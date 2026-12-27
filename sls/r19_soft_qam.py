"""Map mismatched APP bit metrics to matched square-QAM AWGN quality before EESM.

For each true bit use log(1+exp(-signed LLR)), averaged over equiprobable
symbols and circular Gaussian disturbance. The production metric uses the
decoder's native LLR scale and Sionna BP's input saturation. Only one real noise dimension
is needed by symmetry and separability of square QAM. See Martinez et al.,
"Bit-Interleaved Coded Modulation Revisited: A Mismatched Decoding Perspective".
"""
from functools import lru_cache
import math

import numpy as np
import torch
from sionna.phy.mapping import pam, qam
from torch.nn.functional import softplus

# Same channel-LLR limit as the Sionna LDPC decoders used for the AWGN curves.
DECODER_LLR_MAX = 20.
LOSS_FLOOR = math.log1p(math.exp(-DECODER_LLR_MAX))


@lru_cache(maxsize=24)
def _constants(order, device, dtype):
    levels = np.unique(qam(order, precision="double").real)
    # PAM indices are the native bit labels for one axis of the QAM grid.
    gray = np.argsort(pam(order // 2, normalize=False, precision="double").real)
    size = levels.size
    indices = []
    for bit in range(order // 2):
        labels = (gray >> bit) & 1
        indices.append(tuple(torch.as_tensor(x, device=device) for x in
                             (np.flatnonzero(labels == 0), np.flatnonzero(labels == 1),
                              labels[size // 2:].astype(bool))))
    nodes, weights = np.polynomial.hermite.hermgauss(20)
    return (*(torch.as_tensor(x, device=device, dtype=dtype)
              for x in (levels, nodes, weights / math.sqrt(math.pi))), indices)


@lru_cache(maxsize=24)
def _stacked_bit_indices(order, device, dtype):
    indices = _constants(order, device, dtype)[3]
    zeros = torch.stack([z for z, _, _ in indices], dim=0)
    ones = torch.stack([o for _, o, _ in indices], dim=0)
    true_labels = torch.stack([t for _, _, t in indices], dim=0).T[None, :, None, None, :].contiguous()
    return zeros, ones, true_labels


@lru_cache(maxsize=8)
def _piecewise_nodes(device, dtype):
    nodes, weights = np.polynomial.legendre.leggauss(8)
    return tuple(torch.as_tensor(x, device=device, dtype=dtype) for x in (
        nodes, weights, [-12., -8., -5., -3., -1., 1., 3., 5., 8., 12.]))


def _sharp_rule(center, amplitude, levels, scale, logarithmic, decoder_excess):
    """Resolve PAM decision transitions and the high-SNR Gaussian tail in noise coordinates."""
    nodes, weights, base = _piecewise_nodes(center.device, center.dtype)
    boundary = (amplitude[:, None] * ((levels[1:] + levels[:-1]) / 2))[:, None, None, :] - center[..., None]
    inverse_slope = (1. / (2 * (levels[1] - levels[0]) * amplitude * scale))[:, None, None, None]
    transition = 3 * inverse_slope
    cuts = (boundary - transition, boundary, boundary + transition)
    if decoder_excess:
        sat = DECODER_LLR_MAX * inverse_slope
        cuts += (boundary - sat, boundary + sat)
    edges = base.expand(*center.shape, -1)
    if logarithmic:
        # In the deep tail the decision surface can be many noise standard
        # deviations away. Include its Gaussian decay scale, as well as the
        # Gaussian means tilted by a likelihood ratio between PAM levels.
        span = 5 / (1 + boundary.abs())
        steps = levels[1:] - levels[0]
        shift = (amplitude * scale)[:, None] * steps
        tilt = torch.cat((-shift, shift), -1)[:, None, None, :].expand(*center.shape, -1)
        edges = torch.cat((edges, *cuts, boundary - span, boundary + span, tilt - 4, tilt, tilt + 4), -1)
    else:
        edges = torch.cat((edges, *(cut.clamp(-12., 12.) for cut in cuts)), -1)
    edges = edges.sort(dim=-1).values
    half = (.5 * edges.diff(dim=-1)).unsqueeze(-1)
    noise = (edges[..., :-1, None] + half * (1. + nodes)).flatten(-2)
    measure = (half * (weights / math.sqrt(math.pi))).flatten(-2)
    return center[..., None] + noise, measure.log() - noise.square() if logarithmic else measure * (-noise.square()).exp()


def _bit_loss(real, imag, assumed, order, *, metric_scale=None, aligned=False, logarithmic=False,
              decoder_excess=False, centered=False):
    # Fixed Hermite nodes work well for broad likelihoods. A steep LLR can
    # switch sign between those nodes, so integrate on both sides explicitly.
    levels = _constants(order, real.device, real.dtype)[0]
    scale = torch.ones_like(assumed) if metric_scale is None else metric_scale
    slope = 2 * (levels[1] - levels[0]) * assumed * scale
    sharp = slope > 4.
    if logarithmic and decoder_excess:
        sharp |= slope * (real.abs() + imag.abs()) > DECODER_LLR_MAX
    sharp_np = sharp.cpu().numpy()
    if not sharp_np.any():
        return _integrate_loss(real, imag, assumed, order, scale,
                               aligned, logarithmic, False, decoder_excess, centered)
    if sharp_np.all():
        return _integrate_loss(real, imag, assumed, order, scale,
                               aligned, logarithmic, True, decoder_excess, centered)
    result = torch.empty_like(real)
    for is_sharp in (False, True):
        idx_np = np.flatnonzero(sharp_np if is_sharp else ~sharp_np)
        idx = torch.as_tensor(idx_np, device=real.device, dtype=torch.long)
        result[idx] = _integrate_loss(real[idx], imag[idx], assumed[idx], order, scale[idx],
                                      aligned, logarithmic, is_sharp, decoder_excess, centered)
    return result


@lru_cache(maxsize=24)
def _pam_tree_signs(order, device, dtype):
    """Return per-bit sign multipliers [n_bits, size // 2] verified against Gray PAM indices."""
    indices = _constants(order, device, dtype)[3]
    expected = {
        4: (([1, 2], [0, 3]), ([2, 3], [0, 1])),
        6: (([1, 2, 5, 6], [0, 3, 4, 7]), ([2, 3, 4, 5], [0, 1, 6, 7]), ([4, 5, 6, 7], [0, 1, 2, 3])),
    }
    if order not in expected:
        return None
    for (z, o, _), (ez, eo) in zip(indices, expected[order]):
        if z.tolist() != ez or o.tolist() != eo:
            return None
    tl = torch.stack([t for _, _, t in indices], dim=0)
    return torch.where(tl, -1.0, 1.0).to(dtype).contiguous()


def _accumulate_qam_loss_from_m(m, signs_per_bit, order, decoder_excess):
    """Compute mean bit loss directly from contiguous m [M_levels, ...] via Gray logaddexp tree."""
    if order == 4:
        llrs = (
            torch.logaddexp(m[0], m[3]) - torch.logaddexp(m[1], m[2]),
            torch.logaddexp(m[0], m[1]) - torch.logaddexp(m[2], m[3]),
        )
    else:
        p01 = torch.logaddexp(m[0], m[1])
        p23 = torch.logaddexp(m[2], m[3])
        p45 = torch.logaddexp(m[4], m[5])
        p67 = torch.logaddexp(m[6], m[7])
        llrs = (
            (torch.logaddexp(torch.logaddexp(m[0], m[3]), torch.logaddexp(m[4], m[7]))
             - torch.logaddexp(torch.logaddexp(m[1], m[2]), torch.logaddexp(m[5], m[6]))),
            torch.logaddexp(p01, p67) - torch.logaddexp(p23, p45),
            torch.logaddexp(p01, p23) - torch.logaddexp(p45, p67),
        )
    p_floor = 1. / (1. + math.exp(DECODER_LLR_MAX)) if decoder_excess else 0.
    total = None
    for llr_k, sgn_k in zip(llrs, signs_per_bit):
        se = llr_k * sgn_k
        if decoder_excess:
            loss_k = torch.log1p(p_floor * torch.expm1(
                se.clamp(-DECODER_LLR_MAX, DECODER_LLR_MAX) + DECODER_LLR_MAX))
        else:
            loss_k = softplus(se)
        total = loss_k if total is None else (total + loss_k)
    return total


def _integrate_sharp_compact(real, imag, assumed, order, metric_scale, aligned, decoder_excess, signs):
    """Deterministic zero-aten::nonzero active-interval compaction for sharp non-log quadrature."""
    n_el = len(real)
    if n_el == 0:
        return torch.empty_like(real)
    device, dtype = real.device, real.dtype
    levels = _constants(order, device, dtype)[0]
    nodes, g_weights, base = _piecewise_nodes(device, dtype)
    in_phase = levels[len(levels) // 2:]
    quadrature = levels[:1] if aligned else levels
    n_in, n_quad, n_bits = len(in_phase), len(quadrature), order // 2
    center = real[:, None, None] * in_phase[None, :, None] - imag[:, None, None] * quadrature
    boundary = (assumed[:, None] * ((levels[1:] + levels[:-1]) / 2))[:, None, None, :] - center[..., None]
    inverse_slope = (1. / (2 * (levels[1] - levels[0]) * assumed * metric_scale))[:, None, None, None]
    transition = 3 * inverse_slope
    cuts = (boundary - transition, boundary, boundary + transition)
    if decoder_excess:
        sat = DECODER_LLR_MAX * inverse_slope
        cuts += (boundary - sat, boundary + sat)
    edges = torch.cat((base.expand(*center.shape, -1), *(cut.clamp(-12., 12.) for cut in cuts)), -1).sort(dim=-1).values
    lo = edges[..., :-1]
    hi = edges[..., 1:]
    half = 0.5 * (hi - lo)
    k_int = lo.shape[-1]
    if dtype == torch.float32 and decoder_excess:
        # exp(-8^2) = 1.6e-28 is 3+ orders below the 1e-25 sensitive fallback threshold when LLRs are clipped.
        active = (half > 0) & (hi > -8.0) & (lo < 8.0)
    else:
        active = half > 0
    counts_b = active.sum(dim=(1, 2, 3))
    ends = counts_b.cumsum(0)
    total, max_m = (int(x) for x in torch.stack((ends[-1], counts_b.max())).tolist())
    if total == 0:
        return torch.zeros_like(real)
    flat_act = active.reshape(-1)
    pos = flat_act.cumsum(0, dtype=torch.int64)
    slot = torch.where(flat_act, pos - 1, total)
    lin_all = torch.arange(flat_act.numel(), device=device, dtype=torch.int64)
    lin_buf = torch.empty(total + 1, device=device, dtype=torch.int64)
    lin_buf.scatter_(0, slot, lin_all)
    lin_idx = lin_buf[:total]

    lo_a = lo.reshape(-1)[lin_idx]
    half_a = half.reshape(-1)[lin_idx]
    biq = lin_idx // k_int
    iq_stride = n_in * n_quad
    b_a = biq // iq_stride
    i_a = (biq // n_quad) % n_in
    cen_a = center.reshape(-1)[biq]
    a_a = assumed[b_a]
    sc_a = metric_scale[b_a]

    w_scale = g_weights / math.sqrt(math.pi)
    ref_levels = levels[:, None]
    contrib_all = real.new_empty((total,))
    inner_chunk = 131072 if dtype == torch.float32 else 32768
    for st in range(0, total, inner_chunk):
        sl = slice(st, st + inner_chunk)
        noise = lo_a[sl, None] + half_a[sl, None] * (1.0 + nodes[None, :])
        smp = cen_a[sl, None] + noise
        w_a = (half_a[sl, None] * w_scale[None, :]) * (-noise.square()).exp()
        ref_v = (ref_levels * a_a[sl][None, :])[:, :, None]
        m = -(smp[None] - ref_v).square() * sc_a[sl][None, :, None]
        ii = i_a[sl]
        signs_per_bit = [signs[k, ii][:, None] for k in range(n_bits)]
        tot = _accumulate_qam_loss_from_m(m, signs_per_bit, order, decoder_excess)
        contrib_all[sl] = (tot * w_a).sum(-1)

    b_starts = ends - counts_b
    local_pos = torch.arange(total, device=device, dtype=torch.int64) - b_starts[b_a]
    acc = real.new_zeros((n_el, max_m))
    acc[b_a, local_pos] = contrib_all
    return (acc.sum(dim=1, dtype=torch.float64) / float(n_in * n_quad * n_bits)).to(dtype)


def _integrate_loss(real, imag, assumed, order, metric_scale, aligned, logarithmic, sharp, decoder_excess, centered):
    # All amplitudes are in units of the complex disturbance standard deviation.
    if order in (4, 6) and not logarithmic and not centered:
        signs = _pam_tree_signs(order, real.device, real.dtype)
        if signs is not None:
            if sharp:
                return _integrate_sharp_compact(real, imag, assumed, order, metric_scale, aligned, decoder_excess, signs)
            levels, nodes, weights, _ = _constants(order, real.device, real.dtype)
            in_phase = levels[len(levels) // 2:]
            quadrature = levels[:1] if aligned else levels
            center = real[:, None, None] * in_phase[None, :, None] - imag[:, None, None] * quadrature
            samples = center[..., None] + nodes
            ref_v = (levels[:, None] * assumed[None, :])[:, :, None, None, None]
            m = -(samples[None] - ref_v).square() * metric_scale[None, :, None, None, None]
            signs_per_bit = [signs[k][None, :, None, None] for k in range(order // 2)]
            total = _accumulate_qam_loss_from_m(m, signs_per_bit, order, decoder_excess)
            return (total * weights).sum(-1).mean((1, 2)) / (order // 2)
    levels, nodes, weights, _ = _constants(order, real.device, real.dtype)
    in_phase = levels[len(levels) // 2:]
    quadrature = levels[:1] if aligned else levels
    center = real[:, None, None] * in_phase[None, :, None] - imag[:, None, None] * quadrature
    if sharp:
        samples, weights = _sharp_rule(center, assumed, levels, metric_scale, logarithmic, decoder_excess)
    else:
        samples = center[..., None] + nodes
        if logarithmic:
            weights = weights.log()
    scale = metric_scale[:, None, None, None]
    if order == 2:
        # For positive true I, this is log p(y|+a)/p(y|-a).
        llr = 4 * levels[-1] * assumed[:, None, None, None] * samples * scale
        signed_errors = (-llr).unsqueeze(0)
    else:
        reference = (assumed[:, None] * levels)[:, None, None, None, :]
        if centered:
            # Cancel the common squared observation before computing either
            # partition. Evaluate nearly equal log-partitions relative to
            # their common value at a zero decoder metric.
            metric = (2 * samples[..., None] - reference) * (reference * scale[..., None])
            small_metric = metric.abs().amax(-1) < 1.
            relative = torch.expm1(metric.clamp(-1., 1.))
        else:
            metric = -(samples[..., None] - reference).square()
            metric *= scale[..., None]
        zeros_idx, ones_idx, true_labels = _stacked_bit_indices(order, real.device, real.dtype)
        llr = torch.logsumexp(metric[..., ones_idx], -1) - torch.logsumexp(metric[..., zeros_idx], -1)
        if centered:
            relative_llr = (torch.log1p(relative[..., ones_idx].mean(-1))
                            - torch.log1p(relative[..., zeros_idx].mean(-1)))
            llr = torch.where(small_metric[..., None], relative_llr, llr)
        signed_errors = torch.where(true_labels, -llr, llr).movedim(-1, 0).contiguous()
    if centered:
        half = .5 * (signed_errors.clamp(-DECODER_LLR_MAX, DECODER_LLR_MAX) if decoder_excess else signed_errors)
        # softplus(x) - ln(2) = x/2 + log(cosh(x/2)). Keep the
        # quadratic term accurate at low information and avoid overflow.
        magnitude = half.abs()
        log_cosh = torch.where(magnitude < 1., torch.log1p(2 * torch.sinh(.5 * magnitude.clamp_max(1.)).square()),
                               magnitude + softplus(-2 * magnitude) - math.log(2.))
        return ((half + log_cosh) * weights).sum(-1).mean((0, 2, 3))
    if decoder_excess:
        # Subtract the universal loss at perfect decisions analytically:
        # softplus(x)-softplus(-L) = log1p(sigmoid(-L)*expm1(x+L)).
        # This preserves the invertible excess in the saturated high-SNR tail.
        p_floor = 1. / (1. + math.exp(DECODER_LLR_MAX))
        losses = torch.log1p(p_floor * torch.expm1(
            signed_errors.clamp(-DECODER_LLR_MAX, DECODER_LLR_MAX) + DECODER_LLR_MAX))
        if logarithmic:
            log_losses = torch.logsumexp(losses.log() + weights, -1).movedim(0, -1).flatten(1)
            return torch.logsumexp(log_losses, -1) - math.log(log_losses.size(-1))
        total = losses[0]
        for bit in range(1, losses.size(0)):
            total = total + losses[bit]
        return (total * weights).sum(-1).mean((1, 2)) / losses.size(0)
    if logarithmic:
        # log(softplus(x)) tends to x for negative x. Retain the exponent
        # even when the probability itself would underflow double precision.
        log_softplus = torch.where(signed_errors < -40., signed_errors, softplus(signed_errors.clamp_min(-40.)).log())
        log_losses = torch.logsumexp(log_softplus + weights, -1).movedim(0, -1).flatten(1)
        return torch.logsumexp(log_losses, -1) - math.log(log_losses.size(-1))
    sp = softplus(signed_errors)
    total = sp[0]
    for bit in range(1, sp.size(0)):
        total = total + sp[bit]
    return (total * weights).sum(-1).mean((1, 2)) / sp.size(0)


@lru_cache(maxsize=12)
def _awgn_curve(order, device, clip_llr):
    # This short one-dimensional inverse is shared across all grants. Match
    # numerical quadrature on the two channels to avoid a baseline offset.
    db = torch.arange(-100., 60.01, .05, dtype=torch.float64)
    amp = torch.pow(10., db / 20.)
    axis = -torch.cat([_bit_loss(a, torch.zeros_like(a), a, order, aligned=True, logarithmic=True, decoder_excess=clip_llr)
                       for a in amp.split(256)])
    axis = torch.cummax(axis, dim=0).values
    return axis.to(device), db.to(device)


def _parse_modulation_orders(modulation_order, shape, device):
    """Validate QAM orders on CPU when possible and return (orders_gpu_or_None, orders_cpu_or_None, present_orders)."""
    if isinstance(modulation_order, (bool, np.bool_)):
        raise ValueError("Table 1 supports 2, 4 or 6 bits per QAM symbol")
    if isinstance(modulation_order, (int, np.integer)):
        val = int(modulation_order)
        if val not in (2, 4, 6):
            raise ValueError("Table 1 supports 2, 4 or 6 bits per QAM symbol")
        return None, None, (val,)
    if torch.is_tensor(modulation_order):
        if (modulation_order.dtype == torch.bool or modulation_order.is_floating_point()
                or modulation_order.is_complex()):
            raise ValueError("Table 1 supports 2, 4 or 6 bits per QAM symbol")
        if modulation_order.device.type == "cpu":
            arr = modulation_order.numpy()
            uniq = np.unique(arr)
            if not np.isin(uniq, (2, 4, 6)).all():
                raise ValueError("Table 1 supports 2, 4 or 6 bits per QAM symbol")
            torch.broadcast_shapes(modulation_order.shape, shape)
            present = tuple(int(o) for o in uniq)
            if len(present) <= 1:
                return None, None, present
            return None, np.broadcast_to(arr, shape), present
        orders = torch.broadcast_to(modulation_order.to(device=device), shape)
        if not torch.all((orders == 2) | (orders == 4) | (orders == 6)):
            raise ValueError("Table 1 supports 2, 4 or 6 bits per QAM symbol")
        return orders, None, (2, 4, 6)
    arr = np.asarray(modulation_order)
    if arr.dtype.kind not in "iu":
        raise ValueError("Table 1 supports 2, 4 or 6 bits per QAM symbol")
    uniq = np.unique(arr)
    if not np.isin(uniq, (2, 4, 6)).all():
        raise ValueError("Table 1 supports 2, 4 or 6 bits per QAM symbol")
    torch.broadcast_shapes(tuple(arr.shape), shape)
    present = tuple(int(o) for o in uniq)
    if len(present) <= 1:
        return None, None, present
    return None, np.broadcast_to(arr, shape), present


def _bucket_chunk_size(order, same_axes, is_sharp, is_double, logarithmic=False):
    """Bound temporary quadrature memory for sharp unaligned high-order QAM without adding syncs."""
    if not is_sharp:
        return 512
    if not is_double and not logarithmic and order in (4, 6):
        # Compact active-interval path chunks internally by active intervals (~35 MB cap),
        # so larger outer chunks minimize syncs and launch overhead.
        return 1024
    if not same_axes:
        if order == 6:
            if is_double:
                return 16 if logarithmic else 32
            return 64
        if order == 4:
            return 64 if is_double else 128
        return 512
    if order == 6 and is_double:
        return 128 if logarithmic else 256
    return 512


def _scaled_demapper_coords(h, est, v_sel):
    """Compute rotated channel & assumed amplitude in float64 without overflow or underflow."""
    h_d = h.to(torch.complex128 if h.is_complex() else torch.float64)
    est_d = est.to(torch.complex128 if est.is_complex() else torch.float64)
    std_d = v_sel.double().sqrt()
    h_max = torch.maximum(h_d.real.abs(), h_d.imag.abs()) if h_d.is_complex() else h_d.abs()
    e_max = torch.maximum(est_d.real.abs(), est_d.imag.abs()) if est_d.is_complex() else est_d.abs()
    s_norm = torch.maximum(torch.maximum(h_max, e_max), std_d).clamp_min(torch.finfo(torch.float64).tiny)
    h_n = h_d / s_norm
    est_n = est_d / s_norm
    std_n = std_d / s_norm
    est_abs_n = est_n.abs()
    rot_n = h_n * (est_n.conj() / est_abs_n)
    rot_r_n = rot_n.real
    rot_i_n = rot_n.imag if rot_n.is_complex() else torch.zeros_like(rot_r_n)
    # Preserve exact h/est geometry while capping >+140 dB SNR (80 dB above the
    # 60 dB AWGN curve ceiling) so quadratic demapper metrics never overflow float64.
    min_n = torch.minimum(h_n.abs(), est_abs_n)
    std_eff = torch.maximum(std_n, min_n * 1e-7)
    rot_r_d = rot_r_n / std_eff
    rot_i_d = rot_i_n / std_eff
    amp_d = est_abs_n / std_eff
    # Bound extreme asymmetric ratios while keeping phase and O(1) partner exact.
    rot_mag = torch.hypot(rot_r_d, rot_i_d)
    rot_cap = torch.where(rot_mag > 1e7, 1e7 / rot_mag.clamp_min(1e7), torch.ones_like(rot_mag))
    rot_r_d = rot_r_d * rot_cap
    rot_i_d = rot_i_d * rot_cap
    amp_d = amp_d.clamp_max(1e7)
    return rot_r_d, rot_i_d, amp_d


@torch.inference_mode()
def soft_decision_sinr(wanted, assumed, variance, modulation_order=2, *, metric_variance=None, clip_llr=True):
    """AWGN-equivalent SINR with LDPC input saturation. Disable clipping for raw APP diagnostics."""
    device = wanted.device
    variance = torch.as_tensor(variance, dtype=wanted.real.dtype, device=device)
    if metric_variance is None:
        metric_variance = variance
    else:
        metric_variance = torch.as_tensor(metric_variance, dtype=variance.dtype, device=device)
    wanted, assumed, variance, metric_variance = torch.broadcast_tensors(wanted, assumed, variance, metric_variance)
    orders_t, orders_cpu, present_orders = _parse_modulation_orders(modulation_order, wanted.shape, device)
    # Standardize the amplitude before squaring. An arbitrary small filter
    # normalization can make |wanted|² underflow while its SINR is finite.
    std = torch.where(variance > 0, variance, 1.).sqrt()
    coherent = (wanted.abs() / std).square()
    usable = (
        torch.isfinite(wanted) & torch.isfinite(assumed)
        & torch.isfinite(variance) & torch.isfinite(metric_variance)
        & (assumed.abs() > 0) & (wanted.abs() > 0) & (variance > 0) & (metric_variance > 0)
    )
    # Independently contracted matrix diagonals can differ by several ULPs.
    eps = torch.finfo(wanted.real.dtype).eps
    same_gain = (wanted - assumed).abs() <= 8 * eps * torch.maximum(wanted.abs(), assumed.abs())
    same_variance = (variance - metric_variance).abs() <= 8 * eps * torch.maximum(variance, metric_variance)
    matched = same_gain & same_variance & usable
    result = torch.where(matched, coherent, 0.)
    if not present_orders:
        return result
    active_mask = (usable & ~matched).reshape(-1)
    wanted_flat = wanted.reshape(-1)
    assumed_flat = assumed.reshape(-1)
    var_flat = variance.reshape(-1)
    mvar_flat = metric_variance.reshape(-1)
    coherent_flat = coherent.reshape(-1)
    result_flat = result.reshape(-1)
    if orders_t is None and active_mask.numel() <= 65536:
        base_np = np.flatnonzero(active_mask.cpu().numpy())
        if base_np.size == 0:
            return result
        if orders_cpu is None:
            order_groups = [(present_orders[0], torch.as_tensor(base_np, device=device, dtype=torch.long))]
        else:
            orders_sel_cpu = orders_cpu.reshape(-1)[base_np]
            parts, sizes, orders_hit = [], [], []
            for order in present_orders:
                sub = base_np[orders_sel_cpu == order]
                if sub.size:
                    orders_hit.append(order)
                    parts.append(sub)
                    sizes.append(int(sub.size))
            packed = torch.as_tensor(np.concatenate(parts), device=device, dtype=torch.long)
            order_groups = list(zip(orders_hit, packed.split(sizes)))
    else:
        base_idx = torch.nonzero(active_mask, as_tuple=True)[0]
        if base_idx.numel() == 0:
            return result
        if orders_t is None and orders_cpu is None:
            order_groups = [(present_orders[0], base_idx)]
        else:
            orders_sel_cpu = (orders_cpu.reshape(-1)[base_idx.cpu().numpy()]
                              if orders_cpu is not None else orders_t.reshape(-1)[base_idx].cpu().numpy())
            order_groups = []
            for order in present_orders:
                pos = np.flatnonzero(orders_sel_cpu == order)
                if pos.size:
                    if pos.size == orders_sel_cpu.size:
                        order_groups.append((order, base_idx))
                    else:
                        order_groups.append((order, base_idx[torch.as_tensor(pos, device=device, dtype=torch.long)]))

    zero_information = math.log(2.) - (LOSS_FLOOR if clip_llr else 0.)
    zero_target = -math.log(zero_information)

    for order, sel_idx in order_groups:
        h = wanted_flat[sel_idx]
        est = assumed_flat[sel_idx]
        v_sel = var_flat[sel_idx]
        mv_sel = mvar_flat[sel_idx]
        rot_r_d, rot_i_d, amp_d = _scaled_demapper_coords(h, est, v_sel)
        scale_d = (v_sel.double() / mv_sel.double()).clamp_max(1e100)
        rot_r = rot_r_d.to(v_sel.dtype)
        rot_i = rot_i_d.to(v_sel.dtype)
        amp = amp_d.to(v_sel.dtype)
        scale = scale_d.to(amp.dtype)
        # With the two axes aligned, the orthogonal PAM symbol has no
        # influence on a bit metric. Allow only roundoff in this decision.
        aligned = rot_i_d.abs() <= 8 * eps * rot_r_d.abs()
        if amp.dtype == torch.float32:
            bound = 2.0 * (rot_r_d.abs() + rot_i_d.abs()) + 1.5 * amp_d + 12.0
            max_coord = torch.maximum(torch.maximum(rot_r_d.abs(), rot_i_d.abs()), amp_d)
            overflow = (
                (~torch.isfinite(scale))
                | (~torch.isfinite(rot_r))
                | (~torch.isfinite(rot_i))
                | (~torch.isfinite(amp))
                | (max_coord > 1e4)
                | (bound.square() * scale_d > 1e35)
            )
        else:
            overflow = torch.zeros_like(aligned)
        levels = _constants(order, device, amp.dtype)[0]
        sharp = (2 * (levels[1] - levels[0]) * amp * scale) > 4.
        # Consolidate all routing flags for this order into one tiny D2H transfer.
        flags = torch.stack((aligned, overflow, sharp), dim=0).cpu().numpy()
        aligned_np, overflow_np, sharp_np = flags[0], flags[1], flags[2]
        safe_np = ~overflow_np
        n_sel = len(amp)
        loss = torch.full((n_sel,), float("nan"), dtype=torch.float64, device=device)
        main_specs, main_parts, main_sizes = [], [], []
        for same_axes in (True, False):
            axis_np = aligned_np if same_axes else ~aligned_np
            for is_sharp in (False, True):
                bucket = np.flatnonzero(safe_np & axis_np & (sharp_np if is_sharp else ~sharp_np))
                if bucket.size:
                    main_specs.append((same_axes, is_sharp, bucket.size == n_sel))
                    if bucket.size != n_sel:
                        main_parts.append(bucket)
                        main_sizes.append(int(bucket.size))
        main_packed = (torch.as_tensor(np.concatenate(main_parts), device=device, dtype=torch.long).split(main_sizes)
                       if main_parts else ())
        packed_iter = iter(main_packed)
        is_double_main = amp.dtype == torch.float64
        for same_axes, is_sharp, is_all in main_specs:
            bucket_t = None if is_all else next(packed_iter)
            bucket_len = n_sel if is_all else len(bucket_t)
            step = _bucket_chunk_size(order, same_axes, is_sharp, is_double_main, logarithmic=False)
            for start in range(0, bucket_len, step):
                idx = slice(start, start + step) if is_all else bucket_t[start:start + step]
                loss[idx] = _integrate_loss(
                    rot_r[idx], rot_i[idx], amp[idx], order, scale[idx],
                    same_axes, False, is_sharp, clip_llr, False,
                ).double()
        log_loss = loss.log()
        tail_floor = 1e-25 if clip_llr else (1e-25 + 1e-12 * (scale_d - 1.).clamp_min(0.))
        sensitive = ~torch.isfinite(loss) | (loss < tail_floor) | ((loss - zero_information).abs() < 1e-4)
        axis, db = _awgn_curve(order, device, clip_llr)
        target = -log_loss
        upper = torch.searchsorted(axis, target).clamp(1, len(axis) - 1)
        lo = upper - 1
        frac = ((target - axis[lo]) / (axis[upper] - axis[lo]).clamp_min(1e-15)).clamp(0., 1.)
        equivalent = torch.pow(10., (db[lo] + frac * (db[upper] - db[lo])) / 10.)
        below_grid = target < axis[0]
        equivalent = equivalent.masked_fill(below_grid, 0.)
        near_zero = below_grid & (target >= zero_target - 1e-12)
        # Bundle both rare FP64 fallback flags into one 2-bool D2H transfer; skip all
        # FP64 casts on the 99.9% fast path where neither sensitive nor near_zero triggers.
        has_sens, has_nz = (bool(x) for x in torch.stack((sensitive.any(), near_zero.any())).tolist())
        slope_d = None
        if has_sens:
            levels_d = _constants(order, device, torch.float64)[0]
            slope_d = 2 * (levels_d[1] - levels_d[0]) * amp_d * scale_d
            sharp_d = slope_d > 4.
            if clip_llr:
                sharp_d = sharp_d | (slope_d * (rot_r_d.abs() + rot_i_d.abs()) > DECODER_LLR_MAX)
            sens_flags = torch.stack((sensitive, sharp_d), dim=0).cpu().numpy()
            sens_np, sharp_d_np = sens_flags[0], sens_flags[1]
            sens_specs, sens_parts, sens_sizes = [], [], []
            for same_axes in (True, False):
                axis_np = aligned_np if same_axes else ~aligned_np
                for is_sharp in (False, True):
                    bucket = np.flatnonzero(sens_np & axis_np & (sharp_d_np if is_sharp else ~sharp_d_np))
                    if bucket.size:
                        sens_specs.append((same_axes, is_sharp, bucket.size == n_sel))
                        if bucket.size != n_sel:
                            sens_parts.append(bucket)
                            sens_sizes.append(int(bucket.size))
            sens_packed = (torch.as_tensor(np.concatenate(sens_parts), device=device, dtype=torch.long).split(sens_sizes)
                           if sens_parts else ())
            sens_iter = iter(sens_packed)
            for same_axes, is_sharp, is_all in sens_specs:
                bucket_t = None if is_all else next(sens_iter)
                bucket_len = n_sel if is_all else len(bucket_t)
                step = _bucket_chunk_size(order, same_axes, is_sharp, True, logarithmic=True)
                for start in range(0, bucket_len, step):
                    idx = slice(start, start + step) if is_all else bucket_t[start:start + step]
                    log_loss[idx] = _integrate_loss(
                        rot_r_d[idx], rot_i_d[idx], amp_d[idx], order, scale_d[idx],
                        same_axes, True, is_sharp, clip_llr, False,
                    )
            target = -log_loss
            upper = torch.searchsorted(axis, target).clamp(1, len(axis) - 1)
            lo = upper - 1
            frac = ((target - axis[lo]) / (axis[upper] - axis[lo]).clamp_min(1e-15)).clamp(0., 1.)
            equivalent = torch.pow(10., (db[lo] + frac * (db[upper] - db[lo])) / 10.)
            below_grid = target < axis[0]
            equivalent = equivalent.masked_fill(below_grid, 0.)
            near_zero = below_grid & (target >= zero_target - 1e-12)
            has_nz = bool(near_zero.any().item())
        if has_nz:
            # Invert from zero to the first AWGN point in linear SINR. Integrate
            # loss relative to zero information there to retain tiny gains that
            # are lost when subtracting the two uncentered expectations.
            if slope_d is None:
                levels_d = _constants(order, device, torch.float64)[0]
                slope_d = 2 * (levels_d[1] - levels_d[0]) * amp_d * scale_d
            floor_information = -zero_information * torch.expm1(zero_target - axis[0])
            sharp_c = slope_d > 4.
            nz_flags = torch.stack((near_zero, sharp_c), dim=0).cpu().numpy()
            nz_np, sharp_c_np = nz_flags[0], nz_flags[1]
            db0_lin = torch.pow(10., db[0] / 10.)
            nz_specs, nz_parts, nz_sizes = [], [], []
            for same_axes in (True, False):
                axis_np = aligned_np if same_axes else ~aligned_np
                for is_sharp in (False, True):
                    bucket = np.flatnonzero(nz_np & axis_np & (sharp_c_np if is_sharp else ~sharp_c_np))
                    if bucket.size:
                        nz_specs.append((same_axes, is_sharp))
                        nz_parts.append(bucket)
                        nz_sizes.append(int(bucket.size))
            nz_packed = (torch.as_tensor(np.concatenate(nz_parts), device=device, dtype=torch.long).split(nz_sizes)
                         if nz_parts else ())
            for (same_axes, is_sharp), bucket_t in zip(nz_specs, nz_packed):
                step = _bucket_chunk_size(order, same_axes, is_sharp, True, logarithmic=False)
                for start in range(0, len(bucket_t), step):
                    idx = bucket_t[start:start + step]
                    c_loss = _integrate_loss(
                        rot_r_d[idx], rot_i_d[idx], amp_d[idx], order, scale_d[idx],
                        same_axes, False, is_sharp, clip_llr, True,
                    )
                    equivalent[idx] = (-c_loss / floor_information).clamp(0., 1.) * db0_lin
        result_flat[sel_idx] = torch.minimum(equivalent.to(result.dtype), coherent_flat[sel_idx])
    return result
