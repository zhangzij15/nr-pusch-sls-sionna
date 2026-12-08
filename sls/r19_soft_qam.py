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
    gray = np.argsort(pam(order//2, normalize=False, precision="double").real)
    size = levels.size
    indices = []
    for bit in range(order//2):
        labels = (gray >> bit) & 1
        indices.append(tuple(torch.as_tensor(x, device=device) for x in
                             (np.flatnonzero(labels == 0), np.flatnonzero(labels == 1),
                              labels[size//2:].astype(bool))))
    nodes, weights = np.polynomial.hermite.hermgauss(20)
    return (*(torch.as_tensor(x, device=device, dtype=dtype)
              for x in (levels, nodes, weights / math.sqrt(math.pi))), indices)


@lru_cache(maxsize=8)
def _piecewise_nodes(device, dtype):
    nodes, weights = np.polynomial.legendre.leggauss(8)
    return tuple(torch.as_tensor(x, device=device, dtype=dtype) for x in (
        nodes, weights, [-12., -8., -5., -3., -1., 1., 3., 5., 8., 12.]))


def _sharp_rule(center, amplitude, levels, scale, logarithmic, decoder_excess):
    """Resolve PAM decision transitions and the high-SNR Gaussian tail in noise coordinates."""
    nodes, weights, base = _piecewise_nodes(center.device, center.dtype)
    boundary = (amplitude[:, None] * ((levels[1:] + levels[:-1]) / 2))[:, None, None, :] - center[..., None]
    inverse_slope = (1. / (2*(levels[1] - levels[0])*amplitude*scale))[:, None, None, None]
    transition = 3 * inverse_slope
    cuts = (boundary-transition, boundary, boundary+transition)
    if decoder_excess:
        sat = DECODER_LLR_MAX * inverse_slope
        cuts += (boundary-sat, boundary+sat)
    edges = base.expand(*center.shape, -1)
    if logarithmic:
        # In the deep tail the decision surface can be many noise standard
        # deviations away. Include its Gaussian decay scale, as well as the
        # Gaussian means tilted by a likelihood ratio between PAM levels.
        span = 5 / (1 + boundary.abs())
        steps = levels[1:] - levels[0]
        shift = (amplitude * scale)[:, None] * steps
        tilt = torch.cat((-shift, shift), -1)[:, None, None, :].expand(*center.shape, -1)
        edges = torch.cat((edges, *cuts, boundary-span, boundary+span, tilt-4, tilt, tilt+4), -1)
    else:
        edges = torch.cat((edges, *(cut.clamp(-12.,12.) for cut in cuts)), -1)
    edges = edges.sort(dim=-1).values
    half = (.5 * edges.diff(dim=-1)).unsqueeze(-1)
    noise = (edges[..., :-1, None] + half * (1. + nodes)).flatten(-2)
    measure = (half * (weights / math.sqrt(math.pi))).flatten(-2)
    return center[..., None] + noise, measure.log()-noise.square() if logarithmic else measure*(-noise.square()).exp()


def _bit_loss(real, imag, assumed, order, *, metric_scale=None, aligned=False, logarithmic=False,
              decoder_excess=False, centered=False):
    # Fixed Hermite nodes work well for broad likelihoods. A steep LLR can
    # switch sign between those nodes, so integrate on both sides explicitly.
    levels = _constants(order, real.device, real.dtype)[0]
    scale = torch.ones_like(assumed) if metric_scale is None else metric_scale
    slope = 2*(levels[1]-levels[0])*assumed*scale
    sharp = slope > 4.
    if logarithmic and decoder_excess:
        sharp |= slope*(real.abs() + imag.abs()) > DECODER_LLR_MAX
    result = torch.empty_like(real)
    for is_sharp in (False, True):
        subset = sharp if is_sharp else ~sharp
        if subset.any():
            result[subset] = _integrate_loss(real[subset], imag[subset], assumed[subset], order, scale[subset],
                                             aligned, logarithmic, is_sharp, decoder_excess, centered)
    return result


def _integrate_loss(real, imag, assumed, order, metric_scale, aligned, logarithmic, sharp, decoder_excess, centered):
    # All amplitudes are in units of the complex disturbance standard deviation.
    levels, nodes, weights, indices = _constants(order, real.device, real.dtype)
    in_phase = levels[len(levels)//2:]
    quadrature = levels[:1] if aligned else levels
    center = real[:, None, None]*in_phase[None, :, None] - imag[:, None, None]*quadrature
    if sharp:
        samples, weights = _sharp_rule(center, assumed, levels, metric_scale, logarithmic, decoder_excess)
    else:
        samples = center[..., None] + nodes
        if logarithmic:
            weights = weights.log()
    scale = metric_scale[:, None, None, None]
    if order == 2:
        # For positive true I, this is log p(y|+a)/p(y|-a).
        llr = 4*levels[-1]*assumed[:, None, None, None]*samples*scale
        signed_errors = [-llr]
    else:
        reference = (assumed[:, None] * levels)[:, None, None, None, :]
        if centered:
            # Cancel the common squared observation before computing either
            # partition. Evaluate nearly equal log-partitions relative to
            # their common value at a zero decoder metric.
            metric = (2*samples[..., None] - reference) * (reference * scale[..., None])
            small_metric = metric.abs().amax(-1) < 1.
            relative = torch.expm1(metric.clamp(-1., 1.))
        else:
            metric = -(samples[..., None] - reference).square()
            metric *= scale[..., None]
        signed_errors = []
        for zeros, ones, true_labels in indices:
            llr = torch.logsumexp(metric[..., ones], -1) - torch.logsumexp(metric[..., zeros], -1)
            if centered:
                relative_llr = torch.log1p(relative[..., ones].mean(-1)) - torch.log1p(relative[..., zeros].mean(-1))
                llr = torch.where(small_metric, relative_llr, llr)
            signed_errors.append(torch.where(true_labels[None, :, None, None], -llr, llr))
    if centered:
        errors = torch.stack(signed_errors)
        half = .5 * (errors.clamp(-DECODER_LLR_MAX, DECODER_LLR_MAX) if decoder_excess else errors)
        # softplus(x) - ln(2) = x/2 + log(cosh(x/2)). Keep the
        # quadratic term accurate at low information and avoid overflow.
        magnitude = half.abs()
        log_cosh = torch.where(magnitude < 1., torch.log1p(2*torch.sinh(.5*magnitude.clamp_max(1.)).square()),
                               magnitude + softplus(-2*magnitude) - math.log(2.))
        return ((half + log_cosh) * weights).sum(-1).mean((0, 2, 3))
    if decoder_excess:
        # Subtract the universal loss at perfect decisions analytically:
        # softplus(x)-softplus(-L) = log1p(sigmoid(-L)*expm1(x+L)).
        # This preserves the invertible excess in the saturated high-SNR tail.
        p_floor = 1. / (1. + math.exp(DECODER_LLR_MAX))
        losses = [torch.log1p(p_floor*torch.expm1(x.clamp(-DECODER_LLR_MAX, DECODER_LLR_MAX) + DECODER_LLR_MAX))
                  for x in signed_errors]
        if logarithmic:
            log_losses = torch.stack([torch.logsumexp(x.log() + weights, -1) for x in losses], -1).flatten(1)
            return torch.logsumexp(log_losses, -1) - math.log(log_losses.size(-1))
        return (sum(losses)*weights).sum(-1).mean((1, 2)) / len(losses)
    if logarithmic:
        # log(softplus(x)) tends to x for negative x. Retain the exponent
        # even when the probability itself would underflow double precision.
        log_losses = []
        for value in signed_errors:
            log_softplus = torch.where(value < -40., value, softplus(value.clamp_min(-40.)).log())
            log_losses.append(torch.logsumexp(log_softplus + weights, -1))
        log_losses = torch.stack(log_losses, -1).flatten(1)
        return torch.logsumexp(log_losses, -1) - math.log(log_losses.size(-1))
    loss = sum(softplus(value) for value in signed_errors)
    return (loss*weights).sum(-1).mean((1, 2)) / len(signed_errors)


@lru_cache(maxsize=12)
def _awgn_curve(order, device, clip_llr):
    # This short one-dimensional inverse is shared across all grants. Match
    # numerical quadrature on the two channels to avoid a baseline offset.
    db = torch.arange(-100., 60.01, .05, dtype=torch.float64)
    amp = torch.pow(10., db/20.)
    axis = -torch.cat([_bit_loss(a, torch.zeros_like(a), a, order, aligned=True, logarithmic=True, decoder_excess=clip_llr)
                       for a in amp.split(256)])
    axis = torch.cummax(axis, dim=0).values
    return axis.to(device), db.to(device)


@torch.inference_mode()
def soft_decision_sinr(wanted, assumed, variance, modulation_order=2, *, metric_variance=None, clip_llr=True):
    """AWGN-equivalent SINR with LDPC input saturation. Disable clipping for raw APP diagnostics."""
    variance = torch.as_tensor(variance, dtype=wanted.real.dtype, device=wanted.device)
    if metric_variance is None:
        metric_variance = variance
    else:
        metric_variance = torch.as_tensor(metric_variance, dtype=variance.dtype, device=variance.device)
    wanted, assumed, variance, metric_variance = torch.broadcast_tensors(wanted, assumed, variance, metric_variance)
    orders = torch.broadcast_to(torch.as_tensor(modulation_order, device=wanted.device), wanted.shape)
    if not torch.all((orders == 2) | (orders == 4) | (orders == 6)):
        raise ValueError("Table 1 supports 2, 4 or 6 bits per QAM symbol")
    # Standardize the amplitude before squaring. An arbitrary small filter
    # normalization can make |wanted|² underflow while its SINR is finite.
    std = torch.where(variance > 0, variance, 1.).sqrt()
    coherent = (wanted.abs() / std).square()
    usable = (assumed.abs() > 0) & (wanted.abs() > 0) & (variance > 0) & (metric_variance > 0)
    # Independently contracted matrix diagonals can differ by several ULPs.
    eps = torch.finfo(wanted.real.dtype).eps
    same_gain = (wanted-assumed).abs() <= 8*eps*torch.maximum(wanted.abs(), assumed.abs())
    same_variance = (variance-metric_variance).abs() <= 8*eps*torch.maximum(variance, metric_variance)
    matched = same_gain & same_variance & usable
    result = torch.where(matched, coherent, 0.)
    for order in (2, 4, 6):
        selected = usable & ~matched & (orders == order)
        if not selected.any():
            continue
        h, est = wanted[selected], assumed[selected]
        std = variance[selected].sqrt()
        rotated = h * (est.conj()/est.abs()) / std
        amp = est.abs() / std
        scale_d = variance[selected].double() / metric_variance[selected].double()
        scale = scale_d.to(amp.dtype)
        # With the two axes aligned, the orthogonal PAM symbol has no
        # influence on a bit metric. Allow only roundoff in this decision.
        aligned = rotated.imag.abs() <= 8*eps*rotated.real.abs()
        target = torch.empty_like(amp, dtype=torch.float64)
        zero_information = math.log(2.) - (LOSS_FLOOR if clip_llr else 0.)
        zero_target = -math.log(zero_information)
        for same_axes in (True, False):
            subset = aligned if same_axes else ~aligned
            if not subset.any():
                continue
            # Bound working memory. Use log-domain integration only in the
            # near-zero-loss tail, and double near the zero-information limit.
            subset_target = []
            for z, a, s, sd in zip(rotated[subset].split(128), amp[subset].split(128),
                                   scale[subset].split(128), scale_d[subset].split(128)):
                if a.dtype == torch.float32:
                    bound = 2.0 * (z.real.abs() + z.imag.abs()) + 1.5 * a + 12.0
                    overflow = (~torch.isfinite(s)) | (bound.double().square() * sd > 1e35)
                else:
                    overflow = None
                if overflow is not None and overflow.any():
                    loss = torch.full(a.shape, float("nan"), dtype=torch.float64, device=a.device)
                    safe = ~overflow
                    if safe.any():
                        loss[safe] = _bit_loss(z.real[safe], z.imag[safe], a[safe], order,
                                               metric_scale=s[safe], aligned=same_axes,
                                               decoder_excess=clip_llr).double()
                else:
                    loss = _bit_loss(z.real, z.imag, a, order, metric_scale=s, aligned=same_axes,
                                     decoder_excess=clip_llr).double()
                log_loss = loss.log()
                sensitive = ~torch.isfinite(loss) | (loss < 1e-25) | ((loss-zero_information).abs() < 1e-4)
                if sensitive.any():
                    zd, ad = z[sensitive].to(torch.complex128), a[sensitive].double()
                    log_loss[sensitive] = _bit_loss(zd.real, zd.imag, ad, order, metric_scale=sd[sensitive],
                                                     aligned=same_axes, logarithmic=True, decoder_excess=clip_llr)
                subset_target.append(-log_loss)
            target[subset] = torch.cat(subset_target)
        axis, db = _awgn_curve(order, wanted.device, clip_llr)
        upper = torch.searchsorted(axis, target).clamp(1, len(axis)-1)
        lo = upper-1
        frac = ((target-axis[lo]) / (axis[upper]-axis[lo]).clamp_min(1e-15)).clamp(0., 1.)
        equivalent = torch.pow(10., (db[lo] + frac*(db[upper]-db[lo]))/10.)
        below_grid = target < axis[0]
        equivalent = equivalent.masked_fill(below_grid, 0.)
        # Invert from zero to the first AWGN point in linear SINR. Integrate
        # loss relative to zero information there to retain tiny gains that
        # are lost when subtracting the two uncentered expectations.
        floor_information = -zero_information * torch.expm1(zero_target - axis[0])
        near_zero = below_grid & (target >= zero_target - 1e-12)
        for same_axes in (True, False):
            subset = near_zero & (aligned == same_axes)
            indices = torch.where(subset)[0]
            for block in indices.split(128):
                if not block.numel():
                    continue
                z, a, s = rotated[block].to(torch.complex128), amp[block].double(), scale_d[block]
                loss = _bit_loss(z.real, z.imag, a, order, metric_scale=s, aligned=same_axes,
                                 decoder_excess=clip_llr, centered=True)
                equivalent[block] = (-loss / floor_information).clamp(0., 1.) * torch.pow(10., db[0]/10.)
        result[selected] = torch.minimum(equivalent.to(result.dtype), coherent[selected])
    return result
