"""Pilot-observation joint PUSCH IRC for a semi-unitary SRS receive beamspace.

Train on the representative PRB and two adjacent PRBs within each half-band.
Fit the central data PRB using noise-adaptive smoothing across the three
local PRBs. Covariance training removes the four home frequency-domain
codes per PRB and DM-RS symbol, including unused codes.
"""
from functools import lru_cache
import math

import numpy as np
import torch

from .r19_array import rx_panel
from .r19_dmrs import DMRS_NOISE_VARIANCE, representative_prbs, type1_pilot_grids


@lru_cache(maxsize=64)
def _training_pilots(widths, num_cells, slot_in_frame, device, dmrs_symbols=1, ruu_mode="flat"):
    if min(widths) < 6:
        raise ValueError("Three covariance-training PRBs must fit in each half-band")
    if ruu_mode not in ("flat", "linear"):
        raise ValueError("ruu_mode must be 'flat' or 'linear'")
    prbs = representative_prbs(widths)[:, None] + np.array([-1, 0, 1])
    pilot = type1_pilot_grids(prbs.ravel(), num_cells, slot_in_frame, dmrs_symbols)
    pilot = pilot.reshape(len(widths), 2, 3, num_cells, 4 * dmrs_symbols, 12 * dmrs_symbols)
    # Project each symbol separately so time evolution in the home CFR does
    # not leak into the residual. On a given symbol time-OCC only changes a
    # port's sign, so ports 0–3 span all home pilot signals on that symbol.
    # Keep the disjoint combs as separate strata for covariance shrinkage.
    cols = 2 if ruu_mode == "linear" else 4
    nullspace = np.zeros((*pilot.shape[:-2], 12 * dmrs_symbols, 2 * cols * dmrs_symbols), dtype=np.complex64)
    df = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], dtype=np.float64)
    for comb in (0, 1):
        for symbol in range(dmrs_symbols):
            tones = slice(12 * symbol + comb, 12 * (symbol + 1), 2)
            first = cols * (comb * dmrs_symbols + symbol)
            x = pilot[..., 2*comb:2*comb+2, tones]
            basis = x if ruu_mode == "flat" else np.concatenate((x, x * df), axis=-2)
            q, _ = np.linalg.qr(basis.conj().swapaxes(-1, -2).astype(np.complex128), mode="complete")
            nullspace[..., tones, first:first+cols] = q[..., 6 - cols:]
    return torch.as_tensor(pilot, device=device), torch.as_tensor(nullspace.copy(), device=device)


def covariance_from_snapshots(samples, *, strata=1, return_sample=False):
    """Shrink the beamspace sample covariance toward its scaled identity.

    Shrinkage estimates the sampling variance of traceless sample outer
    products, divided by their squared sample-mean norm. This is the
    finite-sample complex Ledoit-Wolf moment estimate; no true covariance
    or true channel is required. Unit thermal noise sets the loading floor.
    """
    if samples.ndim < 2:
        raise ValueError("samples must have at least two dimensions [..., d, n]")
    if isinstance(strata, (bool, np.bool_)) or not isinstance(strata, (int, np.integer)) or int(strata) < 1:
        raise ValueError("strata must be a positive integer")
    strata = int(strata)
    d, n = samples.shape[-2:]
    if d < 1:
        raise ValueError("snapshot dimension d must be at least 1")
    if n < 2 or n % strata != 0 or (n // strata) < 2:
        raise ValueError(
            f"need at least two snapshots per stratum and n divisible by strata (got n={n}, strata={strata})"
        )
    work_dtype = torch.complex128 if samples.is_complex() else torch.float64
    if samples.numel() == 0:
        cov = torch.empty((*samples.shape[:-2], d, d), device=samples.device, dtype=samples.dtype)
        weight_out = torch.empty(samples.shape[:-2], device=samples.device, dtype=samples.real.dtype)
        return (cov, weight_out, cov.clone()) if return_sample else (cov, weight_out)
    if samples.is_complex():
        s_max = torch.maximum(samples.real.abs(), samples.imag.abs()).amax()
        finite_ok = torch.isfinite(samples.real).all() & torch.isfinite(samples.imag).all()
    else:
        s_max = samples.abs().amax()
        finite_ok = torch.isfinite(samples).all()
    ok_val, max_val = torch.stack((finite_ok.to(torch.float64), s_max.to(torch.float64))).tolist()
    if not ok_val:
        raise ValueError("samples must be finite")
    s = samples.to(work_dtype)
    scale2 = 1.0
    if 1e30 < max_val < 1e150:
        exp = math.floor(math.log2(max_val))
        s = s * math.ldexp(1.0, -exp)
        scale2 = math.ldexp(1.0, 2 * exp)
    eye = torch.eye(d, device=samples.device, dtype=work_dtype)
    norms2 = s.abs().square().sum(-2)
    if strata == 1:
        sample_cov = (s @ s.mH) / n
        sample_cov = 0.5 * sample_cov + 0.5 * sample_cov.mH
        scale = sample_cov.diagonal(dim1=-2, dim2=-1).real.mean(-1)
        anisotropy = (sample_cov - scale[..., None, None] * eye).abs().square().sum((-1, -2))
        variance = ((1. - 1./d) * norms2.square().mean(-1) - anisotropy) / (n - 1)
    else:
        # Estimate uncertainty *within* each of the equally weighted combs, and reuse
        # the comb covariances to form sample_cov = mean(comb_cov) without a second GEMM.
        groups = s.unflatten(-1, (strata, n // strata)).transpose(-3, -2)
        comb_cov = (groups @ groups.mH) / groups.size(-1)
        sample_cov = comb_cov.mean(-3)
        sample_cov = 0.5 * sample_cov + 0.5 * sample_cov.mH
        scale = sample_cov.diagonal(dim1=-2, dim2=-1).real.mean(-1)
        anisotropy = (sample_cov - scale[..., None, None] * eye).abs().square().sum((-1, -2))
        comb_mean = comb_cov.diagonal(dim1=-2, dim2=-1).real.mean(-1)
        comb_anisotropy = (comb_cov - comb_mean[..., None, None] * eye).abs().square().sum((-2, -1))
        fourth = norms2.unflatten(-1, (strata, n // strata)).square().mean(-1)
        variance = (((1. - 1./d) * fourth - comb_anisotropy).clamp_min(0).mean(-1)
                    / (strata * (groups.size(-1) - 1)))
    work_eps = torch.finfo(scale.dtype).eps
    out_eps = torch.finfo(samples.real.dtype).eps
    weight = torch.where(anisotropy > 0, variance / anisotropy.clamp_min(work_eps**2), 1.).clamp(0., 1.)
    if n >= d:
        minimum = torch.linalg.eigvalsh(sample_cov)[..., 0]
    if scale2 != 1.0:
        sample_cov = sample_cov * scale2
        scale = scale * scale2
        if n >= d:
            minimum = minimum * scale2
    jitter = out_eps * d * scale.clamp_min(1.)
    loading = weight * scale.clamp_min(1.) + jitter
    # Always verify the minimum eigenvalue in double precision so numerical
    # cancellation or downcasting cannot violate the unit thermal floor.
    # When n < d, sample_cov is rank-deficient so lambda_min == 0 identically.
    if n < d:
        required = 1. + jitter
    else:
        required = 1. - (1. - weight) * minimum + jitter
    loading = torch.maximum(loading, required)
    cov_64 = (1. - weight[..., None, None]) * sample_cov + loading[..., None, None] * eye
    weight_out = weight.to(samples.real.dtype)
    keep_double = False
    if samples.real.dtype == torch.float32 and max_val > 1e18:
        max_diag = cov_64.diagonal(dim1=-2, dim2=-1).real.amax()
        if return_sample:
            max_diag = torch.maximum(max_diag, sample_cov.diagonal(dim1=-2, dim2=-1).real.amax())
        max_d_val = float(max_diag.item())
        keep_double = (not math.isfinite(max_d_val)) or (max_d_val > torch.finfo(torch.float32).max)
    cov = cov_64 if keep_double else cov_64.to(samples.dtype)
    if return_sample:
        raw_out = sample_cov if keep_double else sample_cov.to(samples.dtype)
        return cov, weight_out, raw_out
    return cov, weight_out


def estimate_from_pilots(observation, own_pilots, nullspace, active, *, return_sample=False, port_mapping=None):
    """Fit the home channel and external covariance from received pilots only.

    Shapes are [..., 3 PRBs, d, 12*symbols], [..., 3, 4 ports, 12*symbols],
    [..., 3, 12*symbols, residual dimensions], and [..., 4 ports].
    """
    # [PRB,beam,comb,residual] -> [beam,comb*PRB*residual].
    projected = (observation @ nullspace).unflatten(-1,(2,-1))
    residual = projected.movedim(-4,-2).flatten(-3)
    variance = DMRS_NOISE_VARIANCE / (own_pilots.shape[-1] // 12)
    per_prb = (observation @ own_pilots.mH) * variance
    left, center, right = per_prb.unbind(-3)
    curvature = center - .5*(left + right)
    # The centre-minus-neighbours LS contrast has 3/2 times the noise
    # power of one PRB. Estimate it from the matching comb's nullspace;
    # only smooth the noise fraction of the observed contrast. The flat
    # case pools all three equally; coherent curvature is retained.
    projected_power = projected.abs().square().sum(-3).mean((-3,-1))
    # Scale the LS noise by the observation's comb. The wide double-symbol
    # set occupies comb 0 exclusively, including its time-OCC ports.
    noise = (1.5 * variance * projected_power).repeat_interleave(2, dim=-1)
    if port_mapping is not None:
        comb = (port_mapping % 4) // 2
        noise = (1.5 * variance * projected_power).gather(-1, comb[:, None, :].expand_as(noise))
    contrast = curvature.abs().square().sum(-2)
    smooth = (noise / contrast.clamp_min(torch.finfo(contrast.dtype).tiny)).clamp(max=1.)
    ls = (center - (2./3.) * smooth.unsqueeze(-2) * curvature) * active.unsqueeze(-2)
    return (ls, *covariance_from_snapshots(residual, strata=2, return_sample=return_sample))


def _robust_joint_weights_subset(h, r):
    """Exact whitened-SVD MMSE combiner for ill-conditioned or extreme-scale batches."""
    m = h.size(-2)
    eps64 = torch.finfo(torch.float64).eps
    r_sym = 0.5 * (r + r.mH)
    if r_sym.is_complex():
        r_max = torch.maximum(r_sym.real.abs(), r_sym.imag.abs()).amax(dim=(-2, -1))
    else:
        r_max = r_sym.abs().amax(dim=(-2, -1))
    _, r_exp = torch.frexp(r_max.clamp_min(1e-300))
    # Force even exponent so 2^(-r_even/2) = 2^(-r_half_exp) is exact with zero roundoff.
    r_half_exp = r_exp >> 1
    r_scaled = r_sym * torch.ldexp(torch.ones_like(r_max), -(r_half_exp * 2))[:, None, None]
    evals, evecs = torch.linalg.eigh(r_scaled)
    eig_max = evals[:, -1:].clamp_min(1e-300)
    floor = torch.where(evals[:, :1] <= 0.0, eps64 * m * eig_max, torch.full_like(eig_max, 1e-300))
    inv_sqrt_scaled = torch.maximum(evals, floor).rsqrt()

    if h.is_complex():
        h_max = torch.maximum(h.real.abs(), h.imag.abs()).amax(dim=(-2, -1))
    else:
        h_max = h.abs().amax(dim=(-2, -1))
    _, h_exp = torch.frexp(h_max.clamp_min(1e-300))
    h_scaled = h * torch.ldexp(torch.ones_like(h_max), -h_exp)[:, None, None]

    ht_scaled = inv_sqrt_scaled[:, :, None] * (evecs.mH @ h_scaled)
    if ht_scaled.is_complex():
        ht_max = torch.maximum(ht_scaled.real.abs(), ht_scaled.imag.abs()).amax(dim=(-2, -1))
    else:
        ht_max = ht_scaled.abs().amax(dim=(-2, -1))
    _, ht_exp = torch.frexp(ht_max.clamp_min(1e-300))
    ht_unit = ht_scaled * torch.ldexp(torch.ones_like(ht_max), -ht_exp)[:, None, None]

    u_h, s_unit, vh_h = torch.linalg.svd(ht_unit, full_matrices=False)
    s_unit = torch.where(s_unit > 64.0 * eps64 * s_unit[:, :1], s_unit, torch.zeros_like(s_unit))

    tot_exp = ht_exp + h_exp - r_half_exp
    s_nz = s_unit > 0
    s_f, s_e = torch.frexp(torch.where(s_nz, s_unit, torch.ones_like(s_unit)))
    eff_exp = tot_exp[:, None] + s_e
    large_s = eff_exp > 0
    inv_s = torch.ldexp(1.0 / s_f, -eff_exp.clamp(0, 1070))
    small_s = torch.ldexp(s_f, eff_exp.clamp(-1070, 0))
    c_large = torch.ldexp(1.0 / (s_f * (1.0 + inv_s * inv_s)), (-eff_exp - r_half_exp[:, None]).clamp(-1074, 1020))
    c_small = torch.ldexp(s_f / (1.0 + small_s * small_s), (eff_exp - r_half_exp[:, None]).clamp(-1074, 1020))
    coeff_r = torch.where(s_nz, torch.where(large_s, c_large, c_small), torch.zeros_like(s_unit))
    return evecs @ ((inv_sqrt_scaled[:, :, None] * u_h) @ (coeff_r[:, :, None] * vh_h))


def joint_weights(channel_estimate, covariance):
    """One multiuser MMSE combiner for all local layers in the receive basis."""
    # Keep double precision through the factorization to retain the noise
    # floor for nearly collinear layers, falling back to whitened SVD when
    # forming H Hᴴ + R loses precision or Cholesky fails. Stored weights act via Wᴴ.
    work_dtype = torch.complex128 if (channel_estimate.is_complex() or covariance.is_complex()) else torch.float64
    h = channel_estimate.to(work_dtype)
    r = covariance.to(work_dtype)
    batch_shape = torch.broadcast_shapes(h.shape[:-2], r.shape[:-2])
    if h.numel() == 0 or r.numel() == 0:
        return torch.empty((*batch_shape, *h.shape[-2:]), dtype=channel_estimate.dtype, device=channel_estimate.device)
    h = h.expand(*batch_shape, *h.shape[-2:])
    r = r.expand(*batch_shape, *r.shape[-2:])
    a = h @ h.mH + r
    chol, info = torch.linalg.cholesky_ex(a)
    r_diag = r.diagonal(dim1=-2, dim2=-1).real
    min_r = r_diag.amin(dim=-1)
    max_r = r_diag.amax(dim=-1)
    c_diag = chol.diagonal(dim1=-2, dim2=-1).real
    min_c = c_diag.amin(dim=-1)
    max_c = c_diag.amax(dim=-1)
    if h.is_complex():
        h_fin = torch.isfinite(h.real).all(dim=(-2, -1)) & torch.isfinite(h.imag).all(dim=(-2, -1))
        r_fin = torch.isfinite(r.real).all(dim=(-2, -1)) & torch.isfinite(r.imag).all(dim=(-2, -1))
        c_fin = torch.isfinite(chol.real).all(dim=(-2, -1)) & torch.isfinite(chol.imag).all(dim=(-2, -1))
        h_norm_sq = (h.real.square() + h.imag.square()).sum(dim=(-2, -1))
    else:
        h_fin = torch.isfinite(h).all(dim=(-2, -1))
        r_fin = torch.isfinite(r).all(dim=(-2, -1))
        c_fin = torch.isfinite(chol).all(dim=(-2, -1))
        h_norm_sq = h.square().sum(dim=(-2, -1))
    finite_in = h_fin & r_fin
    bad = (
        (~finite_in)
        | (info != 0)
        | (~c_fin)
        | (~torch.isfinite(h_norm_sq))
        | (min_r <= 0.0)
        | (min_c <= 0.0)
        | (max_c > 1e6 * min_c)
        | (max_r > 1e12 * min_r)
        | (h_norm_sq > 1e11 * min_r)
    )
    if not bad.any():
        return torch.cholesky_solve(h, chol).to(channel_estimate.dtype)
    chol_safe = chol.clone()
    eye_m = torch.eye(r.size(-1), dtype=work_dtype, device=h.device)
    chol_safe[bad] = eye_m
    w = torch.cholesky_solve(h, chol_safe)
    if (~finite_in).any():
        w[~finite_in] = float("nan")
    fix = bad & finite_in
    if fix.any():
        w[fix] = _robust_joint_weights_subset(h[fix], r[fix])
    return w.to(channel_estimate.dtype)


def _data_sinr_terms(weights, local, external, gain_estimate=None, *, covariance_estimate=None):
    transfer = weights.mH @ local
    own = transfer.diagonal(dim1=-2, dim2=-1)
    local_power = transfer.abs().square()
    local_power.diagonal(dim1=-2, dim2=-1).zero_()
    thermal = weights.abs().square().sum(-2)
    outside = thermal + (weights.mH @ external).abs().square().sum(-1)
    interference = outside + local_power.sum(-1)
    if gain_estimate is None and covariance_estimate is None:
        return own, None, interference, None
    estimated_transfer = transfer if gain_estimate is None else weights.mH @ gain_estimate
    assumed = estimated_transfer.diagonal(dim1=-2, dim2=-1)
    estimated_leakage = estimated_transfer.abs().square()
    estimated_leakage.diagonal(dim1=-2, dim2=-1).zero_()
    # MU ICE and RCE both learn external interference plus noise from pilots.
    # The separate full-array SU reference assumes a known external covariance.
    if covariance_estimate is None:
        measured_outside = outside
    else:
        w_cov = weights.to(covariance_estimate.dtype)
        measured_outside = (w_cov.conj() * (covariance_estimate @ w_cov)).sum(-2).real.clamp_min(0.).to(outside.dtype)
    metric_variance = measured_outside + estimated_leakage.sum(-1)
    return own, assumed, interference, metric_variance


def data_sinr(weights, local, external, gain_estimate=None, modulation_order=2, *, covariance_estimate=None):
    """Score the physical samples with the gain and disturbance assumed by the demapper."""
    own, assumed, interference, metric_variance = _data_sinr_terms(
        weights, local, external, gain_estimate, covariance_estimate=covariance_estimate)
    if assumed is None:
        std = torch.where(interference > 0, interference, 1.).sqrt()
        return (own.abs() / std).square()
    from .r19_soft_qam import soft_decision_sinr
    return soft_decision_sinr(own, assumed, interference, modulation_order, metric_variance=metric_variance)


def _batched_data_sinr(strata_inputs, modulation_order):
    """Batch multiple strata into a single soft_decision_sinr call with 0-ULP matmul parity."""
    owns, assumeds, interferences, mvars = [], [], [], []
    for w, loc, ext, gain_est, cov_est in strata_inputs:
        own, assumed, interf, mvar = _data_sinr_terms(w, loc, ext, gain_est, covariance_estimate=cov_est)
        owns.append(own)
        assumeds.append(assumed)
        interferences.append(interf)
        mvars.append(mvar)
    from .r19_soft_qam import soft_decision_sinr
    return soft_decision_sinr(
        torch.stack(owns, dim=0),
        torch.stack(assumeds, dim=0),
        torch.stack(interferences, dim=0),
        modulation_order,
        metric_variance=torch.stack(mvars, dim=0),
    )


def _validate_port_mapping(mapping, expected_shape, limit, device, message):
    if torch.is_tensor(mapping):
        if mapping.shape != expected_shape:
            raise ValueError(message)
        if mapping.device.type == "cpu":
            if ((mapping < 0) | (mapping >= limit)).any():
                raise ValueError(message)
            return mapping.to(device=device, dtype=torch.long)
        out = mapping.to(device=device, dtype=torch.long)
        if ((out < 0) | (out >= limit)).any():
            raise ValueError(message)
        return out
    arr = np.asarray(mapping, dtype=np.int64)
    if arr.shape != expected_shape or ((arr < 0) | (arr >= limit)).any():
        raise ValueError(message)
    if not arr.flags.writeable:
        arr = arr.copy()
    return torch.as_tensor(arr, dtype=torch.long, device=device)


@torch.inference_mode()
def mu_pusch_sinr(local, external, local_active, bands, cells, *, band_prbs,
                  slot, seed, dmrs_csi, num_cells, modulation_order=2, external_timing_s=None, pilot_local=None, pilot_external=None,
                  pilot_observation=None, physical_ports=None, num_rx_ant=256,
                  return_diagnostics=False, covariance_observer=None, secondary_data=None, additional_data=None,
                  dmrs_symbols=1, port_mapping=None, external_port_mapping=None, ruu_mode="flat"):
    """Synthesize received pilots, train joint IRC, then measure actual SINR.

    local [V,2,d,4], external [V,2,d,4*num_cells] are true effective data
    channels in the supplied semi-unitary receive basis, in thermal-noise
    units. Pack up to four local layers on disjoint logical slots 0..3;
    pad unused slots with zero. External is indexed by sector*4+logical slot; padding
    and all serving-sector columns must be zero. local_active [V,4] masks
    unused ports. bands and cells are [V]. ICE uses ideal home CSI only.
    pilot_observation [V,2,3,d,12*dmrs_symbols] supplies the noiseless, exact per-RE DMRS
    samples. Controlled tests can omit it and supply PRB-flat channels via
    pilot_local and pilot_external. Omitting all three uses the data channels.
    additional_data supplies later samples with the same layout as local and
    external. Both operational and matched-diagnostic SINRs preserve each
    supplied data sample. Pilot covariance diagnostics use the primary sample.
    """
    if dmrs_csi not in ("ice", "rce"):
        raise ValueError("dmrs_csi must be 'ice' or 'rce'")
    if ruu_mode not in ("flat", "linear"):
        raise ValueError("ruu_mode must be 'flat' or 'linear'")
    device, dtype = local.device, local.dtype
    widths = tuple(int(b) for b in band_prbs)
    bands = torch.as_tensor(bands, dtype=torch.long, device=device)
    cells = torch.as_tensor(cells, dtype=torch.long, device=device)
    active = torch.as_tensor(local_active, dtype=torch.bool, device=device)[:, None, :]
    d = local.shape[-2]
    if (isinstance(dmrs_symbols, (bool, np.bool_)) or not isinstance(dmrs_symbols, (int, np.integer))
            or int(dmrs_symbols) not in (1, 2)):
        raise ValueError("DMRS length must be one or two symbols")
    dmrs_symbols = int(dmrs_symbols)
    re_count = 12 * dmrs_symbols
    grids, complements = _training_pilots(widths, num_cells, int(slot) % 20, device, dmrs_symbols, ruu_mode)
    own = grids[bands, :, :, cells].to(dtype)
    if port_mapping is None:
        own = own[..., :4, :]
    else:
        port_mapping = _validate_port_mapping(
            port_mapping, (len(cells), 4), own.size(-2), device,
            "Provide one valid DMRS port for each local layer slot",
        )
        index = port_mapping[:, None, None, :, None].expand(-1, 2, own.size(2), -1, re_count)
        own = own.gather(-2, index)
    nullspace = complements[bands, :, :, cells].to(dtype)
    if pilot_observation is None:
        if external_port_mapping is None:
            tx_pilots = grids[bands, ..., :4, :].to(dtype).flatten(-3, -2)
        else:
            if torch.is_tensor(external_port_mapping):
                ext_src = (external_port_mapping.unsqueeze(0).expand(len(cells), -1, -1)
                           if external_port_mapping.ndim == 2 and external_port_mapping.shape == (num_cells, 4)
                           else external_port_mapping)
            else:
                ext_arr = np.asarray(external_port_mapping, dtype=np.int64)
                ext_src = (np.broadcast_to(ext_arr, (len(cells), num_cells, 4))
                           if ext_arr.ndim == 2 and ext_arr.shape == (num_cells, 4) else ext_arr)
            ext_ports = _validate_port_mapping(
                ext_src, (len(cells), num_cells, 4), grids.size(-2), device,
                "Provide four valid DMRS ports for each external cell",
            )
            ext_index = ext_ports[:, None, None, :, :, None].expand(-1, 2, grids.size(2), -1, -1, re_count)
            tx_pilots = grids[bands].gather(-2, ext_index).to(dtype).flatten(-3, -2)
        if (pilot_local is None) != (pilot_external is None):
            raise ValueError("Supply both three-PRB training channels together")
        if pilot_local is None:
            pilot_local = local.unsqueeze(-3)
            pilot_external = external.unsqueeze(-3)
        elif (pilot_local.shape != local.shape[:-2] + (3,) + local.shape[-2:]
              or pilot_external.shape != external.shape[:-2] + (3,) + external.shape[-2:]):
            raise ValueError("Training channels must include three aligned PRBs per frequency sample")
        if external_timing_s is not None:
            delay = torch.as_tensor(external_timing_s, device=device, dtype=local.real.dtype)
            if delay.shape != (len(cells), external.size(-1)):
                raise ValueError("Provide one serving-referenced delay per victim and foreign port")
            offset_hz = 30000. * (torch.arange(12, device=device, dtype=local.real.dtype) - 5.5).repeat(dmrs_symbols)
            phase = -2*torch.pi * delay[:, None, None, :, None] * offset_hz
            tx_pilots = tx_pilots * torch.polar(torch.ones_like(phase), phase)
        y = pilot_external.to(device=device, dtype=dtype) @ tx_pilots + pilot_local.to(device=device, dtype=dtype) @ own
    else:
        if (pilot_local is not None or pilot_external is not None
                or external_timing_s is not None or external_port_mapping is not None):
            raise ValueError("Supply either the pilot observations or the PRB-center channels")
        if pilot_observation.shape != (*local.shape[:-2], 3, d, re_count):
            raise ValueError("Provide one sample per pilot RE, training PRB and beam")
        y = pilot_observation.to(device=device, dtype=dtype)
    generator = torch.Generator(device=device).manual_seed(
        ((int(seed) ^ 0x44524D55) + int(slot) * 0x9E3779B97F4A7C15) % (1 << 63))
    # Draw once by absolute DFT port so permuting or changing the selected
    # beams preserves common thermal samples on all overlapping directions.
    if physical_ports is not None:
        rx_panel(num_rx_ant)
    port_count = d if physical_ports is None else num_rx_ant
    shape = (len(widths), num_cells, 2, 3, port_count, 12)
    ports = None if physical_ports is None else torch.as_tensor(physical_ports, device=device, dtype=torch.long)

    def _draw_symbol_noise():
        raw = torch.randn(shape, device=device, dtype=dtype, generator=generator)
        if ports is None:
            return raw[bands, cells]
        return raw[bands[:, None], cells[:, None], :, :, ports].permute(0, 2, 3, 1, 4)

    noise = _draw_symbol_noise()
    if dmrs_symbols == 2:
        # Preserve the first-symbol noise on matched single/double grants.
        noise = torch.cat((noise, _draw_symbol_noise()), dim=-1)
    options = {} if port_mapping is None else dict(port_mapping=port_mapping)
    estimated, cov, shrinkage, raw_cov = estimate_from_pilots(y + noise, own, nullspace, active,
                                                               return_sample=True, **options)
    selected = local if dmrs_csi == "ice" else estimated
    weights = joint_weights(selected, cov)
    if not secondary_data:
        secondary = ()
    elif isinstance(secondary_data, tuple) and len(secondary_data) == 4 and not isinstance(secondary_data[0], tuple):
        secondary = (secondary_data,)
    else:
        secondary = secondary_data
    extra_samples = list(additional_data) if additional_data is not None else None
    gain = estimated if dmrs_csi == "rce" else None
    if extra_samples is not None:
        strata_inputs = [(weights, local, external, gain, cov)]
        for local_next, external_next in extra_samples:
            next_weights = weights if dmrs_csi == "rce" else joint_weights(local_next, cov)
            strata_inputs.append((next_weights, local_next, external_next, gain, cov))
        batched = _batched_data_sinr(strata_inputs, modulation_order) * active
        primary = batched[0]
        sinr = primary
        if secondary:
            sinr = primary.clone()
            q = torch.broadcast_to(torch.as_tensor(modulation_order, device=device), primary.shape)
            for groups, local2, external2, ports2 in secondary:
                if dmrs_csi == "rce":
                    w2, gain2 = weights[groups], estimated[groups]
                else:
                    w2, gain2 = joint_weights(local2, cov[groups]), None
                alternate = data_sinr(w2, local2, external2, gain2, q[groups], covariance_estimate=cov[groups])
                ports2_mask = torch.as_tensor(ports2, dtype=torch.bool, device=device) & active[groups]
                sinr[groups] = torch.where(ports2_mask, alternate, sinr[groups])
            result = torch.stack((sinr, *batched[1:].unbind(0)), dim=-1)
        else:
            result = batched.movedim(0, -1)
    else:
        primary = data_sinr(weights, local, external, gain,
                            modulation_order, covariance_estimate=cov) * active
        sinr = primary
        if secondary:
            sinr = primary.clone()
            q = torch.broadcast_to(torch.as_tensor(modulation_order, device=device), primary.shape)
        for groups, local2, external2, ports2 in secondary:
            # RCE retains the very same filter learned from DMRS. ICE has
            # instantaneous local CSI on this RE, and the same measured Ruu.
            if dmrs_csi == "rce":
                w2, gain2 = weights[groups], estimated[groups]
            else:
                w2, gain2 = joint_weights(local2, cov[groups]), None
            alternate = data_sinr(w2, local2, external2, gain2, q[groups], covariance_estimate=cov[groups])
            ports2_mask = torch.as_tensor(ports2, dtype=torch.bool, device=device) & active[groups]
            sinr[groups] = torch.where(ports2_mask, alternate, sinr[groups])
        result = sinr
    if covariance_observer is not None:
        covariance_observer(raw_cov)
    if not return_diagnostics:
        return result
    # True covariance is constructed only after the receiver output is fixed.
    ref = external @ external.mH + torch.eye(d, device=device, dtype=dtype)
    def nmse(observed, reference):
        energy = reference.abs().square().sum((-1, -2))
        error = (observed - reference).abs().square().sum((-1, -2))
        return torch.where(energy > 0, error / energy.clamp_min(torch.finfo(energy.dtype).tiny), 0.)
    # Compare channel estimates at the exact same grant, CSI age, pilot
    # noise, measured covariance, transmit power, ranks and data channels.
    alt_gain = estimated if dmrs_csi == "ice" else None
    if extra_samples is not None:
        alt_w0 = joint_weights(estimated if dmrs_csi == "ice" else local, cov)
        alt_inputs = [(alt_w0, local, external, alt_gain, cov)]
        for local_next, external_next in extra_samples:
            alt_w = alt_w0 if dmrs_csi == "ice" else joint_weights(local_next, cov)
            alt_inputs.append((alt_w, local_next, external_next, alt_gain, cov))
        alt_batched = _batched_data_sinr(alt_inputs, modulation_order) * active
        if secondary:
            alt_sinr0 = alt_batched[0].clone()
            for groups, local2, external2, ports2 in secondary:
                alternate_estimate = estimated[groups] if dmrs_csi == "ice" else local2
                alternate_gain = alternate_estimate if dmrs_csi == "ice" else None
                control = data_sinr(joint_weights(alternate_estimate, cov[groups]), local2, external2,
                                    alternate_gain, q[groups], covariance_estimate=cov[groups])
                ports2_mask = torch.as_tensor(ports2, dtype=torch.bool, device=device) & active[groups]
                alt_sinr0[groups] = torch.where(ports2_mask, control, alt_sinr0[groups])
            alt_sinr = torch.stack((alt_sinr0, *alt_batched[1:].unbind(0)), dim=-1)
        else:
            alt_sinr = alt_batched.movedim(0, -1)
    else:
        alt = estimated if dmrs_csi == "ice" else local
        alt_sinr = data_sinr(joint_weights(alt, cov), local, external, alt_gain,
                             modulation_order, covariance_estimate=cov) * active
        for groups, local2, external2, ports2 in secondary:
            alternate_estimate = estimated[groups] if dmrs_csi == "ice" else local2
            alternate_gain = alternate_estimate if dmrs_csi == "ice" else None
            control = data_sinr(joint_weights(alternate_estimate, cov[groups]), local2, external2,
                                alternate_gain, q[groups], covariance_estimate=cov[groups])
            ports2_mask = torch.as_tensor(ports2, dtype=torch.bool, device=device) & active[groups]
            alt_sinr[groups] = torch.where(ports2_mask, control, alt_sinr[groups])
    ice, rce = (result, alt_sinr) if dmrs_csi == "ice" else (alt_sinr, result)
    return result, dict(covariance_nmse=nmse(cov, ref), shrinkage=shrinkage,
                      ls_nmse=nmse(estimated, local),
                      covariance_snapshots=(12 if ruu_mode == "linear" else 24) * dmrs_symbols,
                      matched_ice_sinr=ice, matched_rce_sinr=rce)
