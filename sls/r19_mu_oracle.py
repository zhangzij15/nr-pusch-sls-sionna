"""Sampled, post-decoding precoder upper bound on the actual projected PUSCH."""
import math

import numpy as np
import torch


RATE_TOLERANCE = 1e-3  # bit/s/Hz
SEMIUNITARY_TOLERANCE = 1e-5


def _svd_whiten(interf, physical):
    """Exact SVD whitening (I + B B^H)^{-1/2} @ physical without squaring B."""
    if interf.size(-1) == 0:
        return physical
    eps64 = torch.finfo(torch.float64).eps
    b_scale = torch.maximum(interf.real.abs(), interf.imag.abs()).amax(dim=(-2, -1)).clamp_min(1.0)
    u, s_s, _ = torch.linalg.svd(interf / b_scale[..., None, None], full_matrices=True)
    s_max = s_s[..., :1]
    s_s = torch.where(s_s > 64.0 * eps64 * s_max, s_s, torch.zeros_like(s_s))
    s = s_s * b_scale[..., None]
    m = s.shape[-1]
    inv_root = torch.ones((*interf.shape[:-2], interf.size(-2)), dtype=torch.float64, device=interf.device)
    inv_root[..., :m] = 1.0 / torch.hypot(torch.ones_like(s), s)
    return inv_root.unsqueeze(-1) * (u.mH @ physical)


def _svd_log2_det(mat, top_k=None, mode_weights=None):
    """Compute sum log2(1 + weight_i * sigma_i(mat)^2) safely via rescaled SVD."""
    eps64 = torch.finfo(torch.float64).eps
    m_scale = torch.maximum(mat.real.abs(), mat.imag.abs()).amax(dim=(-2, -1)).clamp_min(1.0)
    s_s = torch.linalg.svdvals(mat / m_scale[..., None, None])
    s_max = s_s[..., :1]
    s_s = torch.where(s_s > 64.0 * eps64 * s_max, s_s, torch.zeros_like(s_s))
    s_asc = (s_s * m_scale[..., None]).flip(-1)
    if top_k is not None:
        if s_asc.size(-1) < top_k:
            pad = torch.zeros((*s_asc.shape[:-1], top_k - s_asc.size(-1)),
                              dtype=s_asc.dtype, device=s_asc.device)
            s_asc = torch.cat((pad, s_asc), dim=-1)
        else:
            s_asc = s_asc[..., -top_k:]
    if mode_weights is not None:
        s_asc = s_asc * mode_weights.sqrt()
    big = s_asc > 1e150
    safe_s = torch.where(big, torch.ones_like(s_asc), s_asc)
    log_terms = torch.where(big, 2.0 * torch.log(s_asc.clamp_min(1.0)), torch.log1p(safe_s * safe_s))
    return log_terms.sum(-1) / math.log(2.)


@torch.inference_mode()
def check_mu_oracle(rx, slot, cell, band, users, ranks, starts, channels, local, external, sinr):
    """Return one bound per UE and frequency, holding other transmitted streams fixed.

    channels contains each served UE's unprecoded data CFR [UE,freq,beam,4]
    in the actual receive directions. local and external are the receiver's
    transmitted stream matrices [freq,beam,port], scaled in thermal-noise
    units. The reference may choose its transmit subspace separately at
    each frequency. The operational precoder, powers and decoder are fixed.
    """
    users = np.asarray(users, dtype=np.int64)
    local = local.to(torch.complex128)
    external = external.to(torch.complex128)
    device = local.device
    nfreq, nbeam, nport = local.shape
    thermal = torch.eye(nbeam, dtype=local.dtype, device=device)
    external_cov = thermal + external @ external.mH
    port_ids = torch.arange(nport, device=device)
    rows = []
    for index, uid in enumerate(users):
        rank, start = int(ranks[uid]), int(starts[uid])
        if rank < 1 or start < 0 or start + rank > nport:
            raise ValueError("invalid target port allocation")
        ports = slice(start, start + rank)
        precoder = (
            rx.precoder_for(uid, band, rank) if hasattr(rx, "precoder_for") else rx.beam[uid, band]
        )[:, :rank].to(local.dtype)
        is_codebook = getattr(rx, "precoding", "svd") == "codebook"
        full_power_mode = getattr(rx, "full_power_mode", "full")
        gram_w = precoder.mH @ precoder
        mode_weights = None
        if is_codebook and (full_power_mode == "mode1" or rank == 3):
            diag = gram_w.diagonal().real
            offdiag = (gram_w - torch.diag(gram_w.diagonal())).abs().max().item() if rank > 1 else 0.0
            trace_excess = max(0.0, diag.sum().item() / float(rank) - 1.0)
            if rank in (1, 2, 4):
                diag_mean = diag.mean().item()
                diag_spread = (diag - diag_mean).abs().max().item()
                rho_snap = round(4.0 * diag_mean)
                rho_err = abs(diag_mean - rho_snap / 4.0) if 1 <= rho_snap <= 4 else abs(diag_mean - 1.0)
                error = max(offdiag, trace_excess, diag_spread, rho_err)
            else:
                diag_sum = diag.sum().item()
                valid_traces = (3.0,) if full_power_mode == "full" else (2.25, 3.0)
                trace_err = min(abs(diag_sum - target) for target in valid_traces)
                min_diag_deficit = max(0.0, 0.75 - diag.min().item())
                error = max(offdiag, trace_excess, trace_err, min_diag_deficit)
            # Weyl/Fan multiplicative majorization: for orthogonal precoder columns
            # with diagonal Gram D = diag(d), sum log2(1 + eig_i(H W W^H H^H)) <=
            # sum log2(1 + eig_i(H^H H) * d_sorted_i) with both factors sorted ascending.
            mode_weights = torch.sort(diag.clamp_min(0.)).values
        else:
            identity = torch.eye(rank, dtype=local.dtype, device=device)
            error = (gram_w - identity).abs().max().item()
        if not math.isfinite(error) or error > SEMIUNITARY_TOLERANCE:
            raise ValueError(f"non-semiunitary transmit precoder at slot {slot}, UE {uid}: {error:g}")
        amplitude = math.sqrt(rx.prb_w[uid, band] / (rank * rx.noise_w))
        physical = channels[index].to(local.dtype) * amplitude
        # Independent check of port indexing, total power division and basis.
        actual = local[..., ports]
        residual = torch.linalg.vector_norm(physical @ precoder - actual, dim=(-2, -1))
        scale = torch.linalg.vector_norm(actual, dim=(-2, -1))
        if not (residual <= 1e-6 + 1e-5 * scale).all():
            raise ArithmeticError(f"physical/precoded stream mismatch at slot {slot}, UE {uid}")

        peers = local[..., (port_ids < start) | (port_ids >= start + rank)]
        covariance = external_cov + peers @ peers.mH
        chol, info = torch.linalg.cholesky_ex(covariance)
        cov_trace = covariance.diagonal(dim1=-2, dim2=-1).real.sum(-1)
        fast_ok = bool((
            (info == 0)
            & torch.isfinite(cov_trace)
            & (cov_trace <= 1e13)
            & torch.isfinite(chol.real).all(dim=(-2, -1))
            & torch.isfinite(chol.imag).all(dim=(-2, -1))
        ).all().item())
        if fast_ok:
            whitened = torch.linalg.solve_triangular(chol, physical, upper=False)
            w_max = float(torch.maximum(whitened.real.abs(), whitened.imag.abs()).amax().item())
        else:
            whitened = _svd_whiten(torch.cat((external, peers), dim=-1), physical)
            w_max = float("inf")
        if fast_ok and math.isfinite(w_max) and w_max <= 1e6:
            gram = whitened.mH @ whitened
            modes = torch.linalg.eigvalsh(gram)[..., -rank:].clamp_min(0.)
            weighted_modes = modes if mode_weights is None else modes * mode_weights
            optimum = torch.log1p(weighted_modes).sum(-1) / math.log(2.)
            used = whitened @ precoder
            used_modes = torch.linalg.eigvalsh(used.mH @ used).clamp_min(0.)
            precoded = torch.log1p(used_modes).sum(-1) / math.log(2.)
        else:
            optimum = _svd_log2_det(whitened, top_k=rank, mode_weights=mode_weights)
            precoded = _svd_log2_det(whitened @ precoder)
        layers = sinr[..., ports].double()
        received = torch.log1p(layers).sum(-1) / math.log(2.)
        rates = torch.stack((received, precoded, optimum), dim=-1)
        if (not torch.isfinite(rates).all() or (layers < 0).any()
                or (rates[:, :-1] - rates[:, 1:] > RATE_TOLERANCE).any()):
            raise ArithmeticError(f"same-grant rate bound violated at slot {slot}, UE {uid}: {rates.tolist()}")
        for freq, (receiver, precoder_rate, optimal) in zip(range(nfreq), rates.cpu().tolist()):
            rows.append(dict(slot=int(slot), cell=int(cell), band=int(band), uid=int(uid),
                             frequency=freq, rank=rank, receiver_rate=receiver,
                             precoder_logdet=precoder_rate, optimal_logdet=optimal,
                             semiunitarity_error=error))
    return rows
