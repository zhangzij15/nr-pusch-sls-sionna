"""Sampled, post-decoding precoder upper bound on the actual projected PUSCH."""
import math

import numpy as np
import torch


RATE_TOLERANCE = 1e-3  # bit/s/Hz
SEMIUNITARY_TOLERANCE = 1e-5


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
        chol = torch.linalg.cholesky(covariance)
        whitened = torch.linalg.solve_triangular(chol, physical, upper=False)
        gram = whitened.mH @ whitened
        modes = torch.linalg.eigvalsh(gram)[..., -rank:].clamp_min(0.)
        weighted_modes = modes if mode_weights is None else modes * mode_weights
        optimum = torch.log1p(weighted_modes).sum(-1) / math.log(2.)
        used = whitened @ precoder
        used_modes = torch.linalg.eigvalsh(used.mH @ used).clamp_min(0.)
        precoded = torch.log1p(used_modes).sum(-1) / math.log(2.)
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
