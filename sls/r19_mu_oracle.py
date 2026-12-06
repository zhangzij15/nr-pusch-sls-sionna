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
        precoder = rx.beam[uid, band, :, :rank].to(local.dtype)
        identity = torch.eye(rank, dtype=local.dtype, device=device)
        error = (precoder.mH @ precoder - identity).abs().max().item()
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
        optimum = torch.log1p(modes).sum(-1) / math.log(2.)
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
