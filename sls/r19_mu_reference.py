"""Post-decoding, same-grant SINR counterfactuals for sampled MU allocations."""
import numpy as np
import torch


def oracle_sinr(channels, desired):
    """Unit-noise optimum using actual streams, only for post-run diagnostics."""
    g = channels.to(torch.complex128)
    indices = torch.as_tensor(desired, device=g.device, dtype=torch.long)
    eye = torch.eye(g.size(-1), dtype=g.dtype, device=g.device)
    # In stream space, solve only for columns corresponding to the desired
    # layers. Score each filter against the other layers and unit noise.
    rhs = eye[:, indices].expand(*g.shape[:-2], g.size(-1), len(indices))
    weights = g @ torch.linalg.solve(g.mH @ g + eye, rhs)
    # Elementwise reduction for single-column weights avoids multi-threaded
    # CPU MKL batched GEMM corruption on [B, 1, M] @ [B, M, K] products.
    if len(indices) == 1:
        transfer = (weights.conj() * g).sum(-2).unsqueeze(-2)
    else:
        transfer = weights.mH @ g
    powers = transfer.abs().square()
    own = torch.arange(len(indices), device=g.device)
    signal = powers[..., own, indices].clone()
    powers[..., own, indices] = 0.
    return signal / (powers.sum(-1) + weights.abs().square().sum(-2)).clamp_min(1e-300)


@torch.inference_mode()
def check_mu_reference(rx, slot, band, cell, users, ranks, starts, local, external, diag, group_index,
                       *, data_time=None, scored_users=None):
    """Rows (256R oracle, beam oracle, beam ICE, beam RCE), each in dB.

    Every row refers to one frequency sample / active, served spatial layer.
    No counterfactual feeds the scheduler, the covariance fit or the decoder.
    """
    users = np.asarray(users, dtype=np.int64)
    rank = np.asarray(ranks, dtype=np.int64)[users]
    start = np.asarray(starts, dtype=np.int64)[users]
    home = rx.serving[users] == cell
    port = np.arange(4)
    active = port[None, :] < rank[:, None]
    scored = home if scored_users is None else (home & np.isin(users, scored_users))
    own = (scored[:, None] & active)[active]
    desired = np.flatnonzero(own)
    local_port = (port + start[:, None])[scored[:, None] & active]
    if (not len(desired) or len(np.unique(local_port)) != len(desired)
            or np.any((local_port < 0) | (local_port > 3))
            or np.any((rank < 1) | (rank > 4))):
        raise ValueError("Inconsistent home port allocation or active transmitter rank")
    device = local.device
    uid = torch.as_tensor(users, device=device)
    sample = 2 * int(band) + torch.arange(2, device=device)
    h = rx.channel.links(torch.as_tensor(cell, device=device), uid[:, None], sample[None, :],
                         slot if data_time is None else data_time)
    transmit = (
        rx.precoder_for(uid, band, torch.as_tensor(rank, device=device))
        if hasattr(rx, "precoder_for") else rx.beam[uid, band]
    ).to(torch.complex128)[:, None]
    scale = np.sqrt(rx.prb_w[users, band] / (rank * rx.noise_w))
    g = (h.to(torch.complex128) @ transmit) * torch.as_tensor(scale, device=device)[:, None, None, None]
    # [freq, antenna, UE*layer], retaining each actual transmitted layer.
    g = g.permute(1, 2, 0, 3).flatten(-2)[..., torch.as_tensor(active.ravel(), device=device)]
    full = oracle_sinr(g, desired)
    projected = torch.cat((local[group_index], external[group_index]), dim=-1)
    beams = oracle_sinr(projected, local_port)
    idx = torch.as_tensor(local_port, dtype=torch.long, device=device)
    ice = diag["matched_ice_sinr"][group_index].index_select(-1, idx)
    rce = diag["matched_rce_sinr"][group_index].index_select(-1, idx)
    db = 10 * torch.stack((full, beams, ice, rce), dim=-1).double().clamp_min(1e-30).log10()
    # Raw CFR, transmit beams and operational receiver use complex64. Allow
    # 0.05 dB for projection/solve roundoff and catch model/index mismatches.
    if (not torch.isfinite(db).all() or (db[..., 1] - db[..., 0] > .05).any()
            or (db[..., 2:] - db[..., 1:2] > .05).any()):
        raise ArithmeticError(f"Same-grant receive-space bound violated at slot {slot}, band {band}, cell {cell}")
    return [tuple(row) for row in db.reshape(-1, 4).cpu().tolist()]
