"""Construct the actual cochannel PUSCH observations for each sector and band."""
import numpy as np
import torch

from .r19_array import rx_panel
from .r19_dmrs import double_grant_ports, slot_data_layout
from .r19_mu_irc import _training_pilots, mu_pusch_sinr
from .r19_mu_prediction import group_directions


DATA_SYMBOLS = tuple(l for l in range(14) if l != 2)
DOUBLE_DATA_SYMBOLS = tuple(l for l in DATA_SYMBOLS if l != 3)


def _validate_dmrs_symbols(dmrs_symbols):
    if (isinstance(dmrs_symbols, (bool, np.bool_))
            or not isinstance(dmrs_symbols, (int, np.integer))
            or int(dmrs_symbols) not in (1, 2)):
        raise ValueError("DMRS length must be one or two symbols")
    return int(dmrs_symbols)


def fresh_symbol(slot, dmrs_symbols=1):
    """Stratify first transmissions over the relative PUSCH data symbols."""
    dmrs_symbols = _validate_dmrs_symbols(dmrs_symbols)
    if isinstance(slot, (bool, np.bool_)) or not isinstance(slot, (int, np.integer)):
        raise ValueError("slot must be an integer")
    data_symbols = DATA_SYMBOLS if dmrs_symbols == 1 else DOUBLE_DATA_SYMBOLS
    return data_symbols[(int(slot) // 5) % len(data_symbols)]


def symbols_for_grants(slot, sample_symbols, num_users, active, dmrs_symbols=1):
    dmrs_symbols = _validate_dmrs_symbols(dmrs_symbols)
    data_symbols = DATA_SYMBOLS if dmrs_symbols == 1 else DOUBLE_DATA_SYMBOLS
    if sample_symbols is None:
        sample_symbols = fresh_symbol(slot, dmrs_symbols)
    symbols = np.broadcast_to(sample_symbols, (num_users,))[active]
    if symbols.dtype.kind not in "iu" or not np.isin(symbols, data_symbols).all():
        raise ValueError("a transport block must sample an integer PUSCH data symbol")
    return symbols


def slot_mean_sinr(samples, dmrs_symbols=1):
    """Equivalent time-averaged spectral efficiency for reporting only."""
    return np.expm1(np.log1p(samples) @ slot_data_layout(dmrs_symbols)[1]) if samples.ndim == 4 else samples


def sounding_beam_energy(h):
    rows, cols, _ = rx_panel(h.shape[-2])
    spectrum = torch.fft.fft2(h.unflatten(-2, (2, cols, rows)), dim=(-3, -2), norm="ortho")
    energy = spectrum.abs().square().sum((1, 2, -1)).reshape(len(h), rows * cols)
    return energy / energy.sum(-1, keepdim=True).clamp_min(1e-35)


def _precoder(rx, tx, band, rank):
    if hasattr(rx, "precoder_for"):
        return rx.precoder_for(tx, band, rank)
    return rx.beam[tx, band]


def _active_ue_transmission(rx, slot, bands, ranks, starts, active, *, center_only=False, return_factors=False):
    """Build per-active-UE precoders, amplitudes, DMRS pilot grids and active combs once."""
    dmrs_symbols = rx.dmrs_symbols
    widths = tuple(int(b) for b in rx.band_prbs)
    if center_only:
        if dmrs_symbols != 1:
            raise ValueError("center_only requires single-symbol DMRS")
        from .r19_dmrs import dmrs_pilot_symbols
        central = dmrs_pilot_symbols(widths, rx.cells, int(slot) % 20, rx.device)
        grids = central.unflatten(-2, (rx.cells, 4)).unsqueeze(2)
    else:
        grids, _ = _training_pilots(widths, rx.cells, int(slot) % 20, rx.device, dmrs_symbols,
                                    getattr(rx, "ruu_mode", "flat"))
    act_bands = np.asarray(bands[active], dtype=np.int64)
    act_ranks = np.asarray(ranks[active], dtype=np.int64)
    act_starts = np.asarray(starts[active], dtype=np.int64)
    act_serving = np.asarray(rx.serving[active], dtype=np.int64)
    packed_idx = torch.as_tensor(
        np.stack((np.asarray(active, dtype=np.int64), act_bands, act_serving), axis=0),
        device=rx.device, dtype=torch.long,
    )
    act_t, band_t, serv_t = packed_idx[0], packed_idx[1], packed_idx[2]
    grid = grids[band_t, :, :, serv_t]
    layers = np.arange(4) < act_ranks[:, None]
    port = np.minimum(act_starts[:, None] + np.arange(4), 3)
    if dmrs_symbols == 2:
        port = double_grant_ports(act_ranks, act_starts)
    comb0 = (layers & (((port % 4) // 2) == 0)).any(axis=1)
    comb1 = (layers & (((port % 4) // 2) == 1)).any(axis=1)
    ue_comb = np.where(comb0 & comb1, 2, np.where(comb0, 0, np.where(comb1, 1, -1)))
    index = torch.as_tensor(port, device=rx.device, dtype=torch.long)[:, None, None, :, None].expand(
        -1, 2, grids.size(2), -1, grids.size(-1)
    )
    layers_t = torch.as_tensor(layers, device=rx.device)[:, None, None, :, None]
    streams = grid.gather(-2, index) * layers_t
    ue_precoder = _precoder(rx, act_t, band_t, act_ranks)
    amplitude = np.sqrt(rx.prb_w[active, act_bands] / (act_ranks * rx.noise_w)).astype(np.float32)
    ue_amp = torch.as_tensor(amplitude, device=rx.device)
    beam = ue_precoder * ue_amp[:, None, None]
    ue_pilots = beam[:, None, None] @ streams.to(beam.dtype)
    if not return_factors:
        return ue_pilots, ue_precoder, ue_amp, ue_comb
    # Exact Type-1 DMRS factorization: for each (comb, sym, parity), the UE transmits a single
    # precoder vector v[u, comb, tx, sym*parity] multiplied by the scalar base Gold sequence.
    p_comb = (port % 4) // 2
    p_odd = np.where(port % 2 == 1, -1.0, 1.0)
    p_s1 = np.where(port >= 4, -1.0, 1.0)
    coeff = np.zeros((len(active), 4, 2, dmrs_symbols, 2), dtype=np.float32)
    for c_sub in (0, 1):
        m = layers & (p_comb == c_sub)
        for s_idx in range(dmrs_symbols):
            st = p_s1 if s_idx == 1 else 1.0
            coeff[:, :, c_sub, s_idx, 0] = np.where(m, st, 0.0)
            coeff[:, :, c_sub, s_idx, 1] = np.where(m, st * p_odd, 0.0)
    coeff_t = torch.as_tensor(coeff, device=rx.device, dtype=beam.dtype)
    ue_v = (beam @ coeff_t.flatten(2)).unflatten(-1, (2, dmrs_symbols * 2)).transpose(1, 2).contiguous()
    seq0 = grid[:, :, :, 0, :].to(beam.dtype).unflatten(-1, (dmrs_symbols, 12))[..., 0::2].unflatten(-1, (3, 2))
    seq1 = grid[:, :, :, 2, :].to(beam.dtype).unflatten(-1, (dmrs_symbols, 12))[..., 1::2].unflatten(-1, (3, 2))
    ue_seq = torch.stack((seq0, seq1), dim=1).permute(0, 1, 3, 4, 2, 5, 6).contiguous()
    return ue_pilots, ue_precoder, ue_amp, ue_comb, (ue_v, ue_seq)


def _sum_packed_dmrs(received, group, n_cells, device):
    # Each write is unique. Summing the packed cochannel contributions avoids
    # colliding CUDA atomics and preserves replay with common noise.
    if n_cells == 0:
        return received.new_zeros((0, *received.shape[1:]))
    counts = np.bincount(group, minlength=n_cells)
    max_count = int(counts.max())
    if max_count == 0:
        return received.new_zeros((n_cells, *received.shape[1:]))
    position = np.arange(len(group)) - np.repeat(counts.cumsum() - counts, counts)
    gp = torch.as_tensor(np.stack((group, position), axis=0), device=device, dtype=torch.long)
    packed = received.new_zeros((n_cells, max_count, *received.shape[1:]))
    packed[gp[0], gp[1]] = received
    return packed.sum(1)


def receive_dmrs(rx, slot, bands, ranks, starts, active, cells, group_bands, directions, *, center_only=False):
    """Sum the noiseless DMRS contributions at each receiving cell/band."""
    dmrs_symbols = _validate_dmrs_symbols(rx.dmrs_symbols)
    if center_only and dmrs_symbols != 1:
        raise ValueError("center_only requires single-symbol DMRS")
    cells = np.asarray(cells, dtype=np.int64)
    group_bands = np.asarray(group_bands, dtype=np.int64)
    active = np.asarray(active, dtype=np.int64)
    bands = np.asarray(bands, dtype=np.int64)
    if cells.shape != group_bands.shape:
        raise ValueError("cells and group_bands must have matching shapes")
    prbs = 1 if center_only else 3
    if cells.size == 0 or active.size == 0:
        return torch.zeros((len(cells), 2, prbs, 16, 12 * dmrs_symbols), dtype=rx.beam.dtype, device=rx.device)
    group, tx_pos = np.nonzero(group_bands[:, None] == bands[active][None, :])
    if group.size == 0:
        return torch.zeros((len(cells), 2, prbs, 16, 12 * dmrs_symbols), dtype=rx.beam.dtype, device=rx.device)
    tx = active[tx_pos]
    ue_pilots, _, _, ue_comb = _active_ue_transmission(
        rx, slot, bands, ranks, starts, active, center_only=center_only,
    )
    link_idx = torch.as_tensor(
        np.stack((cells[group], tx, bands[tx], group, tx_pos), axis=0),
        device=rx.device, dtype=torch.long,
    )
    cells_t, tx_t, band_t, group_t, tx_pos_t = link_idx[0], link_idx[1], link_idx[2], link_idx[3], link_idx[4]
    dir_t = torch.as_tensor(directions, device=rx.device, dtype=torch.long)[group_t]
    pilots = ue_pilots[tx_pos_t]
    paths = cells_t, tx_t, band_t, dir_t, slot
    link_comb = ue_comb[tx_pos]
    has_fused = hasattr(rx.channel, "beamspace_slot_observations")
    if dmrs_symbols == 1:
        if has_fused:
            received = rx.channel.beamspace_dmrs(*paths, pilots, active_comb=link_comb)
        else:
            received = rx.channel.beamspace_dmrs(*paths, pilots)
    else:
        if has_fused:
            received = rx.channel.beamspace_dmrs(*paths, pilots, symbol=(2, 3), active_comb=link_comb)
        else:
            first = rx.channel.beamspace_dmrs(*paths, pilots[..., :12])
            second = rx.channel.beamspace_dmrs(*paths, pilots[..., 12:], symbol=3)
            received = torch.cat((first, second), dim=-1)
    return _sum_packed_dmrs(received, group, len(cells), rx.device)


def receive_mu(rx, slot, bands, ranks, starts, active, *, sample_symbols=None, modulation_order=2, whole_slot=False):
    """Reuse one DMRS observation per cell/band across the scored data times."""
    if whole_slot and sample_symbols is not None:
        raise ValueError("whole-slot reception fixes the representative OFDM symbols for all grants")
    dmrs_symbols = rx.dmrs_symbols
    slot_symbols, _ = slot_data_layout(dmrs_symbols)
    shape = (rx.users, 2, 4)
    answer = np.zeros((*shape, len(slot_symbols)) if whole_slot else shape, dtype=np.float32)
    if not len(active):
        return answer
    active = np.asarray(active, dtype=np.int64)
    bands = np.asarray(bands, dtype=np.int64)
    ranks = np.asarray(ranks, dtype=np.int64)
    starts = np.asarray(starts, dtype=np.int64)
    if np.any((ranks[active] <= 0) | (ranks[active] > 4)):
        raise ValueError("active UEs in receive_mu must have rank in 1..4")
    keys = rx.serving[active] * rx.band_count + bands[active]
    groups, inverse, multiplicity = np.unique(keys, return_inverse=True, return_counts=True)
    cells, gb = np.divmod(groups, rx.band_count)
    n = len(groups)
    users, layer = np.nonzero(np.arange(4) < ranks[active, None])
    stream_starts = starts
    port_mapping = None
    if dmrs_symbols == 2:
        physical = double_grant_ports(ranks[active], starts[active])[users, layer]
        if (np.bincount(inverse[users]).max() > 4 or
                np.unique(8 * inverse[users] + physical).size != users.size):
            raise ValueError("overlapping or out-of-range same-sector MU DMRS ports or layers")
        # Pack each UE's data columns contiguously into a four-layer receiver.
        # The pilot correlator uses the actual 0..7 port carried by each column.
        order = np.argsort(inverse, kind="stable")
        ends = np.cumsum(ranks[active[order]])
        _, first = np.unique(inverse[order], return_index=True)
        offsets = ends - ranks[active[order]]
        stream_starts = starts.copy()
        stream_starts[active[order]] = offsets - np.repeat(offsets[first], multiplicity)
        local_ports = stream_starts[active[users]] + layer
        port_mapping = np.zeros((n, 4), dtype=int)
        port_mapping[inverse[users], local_ports] = physical
    else:
        local_ports = starts[active[users]] + layer
        if (max(multiplicity) > 2 or min(local_ports) < 0 or max(local_ports) >= 4 or
                np.unique(inverse[users] * 4 + local_ports).size != users.size):
            raise ValueError("overlapping or out-of-range same-sector MU DMRS ports")
        wide = ranks[active] >= 3
        if np.any(starts[active[ranks[active] == 2]] % 2) or np.any(starts[active[wide]] != 0):
            raise ValueError("Type 1 DMRS requires one CDM pair for rank 2 and port start 0 for rank 3 or 4")
    port_mask = np.zeros((n, 4), dtype=bool)
    port_mask[inverse[users], local_ports] = True

    # Use the same receive direction selection as the pre-grant forecast.
    powers = rx.spatial_srs[active, bands[active]]
    directions = group_directions(powers, inverse, n)
    device = rx.device
    tensor = lambda x: torch.as_tensor(x, device=device)

    # Hoist per-active-UE precoder, amplitude, DMRS pilots and comb out of 21x link expansion.
    has_fused = hasattr(rx.channel, "beamspace_slot_observations")
    if has_fused:
        ue_pilots, ue_precoder, ue_amp, ue_comb, dmrs_factors = _active_ue_transmission(
            rx, slot, bands, ranks, starts, active, return_factors=True,
        )
    else:
        ue_pilots, ue_precoder, ue_amp, ue_comb = _active_ue_transmission(
            rx, slot, bands, ranks, starts, active,
        )
        dmrs_factors = None
    dir_all_t = torch.as_tensor(directions, device=device, dtype=torch.long)

    def _pack_effective(h, tx_pos_t, n_selected, selected_cells_t, p_t, stream_t, rows_t):
        effective = h @ ue_precoder[tx_pos_t][:, None]
        effective *= ue_amp[tx_pos_t][:, None, None, None]
        table = effective.new_zeros((n_selected * rx.cells * 4, 2, 16))
        table[rows_t] = effective.permute(0, 3, 1, 2)[p_t, stream_t]
        table = table.reshape(n_selected, rx.cells, 4, 2, 16)
        gi = torch.arange(n_selected, device=device)
        home_eff = table[gi, selected_cells_t].permute(0, 2, 3, 1).contiguous()
        table[gi, selected_cells_t] = 0
        ext_eff = table.permute(0, 3, 4, 1, 2).flatten(-2)
        return home_eff, ext_eff

    def _link_layout(selected):
        group, tx_pos = np.nonzero(gb[selected, None] == bands[active][None, :])
        tx = active[tx_pos]
        dest = selected[group]
        p, stream = np.nonzero(np.arange(4) < ranks[tx, None])
        port = stream_starts[tx[p]] + stream
        rows = (group[p] * rx.cells + rx.serving[tx[p]]) * 4 + port
        link_idx = torch.as_tensor(
            np.stack((cells[dest], tx, gb[dest], dest, tx_pos), axis=0),
            device=device, dtype=torch.long,
        )
        stream_idx = torch.as_tensor(np.stack((rows, p, stream), axis=0), device=device, dtype=torch.long)
        sel_cells_t = torch.as_tensor(cells[selected], device=device, dtype=torch.long)
        return group, tx_pos, tx, link_idx, stream_idx, sel_cells_t

    def stream_channels(selected, symbols):
        group, tx_pos, tx, link_idx, stream_idx, sel_cells_t = _link_layout(selected)
        h = rx.channel.beamspace_links(
            link_idx[0], link_idx[1], link_idx[2], dir_all_t[link_idx[3]], slot,
            data_symbol=symbols[group], data_only=True,
        )[:, :, 0]
        home_eff, ext_eff = _pack_effective(
            h, link_idx[4], len(selected), sel_cells_t, stream_idx[1], stream_idx[2], stream_idx[0],
        )
        return home_eff, ext_eff, h, group, tx

    sampled = symbols_for_grants(slot, slot_symbols[0] if whole_slot else sample_symbols,
                                 rx.users, active, dmrs_symbols)
    order = np.broadcast_to(modulation_order, (rx.users,))
    qm = np.full((n, 1, 4), 2, dtype=int)
    qm[inverse[users], 0, local_ports] = order[active[users]]
    # When home TBs use different sampled times, reuse the same DMRS
    # observation and evaluate extra data channels only where needed.
    first = np.full(n, 14)
    np.minimum.at(first, inverse, sampled)
    all_groups = np.arange(n)
    shared = np.flatnonzero(multiplicity >= 2)
    check = slot % 160 == 4 and len(shared) > 0
    secondary_data, secondary_probes = [], []
    later_probes = []
    additional_data = None

    if has_fused:
        group, tx_pos, tx, link_idx, stream_idx, sel_cells_t = _link_layout(all_groups)
        data_syms = tuple(int(s) for s in slot_symbols) if whole_slot else first[group]
        h_all, dmrs_rx = rx.channel.beamspace_slot_observations(
            link_idx[0], link_idx[1], link_idx[2], dir_all_t[link_idx[3]], slot,
            data_syms, ue_pilots, link_idx[4],
            dmrs_symbols=dmrs_symbols, active_comb=ue_comb[tx_pos], dmrs_factors=dmrs_factors,
        )
        pilot_observation = _sum_packed_dmrs(dmrs_rx, group, n, device)
        h = h_all[0]
        home, external = _pack_effective(
            h, link_idx[4], n, sel_cells_t, stream_idx[1], stream_idx[2], stream_idx[0],
        )
        if whole_slot:
            extra_pairs = []
            for s_idx in range(1, len(slot_symbols)):
                hs = h_all[s_idx]
                h_eff, e_eff = _pack_effective(
                    hs, link_idx[4], n, sel_cells_t, stream_idx[1], stream_idx[2], stream_idx[0],
                )
                extra_pairs.append((h_eff, e_eff))
                if check:
                    later_probes.append((h_eff, e_eff, hs, group, tx))
            additional_data = extra_pairs
    else:
        home, external, h, group, tx = stream_channels(all_groups, first)
        pilot_observation = receive_dmrs(rx, slot, bands, ranks, starts, active, cells, gb, directions)
        if whole_slot:
            def later_samples():
                for symbol in slot_symbols[1:]:
                    observation = stream_channels(all_groups, np.full(n, symbol))
                    if check:
                        later_probes.append(observation)
                    yield observation[:2]
            additional_data = later_samples()

    pending = np.where(sampled == first[inverse], 14, sampled)
    while (pending < 14).any():
        next_symbols = np.full(n, 14)
        np.minimum.at(next_symbols, inverse, pending)
        selected = np.flatnonzero(next_symbols < 14)
        scores_at_time = (sampled == next_symbols[inverse])
        observation = stream_channels(selected, next_symbols[selected])
        ports_at_time = np.zeros_like(port_mask)
        ports_at_time[inverse[users], local_ports] = scores_at_time[users]
        secondary_data.append((tensor(selected), *observation[:2], tensor(ports_at_time[selected, None])))
        if check:
            secondary_probes.append((selected, next_symbols, observation))
        pending[scores_at_time] = 14

    history = getattr(rx, "mu_covariance", None)
    def record_measurement(cov):
        history.observe(slot, cells, gb, directions, cov)
    out = mu_pusch_sinr(home, external, port_mask, gb, cells,
                        band_prbs=rx.band_prbs, slot=slot, seed=rx.mu_seed, dmrs_csi=rx.dmrs_csi,
                        num_cells=rx.cells, pilot_observation=pilot_observation,
                        modulation_order=qm, secondary_data=secondary_data, additional_data=additional_data,
                        num_rx_ant=2 * powers.shape[-1],
                        physical_ports=np.concatenate((directions, directions + powers.shape[-1]), axis=-1),
                        return_diagnostics=check, covariance_observer=record_measurement if history is not None else None,
                        dmrs_symbols=dmrs_symbols, port_mapping=port_mapping,
                        ruu_mode=getattr(rx, "ruu_mode", "flat"))
    if check:
        from .r19_mu_oracle import check_mu_oracle
        from .r19_mu_reference import check_mu_reference
        out, diag = out
        i = shared[(slot // 160) % len(shared)]
        def check_symbol(symbol, row, local, foreign, channels, group_ids, transmitters, sample=None):
            match = inverse == i
            if sample is None:
                match &= sampled == symbol
            scored = active[match]
            home_data, external_data = local[row:row + 1], foreign[row:row + 1]
            matched = {k: diag[k][i:i + 1] for k in ("matched_ice_sinr", "matched_rce_sinr")}
            measured = out[i]
            if sample is not None:
                matched = {k: v[..., sample] for k, v in matched.items()}
                measured = measured[..., sample]
            rx.mu_reference.extend(check_mu_reference(
                rx, slot, gb[i], cells[i], active[bands[active] == gb[i]], ranks, stream_starts,
                home_data, external_data, matched, 0, data_time=slot + (symbol + .5) / 14, scored_users=scored))
            if history is not None:
                own = np.flatnonzero((group_ids == row) & np.isin(transmitters, scored))
                rows = check_mu_oracle(rx, slot, cells[i], gb[i], transmitters[own], ranks,
                                       stream_starts, channels[tensor(own)], home_data[0], external_data[0], measured)
                if sample is not None:
                    for row in rows:
                        row["data_symbol"] = int(symbol)
                rx.mu_oracle.extend(rows)

        primary = (home, external, h, group, tx)
        if whole_slot:
            for sample, (symbol, observation) in enumerate(zip(slot_symbols, (primary, *later_probes), strict=True)):
                check_symbol(symbol, i, *observation, sample=sample)
        else:
            check_symbol(first[i], i, *primary)
            for selected, symbols, observation in secondary_probes:
                if i in selected:
                    check_symbol(symbols[i], np.searchsorted(selected, i), *observation)
    rx.ruu_matrix_count += n * 2
    post = out.cpu().numpy()
    answer[active[users], :, layer] = post[inverse[users], :, local_ports]
    return answer
