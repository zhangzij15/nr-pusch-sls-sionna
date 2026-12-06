"""Construct the actual cochannel PUSCH observations for each sector and band."""
import numpy as np
import torch

from .r19_dmrs import SLOT_DATA_SYMBOLS, SLOT_DATA_WEIGHTS
from .r19_mu_irc import _training_pilots, mu_pusch_sinr
from .r19_mu_prediction import group_directions


DATA_SYMBOLS = tuple(l for l in range(14) if l != 2)


def fresh_symbol(slot):
    """Stratify first transmissions over all thirteen relative data symbols."""
    return DATA_SYMBOLS[(slot // 5) % len(DATA_SYMBOLS)]


def symbols_for_grants(slot, sample_symbols, num_users, active):
    symbols = np.broadcast_to(fresh_symbol(slot) if sample_symbols is None else sample_symbols, (num_users,))[active]
    if symbols.dtype.kind not in "iu" or not np.isin(symbols, DATA_SYMBOLS).all():
        raise ValueError("a transport block must sample an integer PUSCH data symbol")
    return symbols


def slot_mean_sinr(samples):
    """Equivalent time-averaged spectral efficiency for reporting only."""
    return np.expm1(np.log1p(samples) @ SLOT_DATA_WEIGHTS) if samples.ndim == 4 else samples


def sounding_beam_energy(h):
    # PanelArray stores the two 8-column by 16-row panels polarization first.
    spectrum = torch.fft.fft2(h.unflatten(-2, (2, 8, 16)), dim=(-3, -2), norm="ortho")
    energy = spectrum.abs().square().sum((1, 2, -1)).reshape(len(h), 128)
    return energy / energy.sum(-1, keepdim=True).clamp_min(1e-35)


def receive_dmrs(rx, slot, bands, ranks, starts, active, cells, group_bands, directions, *, center_only=False):
    """Sum the noiseless DMRS contributions at each receiving cell/band."""
    group, tx_pos = np.nonzero(group_bands[:, None] == bands[active][None, :])
    tx = active[tx_pos]
    tensor = lambda x: torch.as_tensor(x, device=rx.device)
    band = tensor(bands[tx])
    widths = tuple(int(b) for b in rx.band_prbs)
    if center_only:
        from .r19_dmrs import dmrs_pilot_symbols
        central = dmrs_pilot_symbols(widths, rx.cells, int(slot) % 20, rx.device)
        grids = central.unflatten(-2, (rx.cells, 4)).unsqueeze(2)
    else:
        grids, _ = _training_pilots(widths, rx.cells, int(slot) % 20, rx.device)
    grid = grids[band, :, :, tensor(rx.serving[tx])]
    layers = np.arange(4) < ranks[tx, None]
    port = np.minimum(starts[tx, None] + np.arange(4), 3)
    index = tensor(port)[:, None, None, :, None].expand(-1, 2, grids.size(2), -1, 12)
    streams = grid.gather(-2, index) * tensor(layers)[:, None, None, :, None]
    amplitude = np.sqrt(rx.prb_w[tx, bands[tx]] / (ranks[tx] * rx.noise_w))
    beam = rx.beam[tensor(tx), band] * tensor(amplitude.astype(np.float32))[:, None, None]
    pilots = beam[:, None, None] @ streams.to(beam.dtype)
    received = rx.channel.beamspace_dmrs(tensor(cells[group]), tensor(tx), band, tensor(directions)[tensor(group)], slot, pilots)

    # Each write is unique. Summing the packed cochannel contributions avoids
    # colliding CUDA atomics and preserves replay with common noise.
    counts = np.bincount(group, minlength=len(cells))
    position = np.arange(len(group)) - np.repeat(counts.cumsum() - counts, counts)
    packed = received.new_zeros((len(cells), int(counts.max()), *received.shape[1:]))
    packed[tensor(group), tensor(position)] = received
    return packed.sum(1)


def receive_mu(rx, slot, bands, ranks, starts, active, *, sample_symbols=None, modulation_order=2, whole_slot=False):
    """Reuse one DMRS observation per cell/band across the scored data times."""
    if whole_slot and sample_symbols is not None:
        raise ValueError("whole-slot reception fixes the representative OFDM symbols for all grants")
    shape = (rx.users, 2, 4)
    answer = np.zeros((*shape, len(SLOT_DATA_SYMBOLS)) if whole_slot else shape, dtype=np.float32)
    if not len(active):
        return answer
    keys = rx.serving[active] * rx.band_count + bands[active]
    groups, inverse, multiplicity = np.unique(keys, return_inverse=True, return_counts=True)
    cells, gb = np.divmod(groups, rx.band_count)
    n = len(groups)
    users, layer = np.nonzero(np.arange(4) < ranks[active, None])
    local_ports = starts[active[users]] + layer
    if (max(multiplicity) > 2 or min(local_ports) < 0 or max(local_ports) >= 4 or
            np.unique(inverse[users]*4 + local_ports).size != users.size):
        raise ValueError("overlapping or out-of-range same-sector MU DMRS ports")
    port_mask = np.zeros((n, 4), dtype=bool)
    port_mask[inverse[users], local_ports] = True

    # Give each served UE its top four directions, then use the strongest
    # remaining directions across their normalized SRS energy profiles.
    powers = rx.spatial_srs[active, bands[active]]
    directions = group_directions(powers, inverse, n)
    tensor = lambda x: torch.as_tensor(x, device=rx.device)
    def stream_channels(selected, symbols):
        # Include every cochannel transmitter at the *victim's* symbol.
        group, tx_pos = np.nonzero(gb[selected, None] == bands[active][None, :])
        tx = active[tx_pos]
        dest = selected[group]
        h = rx.channel.beamspace_links(tensor(cells[dest]), tensor(tx), tensor(gb[dest]),
                                       tensor(directions[dest]), slot, data_symbol=tensor(symbols[group]),
                                       data_only=True)[:, :, 0]
        effective = h @ rx.beam[tensor(tx), tensor(bands[tx])][:, None]
        amplitude = np.sqrt(rx.prb_w[tx, bands[tx]] / (ranks[tx] * rx.noise_w))
        effective *= tensor(amplitude.astype(np.float32))[:, None, None, None]
        p, stream = np.nonzero(np.arange(4) < ranks[tx, None])
        port = starts[tx[p]] + stream
        rows = tensor((group[p]*rx.cells + rx.serving[tx[p]])*4 + port)
        table = effective.new_zeros((len(selected)*rx.cells*4, 2, 16))
        table[rows] = effective.permute(0, 3, 1, 2)[tensor(p), tensor(stream)]
        table = table.reshape(len(selected), rx.cells, 4, 2, 16)
        gi, cid = torch.arange(len(selected), device=rx.device), tensor(cells[selected])
        home = table[gi, cid].permute(0, 2, 3, 1).contiguous()
        table[gi, cid] = 0
        external = table.permute(0, 3, 4, 1, 2).flatten(-2)
        return home, external, h, group, tx

    sampled = symbols_for_grants(slot, SLOT_DATA_SYMBOLS[0] if whole_slot else sample_symbols, rx.users, active)
    order = np.broadcast_to(modulation_order, (rx.users,))
    qm = np.full((n, 1, 4), 2, dtype=int)
    qm[inverse[users], 0, local_ports] = order[active[users]]
    # Each physical group contains at most two served TBs. When their
    # sampled symbols differ, evaluate just the extra data CFR for that group.
    first, last = np.full(n, 14), np.full(n, -1)
    np.minimum.at(first, inverse, sampled)
    np.maximum.at(last, inverse, sampled)
    all_groups = np.arange(n)
    home, external, h, group, tx = stream_channels(all_groups, first)
    second = np.flatnonzero(first != last)
    secondary_data = None
    if len(second):
        alt_home, alt_external, alt_h, alt_group, alt_tx = stream_channels(second, last[second])
        second_ports = np.zeros_like(port_mask)
        second_ports[inverse[users],local_ports] = sampled[users] != first[inverse[users]]
        secondary_data = (tensor(second), alt_home, alt_external, tensor(second_ports[second, None]))
    check = slot % 160 == 4 and (multiplicity == 2).any()
    later_probes = []

    def later_samples():
        for symbol in SLOT_DATA_SYMBOLS[1:]:
            observation = stream_channels(all_groups, np.full(n, symbol))
            if check:
                later_probes.append(observation)
            yield observation[:2]

    additional_data = later_samples() if whole_slot else None
    history = getattr(rx, "mu_covariance", None)
    def record_measurement(cov):
        history.observe(slot, cells, gb, directions, cov)
    out = mu_pusch_sinr(home, external, port_mask, gb, cells,
                        band_prbs=rx.band_prbs, slot=slot, seed=rx.mu_seed, dmrs_csi=rx.dmrs_csi,
                        num_cells=rx.cells, pilot_observation=receive_dmrs(rx, slot, bands, ranks, starts, active,
                                                                        cells, gb, directions),
                        modulation_order=tensor(qm), secondary_data=secondary_data, additional_data=additional_data,
                        physical_ports=np.concatenate((directions, directions+128), axis=-1),
                        return_diagnostics=check, covariance_observer=record_measurement if history is not None else None)
    if check:
        from .r19_mu_oracle import check_mu_oracle
        from .r19_mu_reference import check_mu_reference
        out, diag = out
        paired = np.flatnonzero(multiplicity == 2)
        i = paired[(slot//160) % len(paired)]
        def check_symbol(symbol, row, local, foreign, channels, group_ids, transmitters, sample=None):
            match = inverse == i
            if sample is None:
                match &= sampled == symbol
            scored = active[match]
            home_data, external_data = local[row:row+1], foreign[row:row+1]
            matched = {k: diag[k][i:i+1] for k in ("matched_ice_sinr", "matched_rce_sinr")}
            measured = out[i]
            if sample is not None:
                matched = {k: v[..., sample] for k, v in matched.items()}
                measured = measured[..., sample]
            rx.mu_reference.extend(check_mu_reference(
                rx, slot, gb[i], cells[i], active[bands[active] == gb[i]], ranks, starts,
                home_data, external_data, matched, 0, data_time=slot + (symbol+.5)/14, scored_users=scored))
            if history is not None:
                own = np.flatnonzero((group_ids == row) & np.isin(transmitters, scored))
                rows = check_mu_oracle(rx, slot, cells[i], gb[i], transmitters[own], ranks,
                                       starts, channels[tensor(own)], home_data[0], external_data[0], measured)
                if sample is not None:
                    for row in rows:
                        row["data_symbol"] = int(symbol)
                rx.mu_oracle.extend(rows)

        primary = (home, external, h, group, tx)
        if whole_slot:
            for sample, (symbol, observation) in enumerate(zip(SLOT_DATA_SYMBOLS, (primary, *later_probes), strict=True)):
                check_symbol(symbol, i, *observation, sample=sample)
        else:
            check_symbol(first[i], i, *primary)
            if first[i] != last[i]:
                check_symbol(last[i], np.searchsorted(second, i), alt_home, alt_external, alt_h, alt_group, alt_tx)
    rx.ruu_matrix_count += n * 2
    post = out.cpu().numpy()
    answer[active[users], :, layer] = post[inverse[users], :, local_ports]
    return answer
