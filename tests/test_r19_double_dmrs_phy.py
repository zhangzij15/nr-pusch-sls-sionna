"""Native double-symbol DM-RS and FD-OCC separation for R19 uplink."""

import json

import numpy as np
import pytest
import torch
from sionna.phy.nr import PUSCHConfig

from sls.r19_dmrs import type1_pilot_grids
from sls.r19_exact import R19ExactChannel
from sls.r19_mu_irc import _training_pilots, estimate_from_pilots
from sls.r19_mu_radio import receive_dmrs
from sls.r19_receiver import Receiver


def test_double_pilots_match_sionna_and_separate_same_comb_ports():
    cfg = PUSCHConfig()
    cfg.carrier.subcarrier_spacing = 30
    cfg.carrier.slot_number = 7
    cfg.carrier.n_size_grid = 8
    cfg.carrier.n_cell_id = 1
    cfg.num_antenna_ports = cfg.num_layers = 4
    cfg.dmrs.num_cdm_groups_without_data = 2
    cfg.dmrs.additional_position = 0
    cfg.dmrs.length = 2
    actual = type1_pilot_grids([3], 2, 7, dmrs_symbols=2)[0, 1]
    expected = []
    for ports in ([0, 1, 2, 3], [4, 5, 6, 7]):
        cfg.dmrs.dmrs_port_set = ports
        expected.append(cfg.dmrs_grid[:, 36:48, 2:4].transpose(0, 2, 1).reshape(4, 24))
    expected = np.concatenate(expected)
    np.testing.assert_allclose(actual, expected, atol=1e-7)
    np.testing.assert_array_equal(actual[0] != 0, actual[1] != 0)
    np.testing.assert_allclose(actual @ actual.conj().T, 24 * np.eye(8), atol=1e-7)


def test_double_residual_excludes_home_ports_on_each_symbol():
    pilots, nullspace = _training_pilots((13,), 1, 4, "cpu", dmrs_symbols=2)
    own = pilots[..., 0, :4, :].cdouble()
    generator = torch.Generator().manual_seed(42)
    first, second = torch.randn(2, 1, 2, 1, 4, 4, generator=generator, dtype=torch.complex128)
    observation = torch.cat((first @ own[..., :12], second @ own[..., 12:]), dim=-1)
    complement = nullspace[..., 0, :, :].cdouble()
    assert complement.shape[-2:] == (24, 16)
    active = torch.ones((1, 1, 4), dtype=torch.bool)
    estimated, _, _, sample = estimate_from_pilots(observation, own, complement, active, return_sample=True)
    torch.testing.assert_close(estimated, (first[:, :, 0]+second[:, :, 0]) / 2, rtol=1e-6, atol=1e-7)
    assert sample.abs().max().item() < 1e-12


def test_exact_double_dmrs_scores_four_same_band_ues_at_their_data_symbols():
    torch.set_num_threads(3)
    channel = R19ExactChannel(42, device="cpu", users_per_sector=3, outdoor_only=True)
    receiver = Receiver(channel, device="cpu", srs_model="pilot_ls", srs_csi="ice",
                        dmrs_symbols=2, dmrs_csi="rce", mu_irc=True)
    cell = np.bincount(receiver.serving).argmax()
    ues = np.flatnonzero(receiver.serving == cell)[:4]
    assert len(ues) == 4
    active = np.isin(np.arange(channel.users), ues)
    ports = np.zeros(channel.users, dtype=int)
    ports[ues] = np.arange(4)
    receiver.update_srs(804)
    granted = dict(band_by_ue=np.where(active, 0, -1), ranks=active.astype(int), dmrs_port_start=ports)
    slot = 809
    data_symbols = np.zeros(channel.users, dtype=int)
    data_symbols[ues] = [0, 4, 8, 11]
    mixed = receiver.physical(slot, sample_symbols=data_symbols, **granted)
    for uid in ues:
        control = receiver.physical(slot, sample_symbols=data_symbols[uid], **granted)
        np.testing.assert_allclose(mixed[uid], control[uid], rtol=3e-4, atol=2e-5)
        assert (mixed[uid, :, 0] > 0).all()
    whole = receiver.physical(slot, whole_slot=True, **granted)
    assert whole.shape == (channel.users, 2, 4, 3)
    stats = receiver.interference_stats()
    assert stats["ruu_residual_dof_total"] == 48 * stats["ruu_matrix_count"]
    assert stats["ruu_snapshot_columns"] == 72 * stats["ruu_matrix_count"]

    # Compare a wide solo grant to two separately propagated waveforms with
    # the native rank-four TD-OCC port set and exact times.
    uid = ues[:1]
    bands = np.zeros(channel.users, dtype=int)
    directions = np.arange(8)[None, :]
    ranks = np.full(channel.users, 4, dtype=int)
    starts = np.zeros_like(ranks)
    grids, _ = _training_pilots(tuple(receiver.band_prbs), receiver.cells, slot % 20, "cpu", 2)
    pilots = grids[0, :, :, cell].index_select(-2, torch.tensor([0, 1, 4, 5]))
    power = np.sqrt(receiver.prb_w[uid, 0] / (4 * receiver.noise_w)).astype(np.float32)
    v = (receiver.beam[uid, 0] * torch.from_numpy(power)[:, None, None])[:, None, None]
    tx = v @ pilots
    paths = [cell], uid, [0], directions
    expected = torch.cat((channel.beamspace_dmrs(*paths, slot, tx[..., :12]),
                          channel.beamspace_dmrs(*paths, slot + 1/14, tx[..., 12:])), dim=-1)
    actual = receive_dmrs(receiver, slot, bands, ranks, starts, uid, np.array([cell]), np.array([0]), directions)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_numpy_integer_dmrs_symbols_and_center_only_guard():
    prior = torch.get_num_threads()
    try:
        torch.set_num_threads(3)
        channel = R19ExactChannel(42, device="cpu", users_per_sector=2, outdoor_only=True)
        receiver = Receiver(channel, device="cpu", srs_model="pilot_ls", srs_csi="ice",
                            dmrs_symbols=np.int64(2), dmrs_csi="ice", mu_irc=True)
        assert type(receiver.dmrs_symbols) is int
        assert receiver.dmrs_symbols == 2
        stats = receiver.interference_stats()
        assert type(stats["ruu_snapshot_columns"]) is int
        assert type(stats["ruu_residual_dof_total"]) is int
        json.dumps(stats, allow_nan=False)

        receiver.update_srs(804)
        cell = int(receiver.serving[0])
        bands = np.zeros(channel.users, dtype=int)
        ranks = np.full(channel.users, 4, dtype=int)
        starts = np.zeros(channel.users, dtype=int)
        directions = np.arange(8)[None, :]
        with pytest.raises(ValueError, match="center_only requires single-symbol DMRS"):
            receive_dmrs(receiver, 804, bands, ranks, starts, np.array([0]),
                         np.array([cell]), np.array([0]), directions, center_only=True)
    finally:
        torch.set_num_threads(prior)


def test_single_and_double_dmrs_port_legality_guards_and_linear_ruu_wiring():
    prior = torch.get_num_threads()
    try:
        torch.set_num_threads(3)
        channel = R19ExactChannel(42, device="cpu", users_per_sector=2, outdoor_only=True)
        cell = int(np.bincount(channel.serving).argmax())
        ues = np.flatnonzero(channel.serving == cell)[:2]
        assert len(ues) == 2

        # Single-symbol DMRS: reject non-DCI port sets, accept legal rank-3 + rank-1 pairing.
        rx1 = Receiver(channel, device="cpu", srs_model="pilot_ls", srs_csi="ice",
                       dmrs_symbols=1, dmrs_csi="rce", mu_irc=True)
        rx1.update_srs(804)
        for bad_rank, bad_start in ((2, 1), (3, 1)):
            bands = np.full(channel.users, -1, dtype=int)
            ranks = np.zeros(channel.users, dtype=int)
            starts = np.zeros(channel.users, dtype=int)
            bands[ues[0]] = 0
            ranks[ues[0]] = bad_rank
            starts[ues[0]] = bad_start
            with pytest.raises(ValueError, match="CDM pair"):
                rx1.physical(809, band_by_ue=bands, ranks=ranks, dmrs_port_start=starts)

        # Legal TS 38.212 Table 7.3.1.1.2-10 + Table -8: rank-3 (0,1,2) + rank-1 (3).
        bands = np.full(channel.users, -1, dtype=int)
        ranks = np.zeros(channel.users, dtype=int)
        starts = np.zeros(channel.users, dtype=int)
        bands[ues] = 0
        ranks[ues] = [3, 1]
        starts[ues] = [0, 3]
        sinr_flat = rx1.physical(809, band_by_ue=bands, ranks=ranks, dmrs_port_start=starts)
        assert np.isfinite(sinr_flat).all()
        assert (sinr_flat[ues[0], :, :3] > 0).all()
        assert (sinr_flat[ues[1], :, :1] > 0).all()

        # Linear Ruu mode wires cleanly through receive_mu for both 1-sym and 2-sym DMRS.
        rx1.ruu_mode = "linear"
        sinr_lin = rx1.physical(809, band_by_ue=bands, ranks=ranks, dmrs_port_start=starts)
        assert np.isfinite(sinr_lin).all()
        assert (sinr_lin[ues[0], :, :3] > 0).all()
        assert (sinr_lin[ues[1], :, :1] > 0).all()
        assert not np.allclose(sinr_flat[ues[0], :, :3], sinr_lin[ues[0], :, :3])

        # Double-symbol DMRS: rank 3 uses ports 0/1/4; a peer can use port 3 but cannot reuse port 4.
        rx2 = Receiver(channel, device="cpu", srs_model="pilot_ls", srs_csi="ice",
                       dmrs_symbols=2, dmrs_csi="rce", mu_irc=True)
        rx2.update_srs(804)
        shared = rx2.physical(809, band_by_ue=bands, ranks=ranks, dmrs_port_start=starts)
        assert np.isfinite(shared).all()
        assert (shared[ues[0], :, :3] > 0).all()
        assert (shared[ues[1], :, :1] > 0).all()
        starts[ues[1]] = 4
        with pytest.raises(ValueError, match="overlapping"):
            rx2.physical(809, band_by_ue=bands, ranks=ranks, dmrs_port_start=starts)
        bands[ues[1]] = -1
        ranks[ues[1]] = 0
        starts[ues[0]] = 1
        with pytest.raises(ValueError, match="port set"):
            rx2.physical(809, band_by_ue=bands, ranks=ranks, dmrs_port_start=starts)
        starts[ues[0]] = 0
        rx2.ruu_mode = "linear"
        sinr_2sym_lin = rx2.physical(809, band_by_ue=bands, ranks=ranks, dmrs_port_start=starts)
        assert np.isfinite(sinr_2sym_lin).all()
        assert (sinr_2sym_lin[ues[0], :, :3] > 0).all()
    finally:
        torch.set_num_threads(prior)


def test_receive_dmrs_reuses_prewarmed_training_pilots_cache_for_flat_and_linear():
    prior = torch.get_num_threads()
    try:
        torch.set_num_threads(3)
        channel = R19ExactChannel(42, device="cpu", users_per_sector=2, outdoor_only=True)
        for ruu_mode in ("flat", "linear"):
            rx = Receiver(channel, device="cpu", srs_model="pilot_ls", srs_csi="ice",
                          dmrs_symbols=2, dmrs_csi="rce", mu_irc=True, ruu_mode=ruu_mode)
            rx.update_srs(804)
            slot = 809
            widths = tuple(int(b) for b in rx.band_prbs)
            _training_pilots.cache_clear()
            _training_pilots(widths, rx.cells, slot % 20, rx.device, rx.dmrs_symbols, ruu_mode)
            before = _training_pilots.cache_info()
            assert before.misses == 1 and before.currsize == 1

            bands = np.full(channel.users, -1, dtype=int)
            ranks = np.zeros(channel.users, dtype=int)
            starts = np.zeros(channel.users, dtype=int)
            bands[0], ranks[0] = 0, 1
            sinr = rx.physical(slot, band_by_ue=bands, ranks=ranks, dmrs_port_start=starts)
            assert np.isfinite(sinr).all()
            after = _training_pilots.cache_info()
            assert after.misses == 1
            assert after.currsize == 1
            assert after.hits >= before.hits + 2
    finally:
        torch.set_num_threads(prior)


def test_double_grant_ports_validation_and_dead_constant_removed():
    import sls.r19_dmrs as r19_dmrs
    from sls.r19_dmrs import DOUBLE_GRANT_PORTS, double_grant_ports

    assert not hasattr(r19_dmrs, "DOUBLE_DMRS_WIDE_PORTS")

    # All 19 TS 38.212 Table 7.3.1.1.2-12..15 layouts decode cleanly.
    ranks_ok, tags_ok, expected_rows = [], [], []
    for rank, layouts in DOUBLE_GRANT_PORTS.items():
        for tag, ports in layouts.items():
            ranks_ok.append(rank)
            tags_ok.append(tag)
            row = [0, 0, 0, 0]
            row[:rank] = ports
            expected_rows.append(row)
    got = double_grant_ports(ranks_ok, tags_ok)
    np.testing.assert_array_equal(got, np.asarray(expected_rows, dtype=int))
    assert double_grant_ports(np.empty(0, dtype=int), np.empty(0, dtype=int)).shape == (0, 4)

    # 0-D scalars, bools, floats, out-of-range, and invalid port sets must raise ValueError.
    invalid_cases = [
        (1, 0),
        (np.int64(2), np.int64(0)),
        (np.array(1), np.array(0)),
        (np.array([True]), np.array([False])),
        ([True], [0]),
        ([1, True], [0, 0]),
        ([1], [False]),
        (np.array([1.0]), np.array([0.0])),
        ([2.0], [0]),
        (np.array([0]), np.array([0])),
        (np.array([5]), np.array([0])),
        (np.array([1]), np.array([-1])),
        (np.array([1]), np.array([10])),
        (np.array([2]), np.array([1])),
        (np.array([3]), np.array([4])),
        (np.array([4]), np.array([9])),
    ]
    for bad_r, bad_t in invalid_cases:
        with pytest.raises(ValueError):
            double_grant_ports(bad_r, bad_t)


def test_srs_cache_hit_publishes_cpu_h_directly_with_bit_exact_parity():
    prior = torch.get_num_threads()
    try:
        torch.set_num_threads(3)
        device = "cuda:0" if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else "cpu"
        channel = R19ExactChannel(42, device=device, users_per_sector=2, outdoor_only=True)
        cache = {}
        common = dict(
            device=device, seed=7, srs_model="pilot_ls", srs_csi="rce", dmrs_csi="rce",
            dmrs_symbols=2, mu_irc=True, matched_mu=True, ruu_mode="linear",
            precoding="codebook", codebook_subset="partialAndNonCoherent",
            full_power_mode="mode1", srs_cache=cache,
        )
        rx_miss = Receiver(channel, **common)
        rx_miss.update_srs(804)
        assert len(cache) > 0

        rx_hit = Receiver(channel, **common)
        seen_h = []
        orig_publish = rx_hit.mu_prediction.publish

        def spy_publish(ids, bands, h, beams, *args, **kwargs):
            seen_h.append((h.device.type, h.dtype, beams.device.type, kwargs["rank_beams"].device.type))
            return orig_publish(ids, bands, h, beams, *args, **kwargs)

        rx_hit.mu_prediction.publish = spy_publish
        rx_hit.update_srs(804)
        assert len(seen_h) == len(cache)
        for h_dev, h_dtype, b_dev, rb_dev in seen_h:
            assert h_dev == "cpu"
            assert h_dtype == torch.complex64
            assert b_dev == "cpu"
            assert rb_dev == "cpu"

        assert torch.equal(rx_hit.beam, rx_miss.beam)
        assert torch.equal(rx_hit.rank_beam, rx_miss.rank_beam)
        np.testing.assert_array_equal(rx_hit.tpmi, rx_miss.tpmi)
        np.testing.assert_array_equal(rx_hit.pred, rx_miss.pred)
        np.testing.assert_array_equal(rx_hit.rank, rx_miss.rank)
        np.testing.assert_array_equal(rx_hit.rates, rx_miss.rates)
        np.testing.assert_array_equal(rx_hit.spatial_srs, rx_miss.spatial_srs)
        assert torch.equal(rx_hit.mu_prediction.rank_response, rx_miss.mu_prediction.rank_response)
        assert torch.equal(rx_hit.mu_prediction.response, rx_miss.mu_prediction.response)
    finally:
        torch.set_num_threads(prior)


def test_exact_channel_negative_indices_and_slot_observations_validation():
    ch = R19ExactChannel(42, device="cpu", users_per_sector=1)
    s1 = int(ch.serving[1])
    # Uncached sparse home path must normalize band=-1 to band=9 for UE 1 (never UE 0).
    got_home = ch.links(s1, 1, -1, 0)
    # Uncached sparse non-home path must normalize negative indices too.
    other_cell = (s1 + 1) % 21
    got_other = ch.links(other_cell, 1, -1, 0)
    got_all_neg = ch.links(-1, -1, -1, 0)

    cfr0 = ch.cfr(0)
    torch.testing.assert_close(got_home, cfr0[s1, 1, -1], rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(got_other, cfr0[other_cell, 1, -1], rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(got_all_neg, cfr0[-1, -1, -1], rtol=1e-5, atol=1e-7)

    # Out-of-bounds indices raise IndexError cleanly on a fresh uncached slot.
    for s, u, b in ((21, 0, 0), (-22, 0, 0), (0, ch.users, 0), (0, -ch.users - 1, 0), (0, 0, 10), (0, 0, -11)):
        with pytest.raises(IndexError):
            ch.links(s, u, b, 1)

    # beamspace_slot_observations validates dmrs_symbols and ue_pilots.shape.
    dirs = torch.arange(8).unsqueeze(0)
    good_pilots = torch.zeros((1, 2, 1, 4, 12), dtype=torch.complex64)
    for bad_dmrs in (0, 3, -1, True, False, 1.0):
        with pytest.raises(ValueError):
            ch.beamspace_slot_observations([0], [0], [0], dirs, 0, (3,), good_pilots, [0], dmrs_symbols=bad_dmrs)
    for bad_shape in ((1, 2, 1, 4, 24), (1, 2, 2, 4, 12), (1, 1, 1, 4, 12), (0, 2, 1, 4, 12)):
        with pytest.raises(ValueError):
            ch.beamspace_slot_observations([0], [0], [0], dirs, 0, (3,),
                                           torch.zeros(bad_shape, dtype=torch.complex64), [0], dmrs_symbols=1)


def test_r19_channel_keep_diffuse_bank_false_and_links_indices():
    from sls.r19_channel import R19Channel

    ch_nobank = R19Channel(42, device="cpu", users_per_sector=1, keep_diffuse_bank=False)
    with pytest.raises(RuntimeError, match="keep_diffuse_bank"):
        ch_nobank.home(0)
    with pytest.raises(RuntimeError, match="keep_diffuse_bank"):
        ch_nobank.links(0, 0, 0, 0)
    with pytest.raises(RuntimeError, match="keep_diffuse_bank"):
        ch_nobank.cfr(0)

    ch = R19Channel(42, device="cpu", users_per_sector=1)
    got_list = ch.links([0, 1], [0, 1], [0, 1], 0)
    ref = ch.cfr(0)[[0, 1], [0, 1], [0, 1]]
    torch.testing.assert_close(got_list, ref)

    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        ch_gpu = R19Channel(42, device="cuda:0", users_per_sector=1)
        got_np = ch_gpu.links(np.array([0, 1]), np.array([0, 1]), np.array([0, 1]), 0)
        assert got_np.device.type == "cuda"
        assert got_np.shape == (2, 256, 4)


def test_dmrs_helpers_guard_empty_prbs_bool_and_float_truncation():
    from sls.r19_dmrs import representative_prbs

    empty1 = type1_pilot_grids([], 2, 0, dmrs_symbols=1)
    assert empty1.shape == (0, 2, 4, 12) and empty1.dtype == np.complex64
    empty2 = type1_pilot_grids([], 2, 0, dmrs_symbols=2)
    assert empty2.shape == (0, 2, 8, 24) and empty2.dtype == np.complex64

    with pytest.raises(ValueError):
        type1_pilot_grids([0], 2, True)
    with pytest.raises(ValueError):
        type1_pilot_grids([0], True, 0)
    with pytest.raises(ValueError):
        type1_pilot_grids([1.5], 2, 0)
    with pytest.raises(ValueError):
        type1_pilot_grids([-1], 2, 0)
    with pytest.raises(ValueError):
        type1_pilot_grids([0], 2, 0, dmrs_symbols=True)
    with pytest.raises(ValueError):
        representative_prbs([13.7, 13.7])
    with pytest.raises(ValueError):
        representative_prbs([True, True])


def test_beamspace_dmrs_and_slot_observations_accept_gpu_tx_pos_and_active_comb():
    devices = ["cpu", "cuda:0"] if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else ["cpu"]
    for dev in devices:
        ch = R19ExactChannel(42, device=dev, users_per_sector=1, outdoor_only=True)
        dirs = torch.arange(8, device=dev).unsqueeze(0).expand(2, 8).contiguous()
        ue_pilots = torch.zeros((2, 2, 1, 4, 12), dtype=torch.complex64, device=dev)
        ue_pilots[0, ..., 0::2] = 1.0
        ue_pilots[1, ..., 1::2] = 1.0
        tx_pos_np = np.array([0, 1], dtype=np.int64)
        tx_pos_t = torch.tensor([0, 1], device=dev, dtype=torch.long)
        comb_np = np.array([0, 1], dtype=np.int64)
        comb_t = torch.tensor([0, 1], device=dev, dtype=torch.long)

        ref_dmrs = ch.beamspace_dmrs([0, 1], [0, 1], [0, 0], dirs, 4, ue_pilots, active_comb=comb_np)
        got_dmrs = ch.beamspace_dmrs([0, 1], [0, 1], [0, 0], dirs, 4, ue_pilots, active_comb=comb_t)
        torch.testing.assert_close(got_dmrs, ref_dmrs)

        ref_h, ref_d = ch.beamspace_slot_observations(
            [0, 1], [0, 1], [0, 0], dirs, 4, (3,), ue_pilots, tx_pos_np, active_comb=comb_np,
        )
        got_h1, got_d1 = ch.beamspace_slot_observations(
            [0, 1], [0, 1], [0, 0], dirs, 4, (3,), ue_pilots, tx_pos_t, active_comb=None,
        )
        got_h2, got_d2 = ch.beamspace_slot_observations(
            [0, 1], [0, 1], [0, 0], dirs, 4, (3,), ue_pilots, tx_pos_t, active_comb=comb_t,
        )
        torch.testing.assert_close(got_h1, ref_h)
        torch.testing.assert_close(got_d1, ref_d)
        torch.testing.assert_close(got_h2, ref_h)
        torch.testing.assert_close(got_d2, ref_d)


def test_mu_radio_dmrs_validation_empty_receive_dmrs_and_nonpositive_active_rank():
    from sls.r19_mu_radio import fresh_symbol, receive_mu, symbols_for_grants

    for bad_dmrs in (True, False, 0, 3, -1, 1.0, "1"):
        with pytest.raises(ValueError):
            fresh_symbol(4, dmrs_symbols=bad_dmrs)
        with pytest.raises(ValueError):
            symbols_for_grants(4, None, 2, np.array([0]), dmrs_symbols=bad_dmrs)
    with pytest.raises(ValueError):
        fresh_symbol(True, dmrs_symbols=1)

    ch = R19ExactChannel(42, device="cpu", users_per_sector=1, outdoor_only=True)
    rx = Receiver(ch, device="cpu", srs_model="pilot_ls", srs_csi="ice",
                  dmrs_symbols=1, dmrs_csi="ice", mu_irc=True)
    rx.update_srs(804)
    bands = np.zeros(ch.users, dtype=int)
    ranks = np.ones(ch.users, dtype=int)
    starts = np.zeros(ch.users, dtype=int)
    empty = receive_dmrs(rx, 804, bands, ranks, starts, [0], [], [], np.zeros((0, 8), dtype=int))
    assert empty.shape == (0, 2, 3, 16, 12)
    assert empty.dtype == rx.beam.dtype

    bad_ranks = np.zeros(ch.users, dtype=int)
    with pytest.raises(ValueError, match="rank"):
        receive_mu(rx, 809, bands, bad_ranks, starts, np.array([0]))
    bad_ranks[0] = -1
    with pytest.raises(ValueError, match="rank"):
        receive_mu(rx, 809, bands, bad_ranks, starts, np.array([0]))
