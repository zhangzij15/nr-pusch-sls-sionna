import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

from sls.engine import NETWORK
from sls.harq import HarqManager, PendingTB
from sls.r19_fd_occ_scheduler import FDOCCScheduler
from sls.r19_link import BandLink
from sls.r19_mu_prediction import MatchedPrediction, group_directions


class RankOneForecast:
    def evaluate_groups(self, users, ranks, bands):
        values = np.zeros((*users.shape, 2, 4), dtype=np.float32)
        values[..., 0] = np.where(ranks == 1, 100., 0.)[..., None]
        return values


class FDOCCScheduleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.link = BandLink()

    def setUp(self):
        self.scheduler = FDOCCScheduler(self.link, np.array([[0, 1, 2, 3]]))
        available = np.zeros((4, len(self.link.widths)), dtype=bool)
        available[:, 0] = True
        self.rx = SimpleNamespace(available=available, mu_prediction=RankOneForecast())
        self.retry = np.zeros_like(available)
        self.rank = np.zeros(4, dtype=int)
        self.ports = np.zeros(4, dtype=int)

    def allocate(self, scheduled=()):
        return self.scheduler.allocate(self.rx, np.ones(4), np.ones(4, dtype=bool), self.retry,
                                       self.rank, self.ports, np.zeros((4, 7)), None,
                                       scheduled_retries=scheduled)

    def test_two_retries_leave_a_valid_time_occ_pair_and_rank_three_can_share(self):
        from sls.r19_dmrs import DOUBLE_GRANT_PORTS
        from sls.r19_fd_occ_scheduler import _allocate_ports
        self.assertEqual(_allocate_ports((0,1,2), (1,1,2), {0:0,1:2}), (0,2,4))
        tags = _allocate_ports((0,1), (3,1), {})
        sets = [set(DOUBLE_GRANT_PORTS[rank][tag]) for rank, tag in zip((3, 1), tags)]
        self.assertEqual(sets, [{0,1,4}, {2}])

    def test_all_ten_single_layer_users_can_share_five_bands(self):
        sched = FDOCCScheduler(self.link, np.arange(10)[None])
        available = np.ones((10,5), dtype=bool)
        rx = SimpleNamespace(available=available, mu_prediction=RankOneForecast())
        grant = sched.allocate(rx, np.ones(10), np.ones(10, bool), np.zeros_like(available),
                               np.zeros(10, int), np.zeros(10, int), np.zeros((10,7)), None)
        self.assertTrue((grant.bands >= 0).all())
        self.assertTrue((np.bincount(grant.bands) <= 4).all())

    def test_four_rank_one_ues_can_share_one_band(self):
        grant = self.allocate()
        np.testing.assert_array_equal(grant.bands, [0, 0, 0, 0])
        np.testing.assert_array_equal(grant.ranks, [1, 1, 1, 1])
        np.testing.assert_array_equal(grant.ports, [0, 2, 1, 3])
        self.assertEqual(set(grant.ports.tolist()), {0, 1, 2, 3})
        self.assertTrue((grant.mcs >= 0).all())

    def test_rank_one_ports_prefer_disjoint_combs_and_pack_four_ues_into_0_to_3(self):
        from sls.r19_fd_occ_scheduler import _allocate_ports

        self.assertEqual(_allocate_ports((0, 1), (1, 1), {}), (0, 2))
        four_ports = _allocate_ports((0, 1, 2, 3), (1, 1, 1, 1), {})
        self.assertEqual(four_ports, (0, 2, 1, 3))
        self.assertEqual(set(four_ports), {0, 1, 2, 3})

        self.rx.available[2:] = False
        pair_grant = self.allocate()
        np.testing.assert_array_equal(pair_grant.bands[:2], [0, 0])
        np.testing.assert_array_equal(pair_grant.ranks[:2], [1, 1])
        np.testing.assert_array_equal(pair_grant.ports[:2], [0, 2])

    def test_five_and_nine_ue_sectors_never_strand_singleton_tail_batch(self):
        # 5-UE sector (len % 4 == 1): splits into (3, 2), so every fresh UE appears in shared candidates.
        sched5 = FDOCCScheduler(self.link, np.arange(5)[None])
        ready5 = np.zeros((5, len(self.link.widths)), dtype=bool)
        ready5[:, 0] = True
        solo5 = np.zeros_like(ready5, dtype=float)
        solo5[:, 0] = [50., 40., 30., 20., 10.]
        sb5, su5, sr5, _, _, free5 = sched5._shared_candidates(
            ready5, solo5, np.zeros_like(ready5), np.zeros(5, dtype=int), np.zeros(5, dtype=int))
        self.assertTrue(free5.all())
        self.assertTrue((sb5 == 0).all())
        for ue in range(5):
            self.assertTrue((su5 == ue).any(), msg=f"5-UE sector stranded UE {ue}")
        # Top 3 form batch (0,1,2) and tail 2 form batch (3,4) — never (4,1).
        self.assertTrue(((su5[:, 0] == 3) & (su5[:, 1] == 4) & (sr5[:, 0] > 0) & (sr5[:, 1] > 0)).any())

        # 10-UE sector with 1 retry on band 1 leaves 9 fresh UEs on unlocked band 0 -> (4, 3, 2).
        sched10 = FDOCCScheduler(self.link, np.arange(10)[None])
        retry10 = np.zeros((10, len(self.link.widths)), dtype=bool)
        retry10[0, 1] = True
        ready10 = np.zeros_like(retry10)
        ready10[1:, 0] = True
        solo10 = np.zeros_like(ready10, dtype=float)
        solo10[1:, 0] = np.linspace(90., 10., 9)
        ranks10 = np.zeros(10, dtype=int)
        ranks10[0] = 1
        ports10 = np.zeros(10, dtype=int)
        sb10, su10, sr10, _, _, _ = sched10._shared_candidates(ready10, solo10, retry10, ranks10, ports10)
        band0_users = su10[sb10 == 0]
        band0_ranks = sr10[sb10 == 0]
        for ue in range(1, 10):
            self.assertTrue((band0_users == ue).any(), msg=f"9-fresh-UE unlocked band stranded UE {ue}")
        self.assertTrue(((band0_users[:, 0] == 8) & (band0_users[:, 1] == 9)
                         & (band0_ranks[:, 0] > 0) & (band0_ranks[:, 1] > 0)).any())

    def test_invalidate_dirty_bounds_dead_slots_with_clean_band_and_preserves_exact_output(self):
        from dataclasses import fields
        from unittest.mock import patch
        from sls.r19_causal_covariance import CausalMuCovariance
        from sls.r19_mu_radio import sounding_beam_energy
        from sls.r19_pair_scheduler import PairGrant

        n_cells, n_per_cell, n_bands = 2, 5, 2
        n_ue = n_cells * n_per_cell
        members = np.arange(n_ue, dtype=int).reshape(n_cells, n_per_cell)
        serving = np.repeat(np.arange(n_cells), n_per_cell)
        link = BandLink((65, 65), min_mcs=0, dmrs_symbols=2)

        for use_aging, speed in ((True, 15.0), (False, 0.0)):
            with self.subTest(use_aging=use_aging):
                rng = np.random.default_rng(2026)
                gen = torch.Generator().manual_seed(2027)
                cov_hist = CausalMuCovariance(n_cells, n_bands, "cpu")
                pred = MatchedPrediction(serving, link.widths, "cpu", dmrs_csi="rce",
                                         speed_kmh=np.full(n_ue, speed), dmrs_symbols=2)
                pred.use_aging = use_aging
                ids_all = np.repeat(np.arange(n_ue), n_bands)
                bands_all = np.tile(np.arange(n_bands), n_ue)
                for slot in (10, 20):
                    h = torch.randn((len(ids_all), 2, 256, 4), dtype=torch.complex64, generator=gen)
                    b = torch.linalg.qr(torch.randn((len(ids_all), 4, 4), dtype=torch.complex64, generator=gen))[0]
                    pred.publish(ids_all, bands_all, h, b, sounding_beam_energy(h).numpy(),
                                 rng.uniform(2.0, 25.0, len(ids_all)), slot, covariance=cov_hist.snapshot(slot))

                rx = SimpleNamespace(available=pred.last_report >= 0, mu_prediction=pred)
                sched = FDOCCScheduler(link, members)
                hist_pf = rng.uniform(10.0, 100.0, n_ue)
                elig = np.ones(n_ue, dtype=bool)
                retry = np.zeros((n_ue, n_bands), dtype=bool)
                zr = np.zeros(n_ue, dtype=int)
                offs = np.zeros((n_ue, 7))
                probe = np.zeros(n_ue, dtype=bool)

                pred.advance(25)
                _ = sched.allocate(rx, hist_pf, elig, retry, zr, zr, offs, probe)
                live_after_warmup = len(sched._shared_slot)
                warm_band1_keys = {
                    k for k, sid in sched._shared_slot.items() if sched._shared_meta_band[sid] == 1
                }
                self.assertGreater(live_after_warmup, 0)
                self.assertGreater(len(warm_band1_keys), 0)

                # Repeatedly dirty ONLY band 0 while band 1 stays permanently clean across 45 epochs.
                dirty_ids = np.arange(n_ue)
                dirty_bands = np.zeros(n_ue, dtype=int)
                evicted_clean_keys = []
                orig_fn = pred.evaluate_group_states if use_aging else pred.evaluate_groups

                def spy_eval(u, r, b, _orig=orig_fn):
                    for k in sched._shared_keys(np.asarray(b), np.asarray(u), np.asarray(r)):
                        if k in warm_band1_keys:
                            evicted_clean_keys.append(k)
                    return _orig(u, r, b)

                target_method = "evaluate_group_states" if use_aging else "evaluate_groups"
                saw_reclaim = False
                prev_sz = sched._shared_size
                with patch.object(pred, target_method, side_effect=spy_eval):
                    for ep in range(45):
                        slot = 30 + 5 * ep
                        h0 = torch.randn((n_ue, 2, 256, 4), dtype=torch.complex64, generator=gen)
                        b0 = torch.linalg.qr(torch.randn((n_ue, 4, 4), dtype=torch.complex64, generator=gen))[0]
                        pred.publish(dirty_ids, dirty_bands, h0, b0, sounding_beam_energy(h0).numpy(),
                                     rng.uniform(2.0, 25.0, n_ue), slot, covariance=cov_hist.snapshot(slot))
                        pred.advance(slot + 2)
                        got = sched.allocate(rx, hist_pf, elig, retry, zr, zr, offs, probe)
                        if sched._shared_size < prev_sz:
                            saw_reclaim = True
                        prev_sz = sched._shared_size

                self.assertTrue(saw_reclaim, "Dead-slot compaction never triggered across 45 epochs")
                self.assertEqual(evicted_clean_keys, [], "Compaction must preserve clean band 1 cache hits")
                self.assertTrue(warm_band1_keys.issubset(sched._shared_slot))
                live_now = len(sched._shared_slot)
                self.assertGreaterEqual(live_now, live_after_warmup)
                self.assertLessEqual(sched._shared_size, 2 * max(live_now, 1024) + live_now)
                self.assertLessEqual(sum(sched._shared_st_size.values()), sched._shared_size)

                # Output must be bit-exact with a brand-new cold FDOCCScheduler.
                cold = FDOCCScheduler(link, members)
                ref = cold.allocate(rx, hist_pf, elig, retry, zr, zr, offs, probe)
                for f in fields(PairGrant):
                    np.testing.assert_array_equal(getattr(got, f.name), getattr(ref, f.name))

    def test_harq_single_symbol_spatial_retries_validate_dmrs_port_start(self):
        cfg = replace(NETWORK, num_rings=0, users_per_sector=2, num_prbs=1)
        mac = HarqManager(cfg, torch.zeros(cfg.num_users, dtype=torch.long))
        mac.pending[0, 0] = PendingTB(0, 0, 1, 1, 3, 100, np.array([0]),
                                      torch.zeros(1), .1, None, rank=1, dmrs_port_start=0)
        mac.pending[1, 0] = PendingTB(1, 0, 1, 1, 3, 100, np.array([0]),
                                      torch.zeros(1), .1, None, rank=2, dmrs_port_start=2)
        retry, _ = mac.plan(1, torch.ones(cfg.num_users, dtype=torch.bool), spatial_retries=True, fd_occ=False)
        np.testing.assert_array_equal(retry[:2, 0].numpy(), [True, True])

        for bad_port in (1, 3, -1, 4, False, True):
            with self.subTest(bad_port=bad_port):
                bad_mac = HarqManager(cfg, torch.zeros(cfg.num_users, dtype=torch.long))
                bad_mac.pending[0, 0] = PendingTB(0, 0, 1, 1, 3, 100, np.array([0]),
                                                  torch.zeros(1), .1, None, rank=1, dmrs_port_start=bad_port)
                with self.assertRaisesRegex(ValueError, "single-symbol spatial retry port"):
                    bad_mac.plan(1, torch.ones(cfg.num_users, dtype=torch.bool), spatial_retries=True, fd_occ=False)
                self.assertIsNone(bad_mac._slot)

        for wide_rank in (3, 4):
            ok_mac = HarqManager(cfg, torch.zeros(cfg.num_users, dtype=torch.long))
            ok_mac.pending[0, 0] = PendingTB(0, 0, 1, 1, 3, 100, np.array([0]),
                                             torch.zeros(1), .1, None, rank=wide_rank, dmrs_port_start=0)
            retry_wide, _ = ok_mac.plan(1, torch.ones(cfg.num_users, dtype=torch.bool),
                                        spatial_retries=True, fd_occ=False)
            self.assertTrue(bool(retry_wide[0, 0]))
            for bad_port in (1, 2, 3, -1, False, True):
                with self.subTest(wide_rank=wide_rank, bad_port=bad_port):
                    bad_mac = HarqManager(cfg, torch.zeros(cfg.num_users, dtype=torch.long))
                    bad_mac.pending[0, 0] = PendingTB(0, 0, 1, 1, 3, 100, np.array([0]),
                                                      torch.zeros(1), .1, None, rank=wide_rank, dmrs_port_start=bad_port)
                    with self.assertRaisesRegex(ValueError, "single-symbol spatial retry port"):
                        bad_mac.plan(1, torch.ones(cfg.num_users, dtype=torch.bool), spatial_retries=True, fd_occ=False)
                    self.assertIsNone(bad_mac._slot)

    def test_harq_finish_validates_up_front_without_partial_mutation_or_wedged_slot(self):
        class CountingTraffic:
            def __init__(self):
                self.reserved = []
                self.confirmed = []
                self.released = []

            def reserve(self, ue, capacity):
                token = SimpleNamespace(ue=ue, bits=capacity, idx=len(self.reserved))
                self.reserved.append((ue, capacity))
                return token

            def confirm(self, token, end_slot):
                self.confirmed.append((token.ue, end_slot))

            def release(self, token):
                self.released.append(token.ue)

        def mk_result(mcs, ack, tbs=None, tbler=None, cum=None):
            n = len(mcs)
            return SimpleNamespace(
                mcs=torch.tensor(mcs, dtype=torch.int32),
                ack=torch.tensor(ack, dtype=torch.int32),
                tbs_bits=torch.tensor(tbs if tbs is not None else [100 if m >= 0 else 0 for m in mcs], dtype=torch.int64),
                tbler=torch.tensor(tbler if tbler is not None else [0.5] * n, dtype=torch.float32),
                cumulative_tbler=torch.tensor(cum if cum is not None else [0.5] * n, dtype=torch.float32),
            )

        cfg = replace(NETWORK, num_rings=0, users_per_sector=1, num_prbs=1,
                      harq_processes=2, harq_rtt_ul_slots=2, harq_max_attempts=3)
        # 1) Invalid fresh ack on UE 1 must not commit UE 0 or wedge _slot.
        mac = HarqManager(cfg, torch.arange(3, dtype=torch.long))
        traffic = CountingTraffic()
        active = torch.ones(3, dtype=torch.bool)
        alloc = torch.ones((3, 1), dtype=torch.bool)
        sinr = torch.ones((3, 1), dtype=torch.float32)
        mac.plan(0, active)
        with self.assertRaises(ValueError):
            mac.finish(0, 1, alloc, sinr, mk_result([5, 5, -1], [1, 99, -1]), None, traffic)
        self.assertIsNone(mac._slot)
        self.assertEqual(mac.first_attempts, 0)
        self.assertEqual(mac.first_nacks, 0)
        self.assertEqual(len(mac.pending), 0)
        np.testing.assert_array_equal(mac.available_at, np.zeros_like(mac.available_at))
        self.assertEqual((traffic.reserved, traffic.confirmed, traffic.released), ([], [], []))
        # Subsequent plan(1, ...) succeeds without RuntimeError.
        mac.plan(1, active)
        mac.finish(1, 2, alloc, sinr, mk_result([5, -1, -1], [0, -1, -1]), None, traffic)
        self.assertEqual(len(mac.pending), 1)

        # 2) Valid retry on UE 0 + invalid fresh ack on UE 1 must not mutate UE 0's pending TB or wedge _slot.
        retry_before = mac.pending[0, 0]
        attempts_before = retry_before.attempts
        avail_before = mac.available_at.copy()
        reserved_before = len(traffic.reserved)
        mac.plan(3, active)
        with self.assertRaises(ValueError):
            mac.finish(
                3, 4, alloc, sinr,
                mk_result([-1, 5, -1], [-1, 99, -1]),
                mk_result([5, -1, -1], [1, -1, -1]),
                traffic,
            )
        self.assertIsNone(mac._slot)
        self.assertEqual(mac.retransmission_attempts, 0)
        self.assertEqual(mac.first_attempts, 1)
        self.assertIn((0, 0), mac.pending)
        self.assertEqual(mac.pending[0, 0].attempts, attempts_before)
        np.testing.assert_array_equal(mac.available_at, avail_before)
        self.assertEqual(len(traffic.reserved), reserved_before)
        self.assertEqual(traffic.confirmed, [])

        # Next plan(4, ...) can still schedule and resolve UE 0's untouched retry.
        retry_mask, _ = mac.plan(4, active)
        self.assertTrue(bool(retry_mask[0, 0]))
        delivered = mac.finish(4, 5, torch.zeros_like(alloc), sinr, None, mk_result([5, -1, -1], [1, -1, -1]), traffic)
        self.assertEqual(int(delivered[0]), 100)
        self.assertEqual(len(mac.pending), 0)

    def test_two_layers_and_two_single_layer_ues_share_four_ports(self):
        def forecast(users, ranks, bands):
            desired_rank = np.where(users == 0, 2, 1)
            active = np.arange(4) < ranks[..., None]
            valid = (ranks == desired_rank)[..., None] & active
            return np.broadcast_to(np.where(valid, 100., 0.)[..., None, :], (*ranks.shape, 2, 4))

        self.rx.mu_prediction.evaluate_groups = forecast
        self.rx.available[3] = False
        grant = self.allocate()
        np.testing.assert_array_equal(grant.bands, [0, 0, 0, -1])
        np.testing.assert_array_equal(grant.ranks, [2, 1, 1, 0])
        np.testing.assert_array_equal(grant.ports[:3], [0, 2, 3])

    def test_odd_fd_occ_retry_ports_remain_occupied(self):
        self.retry[[0, 1], 0] = True
        self.rank[[0, 1]] = 1
        self.ports[[0, 1]] = [1, 3]
        scheduled = [(ue, SimpleNamespace(mcs=mcs)) for ue, mcs in enumerate((9, 11))]
        grant = self.allocate(scheduled)
        np.testing.assert_array_equal(grant.bands, [0, 0, 0, 0])
        np.testing.assert_array_equal(grant.ports, [1, 3, 0, 2])
        np.testing.assert_array_equal(grant.mcs[:2], [9, 11])

    def test_harq_reserves_exact_port_for_each_rank_one_retry(self):
        cfg = replace(NETWORK, num_rings=0, users_per_sector=2, num_prbs=1)
        mac = HarqManager(cfg, torch.zeros(cfg.num_users, dtype=torch.long))
        for ue, port in enumerate((1, 0, 1, 3)):
            mac.pending[ue, 0] = PendingTB(ue, 0, 1, 1, 3, 100, np.array([0]),
                                          torch.zeros(1), .1, None, rank=1, dmrs_port_start=port)
        retry, _ = mac.plan(1, torch.ones(cfg.num_users, dtype=torch.bool), spatial_retries=True, fd_occ=True)
        np.testing.assert_array_equal(retry[:4, 0].numpy(), [True, True, False, True])

    def test_group_forecast_matches_independent_four_stream_mmse(self):
        power = np.zeros((4, 128), dtype=np.float32)
        power[np.arange(4), np.arange(4)] = 1.
        directions = group_directions(power, np.zeros(4, dtype=int), 1)
        self.assertTrue(set(range(4)).issubset(set(directions[0])))
        predictor = MatchedPrediction(np.zeros(4), (65,), "cpu", dmrs_symbols=2)
        predictor.last_report[:] = 3
        predictor.power[:, 0] = power
        predictor.response.zero_()
        strength = torch.arange(1, 5, dtype=torch.float32)
        for ue in range(4):
            predictor.response[ue, 0, ue, :, 0, 0] = strength[ue]
        predictor.covariance = SimpleNamespace(lookup=lambda c, b, d: torch.eye(16).expand(len(c), 2, 16, 16))
        forecast = predictor.evaluate_groups(np.arange(4)[None], np.ones((1, 4), dtype=int), np.array([0]))
        np.testing.assert_allclose(forecast[0, :, :, 0], strength.square().numpy()[:, None] * np.ones((4, 2)))
        self.assertFalse(forecast[..., 1:].any())

    def test_packed_pair_matches_legacy_prediction_with_separate_srs_ages(self):
        rng = torch.Generator().manual_seed(7298)
        predictor = MatchedPrediction([0, 0], (65,), "cpu", dmrs_csi="rce", speed_kmh=[3, 30], dmrs_symbols=2)
        predictor.last_report[:, 0] = [3, 8]
        predictor.coherence[:, 0] = [.1875, .75]
        predictor.response[:] = torch.randn(predictor.response.shape, dtype=torch.complex64, generator=rng)
        predictor.alternate_response[:] = torch.randn(predictor.response.shape, dtype=torch.complex64, generator=rng)
        predictor.power[:] = torch.rand(predictor.power.shape, generator=rng).numpy()
        predictor.covariance = SimpleNamespace(lookup=lambda c, b, d: torch.eye(16).expand(len(c), 2, 16, 16))
        old = predictor.evaluate([0], [1], [0])[0]
        new = predictor.evaluate_groups(np.tile([0, 1, -1, -1], (4, 1)),
                                        [[1, 1, 0, 0], [1, 2, 0, 0], [2, 1, 0, 0], [2, 2, 0, 0]],
                                        np.zeros(4, dtype=int))
        np.testing.assert_allclose(new[:, :2], old, rtol=2e-6)

    def test_rescue_excludes_layer_cap_and_port_fragmented_rank_one_grants(self):
        def scaled_forecast(users, ranks, bands):
            values = np.zeros((*users.shape, 2, 4), dtype=np.float32)
            for i in range(len(bands)):
                for j in range(4):
                    rank = ranks[i, j]
                    if rank > 0:
                        values[i, j, :, :rank] = 400. / (rank * rank)
            return values

        self.rx.mu_prediction.evaluate_groups = scaled_forecast
        four_ue = self.allocate()
        np.testing.assert_array_equal(four_ue.ranks, [1, 1, 1, 1])
        np.testing.assert_array_equal(four_ue.mcs, [28, 28, 28, 28])
        self.assertFalse(four_ue.rescue.any())

        self.rx.available[3] = False
        three_ue = self.scheduler.allocate(
            self.rx, np.array([.5, 1., 1., 1.]), np.ones(4, dtype=bool), self.retry,
            self.rank, self.ports, np.zeros((4, 7)), None)
        np.testing.assert_array_equal(three_ue.ranks[:3], [2, 1, 1])
        np.testing.assert_array_equal(three_ue.mcs[:3], [28, 28, 28])
        self.assertFalse(three_ue.rescue.any())

        self.retry[[0, 1], 0] = True
        self.rank[[0, 1]] = 1
        self.ports[[0, 1]] = [0, 2]
        fragmented = self.allocate([(0, SimpleNamespace(mcs=10)), (1, SimpleNamespace(mcs=10))])
        np.testing.assert_array_equal(fragmented.ranks[:3], [1, 1, 2])
        np.testing.assert_array_equal(fragmented.ports[:3], [0, 2, 4])
        self.assertEqual(fragmented.mcs[2], 28)
        self.assertFalse(fragmented.rescue.any())

    def test_rescue_checks_own_higher_rank_admission_only(self):
        def peer_blocked(users, ranks, bands):
            values = np.zeros((*users.shape, 2, 4), dtype=np.float32)
            for i in range(len(bands)):
                if (users[i, :2] == [0, 1]).all():
                    if (ranks[i, :2] == [1, 1]).all():
                        values[i, 0, :, 0] = 100.
                        values[i, 1, :, 0] = 100.
                    elif (ranks[i, :2] == [2, 1]).all():
                        values[i, 0, :, :2] = 100.
                else:
                    values[i, 0, :, 0] = 2.
            return values

        self.rx.available[2:] = False
        self.rx.mu_prediction.evaluate_groups = peer_blocked
        pair_grant = self.allocate()
        np.testing.assert_array_equal(pair_grant.ranks[:2], [1, 1])
        np.testing.assert_array_equal(pair_grant.rescue[:2], [False, True])

        def three_ue_partial_rescue(users, ranks, bands):
            values = np.zeros((*users.shape, 2, 4), dtype=np.float32)
            for i in range(len(bands)):
                if (users[i, :3] == [0, 1, 2]).all():
                    if (ranks[i, :3] == [1, 1, 1]).all():
                        values[i, :3, :, 0] = 100.
                    elif (ranks[i, :3] == [2, 1, 1]).all():
                        values[i, 0, :, :2] = 1.2
                        values[i, 1:3, :, 0] = 1.2
                else:
                    values[i, 0, :, 0] = 2.
            return values

        self.rx.available[2] = True
        self.rx.mu_prediction.evaluate_groups = three_ue_partial_rescue
        triple_grant = self.allocate()
        np.testing.assert_array_equal(triple_grant.ranks[:3], [1, 1, 1])
        np.testing.assert_array_equal(triple_grant.rescue[:3], [False, True, True])

        self.rx.available[1:] = False
        self.rx.mu_prediction.evaluate_groups = RankOneForecast().evaluate_groups
        solo_rescue = self.allocate()
        self.assertEqual(solo_rescue.ranks[0], 1)
        self.assertTrue(solo_rescue.rescue[0])

    def test_unsorted_sector_members_preserve_retry_fallback_order(self):
        predictor = MatchedPrediction(np.zeros(4, dtype=int), self.link.widths, "cpu", dmrs_symbols=2)
        predictor.last_report[:, 0] = 3
        predictor.power[:, 0, 0] = 1.
        predictor.response.zero_()
        for ue in range(4):
            predictor.response[ue, 0, ue, :, 0, 0] = 5.
        predictor.covariance = SimpleNamespace(lookup=lambda c, b, d: torch.eye(16).expand(len(c), 2, 16, 16))
        scheduler = FDOCCScheduler(self.link, np.array([[2, 0, 3, 1]]))
        rx = SimpleNamespace(available=self.rx.available, mu_prediction=predictor)
        self.retry[[0, 2], 0] = True
        self.rank[[0, 2]] = 1
        self.ports[[0, 2]] = [0, 1]
        scheduled = [(0, SimpleNamespace(mcs=5)), (2, SimpleNamespace(mcs=6))]
        fallback_only = scheduler.allocate(
            rx, np.ones(4), np.zeros(4, dtype=bool), self.retry, self.rank, self.ports,
            np.zeros((4, 7)), None, scheduled_retries=scheduled)
        np.testing.assert_array_equal(fallback_only.bands, [0, -1, 0, -1])
        np.testing.assert_array_equal(fallback_only.ports[[0, 2]], [0, 1])
        np.testing.assert_array_equal(fallback_only.mcs[[0, 2]], [5, 6])
        with_fresh = scheduler.allocate(
            rx, np.ones(4), np.ones(4, dtype=bool), self.retry, self.rank, self.ports,
            np.zeros((4, 7)), None, scheduled_retries=scheduled)
        np.testing.assert_array_equal(with_fresh.bands, [0, 0, 0, 0])
        np.testing.assert_array_equal(with_fresh.ports[[0, 2]], [0, 1])
        self.assertEqual(set(with_fresh.ports.tolist()), {0, 1, 2, 3})

    def test_retry_locked_band_free_and_admissible_cover_all_candidates(self):
        scheduler = FDOCCScheduler(self.link, np.arange(10)[None])
        available = np.zeros((10, len(self.link.widths)), dtype=bool)
        available[:, 0] = True
        rx = SimpleNamespace(available=available, mu_prediction=RankOneForecast())
        retry = np.zeros_like(available)
        retry[0, 0] = True
        ranks = np.zeros(10, dtype=int)
        ranks[0] = 1
        ports = np.zeros(10, dtype=int)
        locked = scheduler.allocate(
            rx, np.linspace(1., 2., 10), np.ones(10, dtype=bool), retry, ranks, ports,
            np.zeros((10, 7)), None, scheduled_retries=[(0, SimpleNamespace(mcs=10))])
        fresh_scheduled = (locked.bands >= 0) & ~retry.any(1)
        self.assertEqual(int(locked.free.sum()), 9)
        self.assertEqual(int(locked.admissible.sum()), 9)
        self.assertFalse((locked.free & ~locked.admissible).any())
        self.assertTrue((fresh_scheduled <= locked.admissible).all())
        self.assertTrue((locked.admissible <= locked.free).all())

        unlocked = scheduler.allocate(
            rx, np.linspace(1., 2., 10), np.ones(10, dtype=bool), np.zeros_like(available),
            np.zeros(10, dtype=int), np.zeros(10, dtype=int), np.zeros((10, 7)), None)
        fresh_unlocked = unlocked.bands >= 0
        self.assertEqual(int(unlocked.free.sum()), 10)
        self.assertEqual(int(unlocked.admissible.sum()), 10)
        self.assertTrue((fresh_unlocked <= unlocked.admissible).all())
        self.assertTrue((unlocked.admissible <= unlocked.free).all())

    def test_omitting_scheduled_retries_preserves_retry_lock_and_co_schedules_fresh_ues(self):
        self.retry[0, 0] = True
        self.rank[0] = 1
        self.ports[0] = 1
        for retry_sinr, offsets in ((1e-6, np.zeros((4, 7))), (100., np.full((4, 7), -30.))):
            def forecast(users, ranks, bands, level=retry_sinr):
                values = np.zeros((*users.shape, 2, 4), dtype=np.float32)
                values[..., 0] = np.where((ranks == 1) & (users == 0), level,
                                          np.where(ranks == 1, 100., 0.))[..., None]
                return values

            self.rx.mu_prediction.evaluate_groups = forecast
            grant = self.scheduler.allocate(
                self.rx, np.ones(4), np.ones(4, dtype=bool), self.retry, self.rank, self.ports,
                offsets, np.ones(4, dtype=bool))
            self.assertEqual((grant.bands[0], grant.ranks[0], grant.ports[0], grant.mcs[0]), (0, 1, 1, -1))
            self.assertFalse(grant.floor[0])
            self.assertFalse(grant.rescue[0])
            self.assertFalse(grant.admissible[0])
            np.testing.assert_array_equal(grant.bands[1:], [0, 0, 0])
            self.assertTrue((grant.mcs[1:] >= 0).all())
            self.assertTrue(grant.admissible[1:].all())
            self.assertEqual(set(grant.ports.tolist()), {0, 1, 2, 3})

    def test_direct_frozen_covariance_without_cb_version_invalidates_stale_cache(self):
        from dataclasses import fields
        from sls.r19_causal_covariance import CausalMuCovariance, FrozenMuCovariance
        from sls.r19_mu_radio import sounding_beam_energy
        from sls.r19_pair_scheduler import PairGrant

        n_ue = 3
        link = BandLink((65,), min_mcs=0, dmrs_symbols=2)
        members = np.arange(n_ue)[None, :]
        gen = torch.Generator().manual_seed(271)
        h = torch.randn((n_ue, 2, 256, 4), dtype=torch.complex64, generator=gen)
        beams = torch.linalg.qr(torch.randn((n_ue, 4, 4), dtype=torch.complex64, generator=gen))[0]
        energy = sounding_beam_energy(h).numpy()
        snr = np.full(n_ue, 10.0)

        for cold_start in ("snapshot", "direct"):
            with self.subTest(cold_start=cold_start):
                pred = MatchedPrediction(np.zeros(n_ue, dtype=int), (65,), "cpu", dmrs_symbols=2)
                cov0 = (CausalMuCovariance(1, 1, "cpu").snapshot(4)
                        if cold_start == "snapshot"
                        else FrozenMuCovariance(1, 1, None, None, None, "cpu"))
                pred.publish(np.arange(n_ue), np.zeros(n_ue, dtype=int), h, beams, energy, snr, 4, covariance=cov0)
                rx = SimpleNamespace(available=pred.last_report >= 0, mu_prediction=pred)
                sched = FDOCCScheduler(link, members)
                hist = np.ones(n_ue)
                elig = np.ones(n_ue, dtype=bool)
                retry = np.zeros((n_ue, 1), dtype=bool)
                zr = np.zeros(n_ue, dtype=int)
                offs = np.zeros((n_ue, 7))
                probe = np.zeros(n_ue, dtype=bool)
                warm = sched.allocate(rx, hist, elig, retry, zr, zr, offs, probe)
                self.assertTrue((warm.mcs >= 0).any())

                excess = torch.zeros((256 * 256, 2), dtype=torch.complex64)
                exposure = torch.zeros(256 * 256, dtype=torch.float32)
                prior_power = torch.full((1, 2), 1e4, dtype=torch.float32)
                cov1 = FrozenMuCovariance(1, 1, excess, exposure, prior_power, "cpu")
                self.assertIsNone(cov1.cb_version)
                pred.publish([0], [0], h[:1], beams[:1], energy[:1], snr[:1], 9, covariance=cov1)

                got = sched.allocate(rx, hist, elig, retry, zr, zr, offs, probe)
                ref = FDOCCScheduler(link, members).allocate(rx, hist, elig, retry, zr, zr, offs, probe)
                for f in fields(PairGrant):
                    np.testing.assert_array_equal(getattr(got, f.name), getattr(ref, f.name))

                # Direct covariance swap without bumping epoch must also invalidate.
                cov2 = FrozenMuCovariance(1, 1, excess, exposure, torch.full((1, 2), 10.0, dtype=torch.float32), "cpu")
                pred.covariance = cov2
                got2 = sched.allocate(rx, hist, elig, retry, zr, zr, offs, probe)
                ref2 = FDOCCScheduler(link, members).allocate(rx, hist, elig, retry, zr, zr, offs, probe)
                for f in fields(PairGrant):
                    np.testing.assert_array_equal(getattr(got2, f.name), getattr(ref2, f.name))

    def test_reused_cb_version_across_distinct_covariance_objects_invalidates_cache(self):
        from dataclasses import fields
        from sls.r19_causal_covariance import CausalMuCovariance, FrozenMuCovariance
        from sls.r19_mu_radio import sounding_beam_energy
        from sls.r19_pair_scheduler import PairGrant

        n_ue = 3
        link = BandLink((65,), min_mcs=0, dmrs_symbols=2)
        members = np.arange(n_ue)[None, :]
        gen = torch.Generator().manual_seed(616)
        h = torch.randn((n_ue, 2, 256, 4), dtype=torch.complex64, generator=gen)
        beams = torch.linalg.qr(torch.randn((n_ue, 4, 4), dtype=torch.complex64, generator=gen))[0]
        energy = sounding_beam_energy(h).numpy()
        snr = np.full(n_ue, 10.0)
        hist = np.ones(n_ue)
        elig = np.ones(n_ue, dtype=bool)
        retry = np.zeros((n_ue, 1), dtype=bool)
        zr = np.zeros(n_ue, dtype=int)
        offs = np.zeros((n_ue, 7))
        probe = np.zeros(n_ue, dtype=bool)
        excess = torch.zeros((256 * 256, 2), dtype=torch.complex64)
        exposure = torch.zeros(256 * 256, dtype=torch.float32)

        # 1) Direct FrozenMuCovariance objects reusing identical cb_version values.
        reused_ver = np.array([[5]], dtype=np.int64)
        cov_clean = FrozenMuCovariance(1, 1, None, None, None, "cpu", cb_version=reused_ver)
        cov_noisy = FrozenMuCovariance(1, 1, excess, exposure, torch.full((1, 2), 1e4, dtype=torch.float32),
                                       "cpu", cb_version=reused_ver)
        pred = MatchedPrediction(np.zeros(n_ue, dtype=int), (65,), "cpu", dmrs_symbols=2)
        pred.publish(np.arange(n_ue), np.zeros(n_ue, dtype=int), h, beams, energy, snr, 4, covariance=cov_clean)
        rx = SimpleNamespace(available=pred.last_report >= 0, mu_prediction=pred)
        sched = FDOCCScheduler(link, members)
        warm = sched.allocate(rx, hist, elig, retry, zr, zr, offs, probe)
        self.assertTrue((warm.mcs >= 0).any())

        pred.publish([0], [0], h[:1], beams[:1], energy[:1], snr[:1], 9, covariance=cov_noisy)
        got = sched.allocate(rx, hist, elig, retry, zr, zr, offs, probe)
        ref = FDOCCScheduler(link, members).allocate(rx, hist, elig, retry, zr, zr, offs, probe)
        for f in fields(PairGrant):
            np.testing.assert_array_equal(getattr(got, f.name), getattr(ref, f.name))

        # 2) Two distinct CausalMuCovariance instances whose snapshots share cb_version values.
        hist_a = CausalMuCovariance(1, 1, "cpu")
        hist_b = CausalMuCovariance(1, 1, "cpu")
        hist_a.observe(4, [0], [0], np.arange(8)[None], (1e4 * torch.eye(16)).expand(1, 2, 16, 16))
        snap_a = hist_a.snapshot(9)
        snap_b = hist_b.snapshot(9)
        snap_b.cb_version = snap_a.cb_version.copy()
        pred2 = MatchedPrediction(np.zeros(n_ue, dtype=int), (65,), "cpu", dmrs_symbols=2)
        pred2.publish(np.arange(n_ue), np.zeros(n_ue, dtype=int), h, beams, energy, snr, 4, covariance=snap_a)
        rx2 = SimpleNamespace(available=pred2.last_report >= 0, mu_prediction=pred2)
        sched2 = FDOCCScheduler(link, members)
        sched2.allocate(rx2, hist, elig, retry, zr, zr, offs, probe)
        pred2.publish([0], [0], h[:1], beams[:1], energy[:1], snr[:1], 9, covariance=snap_b)
        got2 = sched2.allocate(rx2, hist, elig, retry, zr, zr, offs, probe)
        ref2 = FDOCCScheduler(link, members).allocate(rx2, hist, elig, retry, zr, zr, offs, probe)
        for f in fields(PairGrant):
            np.testing.assert_array_equal(getattr(got2, f.name), getattr(ref2, f.name))

    def test_harq_spatial_retries_validate_rank_strictly(self):
        cfg = replace(NETWORK, num_rings=0, users_per_sector=2, num_prbs=1)
        for fd_occ in (False, True):
            for bad_rank in (None, 0, 5, -1, True, False, 1.5):
                with self.subTest(fd_occ=fd_occ, bad_rank=bad_rank):
                    mac = HarqManager(cfg, torch.zeros(cfg.num_users, dtype=torch.long))
                    mac.pending[0, 0] = PendingTB(0, 0, 1, 1, 3, 100, np.array([0]),
                                                  torch.zeros(1), .1, None, rank=bad_rank, dmrs_port_start=0)
                    with self.assertRaises(ValueError):
                        mac.plan(1, torch.ones(cfg.num_users, dtype=torch.bool),
                                 spatial_retries=True, fd_occ=fd_occ)
                    self.assertIsNone(mac._slot)

    def test_harq_finish_edge_cases_and_atomic_ftp3_confirm_rollback(self):
        from unittest.mock import Mock
        from sls.traffic import FTP3Traffic

        def mk_res(mcs, ack, tbs, tbler=None, cum=None):
            n = len(mcs)
            return SimpleNamespace(
                mcs=torch.tensor(mcs, dtype=torch.int32),
                ack=torch.tensor(ack, dtype=torch.int32),
                tbs_bits=tbs,
                tbler=torch.tensor(tbler if tbler is not None else [0.5] * n, dtype=torch.float32),
                cumulative_tbler=torch.tensor(cum if cum is not None else [0.5] * n, dtype=torch.float32),
            )

        cfg = replace(NETWORK, num_rings=0, users_per_sector=1, num_prbs=1,
                      harq_processes=2, harq_rtt_ul_slots=2, harq_max_attempts=3,
                      ftp_file_bytes=20, ftp_lambda_per_ue=1.0)
        active = torch.ones(3, dtype=torch.bool)
        alloc = torch.ones((3, 1), dtype=torch.bool)
        sinr = torch.ones((3, 1), dtype=torch.float32)

        # 1) Reject negative, float, and bool fresh.tbs_bits without mutating state.
        for bad_tbs in (
            torch.tensor([-10, 0, 0], dtype=torch.int64),
            torch.tensor([10.5, 0.0, 0.0], dtype=torch.float32),
            torch.tensor([True, False, False], dtype=torch.bool),
            [True, 0, 0],
            [1.5, 0, 0],
        ):
            with self.subTest(bad_tbs=bad_tbs):
                mac = HarqManager(cfg, torch.arange(3, dtype=torch.long))
                traffic = FTP3Traffic(cfg, seed=7)
                traffic._rng = Mock()
                traffic._rng.poisson.return_value = np.array([1, 0, 0])
                traffic.step_arrivals(0)
                mac.plan(0, active)
                with self.assertRaises(ValueError):
                    mac.finish(0, 1, alloc, sinr, mk_res([5, -1, -1], [1, -1, -1], bad_tbs), None, traffic)
                self.assertIsNone(mac._slot)
                self.assertEqual(mac.first_attempts, 0)
                self.assertEqual(len(traffic._in_flight), 0)
                self.assertEqual(traffic.report()["pending_bits"], traffic.report()["arrived_bits"])

        # 2) Reject empty allocation[ue] on fresh NACK without mutating HARQ or leaking traffic tokens.
        mac = HarqManager(cfg, torch.arange(3, dtype=torch.long))
        traffic = FTP3Traffic(cfg, seed=8)
        traffic._rng = Mock()
        traffic._rng.poisson.return_value = np.array([1, 1, 0])
        traffic.step_arrivals(0)
        mac.plan(0, active)
        empty_alloc = torch.zeros((3, 1), dtype=torch.bool)
        with self.assertRaises(ValueError):
            mac.finish(0, 1, empty_alloc, sinr,
                       mk_res([5, -1, -1], [0, -1, -1], torch.tensor([80, 0, 0], dtype=torch.int64)),
                       None, traffic)
        self.assertEqual(len(mac.pending), 0)
        self.assertEqual(len(traffic._in_flight), 0)

        # 3) Reject invalid slot_end <= arrival_slot on fresh ACK without leaking in-flight tokens.
        mac.plan(0, active)
        with self.assertRaises(ValueError):
            mac.finish(0, 0, alloc, sinr,
                       mk_res([5, -1, -1], [1, -1, -1], torch.tensor([80, 0, 0], dtype=torch.int64)),
                       None, traffic)
        self.assertEqual(mac.first_attempts, 0)
        self.assertEqual(len(traffic._in_flight), 0)
        self.assertEqual(traffic.report()["delivered_bits"], 0)
        self.assertEqual(traffic.report()["arrived_bits"], traffic.report()["pending_bits"])

        # 4) Fresh NACK succeeds cleanly, then verify:
        #    (a) scheduled_retries and _fresh_pid are cleared after normal finish,
        #    (b) mismatched retry_sinr shape is rejected up front without mutation,
        #    (c) invalid slot_end on retry ACK leaves pending TB and traffic._in_flight intact,
        #    (d) tb.attempts >= harq_max_attempts resolves instead of looping forever.
        mac.plan(0, active)
        mac.finish(0, 1, alloc, sinr,
                   mk_res([5, -1, -1], [0, -1, -1], torch.tensor([80, 0, 0], dtype=torch.int64)),
                   None, traffic)
        self.assertEqual(list(mac.scheduled_retries), [])
        self.assertEqual(mac._fresh_pid, {})
        self.assertIn((0, 0), mac.pending)
        self.assertEqual(len(traffic._in_flight), 1)

        # (b) Mismatched retry_sinr shape
        mac.plan(2, active)
        bad_sinr = torch.ones((3, 1, 2), dtype=torch.float32)
        with self.assertRaises(ValueError):
            mac.finish(2, 3, alloc, bad_sinr, None,
                       mk_res([5, -1, -1], [0, -1, -1], torch.tensor([80, 0, 0], dtype=torch.int64)),
                       traffic)
        self.assertEqual(mac.retransmission_attempts, 0)
        self.assertEqual(mac.pending[0, 0].attempts, 1)
        self.assertEqual(list(mac.scheduled_retries), [])

        # (c) Invalid slot_end <= arrival_slot on retry ACK preserves pending TB and _in_flight token.
        mac.plan(2, active)
        with self.assertRaises(ValueError):
            mac.finish(2, 0, alloc, sinr, None,
                       mk_res([5, -1, -1], [1, -1, -1], torch.tensor([80, 0, 0], dtype=torch.int64)),
                       traffic)
        self.assertIn((0, 0), mac.pending)
        self.assertEqual(mac.retransmission_attempts, 0)
        self.assertEqual(len(traffic._in_flight), 1)

        # (d) Attempts already >= harq_max_attempts resolves cleanly on NACK instead of looping forever.
        mac.pending[0, 0].attempts = cfg.harq_max_attempts
        mac.plan(2, active)
        mac.finish(2, 3, alloc, sinr, None,
                   mk_res([5, -1, -1], [0, -1, -1], torch.tensor([80, 0, 0], dtype=torch.int64)),
                   traffic)
        self.assertNotIn((0, 0), mac.pending)
        self.assertEqual(mac.exhausted_tbs, 1)
        self.assertEqual(list(mac.scheduled_retries), [])
        self.assertEqual(mac._fresh_pid, {})

        # 5) Custom traffic raising inside confirm() rolls back reserved fresh tokens cleanly.
        class FailingConfirmTraffic:
            def __init__(self):
                self.in_flight = []

            def reserve(self, ue, cap):
                tok = SimpleNamespace(ue=ue, bits=cap)
                self.in_flight.append(tok)
                return tok

            def confirm(self, tok, end_slot):
                raise RuntimeError("confirm boom")

            def release(self, tok):
                self.in_flight.remove(tok)

        mac2 = HarqManager(cfg, torch.arange(3, dtype=torch.long))
        custom = FailingConfirmTraffic()
        mac2.plan(0, active)
        with self.assertRaisesRegex(RuntimeError, "confirm boom"):
            mac2.finish(0, 1, alloc, sinr,
                        mk_res([5, 5, -1], [0, 1, -1], torch.tensor([80, 80, 0], dtype=torch.int64)),
                        None, custom)
        self.assertEqual(len(custom.in_flight), 0)
        self.assertEqual(len(mac2.pending), 0)
        self.assertEqual(mac2.first_attempts, 0)

    def test_extreme_olla_offsets_and_upfront_validation_in_fd_occ_scheduler(self):
        import warnings

        u = np.array([0])
        old = np.zeros((1, 2, 4))
        old[..., 0] = 1.0
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            saved0 = self.scheduler.nack_forecasts(u, old, np.array([0]), np.array([1]), np.array([28]), np.array([0.0]))
            self.assertIn(0, saved0)
            self.assertEqual(saved0[0].marginal_bler, 1.0)

            def zero_retry_forecast(users, ranks, bands):
                values = np.zeros((*users.shape, 2, 4), dtype=np.float32)
                values[..., 0] = np.where((ranks == 1) & (users != 0), 100.0, 0.0)[..., None]
                return values

            self.rx.mu_prediction.evaluate_groups = zero_retry_forecast
            self.retry[0, 0] = True
            self.rank[0] = 1
            self.ports[0] = 0
            tb = SimpleNamespace(mcs=28, scheduling_forecast=saved0[0])
            for ext in (4000.0, -4000.0):
                grant = self.scheduler.allocate(
                    self.rx, np.ones(4), np.ones(4, dtype=bool), self.retry,
                    self.rank, self.ports, np.full((4, 7), ext), np.zeros(4, dtype=bool),
                    scheduled_retries=[(0, tb)],
                )
                self.assertEqual(grant.bands[0], 0)
                self.assertEqual(grant.mcs[0], 28)

        # Even with zero ready/retry candidates (empty opt_bands), malformed offset_db or probe must raise ValueError.
        empty_rx = SimpleNamespace(available=np.zeros((4, 5), dtype=bool), mu_prediction=RankOneForecast())
        empty_retry = np.zeros((4, 5), dtype=bool)
        for bad_off in (
            np.full((4, 7), np.nan),
            np.full((4, 7), np.inf),
            np.zeros((4, 7), dtype=bool),
            np.zeros((4, 5)),
            np.zeros(3),
        ):
            with self.subTest(bad_off=bad_off), self.assertRaises(ValueError):
                self.scheduler.allocate(
                    empty_rx, np.ones(4), np.zeros(4, dtype=bool), empty_retry,
                    np.zeros(4, dtype=int), np.zeros(4, dtype=int), bad_off, None,
                )
        for bad_probe in (np.ones(4, dtype=int), np.zeros(3, dtype=bool), False):
            with self.subTest(bad_probe=bad_probe), self.assertRaises(ValueError):
                self.scheduler.allocate(
                    empty_rx, np.ones(4), np.zeros(4, dtype=bool), empty_retry,
                    np.zeros(4, dtype=int), np.zeros(4, dtype=int), np.zeros((4, 7)), bad_probe,
                )


if __name__ == "__main__":
    unittest.main()
