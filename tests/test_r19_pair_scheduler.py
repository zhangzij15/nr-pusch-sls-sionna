import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sls.r19_link import BandLink
from sls.r19_pair_scheduler import PairScheduler


class Forecast:
    def __init__(self, levels):
        self.levels = levels
        self.epoch = 0
        self.calls = 0

    def evaluate(self, users, partners, bands):
        self.calls += 1
        out = np.zeros((len(users), 4, 2, 2, 4), dtype=np.float32)
        for i, (u, v, b) in enumerate(zip(users, partners, bands)):
            modes = [(r, 0) for r in range(1, 5)] if v == -1 else [(1, 1), (1, 2), (2, 1), (2, 2)]
            for mode, ranks in enumerate(modes):
                for side, r in enumerate(ranks):
                    if r:
                        out[i, mode, side, :, :r] = self.levels(u, v, b, ranks, side)
        return out


class PairSchedulerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.link = BandLink()

    def scenario(self, levels, users=3, bands=1, members=None):
        if members is None:
            members = np.arange(users)[None, :]
        s = PairScheduler(self.link, members)
        available = np.zeros((users, len(self.link.widths)), dtype=bool)
        available[:, :bands] = True
        rx = SimpleNamespace(available=available, mu_prediction=Forecast(levels))
        args = [rx, np.ones(users), np.ones(users, dtype=bool), np.zeros_like(available),
                np.zeros(users, dtype=int), np.zeros(users, dtype=int), np.zeros(users),
                np.zeros(users, dtype=bool)]
        return s, args

    def test_rank_and_partner_are_one_decision(self):
        def levels(u, v, b, rank, side):
            if v < 0 and rank[0] == 1:
                return 5.
            return (12., 7.)[side] if (u, v, rank) == (0, 2, (2, 1)) else .001

        s, args = self.scenario(levels)
        g = s.allocate(*args)
        np.testing.assert_array_equal(g.bands, [0, -1, 0])
        np.testing.assert_array_equal(g.ranks, [2, 0, 1])
        np.testing.assert_array_equal(g.ports, [0, 0, 2])
        np.testing.assert_array_equal(g.pred[0, :, :2], [[12., 12.], [12., 12.]])
        np.testing.assert_array_equal(g.pred[2, :, 0], [7., 7.])
        np.testing.assert_array_equal(self.link.select(g.pred, g.bands, g.ranks, args[6]), g.mcs)
        self.assertTrue(g.admissible.all())

    def test_empty_sector_and_padding_do_not_create_ues_or_reservations(self):
        members = np.array([[0, -1, -1], [-1, -1, -1], [1, 2, 3]])
        s, args = self.scenario(lambda *args: 7., users=4, bands=2, members=members)
        args[3][3, 0] = True
        args[4][3] = 4
        g = s.allocate(*args)
        self.assertEqual(g.bands[0], 0)
        self.assertEqual(g.bands[3], 0)
        self.assertEqual(g.ranks[3], 4)
        selected = (g.bands >= 0) & np.isin(np.arange(4), [1, 2])
        self.assertTrue((g.bands[selected] == 1).all())

    def test_candidate_rank_and_pair_have_separate_olla_offsets(self):
        s, args = self.scenario(lambda *args: 3., users=2)
        s._refresh(args[0])
        offsets = np.zeros((2, 6))
        base = s._select(offsets, args[-1])[0]
        offsets[0, 3] = -20.
        after = s._select(offsets, args[-1])[0]
        changed = (s.owner == 0) & (s.context == 3)
        self.assertTrue((after[changed] < base[changed]).all())
        np.testing.assert_array_equal(base[~changed], after[~changed])

    def test_superior_rank_four_solo_beats_viable_pair(self):
        def levels(u, v, b, rank, side):
            return 28. if u == 1 and v == -1 and rank[0] == 4 else 1.

        s, args = self.scenario(levels)
        g = s.allocate(*args)
        np.testing.assert_array_equal(g.bands, [-1, 0, -1])
        self.assertEqual(g.ranks[1], 4)
        self.assertTrue(g.admissible.all())

    def test_retry_keeps_rank_port_band_and_mcs_with_fresh_peer(self):
        def levels(u, v, b, rank, side):
            if v < 0:
                return 15.
            return (8., 15.)[side] if (u, v, rank) == (0, 2, (1, 2)) else .001

        s, args = self.scenario(levels)
        args[3][2, 0] = True
        args[4][2] = 2
        for port in (0, 2):
            args[5][2] = port
            g = s.allocate(*args, scheduled_retries=[(2, SimpleNamespace(mcs=8))])
            np.testing.assert_array_equal(g.ranks, [1, 0, 2])
            np.testing.assert_array_equal(g.bands, [0, -1, 0])
            np.testing.assert_array_equal(g.ports, [2-port, 0, port])
            self.assertEqual(g.mcs[2], 8)
            np.testing.assert_array_equal(g.pred[2, :, :2], [[15., 15.], [15., 15.]])
            self.assertFalse(g.free[2] or g.admissible[2])

    def test_no_new_peer_for_wide_or_vulnerable_retry(self):
        def levels(u, v, b, rank, side):
            if v < 0:
                return 22.
            return .001 if side == 0 else 10.

        s, args = self.scenario(levels, users=2)
        args[3][0, 0] = True
        args[1][1] = 1e6
        for rank in (2, 3, 4):
            args[4][0] = rank
            g = s.allocate(*args, scheduled_retries=[(0, SimpleNamespace(mcs=19))])
            np.testing.assert_array_equal(g.bands, [0, -1])
            self.assertEqual(g.ranks[0], rank)
            self.assertEqual(g.free[1], rank == 2)
            np.testing.assert_array_equal(g.pred[0, :, :rank], np.full((2, rank), 22.))

    def test_reserved_retry_uses_conditional_chase_gain_in_partner_choice(self):
        # In the first case both candidates fail as stand-alone transmissions.
        # The solo grant can rescue the original TB after Chase combining.
        # In the second both combined grants work and the peer can be admitted.
        for solo_db, pair_db, expected_peer in [(18., 14., -1), (20., 18., 0)]:
            def levels(ue, partner, band, ranks, side):
                if partner < 0:
                    return 10**(solo_db/10.) if ue == 0 else .001
                if ranks == (1, 1):
                    return 10**((pair_db if side == 0 else -4.)/10.)
                return .001

            s, args = self.scenario(levels, users=2)
            u = np.array([0])
            old = np.zeros((1, 2, 4))
            old[..., 0] = 10**(1.5 if expected_peer == -1 else 1.7)
            saved = s.nack_forecasts(u, old, u, np.array([1]), np.array([28]), np.zeros(1))
            args[3][0, 0] = True
            args[4][0] = 1
            # No physical decoder SINR or true TBLER is exposed to PF.
            tb = SimpleNamespace(mcs=28, scheduling_forecast=saved[0])
            g = s.allocate(*args, scheduled_retries=[(0, tb)])
            np.testing.assert_array_equal(g.bands, [0, expected_peer])
            self.assertEqual(g.mcs[0], 28)

    def test_retry_combines_each_frequency_before_eesm_and_freezes_old_olla(self):
        s, args = self.scenario(lambda *unused: 1., users=1)
        u, ranks, mcs = np.array([0]), np.array([1]), np.array([28])
        old, new = np.zeros((2, 1, 2, 4))
        old[0, :, 0], new[0, :, 0] = [1., 75.], [75., 1.]
        saved = s.nack_forecasts(u, old, u, ranks, mcs, np.array([-3.]))
        args[3][0, 0], args[4][0] = True, 1
        s.allocate(*args, scheduled_retries=[(0, SimpleNamespace(mcs=28, scheduling_forecast=saved[0]))])
        later = s.nack_forecasts(u, new, u, ranks, mcs, np.zeros(1))[0]
        np.testing.assert_allclose(later.sinr, (old+new)[0])
        self.assertAlmostEqual(later.effective, 76., places=6)
        self.assertAlmostEqual(later.adjusted, 76. + saved[0].adjusted - saved[0].effective, places=6)
        self.assertLessEqual(later.marginal_bler, saved[0].marginal_bler)

    def test_ftp_tail_payload_changes_retry_partner_benefit_in_both_directions(self):
        def levels(ue, partner, band, ranks, side):
            if partner < 0:
                return 10**1.8 if ue == 0 else .001
            return 10**((14. if side == 0 else -4.)/10) if ranks == (1, 1) else .001

        s, args = self.scenario(levels, users=2)
        u = np.array([0])
        old = np.zeros((1, 2, 4))
        old[..., 0] = 10**1.5
        saved = s.nack_forecasts(u, old, u, np.array([1]), np.array([28]), np.zeros(1))[0]
        args[3][0, 0], args[4][0] = True, 1
        full_tb = int(s.link.tbs[0, 0, 28])
        # Same channel and physical TBS in both cases. The prior TB has
        # 64 useful bits in case one; the new UE has only 64 in case two.
        for prior_payload, new_payload, hist, expected in [(64, 4000, 1., 0), (full_tb, 64, 100., -1)]:
            tb = SimpleNamespace(mcs=28, scheduling_forecast=saved, token=SimpleNamespace(bits=prior_payload))
            args[1][0] = hist
            unbounded = s.allocate(*args, scheduled_retries=[(0, tb)])
            grant = s.allocate(*args, scheduled_retries=[(0, tb)], available_bits=np.array([0, new_payload]))
            self.assertNotEqual(unbounded.bands[1], expected)
            np.testing.assert_array_equal(grant.bands, [0, expected])

    def test_forecast_audit_starts_at_first_ul_with_unaligned_warmup(self):
        from dataclasses import replace
        from sls.engine import NETWORK, TrafficCase
        from tests.test_r19_cohort import Radio

        cfg = replace(NETWORK, num_rings=0, users_per_sector=1)
        state = TrafficCase("full_buffer", 42, np.arange(3), 7, 200, cfg,
                            pf_admission=True, mu_irc=True, matched_mu=True)
        radio = Radio()
        radio.pred = np.full((3, 5, 4, 2, 4), 20.)
        radio.mu_prediction = Forecast(lambda u, v, b, ranks, side: 20. if ranks == (2, 0) else .001)
        radio.physical = lambda *args, **kw: np.full((3, 2, 4), 1000.)
        for i, slot in enumerate(range(4, 200, 5)):
            state.transmit(slot, i, radio, self.link)
        # Measurements start at UL slot 9, then recur at 194. Each has
        # two frequencies and two layers for each of the three fresh TBs.
        self.assertEqual([entry[0] for entry in state.forecast_errors], [12, 12])

    def test_two_committed_retries_hold_both_port_groups(self):
        s, args = self.scenario(lambda *unused: 12.)
        args[3][[1, 2], 0] = True
        args[4][[1, 2]] = [2, 1]
        args[5][1] = 2
        g = s.allocate(*args, scheduled_retries=[(1, SimpleNamespace(mcs=17)), (2, SimpleNamespace(mcs=4))])
        np.testing.assert_array_equal(g.bands, [-1, 0, 0])
        np.testing.assert_array_equal(g.ports, [0, 2, 0])
        np.testing.assert_array_equal(g.mcs, [-1, 17, 4])
        self.assertFalse(g.free.any() or g.admissible.any())

    def test_probe_rank_one_and_no_recomputation_between_reports(self):
        s, args = self.scenario(lambda *unused: .8, users=1)
        args[6][:] = -20.
        g = s.allocate(*args)
        self.assertEqual(g.bands[0], -1)
        args[7][:] = True
        g = s.allocate(*args)
        self.assertEqual(g.bands[0], 0)
        self.assertEqual(g.ranks[0], 1)
        self.assertEqual(g.mcs[0], 0)
        self.assertTrue(g.floor[0] and g.rescue[0])
        self.assertEqual(args[0].mu_prediction.calls, 1)
        args[0].mu_prediction.levels = lambda *unused: .001
        args[0].mu_prediction.epoch += 1
        self.assertFalse(s.allocate(*args).admissible[0])
        self.assertEqual(args[0].mu_prediction.calls, 2)

    def test_mcs_thresholds_match_direct_link_for_all_conditional_ranks(self):
        rng = np.random.default_rng(107)
        def levels(u, v, b, ranks, side):
            return rng.lognormal(1., 1.3, size=(2, ranks[side]))
        s, args = self.scenario(levels, users=6, bands=5, members=np.array([[1, 3, 5], [0, 4, 2]]))
        s._refresh(args[0])
        c, b, g, mode, side = np.nonzero(s.row >= 0)
        x = s.grid[c, b, g, mode, side]
        for _ in range(10):
            offset = rng.uniform(-13, 13, 6)
            col, floor, _ = s._select(offset, args[7])
            reference = self.link.select(x, b, s.layers, offset[s.owner], floor_probe=args[7][s.owner])
            np.testing.assert_array_equal(np.where(col >= 0, col + self.link.min_mcs, -1), reference)
            self.assertFalse(floor.any())
        for _ in range(6):
            args[1] = rng.uniform(1., 300., 6)
            args[6] = rng.uniform(-6, 6, 6)
            g = s.allocate(*args)
            np.testing.assert_array_equal(g.mcs, self.link.select(
                g.pred, g.bands, g.ranks, args[6], floor_probe=args[7]))
            assigned = g.bands >= 0
            key = s.sector[assigned] * 5 + g.bands[assigned]
            self.assertTrue((np.bincount(key) <= 2).all())
            self.assertTrue((np.bincount(key, weights=g.ranks[assigned]) <= 4).all())

    def test_direct_frozen_covariance_without_cb_version_invalidates_stale_cache(self):
        from dataclasses import fields
        from sls.r19_causal_covariance import CausalMuCovariance, FrozenMuCovariance
        from sls.r19_mu_prediction import MatchedPrediction
        from sls.r19_mu_radio import sounding_beam_energy
        from sls.r19_pair_scheduler import PairGrant

        n_ue = 3
        link = BandLink((65,), min_mcs=0)
        members = np.arange(n_ue)[None, :]
        gen = torch.Generator().manual_seed(314)
        h = torch.randn((n_ue, 2, 256, 4), dtype=torch.complex64, generator=gen)
        beams = torch.linalg.qr(torch.randn((n_ue, 4, 4), dtype=torch.complex64, generator=gen))[0]
        energy = sounding_beam_energy(h).numpy()
        snr = np.full(n_ue, 10.0)

        for cold_start in ("snapshot", "direct"):
            with self.subTest(cold_start=cold_start):
                pred = MatchedPrediction(np.zeros(n_ue, dtype=int), (65,), "cpu")
                cov0 = (CausalMuCovariance(1, 1, "cpu").snapshot(4)
                        if cold_start == "snapshot"
                        else FrozenMuCovariance(1, 1, None, None, None, "cpu"))
                pred.publish(np.arange(n_ue), np.zeros(n_ue, dtype=int), h, beams, energy, snr, 4, covariance=cov0)
                rx = SimpleNamespace(available=pred.last_report >= 0, mu_prediction=pred)
                sched = PairScheduler(link, members)
                hist = np.ones(n_ue)
                elig = np.ones(n_ue, dtype=bool)
                retry = np.zeros((n_ue, 1), dtype=bool)
                zr = np.zeros(n_ue, dtype=int)
                offs = np.zeros((n_ue, 6))
                probe = np.zeros(n_ue, dtype=bool)
                warm = sched.allocate(rx, hist, elig, retry, zr, zr, offs, probe)
                self.assertTrue((warm.mcs >= 0).any())

                # Direct FrozenMuCovariance with cb_version=None and strong prior interference,
                # updating only UE 0 so UE 1/2 have unchanged user_epoch.
                excess = torch.zeros((256 * 256, 2), dtype=torch.complex64)
                exposure = torch.zeros(256 * 256, dtype=torch.float32)
                prior_power = torch.full((1, 2), 1e4, dtype=torch.float32)
                cov1 = FrozenMuCovariance(1, 1, excess, exposure, prior_power, "cpu")
                self.assertIsNone(cov1.cb_version)
                pred.publish([0], [0], h[:1], beams[:1], energy[:1], snr[:1], 9, covariance=cov1)

                got = sched.allocate(rx, hist, elig, retry, zr, zr, offs, probe)
                ref = PairScheduler(link, members).allocate(rx, hist, elig, retry, zr, zr, offs, probe)
                for f in fields(PairGrant):
                    np.testing.assert_array_equal(getattr(got, f.name), getattr(ref, f.name))
                cold_ref = PairScheduler(link, members)
                cold_ref._refresh(rx)
                np.testing.assert_array_equal(sched.grid, cold_ref.grid)

                # Direct covariance swap without bumping epoch must also invalidate.
                cov2 = FrozenMuCovariance(1, 1, excess, exposure, torch.full((1, 2), 10.0, dtype=torch.float32), "cpu")
                pred.covariance = cov2
                got2 = sched.allocate(rx, hist, elig, retry, zr, zr, offs, probe)
                ref2 = PairScheduler(link, members).allocate(rx, hist, elig, retry, zr, zr, offs, probe)
                for f in fields(PairGrant):
                    np.testing.assert_array_equal(getattr(got2, f.name), getattr(ref2, f.name))

    def test_reused_cb_version_across_distinct_covariance_objects_invalidates_cache(self):
        from dataclasses import fields
        from sls.r19_causal_covariance import CausalMuCovariance, FrozenMuCovariance
        from sls.r19_mu_prediction import MatchedPrediction
        from sls.r19_mu_radio import sounding_beam_energy
        from sls.r19_pair_scheduler import PairGrant

        n_ue = 3
        link = BandLink((65,), min_mcs=0)
        members = np.arange(n_ue)[None, :]
        gen = torch.Generator().manual_seed(515)
        h = torch.randn((n_ue, 2, 256, 4), dtype=torch.complex64, generator=gen)
        beams = torch.linalg.qr(torch.randn((n_ue, 4, 4), dtype=torch.complex64, generator=gen))[0]
        energy = sounding_beam_energy(h).numpy()
        snr = np.full(n_ue, 10.0)
        hist = np.ones(n_ue)
        elig = np.ones(n_ue, dtype=bool)
        retry = np.zeros((n_ue, 1), dtype=bool)
        zr = np.zeros(n_ue, dtype=int)
        offs = np.zeros((n_ue, 6))
        probe = np.zeros(n_ue, dtype=bool)
        excess = torch.zeros((256 * 256, 2), dtype=torch.complex64)
        exposure = torch.zeros(256 * 256, dtype=torch.float32)

        # 1) Directly constructed FrozenMuCovariance objects sharing identical cb_version values.
        pred = MatchedPrediction(np.zeros(n_ue, dtype=int), (65,), "cpu")
        reused_ver = np.array([[7]], dtype=np.int64)
        cov_clean = FrozenMuCovariance(1, 1, None, None, None, "cpu", cb_version=reused_ver)
        cov_noisy = FrozenMuCovariance(1, 1, excess, exposure, torch.full((1, 2), 1e4, dtype=torch.float32),
                                       "cpu", cb_version=reused_ver)
        pred.publish(np.arange(n_ue), np.zeros(n_ue, dtype=int), h, beams, energy, snr, 4, covariance=cov_clean)
        rx = SimpleNamespace(available=pred.last_report >= 0, mu_prediction=pred)
        sched = PairScheduler(link, members)
        warm = sched.allocate(rx, hist, elig, retry, zr, zr, offs, probe)
        self.assertTrue((warm.mcs >= 0).any())

        # Publish only UE 0 with a distinct FrozenMuCovariance having the exact same cb_version=[[7]].
        pred.publish([0], [0], h[:1], beams[:1], energy[:1], snr[:1], 9, covariance=cov_noisy)
        got = sched.allocate(rx, hist, elig, retry, zr, zr, offs, probe)
        ref = PairScheduler(link, members).allocate(rx, hist, elig, retry, zr, zr, offs, probe)
        for f in fields(PairGrant):
            np.testing.assert_array_equal(getattr(got, f.name), getattr(ref, f.name))

        # 2) Two distinct CausalMuCovariance instances whose snapshots share cb_version values.
        hist_a = CausalMuCovariance(1, 1, "cpu")
        hist_b = CausalMuCovariance(1, 1, "cpu")
        hist_a.observe(4, [0], [0], np.arange(8)[None], (1e4 * torch.eye(16)).expand(1, 2, 16, 16))
        snap_a = hist_a.snapshot(9)
        snap_b = hist_b.snapshot(9)
        # Force matching cb_version numbers across two distinct source instances to test source_id guarding.
        snap_b.cb_version = snap_a.cb_version.copy()
        pred2 = MatchedPrediction(np.zeros(n_ue, dtype=int), (65,), "cpu")
        pred2.publish(np.arange(n_ue), np.zeros(n_ue, dtype=int), h, beams, energy, snr, 4, covariance=snap_a)
        rx2 = SimpleNamespace(available=pred2.last_report >= 0, mu_prediction=pred2)
        sched2 = PairScheduler(link, members)
        sched2.allocate(rx2, hist, elig, retry, zr, zr, offs, probe)
        pred2.publish([0], [0], h[:1], beams[:1], energy[:1], snr[:1], 9, covariance=snap_b)
        got2 = sched2.allocate(rx2, hist, elig, retry, zr, zr, offs, probe)
        ref2 = PairScheduler(link, members).allocate(rx2, hist, elig, retry, zr, zr, offs, probe)
        for f in fields(PairGrant):
            np.testing.assert_array_equal(getattr(got2, f.name), getattr(ref2, f.name))

    def test_extreme_olla_offsets_and_strict_offset_probe_validation(self):
        import warnings

        s, args = self.scenario(lambda *unused: 5.0, users=2)
        u = np.array([0])
        old = np.zeros((1, 2, 4))
        old[..., 0] = 10.0

        # Round-1 and zero-increment round-2 with extreme +4000/-4000 dB must never overflow or produce NaN -> BLER=0.
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            saved0 = s.nack_forecasts(u, old, np.array([0]), np.array([1]), np.array([28]), np.array([0.0]))
            self.assertIn(0, saved0)
            self.assertEqual(saved0[0].marginal_bler, 1.0)
            s.past_grid[0] = saved0[0].sinr
            s.past_effective[0] = saved0[0].effective
            s.past_adjusted[0] = saved0[0].adjusted
            s.past_bler[0] = saved0[0].marginal_bler
            zero_new = np.zeros((1, 2, 4))
            saved_hi = s.nack_forecasts(u, zero_new, np.array([0]), np.array([1]), np.array([28]), np.array([4000.0]))
            self.assertIn(0, saved_hi)
            self.assertEqual(saved_hi[0].marginal_bler, 1.0)

            # HARQ retry + fresh candidate MU scoring at +4000 / -4000 dB stays finite and warning-free.
            args_retry = list(args)
            args_retry[3] = args[3].copy()
            args_retry[3][0, 0] = True
            args_retry[4] = np.array([1, 0])
            for ext_off in (np.full((2, 6), 4000.0), np.full((2, 6), -4000.0)):
                args_retry[6] = ext_off
                tb = SimpleNamespace(mcs=28, scheduling_forecast=saved0[0])
                grant = s.allocate(*args_retry, scheduled_retries=[(0, tb)])
                self.assertEqual(grant.bands[0], 0)
                self.assertEqual(grant.mcs[0], 28)

        # Reject NaN/Inf/bool/wrong-shape offset_db and non-bool probe even when no SRS reports are available.
        s_cold, cold_args = self.scenario(lambda *unused: 5.0, users=2, bands=0)
        for bad_off in (
            np.array([np.nan, 0.0]),
            np.array([np.inf, 0.0]),
            np.array([True, False]),
            [True, 0.0],
            np.zeros(3),
            np.zeros((2, 5)),
        ):
            with self.subTest(bad_off=bad_off):
                bad_args = list(cold_args)
                bad_args[6] = bad_off
                with self.assertRaises(ValueError):
                    s_cold.allocate(*bad_args)
        for bad_probe in (np.array([1, 0]), np.zeros(3, dtype=bool), True):
            with self.subTest(bad_probe=bad_probe):
                bad_args = list(cold_args)
                bad_args[7] = bad_probe
                with self.assertRaises(ValueError):
                    s_cold.allocate(*bad_args)
        for bad_nack_off in (np.array([np.nan]), np.array([True]), [False], np.zeros((1, 6)), np.zeros(2)):
            with self.subTest(bad_nack_off=bad_nack_off), self.assertRaises(ValueError):
                s.nack_forecasts(u, old, np.array([0]), np.array([1]), np.array([10]), bad_nack_off)

        # Torch tensor offset_db and floor_probe (CPU & CUDA) work cleanly while rejecting torch.bool offsets.
        t_args = list(args)
        t_args[6] = torch.zeros((2, 6), dtype=torch.float32)
        t_args[7] = torch.zeros(2, dtype=torch.bool)
        g_cpu = s.allocate(*t_args)
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            t_args_gpu = list(args)
            t_args_gpu[6] = torch.zeros((2, 6), dtype=torch.float32, device="cuda:0")
            t_args_gpu[7] = torch.zeros(2, dtype=torch.bool, device="cuda:0")
            g_gpu = s.allocate(*t_args_gpu)
            np.testing.assert_array_equal(g_cpu.mcs, g_gpu.mcs)
        bad_t_off = list(cold_args)
        bad_t_off[6] = torch.tensor([True, False])
        with self.assertRaises(ValueError):
            s_cold.allocate(*bad_t_off)
        bad_t_probe = list(cold_args)
        bad_t_probe[7] = torch.tensor([1, 0])
        with self.assertRaises(ValueError):
            s_cold.allocate(*bad_t_probe)
