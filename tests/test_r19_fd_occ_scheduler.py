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
                                       self.rank, self.ports, np.zeros((4, 6)), None,
                                       scheduled_retries=scheduled)

    def test_four_rank_one_ues_can_share_one_band(self):
        grant = self.allocate()
        np.testing.assert_array_equal(grant.bands, [0, 0, 0, 0])
        np.testing.assert_array_equal(grant.ranks, [1, 1, 1, 1])
        np.testing.assert_array_equal(grant.ports, [0, 1, 2, 3])
        self.assertTrue((grant.mcs >= 0).all())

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
            self.rank, self.ports, np.zeros((4, 6)), None)
        np.testing.assert_array_equal(three_ue.ranks[:3], [2, 1, 1])
        np.testing.assert_array_equal(three_ue.mcs[:3], [28, 28, 28])
        self.assertFalse(three_ue.rescue.any())

        self.retry[[0, 1], 0] = True
        self.rank[[0, 1]] = 1
        self.ports[[0, 1]] = [0, 2]
        fragmented = self.allocate([(0, SimpleNamespace(mcs=10)), (1, SimpleNamespace(mcs=10))])
        np.testing.assert_array_equal(fragmented.ranks[:3], [1, 1, 1])
        np.testing.assert_array_equal(fragmented.ports[:3], [0, 2, 1])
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
            np.zeros((4, 6)), None, scheduled_retries=scheduled)
        np.testing.assert_array_equal(fallback_only.bands, [0, -1, 0, -1])
        np.testing.assert_array_equal(fallback_only.ports[[0, 2]], [0, 1])
        np.testing.assert_array_equal(fallback_only.mcs[[0, 2]], [5, 6])
        with_fresh = scheduler.allocate(
            rx, np.ones(4), np.ones(4, dtype=bool), self.retry, self.rank, self.ports,
            np.zeros((4, 6)), None, scheduled_retries=scheduled)
        np.testing.assert_array_equal(with_fresh.bands, [0, 0, 0, 0])
        np.testing.assert_array_equal(with_fresh.ports[[0, 2]], [0, 1])
        self.assertEqual(set(with_fresh.ports.tolist()), {0, 1, 2, 3})

    def test_retry_locked_band_free_and_admissible_match_shortlist(self):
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
            np.zeros((10, 6)), None, scheduled_retries=[(0, SimpleNamespace(mcs=10))])
        fresh_scheduled = (locked.bands >= 0) & ~retry.any(1)
        self.assertEqual(int(locked.free.sum()), 4)
        self.assertEqual(int(locked.admissible.sum()), 4)
        self.assertFalse((locked.free & ~locked.admissible).any())
        self.assertTrue((fresh_scheduled <= locked.admissible).all())
        self.assertTrue((locked.admissible <= locked.free).all())

        unlocked = scheduler.allocate(
            rx, np.linspace(1., 2., 10), np.ones(10, dtype=bool), np.zeros_like(available),
            np.zeros(10, dtype=int), np.zeros(10, dtype=int), np.zeros((10, 6)), None)
        fresh_unlocked = unlocked.bands >= 0
        self.assertEqual(int(unlocked.free.sum()), 10)
        self.assertEqual(int(unlocked.admissible.sum()), 10)
        self.assertTrue((fresh_unlocked <= unlocked.admissible).all())
        self.assertTrue((unlocked.admissible <= unlocked.free).all())

    def test_omitting_scheduled_retries_preserves_retry_lock_and_co_schedules_fresh_ues(self):
        self.retry[0, 0] = True
        self.rank[0] = 1
        self.ports[0] = 1
        for retry_sinr, offsets in ((1e-6, np.zeros((4, 6))), (100., np.full((4, 6), -30.))):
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


if __name__ == "__main__":
    unittest.main()
