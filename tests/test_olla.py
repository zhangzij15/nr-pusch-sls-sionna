from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from sls.link_adapt import LinkAdapter, OuterLoop


class OuterLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = LinkAdapter(SimpleNamespace(num_prbs=10, re_per_prb=156, bler_target=0.1))

    def test_first_feedback_is_per_ue_and_missing_feedback_keeps_offset(self):
        loop = OuterLoop(SimpleNamespace(num_users=3, bler_target=0.1, olla_step_db=0.9))
        loop.update(torch.tensor([-1, 0, 1]))
        torch.testing.assert_close(loop.offset_db, torch.tensor([0., -0.9, 0.1]))
        loop.update(torch.tensor([1, -1, 0]))
        torch.testing.assert_close(loop.offset_db, torch.tensor([0.1, -0.9, -0.8]))
        for _ in range(300):
            loop.update(torch.tensor([0, -1, 1]))
        torch.testing.assert_close(loop.offset_db, torch.tensor([-20., -0.9, 20.]))

    def test_optimistic_estimate_changes_mcs_but_true_sinr_controls_errors(self):
        sinr = torch.full((1, 10), 10**0.5)  # 5 dB
        mask = torch.ones_like(sinr, dtype=torch.bool)
        biased = self.adapter.first_transmission(sinr, mask, torch.tensor([1.0]))
        unshifted = self.adapter(sinr, mask)
        apparent = self.adapter(sinr * 10**0.1, mask)
        true_link = self.adapter.retransmission(sinr, mask, biased.mcs)
        self.assertEqual(biased.mcs.item(), apparent.mcs.item())
        self.assertGreater(biased.mcs.item(), unshifted.mcs.item())
        self.assertGreater(biased.tbler.item(), 0.1)
        torch.testing.assert_close(biased.tbler, true_link.tbler)
        torch.testing.assert_close(biased.cumulative_tbler, true_link.cumulative_tbler)

    def test_robust_mcs_can_restore_feedback_without_fabricating_deep_coverage(self):
        sinr = torch.tensor([[1.0], [0.01], [1.0]]).expand(-1, 10)
        mask = torch.ones_like(sinr, dtype=torch.bool)
        mask[2] = False
        result = self.adapter.first_transmission(sinr, mask, torch.full((3,), -15.0))
        self.assertEqual(result.mcs.tolist(), [3, -1, -1])
        self.assertEqual(result.outage.tolist(), [False, True, False])
        self.assertEqual(result.ack[1:].tolist(), [-1, -1])

    def test_retry_keeps_original_tbs_and_uses_conditional_error_probability(self):
        sinr = torch.full((2, 10), 10**0.5)
        mask = torch.arange(2)[:, None].expand_as(sinr) == 0
        first = self.adapter.first_transmission(sinr, mask, torch.tensor([1., 1.]))
        # Reusing the previous observation adds no information after a NACK.
        unchanged = self.adapter.retransmission(sinr, mask, first.mcs, first.cumulative_tbler)
        self.assertEqual(unchanged.tbler.tolist(), [1.0, -1.0])
        self.assertEqual(unchanged.ack.tolist(), [0, -1])
        combined = sinr + 0.1 * sinr
        retry = self.adapter.retransmission(combined, mask, first.mcs, first.cumulative_tbler)
        torch.testing.assert_close(retry.tbs_bits, first.tbs_bits)
        torch.testing.assert_close(retry.mcs, first.mcs)
        self.assertGreater(retry.cumulative_tbler[0].item(), 0)
        self.assertLess(retry.cumulative_tbler[0].item(), first.tbler[0].item())
        self.assertAlmostEqual((first.tbler[0] * retry.tbler[0]).item(), retry.cumulative_tbler[0].item())
        with self.assertRaises(ValueError):
            self.adapter.retransmission(combined, mask, first.mcs, torch.tensor([0.0, -1.0]))

    def test_saturated_first_attempt_bler_tracks_target_after_warmup(self):
        users = 32
        cfg = SimpleNamespace(num_users=users, bler_target=0.1, olla_step_db=0.9)
        loop = OuterLoop(cfg)
        sinr = torch.full((users, 5), 10**0.6)
        mask = torch.ones_like(sinr, dtype=torch.bool)
        nacks = 0
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            for slot in range(300):
                result = self.adapter.first_transmission(sinr, mask, loop.offset_db)
                self.assertTrue((result.mcs >= 0).all())
                loop.update(result.ack)
                if slot >= 50:
                    nacks += (result.ack == 0).sum().item()
        self.assertAlmostEqual(nacks / (250 * users), cfg.bler_target, delta=0.01)

    def test_dedicated_ack_generator_is_independent_of_other_simulations(self):
        cfg = SimpleNamespace(num_prbs=5, re_per_prb=156, bler_target=0.1)
        left = LinkAdapter(cfg, rng=torch.Generator().manual_seed(17))
        right = LinkAdapter(cfg, rng=torch.Generator().manual_seed(17))
        sinr = torch.ones((40, 5))
        mask = torch.ones_like(sinr, dtype=torch.bool)
        with torch.random.fork_rng(devices=[]):
            for _ in range(3):
                a = left(sinr, mask)
                torch.rand(113)
                b = right(sinr, mask)
                torch.testing.assert_close(a.ack, b.ack)

    def test_minimum_sinr_for_each_width_matches_physical_bler_grid_edge(self):
        a = self.adapter
        threshold = a.min_mcs_sinr_by_prbs
        self.assertIs(threshold, a.min_mcs_sinr_by_prbs)
        self.assertTrue(torch.isposinf(threshold[0]))
        self.assertTrue((threshold[1:] > 0).all())
        widths = torch.arange(1, 11)
        columns = torch.zeros_like(widths)
        for levels, should_pass in [(threshold[1:], True),
                                    (torch.nextafter(threshold[1:], torch.zeros(10)), False)]:
            cbler = a.phy.get_bler(3, 1, 1, a.cb_size[widths, columns], levels)
            tbler = 1 - (1 - cbler)**a.num_cb[widths, columns]
            self.assertTrue(((tbler <= a.bler_target) == should_pass).all())

    def test_threshold_clamped_at_low_edge_and_missing_coverage(self):
        a = LinkAdapter(SimpleNamespace(num_prbs=2, re_per_prb=156, bler_target=0.1))
        def synthetic_curve(mcs, mcs_table_index, mcs_category, cb_size, snr_eff):
            return (cb_size == a.cb_size[2, 0]).float()
        with patch.object(a.phy, "get_bler", side_effect=synthetic_curve):
            self.assertEqual(a.min_mcs_sinr_by_prbs.tolist(), [float("inf"), 0., float("inf")])
