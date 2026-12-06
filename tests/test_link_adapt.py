import math
import unittest
from types import SimpleNamespace

import torch

from sls.link_adapt import LinkAdapter


class LinkAdaptationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = LinkAdapter(SimpleNamespace(num_prbs=51, re_per_prb=156, bler_target=0.1))

    def test_masked_eesm_uses_mcs_specific_beta_and_preserves_deep_nulls(self):
        sinr = torch.tensor([[0.0, 20.0, 500.0], [4.0, 4.0, 500.0]])
        grant = torch.tensor([[True, True, False], [True, True, False]])
        effective = self.adapter.effective_sinr(sinr, grant)
        for idx, beta in [(0, 1.65), (25, 34.28)]:
            reference = -beta * math.log((1 + math.exp(-20 / beta)) / 2)
            self.assertAlmostEqual(effective[0, idx].item(), reference, places=5)
            self.assertLess(effective[0, idx].item(), 10.0)
            self.assertAlmostEqual(effective[1, idx].item(), 4.0, places=6)

    def test_highest_admissible_mcs_matches_sionna_full_tb_abstraction(self):
        levels_db = torch.tensor([-8.0, 0.0, 5.0, 12.0, 23.0])
        levels = 10 ** (levels_db * 0.1)
        counts = torch.tensor([4, 10, 51, 17, 5])
        sinr = levels[:, None].expand(-1, 51)
        grant = torch.arange(51)[None, :] < counts[:, None]
        selected = self.adapter(sinr, grant)
        mcs_grid = torch.arange(3, 29).expand(len(counts), -1)
        # Flat channel: its EESM equals the specified linear SINR for every MCS.
        _, _, _, tbler, _ = self.adapter.phy(
            mcs_grid, sinr_eff=levels[:, None].expand_as(mcs_grid),
            num_allocated_re=(counts[:, None] * 156).expand_as(mcs_grid),
            mcs_table_index=1, mcs_category=1,
        )
        admissible = (tbler >= 0) & (tbler <= 0.1)
        expected = torch.where(admissible, mcs_grid, -1).amax(dim=1)
        torch.testing.assert_close(selected.mcs.long(), expected)
        valid = expected >= 3
        torch.testing.assert_close(selected.tbler[valid], tbler[valid, expected[valid] - 3])

    def test_outage_and_idle_have_no_tb_or_ack(self):
        sinr = torch.tensor([[100.0], [0.0], [100.0]])
        result = self.adapter(sinr, torch.tensor([[False], [True], [True]]))
        self.assertEqual(result.outage.tolist(), [False, True, False])
        self.assertEqual(result.mcs.tolist(), [-1, -1, 27])
        self.assertEqual(result.tbs_bits.tolist(), [0, 0, 848])
        self.assertEqual(result.tbler[:2].tolist(), [-1.0, -1.0])
        self.assertEqual(result.ack[:2].tolist(), [-1, -1])
        self.assertEqual(result.delivered_bits[:2].tolist(), [0, 0])

    def test_retransmission_refuses_an_unencodable_one_prb_mcs(self):
        sinr = torch.full((1, 1), 100.)
        with self.assertRaisesRegex(ValueError, "No calibrated curve"):
            self.adapter.retransmission(sinr, torch.ones_like(sinr, dtype=torch.bool), torch.tensor([28]))

    def test_payload_for_segmented_transport_block(self):
        sinr = torch.full((1, 51), 100.0)
        result = self.adapter(sinr, torch.ones_like(sinr, dtype=torch.bool))
        # MCS 28, 51 * 156 RE: TS 38.214 gives six code blocks and 44,040
        # payload bits. TB/CB parity bits must not count toward throughput.
        self.assertEqual(result.tbs_bits.item(), 44040)

    def test_large_tbs_quantization_rounds_exact_half_up(self):
        adapter = LinkAdapter(SimpleNamespace(num_prbs=24, re_per_prb=128, bler_target=0.1))
        # MCS 12, Ninfo = 5208. (Ninfo - 24)/128 = 40.5 -> 41.
        self.assertEqual(adapter.tbs[24, 12 - 3].item(), 5248)

    def test_ack_draw_only_for_admitted_blocks_and_nack_delivers_zero(self):
        sinr = torch.ones((96, 1))
        sinr[::3] = 0
        grant = torch.ones_like(sinr, dtype=torch.bool)
        grant[1::3] = False
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(14)
            result = self.adapter(sinr, grant)
            valid = result.mcs >= 0
            torch.manual_seed(14)
            expected_ack = torch.rand(valid.sum().item()) >= result.tbler[valid]
        self.assertTrue(torch.any(~expected_ack))
        self.assertTrue(torch.any(expected_ack))
        torch.testing.assert_close(result.ack[valid], expected_ack.int())
        torch.testing.assert_close(result.delivered_bits, result.tbs_bits * (result.ack == 1))
