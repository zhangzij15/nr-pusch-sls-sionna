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

    def test_144_re_per_prb_uses_calibrated_grant_and_low_mcs_tables(self):
        from sls.config import SimConfig
        from sls.pusch_low_lookup import LowMCSLookup, MeasuredGrantLookup
        from sls.r19_link import BandLink

        adapter144 = LinkAdapter(SimConfig(num_prbs=13, re_per_prb=144, min_mcs=0))
        self.assertEqual(int((adapter144.measured_grants.fit_ids != 0).sum()), 26)
        band2 = BandLink((13,), min_mcs=0, dmrs_symbols=2)
        alloc = torch.ones((1, 13), dtype=torch.bool)
        for mcs, snr_db in ((0, -6.5), (1, -5.0), (2, -4.0), (4, -2.0), (14, 6.8), (19, 10.5)):
            lin = 10.0 ** (snr_db / 10.0)
            got = adapter144.retransmission(torch.full((1, 13), lin), alloc, torch.tensor([mcs]))
            expected, bits = band2.probability(torch.full((1, 2, 4), lin).numpy(), [0], [1], [mcs])
            self.assertAlmostEqual(got.tbler.item(), float(expected[0]), places=5)
            self.assertEqual(got.tbs_bits.item(), int(bits[0]))
        # Non-156/144 re_per_prb with min_mcs=0 stays supported without false exact-grant overrides.
        adapter128 = LinkAdapter(SimConfig(num_prbs=13, re_per_prb=128, min_mcs=0))
        self.assertEqual(int((adapter128.measured_grants.fit_ids != 0).sum()), 0)
        for bad in (True, 0, -12, 144.0):
            with self.assertRaises(ValueError):
                MeasuredGrantLookup(0, adapter144.mcs, adapter144.cb_size, adapter144.num_cb,
                                    adapter144.tbs, adapter144.cb_size, re_per_prb=bad)
            with self.assertRaises(ValueError):
                LowMCSLookup(adapter144.cb_size, adapter144.num_cb, 288, re_per_prb=bad)

    def test_min_mcs_1_and_2_use_low_mcs_curves_and_validate_bounds(self):
        from sls.link_adapt import OuterLoop

        la0 = LinkAdapter(SimpleNamespace(num_users=1, num_prbs=13, re_per_prb=156, bler_target=0.1,
                                          olla_step_db=0.5, min_mcs=0))
        la1 = LinkAdapter(SimpleNamespace(num_users=1, num_prbs=13, re_per_prb=156, bler_target=0.1,
                                          olla_step_db=0.5, min_mcs=1))
        la2 = LinkAdapter(SimpleNamespace(num_users=1, num_prbs=13, re_per_prb=156, bler_target=0.1,
                                          olla_step_db=0.5, min_mcs=2))
        la28 = LinkAdapter(SimpleNamespace(num_users=1, num_prbs=13, re_per_prb=156, bler_target=0.1,
                                           olla_step_db=0.5, min_mcs=28))
        self.assertIsNotNone(la1.low)
        self.assertIsNotNone(la2.low)
        self.assertIsNone(la28.low)

        sinr = torch.full((1, 13), 10.0 ** (-4.0 / 10.0))
        alloc = torch.ones((1, 13), dtype=torch.bool)
        # True MCS 1 TBLER at -4 dB (13 PRB) is ~0.0048 (< 0.1), so select_first picks MCS 1.
        self.assertEqual(la1.select_first(sinr, alloc).tolist(), [1])
        res0_m1 = la0.retransmission(sinr, alloc, torch.tensor([1]))
        res1_m1 = la1.retransmission(sinr, alloc, torch.tensor([1]))
        self.assertEqual(res1_m1.tbler.item(), res0_m1.tbler.item())
        self.assertLess(res1_m1.tbler.item(), 0.05)

        res0_m2 = la0.retransmission(sinr, alloc, torch.tensor([2]))
        res1_m2 = la1.retransmission(sinr, alloc, torch.tensor([2]))
        res2_m2 = la2.retransmission(sinr, alloc, torch.tensor([2]))
        self.assertEqual(res1_m2.tbler.item(), res0_m2.tbler.item())
        self.assertEqual(res2_m2.tbler.item(), res0_m2.tbler.item())
        self.assertLess(res2_m2.tbler.item(), 0.4)

        for bad_mcs in (-1, 29, True, False, 1.5, "1"):
            with self.subTest(bad_mcs=bad_mcs), self.assertRaises(ValueError):
                LinkAdapter(SimpleNamespace(num_prbs=13, re_per_prb=156, bler_target=0.1, min_mcs=bad_mcs))
        for bad_target in (float("nan"), float("inf"), float("-inf"), 0.0, 1.0, True):
            with self.subTest(bad_target=bad_target), self.assertRaises(ValueError):
                LinkAdapter(SimpleNamespace(num_prbs=13, re_per_prb=156, bler_target=bad_target, min_mcs=0))
            with self.subTest(olla_target=bad_target), self.assertRaises(ValueError):
                OuterLoop(SimpleNamespace(num_users=2, bler_target=bad_target, olla_step_db=0.5))
        for bad_step in (float("nan"), float("inf"), float("-inf"), 0.0, -0.5, True):
            with self.subTest(bad_step=bad_step), self.assertRaises(ValueError):
                OuterLoop(SimpleNamespace(num_users=2, bler_target=0.1, olla_step_db=bad_step))

    def test_measured_grant_lookup_guards_out_of_range_indices(self):
        la0 = LinkAdapter(SimpleNamespace(num_prbs=13, re_per_prb=156, bler_target=0.1, min_mcs=0))
        la3 = LinkAdapter(SimpleNamespace(num_prbs=13, re_per_prb=156, bler_target=0.1, min_mcs=3))
        base = torch.tensor([0.5])
        eff = torch.tensor([10.0])
        for lookup, mcs, units, layers in (
            (la0.measured_grants, -1, 13, 1),
            (la0.measured_grants, 29, 13, 1),
            (la3.measured_grants, 2, 13, 1),
            (la3.measured_grants, -1, 13, 1),
            (la0.measured_grants, 10, 0, 1),
            (la0.measured_grants, 10, -1, 1),
            (la0.measured_grants, 10, 99, 1),
            (la0.measured_grants, 10, 13, 0),
            (la0.measured_grants, 10, 13, 5),
        ):
            got = lookup.apply(base, torch.tensor([mcs]), torch.tensor([units]), eff, torch.tensor([layers]))
            self.assertEqual(got.item(), 0.5)

    def test_extreme_sinr_and_olla_offset_never_invert_mcs_via_float32_overflow(self):
        from sionna.sys import EESM
        from sls.pusch_bler_table import PuschTable1, center_grant_sinr

        la = LinkAdapter(SimpleNamespace(num_prbs=13, re_per_prb=156, bler_target=0.1, min_mcs=0))
        alloc = torch.ones((1, 13), dtype=torch.bool)
        for sinr_val, offset_val, dt in (
            (1e10, 290.0, torch.float32),
            (1e38, 10.0, torch.float32),
            (1e38, 0.0, torch.float32),
            (1e300, 300.0, torch.float64),
        ):
            with self.subTest(sinr=sinr_val, offset=offset_val, dtype=dt):
                sinr = torch.full((1, 13), sinr_val, dtype=dt)
                selected = la.select_first(sinr, alloc, torch.tensor([offset_val], dtype=torch.float32))
                self.assertEqual(selected.item(), 28)

        # Direct PuschTable1.get_bler clamping prevents float32 +inf -> BLER=1.0 inversion.
        for huge in (1e40, torch.tensor([1e38], dtype=torch.float32),
                     torch.tensor([1e40], dtype=torch.float64), torch.tensor([1e300], dtype=torch.float64)):
            bler = la.phy.get_bler(28, 1, 1, 8448, huge)
            self.assertTrue(torch.isfinite(bler).all())
            self.assertLess(bler.max().item(), 1e-3)

        # PuschTable1 validates strict positive non-bool integer re_per_prb.
        eesm = EESM(sinr_eff_max_db=60., precision="double", device="cpu")
        for bad_re in (True, False, 0, -12, 156.0, "156"):
            with self.subTest(bad_re=bad_re), self.assertRaises(ValueError):
                PuschTable1(eesm, "cpu", bad_re)

        # center_grant_sinr cleanly rejects 0-PRB and 1-D tensors with ValueError.
        for bad_sinr in (torch.empty((2, 0)), torch.empty((0, 0)), torch.ones((4,))):
            with self.subTest(shape=tuple(bad_sinr.shape)), self.assertRaises(ValueError):
                center_grant_sinr(bad_sinr)

    def test_low_mcs_lookup_negative_and_nan_sinr_and_init_validation(self):
        from sls.pusch_low_lookup import LowMCSLookup

        la = LinkAdapter(SimpleNamespace(num_prbs=13, re_per_prb=156, bler_target=0.1, min_mcs=0))
        mcs = torch.zeros(5, dtype=torch.long)
        units = torch.full((5,), 13, dtype=torch.long)
        layers = torch.ones(5, dtype=torch.long)
        levels = torch.tensor([-10.0, float("-inf"), 0.0, float("nan"), 100.0], dtype=torch.float32)
        got = la.low.tbler(mcs, units, levels, layers)
        self.assertEqual(got[0].item(), 1.0)
        self.assertEqual(got[1].item(), 1.0)
        self.assertEqual(got[2].item(), 1.0)
        self.assertTrue(math.isnan(got[3].item()))
        self.assertEqual(got[4].item(), 0.0)

        for bad_layers in (0, -1, True, False, 1.0, "1"):
            with self.subTest(bad_layers=bad_layers), self.assertRaises(ValueError):
                LowMCSLookup(la.cb_size, la.num_cb, 312, max_layers=bad_layers)
        for bad_cb, bad_n in (
            (torch.empty((0, 3), dtype=torch.int32), torch.empty((0, 3), dtype=torch.int32)),
            (torch.zeros((1, 3), dtype=torch.int32), torch.zeros((1, 3), dtype=torch.int32)),
            (la.cb_size[:, :2], la.num_cb[:, :2]),
            (la.cb_size, la.num_cb[:2]),
        ):
            with self.subTest(cb_shape=tuple(bad_cb.shape)), self.assertRaises(ValueError):
                LowMCSLookup(bad_cb, bad_n, 312)

        sinr = torch.full((2, 13), 5.0)
        alloc = torch.ones((2, 13), dtype=torch.bool)
        with self.assertRaises(ValueError):
            la.select_first(sinr, alloc, torch.tensor([True, False]))
        with self.assertRaises(ValueError):
            la.retransmission(sinr, alloc, torch.tensor([5, 5]), previous_tbler=torch.tensor([True, True]))

        # OuterLoop.update rejects torch.bool and floating-point ACK tensors.
        from sls.config import SimConfig
        from sls.link_adapt import OuterLoop

        ol = OuterLoop(SimConfig(num_rings=0, users_per_sector=1))
        for bad_ack in (
            torch.tensor([True, False, True]),
            torch.tensor([1.0, 0.0, -1.0]),
            [1, 0, -1],
        ):
            with self.subTest(bad_ack=type(bad_ack).__name__), self.assertRaises(ValueError):
                ol.update(bad_ack)

        # LinkAdapter.first_transmission rejects non-1D or non-boolean admitted masks (no silent (N, N) broadcast).
        for bad_adm in (
            torch.tensor([[True], [False]]),
            torch.tensor([1, 0]),
            [True, False],
        ):
            with self.subTest(bad_adm=str(bad_adm)), self.assertRaises(ValueError):
                la.first_transmission(sinr, alloc, admitted=bad_adm)

    def test_short_grant_min_sinr_and_olla_recovery_use_first_encodable_mcs(self):
        from sls.config import SimConfig

        # At 12 RE/PRB, 1-PRB QPSK MCS 0..9 exceed the 0.95 LDPC rate cap while MCS 10..24 are encodable.
        la12 = LinkAdapter(SimConfig(num_prbs=2, re_per_prb=12, min_mcs=0))
        self.assertFalse(bool(la12.encodable[1, :10].any()))
        self.assertTrue(bool(la12.encodable[1, 10]))
        self.assertTrue(bool(la12.encodable[2, 0]))

        thr = la12.min_mcs_sinr_by_prbs
        self.assertTrue(torch.isposinf(thr[0]))
        self.assertTrue(torch.isfinite(thr[1:]).all())
        self.assertGreater(thr[1].item(), thr[2].item())
        for width, first_mcs in ((1, 10), (2, 0)):
            w_t = torch.tensor([width])
            col_t = torch.tensor([first_mcs])
            good = la12._tbler(first_mcs, thr[width].unsqueeze(0), w_t, col_t)
            bad = la12._tbler(first_mcs, torch.nextafter(thr[width], torch.tensor(0.0)).unsqueeze(0), w_t, col_t)
            self.assertLessEqual(good.item(), la12.bler_target)
            self.assertGreater(bad.item(), la12.bler_target)

        sinr = torch.tensor([[10.0, 10.0], [1.0, 1.0], [10.0, 10.0]])
        alloc = torch.tensor([[True, False], [True, False], [False, False]])
        recovered = la12.first_transmission(sinr, alloc, torch.full((3,), -15.0))
        self.assertEqual(recovered.mcs.tolist(), [10, -1, -1])
        self.assertEqual(recovered.outage.tolist(), [False, True, False])
        self.assertLessEqual(recovered.tbler[0].item(), la12.bler_target)
        self.assertGreater(recovered.tbs_bits[0].item(), 0)

        # At 8 RE/PRB, 1-PRB first encodable MCS is 17 (64-QAM, threshold > +7 dB above low-MCS knot range).
        la8 = LinkAdapter(SimConfig(num_prbs=1, re_per_prb=8, min_mcs=0))
        self.assertFalse(bool(la8.encodable[1, :17].any()))
        self.assertTrue(bool(la8.encodable[1, 17]))
        thr8 = la8.min_mcs_sinr_by_prbs[1]
        self.assertTrue(math.isfinite(thr8.item()) and thr8.item() > 5.0)
        self.assertLessEqual(
            la8._tbler(17, thr8.unsqueeze(0), torch.tensor([1]), torch.tensor([17])).item(),
            la8.bler_target,
        )
        self.assertGreater(
            la8._tbler(
                17, torch.nextafter(thr8, torch.tensor(0.0)).unsqueeze(0), torch.tensor([1]), torch.tensor([17])
            ).item(),
            la8.bler_target,
        )
        rec8 = la8.select_first(torch.tensor([[100.0]]), torch.tensor([[True]]), torch.tensor([-30.0]))
        self.assertEqual(rec8.tolist(), [17])

        # Width with zero encodable MCS stays +inf and never recovers to an unencodable MCS.
        la1 = LinkAdapter(SimConfig(num_prbs=1, re_per_prb=1, min_mcs=0))
        self.assertFalse(bool(la1.encodable[1].any()))
        self.assertTrue(torch.isposinf(la1.min_mcs_sinr_by_prbs[1]))
        unenc = la1.first_transmission(torch.tensor([[100.0]]), torch.tensor([[True]]), torch.tensor([-15.0]))
        self.assertEqual(unenc.mcs.tolist(), [-1])
        self.assertEqual(unenc.outage.tolist(), [True])
