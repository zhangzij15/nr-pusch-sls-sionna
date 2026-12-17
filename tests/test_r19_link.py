import unittest
import json
from pathlib import Path

import numpy as np
import torch
from sionna.phy.nr.utils import calculate_tb_size, decode_mcs_index
from sionna.sys import EESM

from sls.config import SimConfig
from sls.pusch_bler_table import PuschTable1
from sls.r19_link import BandLink


class R19BandLinkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(3, torch.get_num_threads()))
        cls.band = BandLink(min_mcs=3)
        cls.phy = PuschTable1(EESM(sinr_eff_max_db=60., precision="double", device="cpu"), "cpu")

    def test_13prb_calibration_matches_the_grant_and_uses_disjoint_crc_checks(self):
        import hashlib
        from sls.pusch_bler_table import DATA, measured_grant_profiles

        raw = json.loads((DATA.parent / "r19_edge_awgn.json").read_text(encoding="utf8"))
        script = Path(__file__).resolve().parents[1] / "tools" / "calibrate_r19_edge_bler.py"
        self.assertEqual(
            raw["settings"]["source_sha256"],
            hashlib.sha256(script.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        )
        self.assertEqual(len(raw["curves"]), 76)
        for re in (144, 156):
            for rank in (1, 2, 3, 4):
                rows = {r["mcs"]: r for r in measured_grant_profiles(re, rank)}
                for row in rows.values():
                    self.assertEqual(row["coded_bits"], 13 * re * rank * row["qm"])
                    self.assertEqual(row["rank"], rank)
                    self.assertEqual(len(row["boundary_observations"]), 5)
                    self.assertTrue(all(pt[2] >= 1024 for pt in row["boundary_observations"]))
                    db, errors, n = row["holdout"]
                    self.assertGreaterEqual(n, 1024)
                    self.assertAlmostEqual(db, row["midpoint_db"] + np.log(9) / row["logit_slope_per_db"])
                    # A broad statistical guard catches a return to near-certain failure.
                    self.assertTrue(.04 < errors / n < .18)
            rows1 = {r["mcs"]: r for r in measured_grant_profiles(re, 1)}
            self.assertEqual(rows1[9]["bg"], "bg2")
            self.assertEqual(rows1[28]["num_cb"], 2)
        errs = sum(c["holdout"][1] for c in raw["curves"])
        tot = sum(c["holdout"][2] for c in raw["curves"])
        z = (errs / tot - 0.1) / np.sqrt(0.1 * 0.9 / tot)
        self.assertLess(abs(z), 2.0)

    def test_bg1_grant_near_seam_uses_its_own_bler_curve(self):
        # A 24-PRB rank-one MCS 7 grant encodes a 3840-bit TB with a
        # 24-bit CRC, so its single 3864-bit block cannot use BG2.
        link = BandLink((24,), min_mcs=3)
        self.assertEqual(link.cb_size[0, 0, 7 - link.min_mcs], 3864)
        sinr = 10**(1.4/10)
        probability, bits = link.probability(np.full((1, 2, 4), sinr), [0], [1], [7])
        self.assertEqual(bits.item(), 3840)
        self.assertLess(probability.item(), .1)
        phy = self.phy
        self.assertAlmostEqual(phy.get_bler(7, 1, 1, 3864, torch.tensor(sinr)).item(), probability.item())
        self.assertGreater(phy.get_bler(7, 1, 1, 3840, torch.tensor(sinr)).item(), .1)

    def test_only_measured_grants_override_the_native_cb_grid(self):
        from sls.pusch_bler_table import tbler_from_cbler
        from sls.r19_pf_admission import AdmissionCache

        phy = self.phy
        from sls.pusch_bler_table import measured_grant_profiles
        expected_by_rank = {
            1: set(range(3, 29)),
            2: {3, 4, 5, 6, 7, 9, 28},
            3: {3, 4, 28},
            4: {3, 28},
        }
        profiles = sum((measured_grant_profiles(156, r) for r in (1, 2, 3, 4)), ())
        for r, mcs_set in expected_by_rank.items():
            self.assertEqual({p["mcs"] for p in profiles if p.get("rank", 1) == r}, mcs_set)
        for minimum in (0, 3):
            link = BandLink((13, 65, 13), min_mcs=minimum)
            self.assertTrue(link._can_bsearch)
            self.assertTrue(link._upper_intervals)
            sizes = torch.tensor(link.cb_size[..., 3-minimum:])
            size_idx = phy.get_idx_from_grid(sizes, "cbs").long()
            original = phy.bler_table_interp[1, 0, torch.arange(3, 29), size_idx, :]
            original = tbler_from_cbler(original, torch.tensor(link.num_cb[..., 3-minimum:, None])).numpy()
            changed = (link.tbler != original).any(-1)
            expected = np.zeros_like(changed)
            admission = AdmissionCache(link)
            for profile in profiles:
                mcs = profile["mcs"]
                rank = profile.get("rank", 1)
                slope = profile["logit_slope_per_db"]
                midpoint = profile["midpoint_db"]
                for band in (0, 2):
                    expected[band, rank - 1, mcs-3] = True
                    edge = float(admission.thresholds[band, rank - 1, mcs-minimum])
                    db = np.rint(10*np.log10(edge)/link.snr_step)*link.snr_step
                    levels = np.arange(-2, 3)*link.snr_step+db
                    gamma = np.broadcast_to(10**(levels[:, None, None]/10), (5, 2, 4))
                    actual, _ = link.probability(gamma, np.full(5, band), np.full(5, rank), np.full(5, mcs))
                    measured = 1/(1+np.exp((levels-midpoint)*slope))
                    np.testing.assert_allclose(actual, measured, rtol=1e-6)
                    np.testing.assert_array_equal(actual <= link.target, 10**(levels/10) >= edge)
                    neighbors = np.array([np.nextafter(edge, 0.), edge, np.nextafter(edge, np.inf)])[:, None]
                    probs = link._prob(neighbors, np.full(3, band), np.full(3, rank), np.array([[mcs-minimum]]))
                    np.testing.assert_array_equal(probs[:, 0] <= link.target, [False, True, True])
            np.testing.assert_array_equal(changed, expected)

    def test_data_symbol_groups_match_eesm_over_all_thirteen_symbols(self):
        x = np.zeros((1, 2, 4, 3))
        x[0, :, :2] = [[[1, 3, 8], [9, 2, 7]], [[12, 0, 6], [4, 5, 1]]]
        expanded = np.repeat(x[0, :, :2, :], [5, 4, 4], axis=-1)
        expanded = np.repeat(expanded, [32, 33], axis=0)
        beta = self.band.beta[10 - self.band.min_mcs]
        expected = -beta * np.log(np.exp(-expanded / beta).mean())
        actual = self.band._effective(x, np.array([0]), np.array([2]), np.array([[beta]]))
        np.testing.assert_allclose(actual, [[expected]], rtol=1e-12)

    def test_late_16qam_symbol_does_not_erase_the_other_data_groups(self):
        from sls.r19_mu_irc import data_sinr

        doppler_hz = (30 / 3.6) * (6.7e9 / 299792458.)
        unit = torch.ones((1, 1), dtype=torch.complex128)
        estimate = 10. * unit  # symbol-2 DMRS, unit thermal noise, 20 dB SNR
        observations = []
        for symbol in (3, 7, 11):
            phase = 2 * np.pi * doppler_hz * (symbol - 2) * .0005 / 14
            channel = estimate * np.exp(1j * phase)
            observations.append(data_sinr(unit, channel, channel[:, :0], estimate, 4).item())
        slot = np.broadcast_to(observations, (1, 2, 4, 3))
        self.assertEqual(observations[-1], 0.)
        args = np.array([0]), np.array([1]), np.array([10])
        late_only, _ = self.band.probability(4 * slot[..., -1], *args)
        whole_slot, _ = self.band.probability(slot, *args)
        self.assertEqual(late_only[0], 1.)
        self.assertLess(whole_slot[0], self.band.target)

    def test_floor_probe_bypasses_negative_offset_only_for_eligible_scheduled_ues(self):
        # Users 0 and 1 share the same viable unadjusted channel. The
        # conservative offset rejects both, but only UE 1 has a probe due.
        bands = np.array([0, 0, 0, 0, -1])
        ranks = np.array([1, 1, 1, 1, 0])
        pred = np.ones((5, 2, 4))
        pred[2] = 0.    # No viable MCS even without the offset.
        pred[3] = 42.   # A feasible high MCS never needs a probe.
        pred[4] = np.nan
        offsets = np.array([-40., -40., -40., 0., -40.])
        legacy = self.band.select(pred, bands, ranks, offsets)
        feasible_mcs = legacy[3]
        self.assertGreater(feasible_mcs, 3)
        np.testing.assert_array_equal(legacy, [3, 3, -1, feasible_mcs, -1])

        probe = np.array([False, True, True, False, True])
        limited, used_floor = self.band.select(pred, bands, ranks, offsets, floor_probe=probe,
                                              return_floor=True)
        np.testing.assert_array_equal(limited, [-1, 3, -1, feasible_mcs, -1])
        np.testing.assert_array_equal(used_floor, [False, True, False, False, False])
        # Without OLLA even a naturally selected MCS 3 is not a floor probe.
        nominal, nominal_floor = self.band.select(pred, bands, ranks, return_floor=True)
        self.assertGreaterEqual(nominal[0], 3)
        self.assertFalse(nominal_floor.any())
        p, bits = self.band.probability(pred, bands, ranks, limited)
        self.assertEqual((p[0], bits[0]), (-1., 0))
        self.assertLessEqual(p[1], self.band.target)
        self.assertGreater(bits[1], 0)
        for invalid in (True, np.ones(5), np.zeros(4, dtype=bool)):
            with self.subTest(probe=invalid), self.assertRaises(ValueError):
                self.band.select(pred, bands, ranks, offsets, floor_probe=invalid)

    def test_four_layers_and_muted_ues(self):
        x = np.full((5, 2, 4), 42.)
        x[-1] = np.nan  # entirely outside the grant
        bands = np.array([0, 0, 1, 4, -1])
        ranks = np.array([1, 2, 3, 4, 0])
        chosen = self.band.select(x, bands, ranks)
        self.assertEqual(chosen[-1], -1)
        p, bits = self.band.probability(x, bands, ranks, chosen)
        self.assertEqual((p[-1], bits[-1]), (-1., 0))
        for i, layers in enumerate(ranks[:4]):
            order, code_rate = decode_mcs_index(torch.tensor(int(chosen[i])), is_pusch=True, device="cpu")
            width = self.band.widths[bands[i]].item()
            tbs, cb, nc, *_ = calculate_tb_size(order, code_rate, num_coded_bits=156*layers*width*order,
                                                 num_layers=int(layers), return_cw_length=False, device="cpu")
            cbler = self.phy.get_bler(int(chosen[i]), 1, 1, cb, torch.full(cb.shape, 42.))
            self.assertEqual(bits[i], int(tbs))
            self.assertAlmostEqual(p[i], -np.expm1(int(nc) * np.log1p(-float(cbler))), places=6)

    def test_mcs28_combining_continues_above_the_native_boundary(self):
        levels = np.array([20., 21., 24., 27.])
        gamma = np.broadcast_to(10**(levels[:, None, None] / 10), (4, 2, 4))
        for band in (0, 4):
            for rank in range(1, 5):
                b, r = np.full(4, band), np.full(4, rank)
                p, _ = self.band.probability(gamma, b, r, np.full(4, 28))
                self.assertGreater(p[1], 0)
                self.assertLess(p[2]/p[1], 1.)
                self.assertTrue(np.all(np.diff(p) <= 0))
                self.assertEqual(self.band.select(gamma[-1:], b[:1], r[:1])[0], 28)
        # Short blocks retain the native measured nonzero 20 dB endpoint.
        # Their extrapolated tail still falls during a fixed-MCS Chase retry.
        p = self.phy.get_bler(28, 1, 1, 100, torch.tensor(10**(levels / 10)))
        self.assertTrue(torch.all(p > 0))
        self.assertTrue(torch.all(p[1:] < p[:-1]))


class R19FullTableTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.link = BandLink((13, 65))

    def test_low_mcs_preserves_tiny_block_error_at_a_measured_tail(self):
        from sls.link_adapt import LinkAdapter

        # The one-PRB MCS 0 lookup decreases from 1/384 at -1.09 dB
        # to zero at 0.16 dB. Moving just below the last point leaves
        # a positive CBLER near 2e-17, which is the TBLER of this one CB.
        gamma = 10**((.16 - 1e-14)/10)
        link = BandLink((1,))
        adapter = LinkAdapter(SimConfig(num_prbs=1))
        probability, _ = link.probability(np.full((1, 2, 4), gamma), [0], [1], [0])
        direct = adapter.low.tbler(torch.tensor([0]), torch.tensor([1]),
                                  torch.tensor([gamma], dtype=torch.float64), torch.ones(1))
        for observed in (probability.item(), direct.item()):
            self.assertGreater(observed, 1e-17)
            self.assertLess(observed, 3e-17)

    def test_one_prb_cannot_admit_an_unencodable_high_rate_codeword(self):
        link = BandLink((1,))
        high = np.full((1, 2, 4), 1000.)
        self.assertEqual(link.select(high, [0], [1]).tolist(), [27])
        with self.assertRaisesRegex(ValueError, "no physical BLER curve"):
            link.probability(high, [0], [1], [28])

    def test_each_low_mcs_is_selectable_and_mcs_zero_is_an_actual_transport_block(self):
        # Rank-one search spans all coverage regimes, including no feasible
        # transmission; using a real zero-index MCS must deliver a nonzero TB.
        db = np.arange(-15., 1., .01)
        pred = np.broadcast_to(10 ** (db[:, None, None] / 10), (len(db), 2, 4))
        bands = np.zeros(len(db), dtype=int)
        ranks = np.ones(len(db), dtype=int)
        selected = self.link.select(pred, bands, ranks)
        for mcs in (-1, 0, 1, 2, 3):
            self.assertIn(mcs, selected)
        p, bits = self.link.probability(pred, bands, ranks, selected)
        self.assertTrue((bits[selected == -1] == 0).all())
        self.assertTrue((p[selected == -1] == -1).all())
        self.assertTrue((bits[selected >= 0] > 0).all())
        self.assertTrue(((p[selected >= 0] >= 0) & (p[selected >= 0] <= self.link.target)).all())

    def test_measured_cbler_and_codeword_lengths_for_all_requested_ranks_and_widths(self):
        from sls.r19_low_mcs import low_mcs_beta, low_mcs_curve, low_mcs_source_grant

        rng = np.random.default_rng(307)
        for band, width in enumerate(self.link.widths):
            for r in range(1, 5):
                for m in range(3):
                    q, rate = decode_mcs_index(torch.tensor(m), is_pusch=True, device="cpu")
                    tbs, cb, count, _, _, lengths = calculate_tb_size(
                        q, rate, num_coded_bits=int(width * r * 156 * q), num_layers=r, device="cpu")
                    self.assertEqual(tbs, self.link.tbs[band, r - 1, m])
                    self.assertEqual(cb, self.link.cb_size[band, r - 1, m])
                    self.assertEqual(count, self.link.num_cb[band, r - 1, m])
                    # Direct, independent EESM and per-block probability
                    # from raw calibrated curves at off-grid physical SNRs.
                    x = np.exp(rng.normal(0, .6, (60, 2, 4)))
                    x *= np.linspace(.03, .85, len(x))[:, None, None]
                    beta = low_mcs_beta(m)
                    average = (np.exp(-x[:, :, :r] / beta).mean(axis=2) * self.link.weights[band]).sum(axis=1)
                    db = 10 * np.log10((-beta * np.log(average)).clip(.001, 1000))
                    success = np.ones(len(x))
                    for e in np.asarray(lengths).ravel():
                        self.assertEqual(low_mcs_source_grant(m, int(cb), int(e)), (int(cb), int(e)))
                        knots, pc = low_mcs_curve(m, int(cb), int(e))
                        success *= 1 - np.interp(db, knots, pc, left=1., right=0.)
                    p, bits = self.link.probability(x, np.full(len(x), band), np.full(len(x), r),
                                                     np.full(len(x), m))
                    np.testing.assert_allclose(p, 1 - success, atol=2.e-12, rtol=1.e-12)
                    self.assertTrue((bits == int(tbs)).all())

    def test_native_decoding_is_bit_identical_in_both_modes(self):
        legacy = BandLink(self.link.widths, min_mcs=3)
        rng = np.random.default_rng(1261)
        x = np.exp(rng.normal(1.3, 1.6, (1040, 2, 4)))
        bands = rng.integers(0, 2, size=len(x))
        ranks = rng.integers(1, 5, size=len(x))
        mcs = np.resize(np.arange(3, 29), len(x))
        before = legacy.probability(x, bands, ranks, mcs)
        after = self.link.probability(x, bands, ranks, mcs)
        np.testing.assert_array_equal(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])

    def test_unequal_rate_matching_lengths_are_counted_separately(self):
        from sls.r19_low_mcs import low_mcs_curve

        link = BandLink((66,))
        m, r = 2, 4
        q, rate = decode_mcs_index(torch.tensor(m), is_pusch=True, device="cpu")
        _, cb, count, _, _, lengths = calculate_tb_size(
            q, rate, num_coded_bits=66 * r * 156 * int(q), num_layers=r, device="cpu")
        sizes, counts = np.unique(lengths.numpy(), return_counts=True)
        self.assertEqual(len(sizes), 2)
        np.testing.assert_array_equal(link.low_counts[0, r - 1, m], counts)
        self.assertEqual(counts.sum(), int(count))
        db = np.linspace(-4.8, -3.1, 58)
        gamma = np.broadcast_to(10**(db[:, None, None] / 10), (len(db), 2, 4))
        p, _ = link.probability(gamma, np.zeros(len(db), dtype=int), np.full(len(db), r), np.full(len(db), m))
        success = np.ones(len(db))
        for e, n in zip(sizes, counts):
            x, y = low_mcs_curve(m, int(cb), int(e))
            success *= (1. - np.interp(db, x, y, left=1., right=0.)) ** n
        np.testing.assert_allclose(p, 1. - success, atol=1.e-12)

    def test_double_dmrs_multirank_measured_grants_and_3d_lookup(self):
        from sls.link_adapt import LinkAdapter
        from sls.pusch_bler_table import _anchors, _load_anchors, measured_grant_profiles, source_support, tbler_from_cbler
        from sls.pusch_low_lookup import MeasuredGrantLookup
        from sls.r19_pf_admission import AdmissionCache

        expected_by_rank = {
            1: set(range(3, 29)),
            2: {3, 4, 5, 6, 7, 9, 28},
            3: {3, 4, 28},
            4: {3, 28},
        }
        profiles = sum((measured_grant_profiles(144, r) for r in (1, 2, 3, 4)), ())
        for r, mcs_set in expected_by_rank.items():
            self.assertEqual({p["mcs"] for p in profiles if p.get("rank", 1) == r}, mcs_set)
        # Warm cache for (156, 1) first to ensure bool rank=True cannot hit cache via True == 1.
        self.assertEqual(len(measured_grant_profiles(156, 1)), 26)
        self.assertEqual(len(measured_grant_profiles(np.uint8(144), np.uint8(1))), 26)
        self.assertEqual(len(measured_grant_profiles(np.uint8(156), np.uint8(2))), 7)
        for bad_re in (True, False, 144.0, "144", 0, 120):
            with self.assertRaises(ValueError):
                measured_grant_profiles(bad_re, 1)
        for bad_rank in (True, False, 0, 5, -1, 1.0, "1"):
            with self.assertRaises(ValueError):
                measured_grant_profiles(156, bad_rank)

        eesm = EESM(sinr_eff_max_db=60., precision="double", device="cpu")
        phy144 = PuschTable1(eesm, "cpu", 144)
        for minimum in (0, 3):
            link = BandLink((13, 65, 13), min_mcs=minimum, dmrs_symbols=2)
            self.assertTrue(link._can_bsearch)
            self.assertTrue(link._upper_intervals)
            sizes = torch.tensor(link.cb_size[..., 3 - minimum:])
            size_idx = phy144.get_idx_from_grid(sizes, "cbs").long()
            original = phy144.bler_table_interp[1, 0, torch.arange(3, 29), size_idx, :]
            original = tbler_from_cbler(original, torch.tensor(link.num_cb[..., 3 - minimum:, None])).numpy()
            changed = (link.tbler != original).any(-1)
            expected = np.zeros_like(changed)
            admission = AdmissionCache(link)
            for profile in profiles:
                mcs = profile["mcs"]
                rank = profile.get("rank", 1)
                slope = profile["logit_slope_per_db"]
                midpoint = profile["midpoint_db"]
                for band in (0, 2):
                    expected[band, rank - 1, mcs - 3] = True
                    edge = float(admission.thresholds[band, rank - 1, mcs - minimum])
                    db = np.rint(10 * np.log10(edge) / link.snr_step) * link.snr_step
                    levels = np.arange(-2, 3) * link.snr_step + db
                    gamma = np.broadcast_to(10**(levels[:, None, None] / 10), (5, 2, 4))
                    actual, _ = link.probability(gamma, np.full(5, band), np.full(5, rank), np.full(5, mcs))
                    measured = 1 / (1 + np.exp((levels - midpoint) * slope))
                    np.testing.assert_allclose(actual, measured, rtol=1e-6)
                    neighbors = np.array([np.nextafter(edge, 0.), edge, np.nextafter(edge, np.inf)])[:, None]
                    probs = link._prob(neighbors, np.full(3, band), np.full(3, rank), np.array([[mcs - minimum]]))
                    np.testing.assert_array_equal(probs[:, 0] <= link.target, [False, True, True])
            np.testing.assert_array_equal(changed, expected)

        # source_support respects re_per_prb and _anchors normalizes non-144 inputs before caching.
        native_mcs3 = phy144.bler_table["category"][1]["index"][1]["MCS"][3]
        sizes_156, _ = source_support(3, native_mcs3, re_per_prb=156)
        sizes_144, _ = source_support(3, native_mcs3, re_per_prb=144)
        self.assertTrue({1048, 2536, 3840}.issubset(sizes_156))
        self.assertTrue({944, 2344, 3840}.issubset(sizes_144))
        self.assertNotIn(944, sizes_156)
        self.assertNotIn(1048, sizes_144)
        _load_anchors.cache_clear()
        _anchors(156)
        _anchors(144)
        before = _load_anchors.cache_info()
        self.assertIs(_anchors(132), _anchors(156))
        after = _load_anchors.cache_info()
        self.assertEqual(after.misses, before.misses)
        self.assertEqual(after.currsize, 2)

        # 3D MeasuredGrantLookup prevents cross-rank collision at equal prbs * layers (26/39/52 PRBs).
        adapter52 = LinkAdapter(SimConfig(num_prbs=52, re_per_prb=156, min_mcs=0))
        self.assertEqual(adapter52.measured_grants.fit_ids.ndim, 3)
        self.assertEqual(adapter52.measured_grants.fit_ids.shape[0], 1)
        self.assertEqual(int((adapter52.measured_grants.fit_ids != 0).sum()), 26)
        order, _ = decode_mcs_index(adapter52.mcs, table_index=1, is_pusch=True,
                                    transform_precoding=False, device="cpu")
        coded = order[None, :] * torch.arange(53, dtype=torch.int32)[:, None] * 156
        lookup4 = MeasuredGrantLookup(0, adapter52.mcs, adapter52.cb_size, adapter52.num_cb,
                                      adapter52.tbs, coded, re_per_prb=156)
        self.assertEqual(lookup4.fit_ids.shape, (4, 53, 29))
        self.assertEqual(int((lookup4.fit_ids[0] != 0).sum()), 26)
        self.assertEqual(int((lookup4.fit_ids[1] != 0).sum()), 7)
        self.assertEqual(int((lookup4.fit_ids[2] != 0).sum()), 3)
        self.assertEqual(int((lookup4.fit_ids[3] != 0).sum()), 2)
        for rank, unit, mcs in ((2, 26, 4), (2, 26, 6), (2, 26, 28), (3, 39, 4), (4, 52, 3), (4, 52, 28)):
            self.assertEqual(int(lookup4.fit_ids[0, unit, mcs]), 0)
            self.assertGreater(int(lookup4.fit_ids[rank - 1, unit, mcs]), 0)
        for bad_layers in (True, False, 0, 5, 2.0):
            with self.assertRaises(ValueError):
                MeasuredGrantLookup(0, adapter52.mcs, adapter52.cb_size, adapter52.num_cb,
                                    adapter52.tbs, coded, re_per_prb=156, max_layers=bad_layers)

    def test_low_mcs_helpers_reject_bool_and_float_and_extreme_offset_db_has_no_warning(self):
        import warnings
        from sls.r19_low_mcs import bg2_lifted_size, low_mcs_beta, low_mcs_curve, low_mcs_source_grant, low_mcs_source_sizes

        # Warm the cache first so bool/float cannot bypass validation via True == 1 == 1.0.
        self.assertEqual(low_mcs_source_grant(1, 40, 200), low_mcs_source_grant(np.int64(1), np.int64(40), np.int64(200)))
        self.assertEqual(bg2_lifted_size(40), bg2_lifted_size(np.int64(40)))
        for bad in (True, False, np.bool_(True), 40.0, 1.0, 1.5, "1"):
            with self.assertRaises(ValueError):
                bg2_lifted_size(bad)
            with self.assertRaises(ValueError):
                low_mcs_beta(bad)
            with self.assertRaises(ValueError):
                low_mcs_source_sizes(bad)
            with self.assertRaises(ValueError):
                low_mcs_source_grant(bad, 40, 200)
            with self.assertRaises(ValueError):
                low_mcs_source_grant(1, bad, 200)
            with self.assertRaises(ValueError):
                low_mcs_source_grant(1, 40, bad)
            with self.assertRaises(ValueError):
                low_mcs_curve(bad, 40, 200)

        pred = np.full((2, 2, 4), 1.0)
        bands = np.array([0, 0])
        ranks = np.array([1, 1])
        extreme_offsets = np.array([5000.0, -5000.0])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            mcs, used_floor, prob = self.link.select_with_prob(pred, bands, ranks, extreme_offsets)
        self.assertEqual(mcs[0], 28)
        self.assertEqual(mcs[1], 0)
        self.assertTrue(bool(used_floor[1]))
        self.assertTrue(np.isfinite(prob).all())

        slow = BandLink((13,))
        slow.tbler = slow.tbler.copy()  # force non-fast path
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            mcs_slow, _, prob_slow = slow.select_with_prob(pred, bands, ranks, extreme_offsets)
        np.testing.assert_array_equal(mcs_slow, mcs)
        self.assertTrue(np.isfinite(prob_slow).all())

    def test_pusch_table1_high_sinr_clamping_and_center_grant_sinr_zero_prb_guard(self):
        from sls.pusch_bler_table import center_grant_sinr

        eesm = EESM(sinr_eff_max_db=60., precision="double", device="cpu")
        phy = PuschTable1(eesm, "cpu", np.int64(156))
        bler = phy.get_bler(28, 1, 1, 8448, torch.tensor([1e38, 1e39, 1e300], dtype=torch.float64))
        self.assertTrue(torch.isfinite(bler).all())
        self.assertTrue((bler < 1e-3).all())
        with self.assertRaises(ValueError):
            PuschTable1(eesm, "cpu", True)
        with self.assertRaises(ValueError):
            PuschTable1(eesm, "cpu", 0)
        with self.assertRaises(ValueError):
            center_grant_sinr(torch.empty((3, 0), dtype=torch.float32))

    def test_band_link_rejects_boolean_sinr_and_boolean_offset_db(self):
        pred = np.full((2, 2, 4), 10.0)
        bands = np.array([0, 0])
        ranks = np.array([1, 1])
        for bad_offset in (np.array([True, False]), [True, False], (False, True)):
            with self.subTest(bad_offset=bad_offset):
                with self.assertRaises(ValueError):
                    self.link.select(pred, bands, ranks, bad_offset)
                with self.assertRaises(ValueError):
                    self.link.select_with_prob(pred, bands, ranks, bad_offset)
        bool_sinr = np.ones((2, 2, 4), dtype=bool)
        with self.assertRaises(ValueError):
            self.link.select(bool_sinr, bands, ranks)
        with self.assertRaises(ValueError):
            self.link.probability(bool_sinr, bands, ranks, np.array([0, 0]))
