"""Regressions for low-rate MCS 0..2 calibrated curve coverage."""

import unittest

import numpy as np
import torch
from sionna.phy.nr.utils import calculate_tb_size, decode_mcs_index

from sls.pusch_bler_table import measured_grant_profiles
from sls.r19_low_mcs import DATA, DATA_144, low_mcs_cbler, low_mcs_curve, low_mcs_source_grant, source_files


def _r19_low_mcs_allocations(re_per_prb=156):
    seen = set()
    for width in (13, 65):
        for layers in range(1, 5):
            for mcs in range(3):
                q, rate = decode_mcs_index(torch.tensor(mcs), is_pusch=True, device="cpu")
                _, cb, _, _, _, lengths = calculate_tb_size(
                    q, rate, num_coded_bits=int(width * layers * re_per_prb * q), num_layers=layers, device="cpu"
                )
                for e in np.unique(np.asarray(lengths).ravel()):
                    key = (mcs, int(cb), int(e))
                    if key not in seen:
                        seen.add(key)
                        yield key


class LowRateCurvesTest(unittest.TestCase):
    def test_measured_sizes_and_snr_support_for_every_r19_allocation(self):
        allocs = list(_r19_low_mcs_allocations())
        self.assertGreater(len(allocs), 0)
        for m, k, e in allocs:
            with self.subTest(mcs=m, cb=k, rate_matched=e):
                self.assertEqual(low_mcs_source_grant(m, k, e), (k, e))
                x, y = low_mcs_curve(m, k, e)
                np.testing.assert_array_equal(low_mcs_cbler(m, k, x, e), y)
                self.assertEqual(low_mcs_cbler(m, k, -40.0, e), 1.0)
                self.assertEqual(low_mcs_cbler(m, k, 40.0, e), 0.0)
                self.assertGreater(y[0], 0.9)
                self.assertLess(y[-1], 0.01)

    def test_threshold_family_is_ordered_on_same_grant(self):
        thresholds = []
        for m, k, e in [(0, 496, 4056), (1, 656, 4056), (2, 784, 4056)]:
            db, p = low_mcs_curve(m, k, e)
            thresholds.append(np.interp(0.1, p[::-1], db[::-1]))
        self.assertLess(thresholds[0], -5.0)
        self.assertTrue(np.all(np.diff(thresholds) > 0.3))

    def test_measured_sizes_and_exact_grant_profiles_for_144_re_double_dmrs(self):
        allocs = list(_r19_low_mcs_allocations(144))
        self.assertEqual(len(allocs), 24)
        for m, k, e in allocs:
            with self.subTest(mcs=m, cb=k, rate_matched=e):
                self.assertEqual(low_mcs_source_grant(m, k, e, re_per_prb=144), (k, e))
                self.assertNotEqual(low_mcs_source_grant(m, k, e, re_per_prb=156), (k, e))
                x, y = low_mcs_curve(m, k, e, re_per_prb=144)
                np.testing.assert_array_equal(low_mcs_cbler(m, k, x, e, re_per_prb=144), y)
                self.assertGreater(y[0], 0.9)
                self.assertLess(y[-1], 0.01)
        self.assertEqual(source_files(1)[-1], DATA)
        self.assertEqual(source_files(2)[-2:], (DATA, DATA_144))
        profiles = measured_grant_profiles(144)
        self.assertEqual([p["mcs"] for p in profiles], list(range(3, 29)))
        for row in profiles:
            self.assertEqual(row["coded_bits"], 13 * 144 * row["qm"])


if __name__ == "__main__":
    unittest.main()
