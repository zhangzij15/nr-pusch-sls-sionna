"""Regressions for low-rate MCS 0..2 calibrated curve coverage."""

import unittest

import numpy as np
import torch
from sionna.phy.nr.utils import calculate_tb_size, decode_mcs_index

from sls.r19_low_mcs import low_mcs_cbler, low_mcs_curve, low_mcs_source_grant


def _r19_low_mcs_allocations():
    seen = set()
    for width in (13, 65):
        for layers in range(1, 5):
            for mcs in range(3):
                q, rate = decode_mcs_index(torch.tensor(mcs), is_pusch=True, device="cpu")
                _, cb, _, _, _, lengths = calculate_tb_size(
                    q, rate, num_coded_bits=int(width * layers * 156 * q), num_layers=layers, device="cpu"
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


if __name__ == "__main__":
    unittest.main()
