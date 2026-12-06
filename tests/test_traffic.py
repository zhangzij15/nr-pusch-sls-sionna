from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from sls.traffic import FTP3Traffic, FullBufferSource


def ftp(users=1, rate=1.0, seed=9):
    cfg = SimpleNamespace(num_users=users, ftp_file_bytes=10, slot_seconds=0.001,
                          ftp_lambda_per_ue=rate)
    return FTP3Traffic(cfg, seed)


class FTPModelTest(unittest.TestCase):
    def test_parallel_reservations_release_and_out_of_order_completion(self):
        traffic = ftp()
        traffic._rng = Mock()
        traffic._rng.poisson.side_effect = [np.array([1]), np.array([1])]
        traffic.step_arrivals(0)
        first = traffic.reserve(0, 30)
        traffic.step_arrivals(1)
        across_files = traffic.reserve(0, 100)
        last = traffic.reserve(0, 90)
        self.assertEqual((first.bits, across_files.bits, last.bits), (30, 100, 30))
        self.assertFalse(traffic.active_mask().any())
        self.assertEqual(traffic.report()["reserved_bits"], 160)

        traffic.confirm(across_files, end_slot=3)
        traffic.release(first)
        self.assertTrue(traffic.active_mask().all())
        partial = traffic.report()
        self.assertEqual((partial["delivered_bits"], partial["pending_bits"], partial["reserved_bits"]),
                         (100, 60, 30))
        with self.assertRaises(ValueError):
            traffic.confirm(first, 4)
        traffic.confirm(last, end_slot=4)
        retry = traffic.reserve(0, 1000)
        self.assertEqual(retry.bits, 30)
        traffic.confirm(retry, end_slot=5)
        report = traffic.report()
        self.assertEqual(report["completion_delays_s"], [0.003, 0.005])
        self.assertEqual(report["file_upt_mbps"], [80 / 3000, 80 / 5000])
        self.assertEqual((report["arrived_files"], report["completed_files"], report["unfinished_files"]),
                         (2, 2, 0))
        self.assertEqual((report["arrived_bits"], report["delivered_bits"], report["pending_bits"]),
                         (160, 160, 0))
        with self.assertRaises(ValueError):
            traffic.confirm(retry, 6)

    def test_multiple_arrivals_same_slot_and_pending_file_censoring(self):
        traffic = ftp(users=3, rate=2.0)
        traffic._rng = Mock()
        traffic._rng.poisson.return_value = np.array([2, 0, 1])
        traffic.step_arrivals(7)
        traffic._rng.poisson.assert_called_once_with(0.002, size=3)
        self.assertEqual(traffic.active_mask().tolist(), [True, False, True])
        self.assertEqual(traffic.reserve(1, 40).bits, 0)
        across_files = traffic.reserve(0, 100)
        with self.assertRaises(ValueError):
            traffic.confirm(across_files, end_slot=7)
        traffic.confirm(across_files, end_slot=8)
        traffic.reserve(2, 50)  # still in flight at the simulation boundary
        report = traffic.report()
        self.assertEqual(report["completed_files"], 1)
        self.assertEqual(report["unfinished_files"], 2)
        self.assertEqual(report["completion_delays_s"], [0.001])
        self.assertEqual(report["arrived_bits"], report["delivered_bits"] + report["pending_bits"])
        self.assertEqual((report["pending_bits"], report["reserved_bits"]), (140, 50))

    def test_arrival_trace_is_reproducible_and_independent_of_service(self):
        a = ftp(users=3, rate=350)
        b = ftp(users=3, rate=350)
        traces = [[], []]
        idle = ftp(users=3, rate=0)
        for slot in range(80):
            for trace, source in zip(traces, (a, b)):
                source.step_arrivals(slot)
                trace.append(source.report()["arrived_files"])
            for ue in range(3):
                a.confirm(a.reserve(ue, 80), end_slot=slot + 1)
            idle.step_arrivals(slot)
        self.assertEqual(traces[0], traces[1])
        self.assertGreater(max(np.diff(traces[0])), 1)
        self.assertEqual(idle.report()["arrived_files"], 0)
        self.assertFalse(idle.active_mask().any())

    def test_full_buffer_reservations_remain_active(self):
        traffic = FullBufferSource(2)
        traffic.step_arrivals(0)
        first = traffic.reserve(0, 10)
        second = traffic.reserve(0, 20)
        traffic.release(first)
        traffic.confirm(second, 1)
        with self.assertRaises(ValueError):
            traffic.confirm(second, 2)
        self.assertEqual((first.bits, second.bits), (10, 20))
        self.assertEqual(traffic.active_mask().tolist(), [True, True])
        self.assertIsNone(traffic.report())


if __name__ == "__main__":
    unittest.main()
