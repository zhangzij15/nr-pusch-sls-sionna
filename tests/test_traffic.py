from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from sls.tdd_traffic import TDDPattern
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

    def test_reserve_rejects_non_int_and_bool_capacity_and_ue(self):
        ftp_src = ftp(users=2)
        ftp_src._rng = Mock()
        ftp_src._rng.poisson.return_value = np.array([1, 1])
        ftp_src.step_arrivals(0)
        fb_src = FullBufferSource(2)

        for bad_cap in (1.5, 1.0, True, False, np.bool_(True), -1, "10", None):
            with self.subTest(bad_cap=bad_cap):
                with self.assertRaises(ValueError):
                    ftp_src.reserve(0, bad_cap)
                with self.assertRaises(ValueError):
                    fb_src.reserve(0, bad_cap)
        for bad_ue in (True, False, np.bool_(False), 0.0, -1, 2):
            with self.subTest(bad_ue=bad_ue):
                with self.assertRaises(ValueError):
                    ftp_src.reserve(bad_ue, 10)
                with self.assertRaises(ValueError):
                    fb_src.reserve(bad_ue, 10)

        rep = ftp_src.report()
        self.assertEqual(rep["arrived_bits"], rep["pending_bits"] + rep["delivered_bits"])
        self.assertEqual(rep["reserved_bits"], 0)
        # Valid numpy integer capacity is still accepted.
        tok = ftp_src.reserve(np.int64(0), np.int64(30))
        self.assertEqual(tok.bits, 30)
        ftp_src.confirm(tok, end_slot=1)
        rep2 = ftp_src.report()
        self.assertEqual(rep2["arrived_bits"], rep2["pending_bits"] + rep2["delivered_bits"])

    def test_ftp3_bounds_and_int64_overflow_protection(self):
        for overrides in (
            dict(ftp_lambda_per_ue=-0.1),
            dict(ftp_lambda_per_ue=1e5 + 1.0),
            dict(ftp_lambda_per_ue=float("inf")),
            dict(ftp_lambda_per_ue=float("nan")),
            dict(ftp_lambda_per_ue=True),
            dict(ftp_file_bytes=0),
            dict(ftp_file_bytes=10**12 + 1),
            dict(ftp_file_bytes=10.5),
            dict(ftp_file_bytes=True),
            dict(slot_seconds=0.0),
            dict(slot_seconds=True),
            dict(num_users=True),
        ):
            cfg = SimpleNamespace(num_users=1, ftp_file_bytes=10, slot_seconds=0.001, ftp_lambda_per_ue=1.0)
            for k, v in overrides.items():
                setattr(cfg, k, v)
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                FTP3Traffic(cfg, seed=1)

        # Guard int64 wraparound atomically in step_arrivals() and multi-UE sum in report().
        big_cfg = SimpleNamespace(num_users=2, ftp_file_bytes=10**12, slot_seconds=0.001, ftp_lambda_per_ue=1.0)
        traffic = FTP3Traffic(big_cfg, seed=2)
        traffic._available[:] = np.iinfo(np.int64).max - 4 * 10**12
        traffic._rng = Mock()
        traffic._rng.poisson.return_value = np.array([1, 0])
        before_avail = traffic._available.copy()
        with self.assertRaises(OverflowError):
            traffic.step_arrivals(0)
        np.testing.assert_array_equal(traffic._available, before_avail)
        self.assertEqual(traffic._arrived, 0)
        self.assertEqual(len(traffic._queues[0]), 0)
        # report() pending_bits must sum in arbitrary-precision Python int without int64 wraparound.
        rep = traffic.report()
        self.assertEqual(rep["pending_bits"], int(before_avail[0]) + int(before_avail[1]))
        self.assertGreater(rep["pending_bits"], int(np.iinfo(np.int64).max))

    def test_tdd_pattern_build_rejects_bool_and_float_ul_slots(self):
        for bad_ul in (True, False, np.bool_(True), 2.0, 2.5, "2", None, 0, -1):
            with self.subTest(bad_ul=bad_ul), self.assertRaises(ValueError):
                TDDPattern.build("DDDSU", bad_ul)
        for bad_pat in ("", "DDDS", "DDXSU", 123, None):
            with self.subTest(bad_pat=bad_pat), self.assertRaises(ValueError):
                TDDPattern.build(bad_pat, 2)
        self.assertEqual(TDDPattern.build("DDDSU", np.int64(2)), TDDPattern(10, [4, 9]))
        self.assertEqual(TDDPattern.build("UUDDS", 3), TDDPattern(6, [0, 1, 5]))
        self.assertEqual(TDDPattern.build("UUDDS", 4), TDDPattern(10, [0, 1, 5, 6]))

    def test_traffic_and_harq_nan_bool_and_serving_tensor_guards(self):
        import torch
        from sls.config import SimConfig
        from sls.harq import HarqManager
        from sls.tdd_traffic import FullBufferTraffic

        for bad_users in (True, False, -1, 1.5, "3"):
            with self.subTest(bad_users=bad_users):
                with self.assertRaises(ValueError):
                    FullBufferTraffic(bad_users)
                with self.assertRaises(ValueError):
                    FullBufferSource(bad_users)
        self.assertEqual(tuple(FullBufferTraffic(0).active_mask().shape), (0,))

        fb = FullBufferSource(2)
        for bad_slot in (True, False, -1, 1.5, float("nan")):
            with self.subTest(fb_bad_slot=bad_slot), self.assertRaises(ValueError):
                fb.step_arrivals(bad_slot)
        tok_fb = fb.reserve(0, 100)
        for bad_end in (True, -1, float("nan")):
            with self.subTest(fb_bad_end=bad_end), self.assertRaises(ValueError):
                fb.confirm(tok_fb, bad_end)
        fb.confirm(tok_fb, 1)

        cfg = SimConfig(num_rings=0, users_per_sector=1, ftp_lambda_per_ue=10_000.0)
        for bad_cohort in ((10, 5), (True, 5), (0, False), (-1, 5), (0, 5, 10), "05"):
            with self.subTest(bad_cohort=bad_cohort), self.assertRaises(ValueError):
                FTP3Traffic(cfg, seed=42, cohort_slots=bad_cohort)
        with self.assertRaises(ValueError):
            FTP3Traffic(cfg, seed=True)

        ftp = FTP3Traffic(cfg, seed=42, cohort_slots=(0, 10))
        for bad_slot in (True, False, -1, 1.5, float("nan")):
            with self.subTest(ftp_bad_slot=bad_slot), self.assertRaises(ValueError):
                ftp.step_arrivals(bad_slot)
        ftp.step_arrivals(0)
        ue = int(np.flatnonzero(ftp.available_bits > 0)[0])
        tok = ftp.reserve(ue, 10**9)
        for bad_end in (float("nan"), float("inf"), True, False, -1, 1.5):
            with self.subTest(ftp_bad_end=bad_end), self.assertRaises(ValueError):
                ftp.confirm(tok, bad_end)
        self.assertEqual(ftp.report()["completed_files"], 0)
        ftp.confirm(tok, 1)
        self.assertGreater(ftp.report()["completed_files"], 0)

        # HarqManager accepts CPU/CUDA torch.Tensor, ndarray, and list serving, and rejects NaN/bool ul_index.
        hm_np = HarqManager(cfg, np.array([0, 1, 2]))
        hm_list = HarqManager(cfg, [0, 1, 2])
        np.testing.assert_array_equal(hm_np.sector, hm_list.sector)
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            hm_cuda = HarqManager(cfg, torch.tensor([0, 1, 2], device="cuda:0"))
            np.testing.assert_array_equal(hm_cuda.sector, np.array([0, 1, 2]))
        for bad_serv in ([0, 1, 99], [True, False, True], np.array([0.0, 1.0, 2.0]), [0, 1]):
            with self.subTest(bad_serv=bad_serv), self.assertRaises(ValueError):
                HarqManager(cfg, bad_serv)
        active = torch.tensor([True, False, False])
        for bad_ul in (True, False, -1, 1.5, float("nan")):
            with self.subTest(harq_bad_ul=bad_ul):
                with self.assertRaises(ValueError):
                    hm_np.advance(bad_ul, fb)
                with self.assertRaises(ValueError):
                    hm_np.plan(bad_ul, active)


if __name__ == "__main__":
    unittest.main()
