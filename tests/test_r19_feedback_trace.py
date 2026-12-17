import unittest

import numpy as np

from sls.r19_feedback_trace import FeedbackTrace


class FeedbackTraceTests(unittest.TestCase):
    def test_calendar_tail_and_measurement_without_ul_pass_window_reconciliation(self):
        from dataclasses import replace
        from sls.engine import NETWORK, TrafficCase
        from tests.test_r19_cohort import FixedLink, Radio

        class AlwaysAck(FixedLink):
            failure = 0.
            def select(self, prediction, bands, ranks, offset, *, floor_probe, return_floor):
                return super().select(prediction, bands, ranks, offset), np.zeros(len(bands), dtype=bool)

        cfg = replace(NETWORK, num_rings=0, users_per_sector=1, harq_rtt_ul_slots=1)
        for warm, length in ((10, 11), (10, 1), (0, 1)):
            with self.subTest(warm=warm, length=length):
                end = warm+length
                matched = end == 1
                state = TrafficCase("full_buffer", 42, np.arange(3), warm, end, cfg, trace_slots=5,
                                    pf_admission=matched, rank1_rescue=matched, mu_irc=matched, matched_mu=matched)
                for ul, slot in enumerate(range(4, end, 5)):
                    state.transmit(slot, ul, Radio(), AlwaysAck())
                case = state.result()
                ws = case["windows"]
                expected_starts = list(range(0, warm, 5)) + list(range(warm, end, 5))
                self.assertEqual([w["start_slot"] for w in ws], expected_starts)
                self.assertEqual([w["end_slot"] for w in ws], expected_starts[1:] + [end])
                prev_offset = 0.0
                for w in ws:
                    self.assertAlmostEqual(w["seconds"], (w["end_slot"] - w["start_slot"]) * cfg.slot_seconds)
                    self.assertAlmostEqual(w["offset_start_sum_db"], prev_offset, places=6)
                    drift = (
                        w["feedback_ack"] * cfg.olla_step_db * cfg.bler_target / (1 - cfg.bler_target)
                        - w["feedback_nack"] * cfg.olla_step_db
                        + w["clipped_lower_db"]
                        - w["clipped_upper_db"]
                    )
                    self.assertAlmostEqual(w["offset_end_sum_db"] - w["offset_start_sum_db"], drift, places=6)
                    prev_offset = w["offset_end_sum_db"]
                offsets = case.get("ue_olla_by_context_db", case["ue_offset_end_db"])
                self.assertAlmostEqual(float(np.sum(offsets)), prev_offset, places=6)
                measure = [w for w in ws if w["start_slot"] >= warm]
                self.assertAlmostEqual(sum(w["seconds"] for w in measure), length * cfg.slot_seconds)
                initial = np.asarray(case["ue_initial_rank_counts"]).sum(axis=1)
                np.testing.assert_array_equal(np.sum([w["ue_first"] for w in measure], axis=0), initial)
                np.testing.assert_array_equal(np.sum([w["ue_bits"] for w in measure], axis=0), case["ue_bits"])
                np.testing.assert_array_equal(np.sum([w["ue_nacks"] for w in measure], axis=0), np.zeros(3))
                np.testing.assert_array_equal(np.sum([w["ue_outage"] for w in measure], axis=0), np.zeros(3))
                last = ws[-1]
                self.assertEqual((last["start_slot"], last["end_slot"]), (end-1, end))
                self.assertEqual(last["ue_bits"], [0, 0, 0])
                self.assertEqual(last["offset_start_sum_db"], last["offset_end_sum_db"])
                if warm:
                    self.assertGreater(last["offset_end_sum_db"], 0.)
                else:
                    self.assertEqual(last["at_lower_contexts"], 0)
                self.assertEqual(case["windows"], state.result()["windows"])

    def test_calendar_windows_split_at_warmup_and_measurement_end(self):
        trace = FeedbackTrace(users=1, start=17, end=31, window_slots=10, slot_seconds=.0005)
        offset = np.array([0.])
        for slot in (4, 9, 14, 19, 24, 29):
            trace.begin(slot, offset)
            trace.record(np.array([0]), (13,), np.array([3]), np.array([1]), np.array([False]),
                         np.array([False]), np.array([10]), offset)
        rows = trace.result()
        self.assertEqual([(r["start_slot"], r["end_slot"]) for r in rows],
                         [(0, 10), (10, 17), (17, 27), (27, 31)])
        np.testing.assert_allclose([r["seconds"] for r in rows], np.array([10, 7, 10, 4]) * .0005)
        self.assertEqual([r["ue_bits"] for r in rows], [[20], [10], [20], [10]])

    def test_feedback_conservation_and_actual_transmissions(self):
        trace = FeedbackTrace(users=6, start=0, end=10, window_slots=10, slot_seconds=.0005)
        old = np.array([19.98, -19.8, 3., 0., -2., 7.])
        trace.begin(4, old)
        feedback = np.array([1, 0, -1, 1, -1, -1])
        proposed = old + .1 * (feedback == 1) - .9 * (feedback == 0)
        updated = proposed.clip(-20., 20.)
        trace.feedback(feedback, proposed, updated)
        # Two initial attempts, two retries, one rejected candidate and one idle UE.
        trace.record(bands=np.array([0, 1, 1, 0, -1, 0]), widths=(65, 13),
                     mcs=np.array([3, 28, 3, -1, -1, 6]), ack=np.array([0, 1, 1, -1, -1, 0]),
                     is_retry=np.array([False, False, True, False, False, True]),
                     floor=np.array([True, False, True, False, False, False]),
                     delivered=np.array([0, 128, 208, 0, 0, 0]), offset=updated)
        row, = trace.result()
        self.assertEqual(row["ue_first"], [1, 1, 0, 0, 0, 0])
        self.assertEqual(row["ue_nacks"], [1, 0, 0, 0, 0, 0])
        self.assertEqual(row["ue_outage"], [0, 0, 0, 1, 0, 0])
        self.assertEqual(row["ue_bits"], [0, 128, 208, 0, 0, 0])
        self.assertEqual(row["widths"], {"65": [1, 1, 1], "13": [1, 0, 0]})
        self.assertEqual(row["counts"], {"mcs3_first": 1, "mcs3_nack": 1, "mcs28_first": 1,
                                         "mcs28_nack": 0, "floor_first": 1, "floor_nack": 1,
                                         "lowest_mcs_first": 1, "lowest_mcs_nack": 1,
                                         **{f"mcs{i}_{field}": 0 for i in (0, 1, 2) for field in ("first", "nack")}})
        self.assertEqual((row["feedback_ack"], row["feedback_nack"]), (2, 1))
        self.assertEqual((row["at_lower"], row["at_upper"]), (1, 1))
        self.assertAlmostEqual(row["clipped_lower_db"], .7)
        self.assertAlmostEqual(row["clipped_upper_db"], .08)
        drift = (.1 * row["feedback_ack"] - .9 * row["feedback_nack"]
                 + row["clipped_lower_db"] - row["clipped_upper_db"])
        self.assertAlmostEqual(row["offset_end_sum_db"] - row["offset_start_sum_db"], drift)

    def test_boundary_validation_monotonic_slots_and_floor_none(self):
        for args in (
            (1, 0, 0, 10, .0005),
            (1, 5, 5, 10, .0005),
            (1, 10, 5, 10, .0005),
            (1, -1, 10, 10, .0005),
            (1, 0, 10, 0, .0005),
            (1, False, 10, 10, .0005),
            (1, 0, True, 10, .0005),
            (1, 0, 10, True, .0005),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                FeedbackTrace(*args)

        trace = FeedbackTrace(users=2, start=0, end=20, window_slots=10, slot_seconds=.0005)
        offset = np.zeros(2)
        with self.assertRaises(ValueError):
            trace.begin(-1, offset)
        with self.assertRaises(ValueError):
            trace.begin(20, offset)
        with self.assertRaises(ValueError):
            trace.begin(True, offset)

        trace.begin(4, offset)
        trace.record(
            bands=np.array([0, -1]), widths=(65,), mcs=np.array([3, -1]), ack=np.array([1, -1]),
            is_retry=np.array([False, False]), floor=None, delivered=np.array([128, 0]), offset=offset,
        )
        trace.begin(14, offset)
        # Out-of-order and out-of-range slots must raise ValueError without polluting any window.
        with self.assertRaises(ValueError):
            trace.begin(4, offset)
        with self.assertRaises(ValueError):
            trace.begin(13, offset)
        with self.assertRaises(ValueError):
            trace.begin(20, offset)
        trace.record(
            bands=np.array([0, 0]), widths=(65,), mcs=np.array([3, 5]), ack=np.array([0, 1]),
            is_retry=np.array([False, False]), floor=None, delivered=np.array([0, 200]), offset=offset,
        )
        rows = trace.result()
        self.assertEqual([(r["start_slot"], r["end_slot"]) for r in rows], [(0, 10), (10, 20)])
        self.assertEqual(rows[0]["ue_bits"], [128, 0])
        self.assertEqual(rows[0]["counts"]["floor_first"], 0)
        self.assertEqual(rows[0]["counts"]["floor_nack"], 0)
        self.assertEqual(rows[1]["ue_bits"], [0, 200])
        self.assertEqual(rows[1]["counts"]["floor_first"], 0)
        self.assertEqual(rows[1]["counts"]["floor_nack"], 0)

    def test_constructor_guards_empty_widths_and_inconsistent_idle_grant_rejection(self):
        for bad_args in (
            (0, 0, 10, 5, .0005),
            (-1, 0, 10, 5, .0005),
            (True, 0, 10, 5, .0005),
            (2.0, 0, 10, 5, .0005),
            (2, 0, 10, 5, 0.0),
            (2, 0, 10, 5, -0.0005),
            (2, 0, 10, 5, float("nan")),
            (2, 0, 10, 5, float("inf")),
            (2, 0, 10, 5, True),
        ):
            with self.subTest(bad_args=bad_args), self.assertRaises(ValueError):
                FeedbackTrace(*bad_args)

        # Idle UEs (-1) with empty widths=() must succeed without negative-index IndexError.
        trace = FeedbackTrace(users=2, start=0, end=10, window_slots=5, slot_seconds=.0005)
        offset = np.zeros(2)
        trace.begin(4, offset)
        trace.record(
            bands=np.array([-1, -1]), widths=(), mcs=np.array([-1, -1]), ack=np.array([-1, -1]),
            is_retry=np.array([False, False]), floor=None, delivered=np.array([0, 0]), offset=offset,
        )
        self.assertEqual(trace.result()[0]["widths"], {})

        # Out-of-range bands or inconsistent mcs >= 0 on idle band -1 must raise ValueError (never wrap to widths[-1]).
        for bad_bands, bad_mcs in (
            (np.array([-1, 0]), np.array([5, 5])),
            (np.array([-2, 0]), np.array([-1, 5])),
            (np.array([0, 2]), np.array([5, 5])),
            (np.array([True, False]), np.array([5, -1])),
            (np.array([0, 0]), np.array([True, False])),
        ):
            with self.subTest(bands=bad_bands.tolist(), mcs=bad_mcs.tolist()), self.assertRaises(ValueError):
                trace.record(
                    bands=bad_bands, widths=(65, 13), mcs=bad_mcs, ack=np.array([1, 1]),
                    is_retry=np.array([False, False]), floor=None, delivered=np.array([0, 0]), offset=offset,
                )

        # Reject NaN/float window_slots/start/end/slot and bool/non-finite offsets.
        for bad_init in (
            (2, 0, 10, float("nan"), .0005),
            (2, 1.5, 10, 5, .0005),
            (2, 0, 10.5, 5, .0005),
            (2, 0, 10, 2.5, .0005),
        ):
            with self.subTest(bad_init=bad_init), self.assertRaises(ValueError):
                FeedbackTrace(*bad_init)
        for bad_slot in (float("nan"), float("inf"), 4.5, True):
            with self.subTest(bad_slot=bad_slot), self.assertRaises(ValueError):
                trace.begin(bad_slot, offset)
        for bad_off in ([True, False], np.array([float("nan"), 0.0]), np.zeros(3)):
            with self.subTest(bad_off=str(bad_off)), self.assertRaises(ValueError):
                trace.begin(5, bad_off)
        trace.begin(5, [0.0, 0.0])
