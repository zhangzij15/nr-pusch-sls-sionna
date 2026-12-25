"""Unit and smoke tests for tools/run_r19_ftp3_study.py."""

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import tools.run_r19_ftp3_study as study


class FTP3StudyTest(unittest.TestCase):
    def test_default_profiles_and_nominal_offered_loads(self):
        self.assertEqual(len(study.DEFAULT_PROFILES), 6)
        by_key = study.PROFILE_BY_KEY
        self.assertAlmostEqual(by_key["ftp3_small_low"].offered_mbps_per_ue, 2.0)
        self.assertAlmostEqual(by_key["ftp3_std_low"].offered_mbps_per_ue, 2.0)
        self.assertAlmostEqual(by_key["ftp3_std_med"].offered_mbps_per_ue, 6.0)
        self.assertAlmostEqual(by_key["ftp3_large_med"].offered_mbps_per_ue, 8.0)
        self.assertAlmostEqual(by_key["ftp3_std_high"].offered_mbps_per_ue, 12.0)
        self.assertIsNone(by_key["full_buffer"].offered_mbps_per_ue)

    def test_aggregate_report_and_replot_handle_zero_arrival_profile(self):
        selected = [study.PROFILE_BY_KEY["ftp3_std_low"], study.PROFILE_BY_KEY["full_buffer"]]
        rows = [
            {
                "seed": 42,
                "profile": asdict(selected[0]),
                "measurement_seconds": 1.0,
                "warmup_seconds": 0.5,
                "followup_seconds": 0.5,
                "measure_ul_slots": 400,
                "mean_active_ues": 0.0,
                "prb_utilization": 0.0,
                "ue_metadata": {"serving": [0, 1], "speed_kmh": [3.0, 30.0]},
                "measure_result": {
                    "ue_bits": [0, 0],
                    "radio_counts": [],
                },
                "cohort_metrics": {
                    "cohort_arrived_files": 0,
                    "cohort_completed_files": 0,
                    "cohort_unfinished_files": 0,
                    "cohort_completion_rate": 1.0,
                    "followup_seconds": 0.5,
                    "cohort_delays_s": [],
                    "cohort_upt_mbps": [],
                },
                "runtime_seconds": 0.1,
            },
            {
                "seed": 42,
                "profile": asdict(selected[1]),
                "measurement_seconds": 1.0,
                "warmup_seconds": 0.5,
                "followup_seconds": 0.0,
                "measure_ul_slots": 400,
                "mean_active_ues": 2.0,
                "prb_utilization": 0.5,
                "ue_metadata": {"serving": [0, 1], "speed_kmh": [3.0, 30.0]},
                "measure_result": {
                    "ue_bits": [10_000_000, 20_000_000],
                    "radio_counts": [
                        {"attempt": "initial", "mcs": 18, "rank": 1, "tbs_count": 6, "nacks": 1},
                        {"attempt": "initial", "mcs": 18, "rank": 2, "tbs_count": 4, "nacks": 0},
                        {"attempt": "retransmission", "mcs": 18, "rank": 1, "tbs_count": 1, "nacks": 0},
                    ],
                },
                "cohort_metrics": None,
                "runtime_seconds": 0.2,
            },
        ]
        agg = study.aggregate_study(rows, selected)
        by_key = {entry["key"]: entry for entry in agg["profiles"]}
        self.assertIsNone(by_key["ftp3_std_low"]["cohort_completion_rate"])
        self.assertEqual(by_key["ftp3_std_low"]["zero_rate_ues"], 2)
        self.assertAlmostEqual(by_key["full_buffer"]["delivered_system_mbps"], 30.0)

        meta = {
            "seeds": [42],
            "num_rx_ant": 32,
            "users_per_sector": 1,
            "total_ues_per_curve": 2,
            "warmup_seconds": 0.5,
            "measure_seconds": 1.0,
            "followup_seconds": 0.5,
            "srs_csi": "rce",
            "dmrs_csi": "rce",
            "dmrs_symbols": 2,
            "precoding": "codebook",
            "codebook_subset": "partialAndNonCoherent",
            "full_power_mode": "mode1",
            "ruu_mode": "linear",
            "workers": 1,
            "torch_threads": 1,
            "wall_seconds": 0.3,
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            raw_dir = out_dir / "profiles"
            raw_dir.mkdir(parents=True)
            for row in rows:
                (raw_dir / f"{row['profile']['key']}_seed42.json").write_text(
                    json.dumps(row),
                    encoding="utf-8",
                )
            (out_dir / "summary.json").write_text(
                json.dumps({"meta": meta, "profiles": agg["profiles"]}),
                encoding="utf-8",
            )
            study._export_ecdf_csv(out_dir / "ecdf_ue_goodput.csv", agg["curves"], "ue_goodput_mbps", "ue_goodput_mbps")
            study._write_markdown_report(out_dir, agg, meta)
            rc = study.main(["--output", str(out_dir), "--replot-only"])
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "ftp3_thp_cdf.png").is_file())
            self.assertTrue((out_dir / "ftp3_dashboard.png").is_file())
            self.assertIn("Full Buffer", (out_dir / "README.md").read_text(encoding="utf-8"))

    def test_tiny_end_to_end_cpu_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            rc = study.main(
                [
                    "--output",
                    str(out_dir),
                    "--device",
                    "cpu",
                    "--num-rx-ant",
                    "32",
                    "--users-per-sector",
                    "1",
                    "--first-seed",
                    "42",
                    "--seeds",
                    "1",
                    "--warmup-slots",
                    "5",
                    "--measure-slots",
                    "10",
                    "--followup-slots",
                    "5",
                    "--full-buffer-measure-slots",
                    "5",
                    "--workers",
                    "1",
                    "--profiles",
                    "ftp3_small_low",
                    "full_buffer",
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual([p["key"] for p in summary["profiles"]], ["ftp3_small_low", "full_buffer"])
            by_key = {p["key"]: p for p in summary["profiles"]}
            self.assertAlmostEqual(by_key["ftp3_small_low"]["measurement_seconds"], 0.005)
            self.assertAlmostEqual(by_key["full_buffer"]["measurement_seconds"], 0.0025)
            self.assertIsNotNone(by_key["ftp3_small_low"]["zero_arrival_ues"])
            self.assertIsNotNone(by_key["ftp3_small_low"]["half_window_drift_pct"])
            self.assertIsNotNone(by_key["full_buffer"]["half_window_drift_pct"])
            self.assertIsNotNone(by_key["full_buffer"]["band_utilization"])
            self.assertIsNotNone(by_key["full_buffer"]["mu_shared_ratio"])
            self.assertEqual(len(by_key["full_buffer"]["mu_group_pct"]), 4)
            self.assertTrue((out_dir / "ftp3_thp_cdf.png").is_file())
            self.assertTrue((out_dir / "ftp3_dashboard.png").is_file())
            self.assertTrue((out_dir / "ecdf_ue_goodput.csv").is_file())


if __name__ == "__main__":
    unittest.main()
