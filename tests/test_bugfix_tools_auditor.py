"""Regression tests for confirmed bugs in tools/run_r19_ftp3_study.py."""

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import tools.run_r19_ftp3_study as study


def _make_profile_row(
    profile_key: str,
    seed: int = 42,
    *,
    ue_bits=None,
    meas_s: float = 1.0,
    ul_slots: int = 400,
    mean_active_ues: float = 2.0,
    mc: dict | None = None,
    radio_counts=None,
    cohort_metrics=None,
) -> dict:
    prof = study.PROFILE_BY_KEY[profile_key]
    if ue_bits is None:
        ue_bits = [10_000_000, 20_000_000]
    measure_res = {
        "ue_bits": list(ue_bits),
        "radio_counts": [] if radio_counts is None else list(radio_counts),
    }
    if mc is not None:
        measure_res["measurement_counts"] = dict(mc)
    return {
        "seed": seed,
        "profile": asdict(prof),
        "measurement_seconds": meas_s,
        "warmup_seconds": 0.5,
        "followup_seconds": 0.5 if prof.traffic == "ftp3" else 0.0,
        "measure_ul_slots": ul_slots,
        "mean_active_ues": mean_active_ues,
        "prb_utilization": 0.5,
        "ue_metadata": {"serving": [0, 1], "speed_kmh": [3.0, 30.0]},
        "measure_result": measure_res,
        "cohort_metrics": cohort_metrics,
        "runtime_seconds": 0.1,
    }


def _make_meta(seeds=(42,), users_per_sector=1) -> dict:
    return {
        "seeds": list(seeds),
        "num_rx_ant": 32,
        "users_per_sector": users_per_sector,
        "total_ues_per_curve": len(seeds) * users_per_sector * 21,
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
        "wall_seconds": 0.2,
    }


class FTP3StudyBugfixTest(unittest.TestCase):
    def test_precoding_svd_auto_aligns_codebook_defaults_and_rejects_explicit_mismatch(self):
        default_args = study.parse_args(["--output", "out"])
        self.assertEqual(default_args.precoding, "codebook")
        self.assertEqual(default_args.codebook_subset, "partialAndNonCoherent")
        self.assertEqual(default_args.full_power_mode, "mode1")

        svd_args = study.parse_args(["--output", "out", "--precoding", "svd"])
        self.assertEqual(svd_args.precoding, "svd")
        self.assertEqual(svd_args.codebook_subset, "fullyAndPartialAndNonCoherent")
        self.assertEqual(svd_args.full_power_mode, "full")

        for bad in (
            ["--output", "out", "--precoding", "svd", "--full-power-mode", "mode1"],
            ["--output", "out", "--precoding", "svd", "--codebook-subset", "nonCoherent"],
            [
                "--output",
                "out",
                "--precoding",
                "codebook",
                "--codebook-subset",
                "fullyAndPartialAndNonCoherent",
                "--full-power-mode",
                "mode1",
            ],
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(SystemExit) as ctx:
                    study.parse_args(bad)
                self.assertEqual(ctx.exception.code, 2)

    def test_mu_group_pct_counts_2ue_pairs_under_single_dmrs_symbol(self):
        prof = study.PROFILE_BY_KEY["full_buffer"]
        row_dmrs1 = _make_profile_row(
            "full_buffer",
            mc={
                "occupied_cell_band_slots": 100,
                "mu_shared_cell_band_slots": 40,
                "first_attempts": 130,
                "retries": 10,
                "used_prb_slots": 6500,
            },
            radio_counts=[{"attempt": "initial", "mcs": 12, "rank": 1, "tbs_count": 140, "nacks": 14}],
        )
        agg1 = study.aggregate_study([row_dmrs1], [prof])
        entry1 = agg1["profiles"][0]
        self.assertEqual(entry1["mu_group_pct"], [60.0, 40.0, 0.0, 0.0])
        self.assertAlmostEqual(sum(entry1["mu_group_pct"]), 100.0)

        row_dmrs2 = _make_profile_row(
            "full_buffer",
            mc={
                "occupied_cell_band_slots": 100,
                "mu_shared_cell_band_slots": 40,
                "mu_shared_groups_2": 20,
                "mu_shared_groups_3": 15,
                "mu_shared_groups_4": 5,
                "first_attempts": 165,
                "retries": 0,
                "used_prb_slots": 6500,
            },
            radio_counts=[{"attempt": "initial", "mcs": 12, "rank": 1, "tbs_count": 165, "nacks": 16}],
        )
        agg2 = study.aggregate_study([row_dmrs2], [prof])
        self.assertEqual(agg2["profiles"][0]["mu_group_pct"], [60.0, 20.0, 15.0, 5.0])

    def test_multiseed_markdown_report_uses_per_seed_ue_denominator_and_clean_null_bler(self):
        profs = [study.PROFILE_BY_KEY["ftp3_std_low"], study.PROFILE_BY_KEY["full_buffer"]]
        zero_cm = {
            "cohort_arrived_files": 0,
            "cohort_completed_files": 0,
            "cohort_unfinished_files": 0,
            "cohort_completion_rate": 1.0,
            "zero_arrival_ues": 2,
            "zero_rate_with_arrivals_ues": 0,
            "arrivals_per_ue_min": 0,
            "arrivals_per_ue_mean": 0.0,
            "followup_seconds": 0.5,
            "cohort_delays_s": [],
            "cohort_upt_mbps": [],
        }
        rows = [
            _make_profile_row("ftp3_std_low", seed=42, ue_bits=[0, 0], mean_active_ues=0.0, cohort_metrics=zero_cm),
            _make_profile_row("ftp3_std_low", seed=43, ue_bits=[0, 0], mean_active_ues=0.0, cohort_metrics=zero_cm),
            _make_profile_row("full_buffer", seed=42, ue_bits=[10_000_000, 20_000_000], mean_active_ues=2.0),
            _make_profile_row("full_buffer", seed=43, ue_bits=[10_000_000, 20_000_000], mean_active_ues=2.0),
        ]
        agg = study.aggregate_study(rows, profs)
        meta = _make_meta(seeds=[42, 43], users_per_sector=1)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            study._write_markdown_report(out_dir, agg, meta)
            md = (out_dir / "README.md").read_text(encoding="utf-8")
            self.assertIn("| 2.0 / 2 |", md)
            self.assertNotIn("| 2.0 / 4 |", md)
            self.assertNotIn("—%", md)

    def test_half_window_drift_aligned_to_tdd_ul_slots_for_odd_tdd_periods(self):
        class _DummyTraffic:
            def __init__(self, n_users):
                self._mask = torch.ones(n_users, dtype=torch.bool)
                self.cohort = []

            def step_arrivals(self, _slot):
                return None

            def active_mask(self):
                return self._mask

        class _DummyChannel:
            def __init__(self, n_users):
                self.serving = torch.zeros(n_users, dtype=torch.int64)
                self.speed_kmh = torch.full((n_users,), 3.0)

        class _DummyReceiver:
            def __init__(self, *_a, **_kw):
                pass

            def clear_interference_stats(self):
                pass

            def update_srs(self, _slot):
                pass

            def interference_stats(self):
                return {}

        def _run_case(warm, meas, bits_per_ul):
            deliveries = iter(bits_per_ul)

            class _DummyTrafficCase:
                def __init__(self, _traffic, _seed, serving, start, _end, _cfg, **_kw):
                    self.start = start
                    self.traffic = _DummyTraffic(len(serving))
                    self.measured = np.zeros(len(serving), dtype=np.int64)

                def transmit(self, slot, _ul_index, _rx, _link):
                    if slot >= self.start:
                        self.measured[0] += next(deliveries)

                def result(self):
                    return {
                        "ue_bits": self.measured.tolist(),
                        "radio_counts": [],
                        "measurement_counts": {"used_prb_slots": 0},
                    }

            params = {
                "device": "cpu",
                "warmup_slots": warm,
                "measure_slots": meas,
                "followup_slots": 0,
                "full_buffer_measure_slots": meas,
                "num_rx_ant": 32,
                "users_per_sector": 1,
                "p0_dbm": -96.0,
                "alpha": 0.8,
                "srs_csi": "rce",
                "dmrs_csi": "rce",
                "dmrs_symbols": 2,
                "precoding": "codebook",
                "codebook_subset": "partialAndNonCoherent",
                "full_power_mode": "mode1",
                "ruu_mode": "linear",
                "probe_slots": 800,
            }
            with (
                patch.object(study.base, "TrafficCase", _DummyTrafficCase),
                patch("sls.r19_receiver.Receiver", _DummyReceiver),
            ):
                return study._simulate_single_profile(
                    _DummyChannel(21), 42, study.PROFILE_BY_KEY["full_buffer"], params, object()
                )

        # Odd number of UL slots (3 UL slots in 15 slots): constant throughput must yield 0.0% drift.
        row_15 = _run_case(0, 15, [1_000_000, 1_000_000, 1_000_000])
        self.assertAlmostEqual(row_15["stability"]["half_window_drift_pct"], 0.0, places=6)

        # Single UL slot (warm=5, meas=5): cannot split into two UL halves -> 0.0% drift (not +200%).
        row_5 = _run_case(5, 5, [1_000_000])
        self.assertAlmostEqual(row_5["stability"]["half_window_drift_pct"], 0.0, places=6)

        # Standard even UL slots (warm=5, meas=10): 1M in half1, 2M in half2 -> +66.667%.
        row_10 = _run_case(5, 10, [1_000_000, 2_000_000])
        self.assertAlmostEqual(row_10["stability"]["half_window_drift_pct"], 66.667, places=3)

    def test_aggregate_plot_replot_and_duplicate_profiles_edge_cases(self):
        # Duplicate --profiles must be deduplicated while preserving order.
        args_dup = study.parse_args(["--output", "out", "--profiles", "full_buffer", "ftp3_std_low", "full_buffer"])
        self.assertEqual(args_dup.profiles, ["full_buffer", "ftp3_std_low"])

        fb = study.PROFILE_BY_KEY["full_buffer"]
        low = study.PROFILE_BY_KEY["ftp3_std_low"]
        row_fb = _make_profile_row("full_buffer")
        unknown_row = _make_profile_row("full_buffer")
        unknown_row["profile"] = dict(unknown_row["profile"], key="legacy_unknown_profile")

        # Extra unknown profile rows must not raise KeyError; missing requested profiles must not crash plotting.
        agg = study.aggregate_study([row_fb, unknown_row], [low, fb])
        self.assertEqual([p["key"] for p in agg["profiles"]], ["full_buffer"])

        meta = _make_meta()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            study._plot_figures(out_dir, agg, [low, fb], meta)
            self.assertTrue((out_dir / "ftp3_thp_cdf.png").is_file())
            self.assertTrue((out_dir / "ftp3_dashboard.png").is_file())

            # --replot-only with empty profiles/ must fail cleanly instead of overwriting summary.json.
            empty_dir = out_dir / "empty_replot"
            (empty_dir / "profiles").mkdir(parents=True)
            (empty_dir / "summary.json").write_text(json.dumps({"meta": meta, "profiles": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                study.main(["--output", str(empty_dir), "--replot-only"])

            # --replot-only with --profiles filters cleanly and refreshes ecdf CSVs + row counts.
            replot_dir = out_dir / "subset_replot"
            raw_dir = replot_dir / "profiles"
            raw_dir.mkdir(parents=True)
            (raw_dir / "full_buffer_seed42.json").write_text(json.dumps(row_fb), encoding="utf-8")
            (raw_dir / "legacy_unknown_seed42.json").write_text(json.dumps(unknown_row), encoding="utf-8")
            (replot_dir / "summary.json").write_text(json.dumps({"meta": meta, "profiles": []}), encoding="utf-8")
            rc = study.main(["--output", str(replot_dir), "--replot-only", "--profiles", "full_buffer"])
            self.assertEqual(rc, 0)
            refreshed = json.loads((replot_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual([p["key"] for p in refreshed["profiles"]], ["full_buffer"])
            self.assertEqual(refreshed["ecdf_ue_goodput_rows"], 2)
            self.assertEqual(refreshed["ecdf_file_upt_rows"], 0)
            self.assertTrue((replot_dir / "ecdf_ue_goodput.csv").is_file())

    def test_cli_validation_rejects_invalid_numeric_and_slot_arguments(self):
        bad_argvs = (
            ["--output", "out", "--seeds", "0"],
            ["--output", "out", "--seeds", "-1"],
            ["--output", "out", "--measure-slots", "0"],
            ["--output", "out", "--full-buffer-measure-slots", "0"],
            ["--output", "out", "--warmup-slots", "-1"],
            ["--output", "out", "--followup-slots", "-1"],
            ["--output", "out", "--users-per-sector", "0"],
            ["--output", "out", "--first-seed", "-1"],
            ["--output", "out", "--workers", "0"],
            ["--output", "out", "--torch-threads", "0"],
            ["--output", "out", "--alpha", "1.5"],
            ["--output", "out", "--alpha", "nan"],
            ["--output", "out", "--p0-dbm", "nan"],
            ["--output", "out", "--floor-probe-ms", "-1"],
            ["--output", "out", "--floor-probe-ms", "nan"],
        )
        for argv in bad_argvs:
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit) as ctx:
                    study.parse_args(argv)
                self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
