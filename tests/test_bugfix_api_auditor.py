"""Regression tests for public API, CLI, and reporting fixes (api-auditor)."""

import copy
from fractions import Fraction
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from sls.api import SimulationConfig, cli_main, preset_config
from sls.engine import save_json
from sls.reporting import (
    _as_numeric_float_array,
    _require_finite_real,
    _require_positive_finite,
    _strict_equal,
    _validate_path_syntax,
    case_name,
    load_seed_records,
    seed_payload_sha256,
    srs_quantile_changes,
    summarize_single_run,
)


def _make_seed(
    seed: int,
    ue_bits: list[int],
    *,
    srs: str | None = "ice",
    dmrs: str | None = "rce",
    seconds: float = 1.0,
    warmup_seconds: float | None = 0.5,
    signature: list | None = None,
    attempts: int | None = None,
    power_basis: str | None = None,
    power_capped: int | None = None,
    power_target_capped: int | None = None,
) -> dict:
    if attempts is None:
        attempts = len(ue_bits) if sum(ue_bits) > 0 else 0
    radio_counts = (
        [{"attempt": "initial", "mcs": 12, "rank": 1, "tbs_count": attempts, "nacks": 0}]
        if attempts > 0
        else []
    )
    case: dict = {
        "ue_bits": list(ue_bits),
        "radio_counts": radio_counts,
        "measurement_counts": {},
    }
    if power_basis is not None:
        case["power_statistics_basis"] = power_basis
    if power_capped is not None:
        case["measurement_counts"]["power_capped_attempts"] = power_capped
    if power_target_capped is not None:
        case["measurement_counts"]["power_target_capped_attempts"] = power_target_capped
    row: dict = {
        "seed": seed,
        "measurement_seconds": seconds,
        "runtime_seconds": 0.1,
        "drop_fingerprint_sha256": f"{seed:064x}",
        "cases": {"full_buffer": case},
    }
    if warmup_seconds is not None:
        row["warmup_seconds"] = warmup_seconds
    if srs is not None:
        row["srs_csi"] = srs
    if dmrs is not None:
        row["dmrs_csi"] = dmrs
    if signature is not None:
        row["signature"] = list(signature)
    elif srs is not None and dmrs is not None:
        row["signature"] = ["hash", 10, 20, "cpu", "exact", f"srs-{srs}", f"dmrs-{dmrs}"]
    else:
        row["signature"] = ["hash", 10, 20, "cpu", "exact"]
    row["payload_sha256"] = seed_payload_sha256(row)
    return row


class ApiAuditorRegressionTest(unittest.TestCase):
    def test_load_seed_records_accepts_partial_config_with_seed_signature_prefix(self):
        prefix = ["hash", 10, 20, "cpu", "exact"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Partial config with seed_signature_prefix and neither srs_csi nor dmrs_csi.
            for label, cfg_extra in (
                ("neither", {}),
                ("srs_only", {"srs_csi": "ice"}),
                ("dmrs_only", {"dmrs_csi": "rce"}),
            ):
                run_dir = root / f"partial_{label}"
                r42 = _make_seed(42, [1_000_000, 2_000_000], srs="ice", dmrs="rce")
                r43 = _make_seed(43, [1_500_000, 2_500_000], srs="ice", dmrs="rce")
                save_json(run_dir / "seeds" / "seed_42.json", r42)
                save_json(run_dir / "seeds" / "seed_43.json", r43)
                cfg = {"seed_first": 42, "seeds": 2, "seed_signature_prefix": prefix, **cfg_extra}
                save_json(run_dir / "configuration.json", cfg)
                with self.subTest(label=label):
                    loaded = load_seed_records(run_dir)
                    self.assertEqual([r["seed"] for r in loaded], [42, 43])
                    summary = summarize_single_run(loaded, config=cfg)
                    self.assertEqual((summary["srs_csi"], summary["dmrs_csi"]), ("ice", "rce"))

            # 2. Seed records without CSI tags match bare prefix directly.
            no_csi_dir = root / "no_csi"
            r_no_csi = _make_seed(42, [1_000_000, 2_000_000], srs=None, dmrs=None, signature=prefix)
            save_json(no_csi_dir / "seeds" / "seed_42.json", r_no_csi)
            save_json(
                no_csi_dir / "configuration.json",
                {"seed_first": 42, "seeds": 1, "seed_signature_prefix": prefix},
            )
            self.assertEqual([r["seed"] for r in load_seed_records(no_csi_dir)], [42])

            # 3. Tampered prefix or mismatched sibling CSI modes are still rejected.
            bad_dir = root / "bad_prefix"
            r_bad = _make_seed(
                42,
                [1_000_000, 2_000_000],
                srs="ice",
                dmrs="rce",
                signature=["other", 10, 20, "cpu", "exact", "srs-ice", "dmrs-rce"],
            )
            save_json(bad_dir / "seeds" / "seed_42.json", r_bad)
            save_json(
                bad_dir / "configuration.json",
                {"seed_first": 42, "seeds": 1, "seed_signature_prefix": prefix},
            )
            with self.assertRaises(ValueError):
                load_seed_records(bad_dir)

    def test_summarize_single_run_preserves_power_capped_attempts_with_zero_attempt_seeds(self):
        # 1. Multi-seed run where seed 43 has 0 emitted transmissions (matching engine.py output).
        s42 = _make_seed(
            42,
            [1_000_000, 2_000_000],
            attempts=10,
            power_basis="radiated_after_precoding",
            power_capped=3,
            power_target_capped=5,
        )
        s43_zero = _make_seed(
            43,
            [0, 0],
            attempts=0,
            power_basis="radiated_after_precoding",
            power_capped=None,
            power_target_capped=0,
        )
        mix = summarize_single_run([s42, s43_zero])
        self.assertEqual(mix["power_statistics_basis"], "radiated_after_precoding")
        self.assertEqual(mix["power_capped_attempts"], 3)
        self.assertAlmostEqual(mix["power_capped_fraction"], 0.3)
        self.assertEqual(mix["power_target_capped_attempts"], 5)
        self.assertAlmostEqual(mix["power_target_capped_fraction"], 0.5)
        json.dumps(mix, allow_nan=False)

        # 2. Single 0-attempt modern seed (and 0-UL-slot modern seed omitting both keys).
        zero_one = summarize_single_run([s43_zero])
        self.assertEqual(zero_one["power_capped_attempts"], 0)
        self.assertIsNone(zero_one["power_capped_fraction"])
        self.assertEqual(zero_one["power_target_capped_attempts"], 0)
        self.assertIsNone(zero_one["power_target_capped_fraction"])

        s44_no_ul = _make_seed(
            44,
            [0, 0],
            attempts=0,
            power_basis="radiated_after_precoding",
            power_capped=None,
            power_target_capped=None,
        )
        no_ul_sum = summarize_single_run([s44_no_ul])
        self.assertEqual(no_ul_sum["power_capped_attempts"], 0)
        self.assertIsNone(no_ul_sum["power_capped_fraction"])
        self.assertEqual(no_ul_sum["power_target_capped_attempts"], 0)
        self.assertIsNone(no_ul_sum["power_target_capped_fraction"])

        # 3. Backward compatibility: legacy records without power_statistics_basis still omit power keys.
        legacy_pos = _make_seed(42, [1_000_000, 2_000_000], attempts=4)
        legacy_zero = _make_seed(43, [0, 0], attempts=0)
        for rows in ([legacy_pos], [legacy_zero], [legacy_pos, legacy_zero]):
            summary = summarize_single_run(rows)
            self.assertNotIn("power_statistics_basis", summary)
            self.assertNotIn("power_capped_attempts", summary)
            self.assertNotIn("power_target_capped_attempts", summary)

        # 4. Never fabricate 0 for a seed with positive attempts that lacks power_capped_attempts.
        missing_on_pos = _make_seed(
            45,
            [1_000_000, 2_000_000],
            attempts=4,
            power_basis="radiated_after_precoding",
            power_capped=None,
            power_target_capped=2,
        )
        partial = summarize_single_run([s42, missing_on_pos])
        self.assertNotIn("power_capped_attempts", partial)
        self.assertEqual(partial["power_target_capped_attempts"], 7)

    def test_summarize_single_run_rejects_mismatched_measurement_and_warmup_seconds(self):
        s42 = _make_seed(42, [1_000_000, 2_000_000], seconds=1.0, warmup_seconds=0.5)
        s43_meas = _make_seed(43, [2_000_000, 4_000_000], seconds=2.0, warmup_seconds=0.5)
        s43_warm = _make_seed(43, [1_000_000, 2_000_000], seconds=1.0, warmup_seconds=1.0)
        s43_no_warm = _make_seed(43, [1_000_000, 2_000_000], seconds=1.0, warmup_seconds=None)

        with self.assertRaisesRegex(ValueError, "measurement_seconds"):
            summarize_single_run([s42, s43_meas])
        with self.assertRaisesRegex(ValueError, "warmup_seconds"):
            summarize_single_run([s42, s43_warm])
        with self.assertRaisesRegex(ValueError, "warmup_seconds"):
            summarize_single_run([s42, s43_no_warm])

    def test_windows_device_namespace_and_unc_share_path_validation(self):
        with patch.object(os, "name", "nt"):
            for bad_path in (
                r"\\.\CON",
                r"\\.\NUL",
                "//./NUL",
                r"\\.\PhysicalDrive0",
                r"\\?\CON",
                r"\\?\NUL",
                r"\\?\GLOBALROOT\Device\Harddisk0",
                r"\\?\UNC\server",
                r"\\?\UNC\\share\out",
                r"\\?\UNC\server\CON\out",
                r"\\server\CON\out",
                r"\\server\share*\out",
            ):
                with self.subTest(bad_path=bad_path), self.assertRaises(ValueError):
                    _validate_path_syntax(bad_path)

            for good_path in (
                r"C:\tmp\out",
                r"\\?\C:\tmp\out",
                r"\\server\share\out",
                r"\\?\UNC\server\share\out",
            ):
                with self.subTest(good_path=good_path):
                    _validate_path_syntax(good_path)

    def test_api_and_reporting_validation_raise_value_error_not_overflow_type_or_key_error(self):
        huge = 10**400
        with self.assertRaises(ValueError):
            SimulationConfig(device="cpu", p0_dbm=huge)
        with self.assertRaises(ValueError):
            SimulationConfig(device="cpu", floor_probe_ms=huge)
        with self.assertRaises(ValueError):
            SimulationConfig(device="cpu", traffic_modes=(["full_buffer"],))
        with self.assertRaises(ValueError):
            preset_config(["smoke"])

        with self.assertRaises(ValueError):
            _require_finite_real(huge, "x")
        with self.assertRaises(ValueError):
            _require_positive_finite(huge, "x")
        with self.assertRaises(ValueError):
            _as_numeric_float_array([huge], "x")
        self.assertFalse(_strict_equal(Fraction(huge, 1), 1.0))
        self.assertTrue(_strict_equal(Fraction(huge, 1), Fraction(huge, 1)))

        base = _make_seed(42, [1_000_000, 2_000_000])
        bad_rt = copy.deepcopy(base)
        bad_rt["runtime_seconds"] = huge
        with self.assertRaisesRegex(ValueError, "runtime_seconds"):
            summarize_single_run([bad_rt])

        bad_ref = copy.deepcopy(base)
        bad_ref["cases"]["full_buffer"]["measurement_counts"]["occupied_cell_band_slots"] = 1
        bad_ref["cases"]["full_buffer"]["interference"] = {"mu_reference": [[huge, 1.0, 2.0, 3.0]]}
        with self.assertRaises(ValueError):
            summarize_single_run([bad_ref])

        srs_huge = copy.deepcopy(base)
        srs_huge["cases"]["full_buffer"]["interference"] = {
            "srs_estimation": {
                "reports": 2,
                "power_capped_reports": 0,
                "ue_ls_nmse_db": [huge, -5.0],
                "ue_nmse_db": [-10.0, huge],
                "ue_foreign_ls_nmse_db": [-20.0],
            }
        }
        srs_sum = summarize_single_run([srs_huge])["srs_estimation"]
        self.assertEqual(srs_sum["ues"], 1)

        with self.assertRaises(ValueError):
            srs_quantile_changes([])
        with self.assertRaises(ValueError):
            srs_quantile_changes({case_name("ice", "ice"): np.array([[1.0, 2.0]])})

    def test_cli_report_only_treats_partial_sweep_dir_as_sweep(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            partial = root / "partial_sweep"
            (partial / case_name("ice", "ice")).mkdir(parents=True)
            (partial / case_name("ice", "rce")).mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                cli_main(["--report-only", "--output", str(partial)])

            # Mixed single + partial sweep layout is still rejected with a clear layout ValueError.
            mixed = root / "mixed_partial"
            (mixed / "seeds").mkdir(parents=True)
            (mixed / case_name("ice", "ice")).mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "sweep"):
                cli_main(["--report-only", "--output", str(mixed)])


if __name__ == "__main__":
    unittest.main()
