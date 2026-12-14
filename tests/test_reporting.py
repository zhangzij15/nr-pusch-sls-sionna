"""Tests for sls.reporting: checksums, ECDF verification, bootstrap CIs, and edge cases."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from sls.engine import save_json
from sls.reporting import (
    CSI_MODES,
    case_name,
    ecdf_quantiles,
    load_seed_records,
    paired_bootstrap_change,
    parameter_text,
    power_signature,
    read_seed,
    save_csi_report,
    save_single_report,
    seed_payload_sha256,
    srs_quantile_changes,
    step_points,
    summarize_csi_sweep,
    summarize_single_run,
    verify_saved_ecdf,
)


def _make_seed_record(
    seed: int,
    ue_bits: list[int],
    *,
    srs: str = "ice",
    dmrs: str = "ice",
    seconds: float = 1.0,
    with_ftp3: bool = False,
    with_diagnostics: bool = False,
    signature: list | None = None,
    fingerprint: str | None = None,
) -> dict:
    n = len(ue_bits)
    total_bits = sum(ue_bits)
    radio_counts = (
        [
            {"attempt": "initial", "mcs": 12, "rank": 1, "tbs_count": n, "nacks": 1},
            {"attempt": "retry", "mcs": 12, "rank": 2, "tbs_count": 1, "nacks": 0},
        ]
        if total_bits > 0
        else []
    )
    case = {
        "ue_bits": list(ue_bits),
        "radio_counts": radio_counts,
        "ue_attempt_rank_counts": [[1, 1 if i == 0 else 0, 0, 0] for i in range(n)] if total_bits > 0 else [[0] * 4] * n,
    }
    if with_diagnostics:
        case["measurement_counts"] = {
            "occupied_cell_band_slots": 10,
            "mu_shared_cell_band_slots": 4,
            "mu_shared_ue_attempts": 8,
            "used_prb_slots": 650,
        }
        case["same_grant_forecast_error"] = {
            "total_layer_frequency_points": 4,
            "previous_su": {"points": 4, "mean_abs_db": 5.0, "signed_p5_p50_p95_db": [1.0, 4.0, 8.0]},
            "matched_mu": {"points": 4, "mean_abs_db": 2.0, "signed_p5_p50_p95_db": [-1.0, 0.5, 3.0]},
        }
        case["interference"] = {
            "ruu_matrix_count": 20,
            "mu_reference": [[15.0, 13.5, 12.0, 11.0], [10.0, 9.0, 8.0, 7.0]],
            "mu_oracle": [
                {"receiver_rate": 4.0, "precoder_logdet": 4.5, "optimal_logdet": 5.0, "semiunitarity_error": 1e-7}
            ],
            "srs_estimation": {
                "reports": n * 2,
                "power_capped_reports": 1,
                "ue_ls_nmse_db": [-5.0] * n,
                "ue_nmse_db": [-10.0] * n,
                "ue_foreign_ls_nmse_db": [-20.0] * n,
            },
        }
    cases = {"full_buffer": case}
    if with_ftp3:
        cases["ftp3"] = {
            "ue_bits": [b // 2 for b in ue_bits],
            "ue_arrived_bits": [max(b, 1000) for b in ue_bits],
            "radio_counts": copy.deepcopy(radio_counts),
        }
    row = {
        "seed": seed,
        "measurement_seconds": seconds,
        "warmup_seconds": 0.5,
        "srs_csi": srs,
        "dmrs_csi": dmrs,
        "srs_model": "pilot_ls",
        "runtime_seconds": 0.25,
        "drop_fingerprint_sha256": fingerprint or f"{seed:064x}",
        "signature": signature if signature is not None else ["hash", 10, 20, "cpu", "exact", f"srs-{srs}", f"dmrs-{dmrs}"],
        "ue_metadata": {"speed_kmh": [3 if i % 2 == 0 else 30 for i in range(n)]},
        "cases": cases,
    }
    row["payload_sha256"] = seed_payload_sha256(row)
    return row


def _strict_json_load(path: Path):
    def reject_nonfinite(token):
        raise ValueError(f"Non-finite JSON constant: {token}")

    return json.loads(path.read_text(encoding="utf8"), parse_constant=reject_nonfinite)


class ReportingTest(unittest.TestCase):
    def test_parameter_text_and_power_signature_normalize_negative_zero(self):
        self.assertEqual(parameter_text(-0.0), "0")
        self.assertEqual(parameter_text(0.0), "0")
        self.assertEqual(parameter_text(0), "0")
        self.assertEqual(parameter_text(-96.0), "-96")
        self.assertEqual(parameter_text(17.00000001), "17.00000001")
        self.assertEqual(power_signature(-0.0, 5.0), "power=0,nf=5")
        self.assertEqual(power_signature(17.0, -0.0), "power=17,nf=0")
        self.assertEqual(power_signature(-0.0, -0.0), "power=0,nf=0")
        self.assertEqual(power_signature(-0.0, 5.0), power_signature(0.0, 5.0))

    def test_seed_checksum_read_and_load_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            seeds_dir = run_dir / "seeds"
            seeds_dir.mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                load_seed_records(run_dir)

            r42 = _make_seed_record(42, [0, 1_000_000, 2_000_000])
            r43 = _make_seed_record(43, [500_000, 1_500_000, 3_000_000])
            save_json(seeds_dir / "seed_42.json", r42)
            save_json(seeds_dir / "seed_43.json", r43)
            # Without configuration.json, loads all sorted seeds.
            loaded = load_seed_records(run_dir)
            self.assertEqual([r["seed"] for r in loaded], [42, 43])

            # With matching configuration.json, verifies signatures.
            cfg = {
                "seed_first": 42,
                "seeds": 2,
                "simulation_sha256": "hash",
                "warmup_slots": 10,
                "measurement_slots": 20,
                "device": "cpu",
                "channel_model": "exact",
                "srs_csi": "ice",
                "dmrs_csi": "ice",
                "seed_signature_prefix": ["hash", 10, 20, "cpu", "exact"],
            }
            save_json(run_dir / "configuration.json", cfg)
            self.assertEqual([r["seed"] for r in load_seed_records(run_dir)], [42, 43])

            # Signature mismatch must fail.
            bad_cfg = dict(cfg, srs_csi="rce")
            save_json(run_dir / "configuration.json", bad_cfg)
            with self.assertRaises(ValueError):
                load_seed_records(run_dir)

            # Tampered checksum and non-dict payload must fail in read_seed.
            tampered = copy.deepcopy(r42)
            tampered["cases"]["full_buffer"]["ue_bits"][0] = 99
            bad_path = seeds_dir / "bad.json"
            bad_path.write_text(json.dumps(tampered), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_seed(bad_path)
            bad_path.write_text("[1, 2, 3]", encoding="utf8")
            with self.assertRaises(ValueError):
                read_seed(bad_path)

    def test_step_points_and_ecdf_quantiles_edge_cases(self):
        x, c = step_points([])
        self.assertEqual((x.size, c.size), (0, 0))
        q_empty = ecdf_quantiles([])
        self.assertTrue(all(v is None for v in q_empty.values()))

        rates = [0.0, 0.0, 1.0, 2.0, 5.0]
        x, c = step_points(rates)
        np.testing.assert_array_equal(x, [0.0, 1.0, 2.0, 5.0])
        np.testing.assert_array_equal(c, [2, 3, 4, 5])
        q = ecdf_quantiles(rates, (0.05, 0.50, 0.95))
        self.assertEqual(q, {"p5": 0.0, "p50": 1.0, "p95": 5.0})

        with self.assertRaises(ValueError):
            step_points([1.0, float("nan")])
        with self.assertRaises(ValueError):
            ecdf_quantiles([1.0, float("inf")])

    def test_summarize_single_run_with_diagnostics_and_zero_tx_case(self):
        r42 = _make_seed_record(42, [0, 2_000_000, 4_000_000, 6_000_000], with_diagnostics=True)
        r43 = _make_seed_record(43, [1_000_000, 3_000_000, 5_000_000, 7_000_000], with_diagnostics=True)
        summary = summarize_single_run([r43, r42])
        self.assertEqual(summary["seeds"], [42, 43])
        self.assertEqual(summary["ues"], 8)
        self.assertEqual(summary["zero_rate_ues"], 1)
        self.assertAlmostEqual(summary["system_mbps"], 14.0)
        self.assertEqual(set(summary["speed_groups"]), {"3", "30"})
        self.assertIn("mu_scheduling", summary)
        self.assertIn("same_grant_forecast_error", summary)
        self.assertIn("same_grant_oracle", summary)
        self.assertTrue(summary["same_grant_oracle"]["all_bounds_satisfied"])
        self.assertIn("srs_estimation", summary)

        # Zero-throughput / zero-attempt record must yield clean None denominators and no NaNs.
        zero_row = _make_seed_record(42, [0, 0, 0, 0])
        zero_sum = summarize_single_run([zero_row])
        self.assertEqual(zero_sum["system_mbps"], 0.0)
        self.assertEqual(zero_sum["zero_rate_ues"], 4)
        self.assertIsNone(zero_sum["initial_bler"])
        self.assertIsNone(zero_sum["all_attempt_bler"])
        self.assertIsNone(zero_sum["mean_initial_mcs"])
        json.dumps(zero_sum, allow_nan=False)

        with self.assertRaises(ValueError):
            summarize_single_run([])
        with self.assertRaises(ValueError):
            summarize_single_run([r42, r42])

    def test_paired_bootstrap_and_srs_quantile_changes_one_seed_multi_seed_and_zero_base(self):
        # 1-seed positive case.
        one = paired_bootstrap_change([10.0], [11.0], seeds=[42])
        self.assertAlmostEqual(one["delta_mbps"], 1.0)
        self.assertEqual(one["delta_95ci_mbps"], [1.0, 1.0])
        self.assertAlmostEqual(one["change"], 0.1)
        self.assertEqual(one["change_95ci"], [one["change"], one["change"]])

        # 1-seed zero-baseline case: relative change is None, delta is finite.
        one_zero = paired_bootstrap_change([0.0], [2.0], seeds=[42])
        self.assertEqual(one_zero["delta_mbps"], 2.0)
        self.assertIsNone(one_zero["change"])
        self.assertIsNone(one_zero["change_95ci"])
        json.dumps(one_zero, allow_nan=False)

        # Multi-seed positive case.
        multi = paired_bootstrap_change([10.0, 20.0, 30.0], [12.0, 22.0, 33.0], seeds=[42, 43, 44], draws=500)
        self.assertLessEqual(multi["change_95ci"][0], multi["change"])
        self.assertGreaterEqual(multi["change_95ci"][1], multi["change"])

        # Multi-seed with a zero-throughput baseline drop: change_95ci is None if any bootstrap sample hits 0.
        mixed_zero = paired_bootstrap_change([0.0, 0.0], [1.0, 2.0], seeds=[42, 43], draws=200)
        self.assertIsNone(mixed_zero["change"])
        self.assertIsNone(mixed_zero["change_95ci"])
        json.dumps(mixed_zero, allow_nan=False)

        # SRS quantile changes: 1-seed with zero P5, and 2-seed normal.
        curves_1 = {
            case_name("ice", "ice"): np.array([[0.0, 1.0, 2.0, 3.0]]),
            case_name("rce", "ice"): np.array([[0.0, 1.5, 2.5, 3.5]]),
            case_name("ice", "rce"): np.array([[0.0, 0.0, 0.0, 0.0]]),
            case_name("rce", "rce"): np.array([[0.0, 0.0, 0.0, 0.0]]),
        }
        q1 = srs_quantile_changes(curves_1, seeds=[42])
        self.assertIsNone(q1["ice"]["p5"]["change"])
        self.assertEqual(q1["ice"]["p5"]["delta_mbps"], 0.0)
        self.assertIsNone(q1["rce"]["p95"]["change"])
        json.dumps(q1, allow_nan=False)

        curves_2 = {
            case_name("ice", "ice"): np.array([[1.0, 2.0, 3.0, 4.0], [1.2, 2.2, 3.2, 4.2]]),
            case_name("rce", "ice"): np.array([[0.8, 2.0, 3.1, 4.3], [1.0, 2.1, 3.3, 4.4]]),
            case_name("ice", "rce"): np.array([[0.5, 1.5, 2.5, 3.5], [0.6, 1.6, 2.6, 3.6]]),
            case_name("rce", "rce"): np.array([[0.4, 1.4, 2.5, 3.6], [0.5, 1.5, 2.6, 3.7]]),
        }
        q2 = srs_quantile_changes(curves_2, seeds=[42, 43], draws=400)
        self.assertIsNotNone(q2["ice"]["p50"]["change_95ci"])
        json.dumps(q2, allow_nan=False)

    def test_save_single_and_csi_reports_verify_ecdf_and_reject_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Dual-traffic single report (full_buffer + ftp3).
            single_dir = root / "single"
            r_dual = _make_seed_record(42, [0, 2_000_000, 4_000_000, 6_000_000], with_ftp3=True)
            save_json(single_dir / "seeds" / "seed_42.json", r_dual)
            single_sum = save_single_report(single_dir)
            self.assertIn("ftp3", single_sum)
            self.assertGreater(single_sum["ecdf_steps_verified"], 0)
            self.assertTrue((single_dir / "ue_thp_cdf.png").read_bytes().startswith(b"\x89PNG"))
            _strict_json_load(single_dir / "summary.json")

            # 2-seed 4-mode CSI sweep report + ECDF verification + tamper checks.
            sweep_dir = root / "sweep"
            offsets = {("ice", "ice"): 0, ("ice", "rce"): -200_000, ("rce", "ice"): 100_000, ("rce", "rce"): -100_000}
            for srs, dmrs in CSI_MODES:
                mdir = sweep_dir / case_name(srs, dmrs)
                for seed in (42, 43):
                    base_bits = [0, 1_000_000 + seed * 1000, 3_000_000, 5_000_000]
                    bits = [max(0, b + offsets[(srs, dmrs)]) for b in base_bits]
                    row = _make_seed_record(seed, bits, srs=srs, dmrs=dmrs, with_diagnostics=(srs == "rce"))
                    save_json(mdir / "seeds" / f"seed_{seed}.json", row)

            data, curves = summarize_csi_sweep(sweep_dir)
            self.assertEqual(data["seeds"], [42, 43])
            report = save_csi_report(sweep_dir)
            self.assertGreater(report["ecdf_steps_verified"], 0)
            self.assertEqual(verify_saved_ecdf(sweep_dir, curves), report["ecdf_steps_verified"])
            self.assertTrue((sweep_dir / "ue_thp_cdf.png").read_bytes().startswith(b"\x89PNG"))
            self.assertTrue((sweep_dir / "README.md").is_file())
            _strict_json_load(sweep_dir / "summary.json")

            # Tampering with CSV ECDF must fail verify_saved_ecdf.
            csv_path = sweep_dir / "ue_thp_ecdf.csv"
            original_csv = csv_path.read_text(encoding="utf8")
            csv_path.write_text(original_csv + "rce,rce,99.0,8,8,1.0\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "trailing rows"):
                verify_saved_ecdf(sweep_dir, curves)
            csv_path.write_text(original_csv, encoding="utf8")

            # Zero-throughput 1-seed 4-mode sweep must also write valid non-NaN artifacts.
            zero_sweep = root / "zero_sweep"
            for srs, dmrs in CSI_MODES:
                mdir = zero_sweep / case_name(srs, dmrs)
                save_json(mdir / "seeds" / "seed_42.json", _make_seed_record(42, [0, 0, 0, 0], srs=srs, dmrs=dmrs))
            zero_report = save_csi_report(zero_sweep)
            self.assertEqual(zero_report["ecdf_steps_verified"], 4)
            _strict_json_load(zero_sweep / "summary.json")

            # Unpaired channel drop fingerprint across modes must be rejected.
            bad_seed = _make_seed_record(42, [1_000_000] * 4, srs="rce", dmrs="rce", fingerprint="f" * 64)
            save_json(sweep_dir / case_name("rce", "rce") / "seeds" / "seed_42.json", bad_seed)
            with self.assertRaisesRegex(ValueError, "Unpaired channel drop fingerprint"):
                summarize_csi_sweep(sweep_dir)

    def test_double_dmrs_mu_pair_vs_total_mu_metrics_and_single_dmrs_compat(self):
        # Single-symbol DMRS (no mu_shared_groups_*): pair and mu fractions stay equal and backward compatible.
        r1 = _make_seed_record(42, [1_000_000, 2_000_000, 3_000_000, 4_000_000], with_diagnostics=True)
        mu1 = summarize_single_run([r1])["mu_scheduling"]
        self.assertAlmostEqual(mu1["simultaneous_pair_fraction"], 4 / 10)
        self.assertAlmostEqual(mu1["simultaneous_mu_fraction"], 4 / 10)
        self.assertEqual(mu1["paired_ue_attempts"], 8)
        self.assertEqual(mu1["shared_ue_attempts"], 8)
        self.assertNotIn("shared_grants_by_ue_count", mu1)

        # Double-symbol DMRS (2/3/4-UE shared groups): pair metrics count strictly 2-UE pairs,
        # while simultaneous_mu_fraction / shared_ue_attempts count all 2-4 UE MU grants.
        r2 = _make_seed_record(42, [1_000_000, 2_000_000, 3_000_000, 4_000_000], with_diagnostics=True)
        r2["cases"]["full_buffer"]["measurement_counts"].update(
            {
                "occupied_cell_band_slots": 100,
                "mu_shared_cell_band_slots": 60,
                "mu_shared_groups_2": 40,
                "mu_shared_groups_3": 15,
                "mu_shared_groups_4": 5,
                "mu_shared_ue_attempts": 2 * 40 + 3 * 15 + 4 * 5,
            }
        )
        r2["cases"]["full_buffer"]["ue_attempt_rank_counts"] = [[50, 0, 0, 0], [50, 0, 0, 0], [50, 0, 0, 0], [50, 0, 0, 0]]
        r2["payload_sha256"] = seed_payload_sha256(r2)
        mu2 = summarize_single_run([r2])["mu_scheduling"]
        self.assertAlmostEqual(mu2["simultaneous_pair_fraction"], 0.40)
        self.assertAlmostEqual(mu2["simultaneous_mu_fraction"], 0.60)
        self.assertEqual(mu2["paired_ue_attempts"], 80)
        self.assertAlmostEqual(mu2["paired_ue_attempt_fraction"], 80 / 200)
        self.assertEqual(mu2["shared_ue_attempts"], 145)
        self.assertAlmostEqual(mu2["shared_ue_attempt_fraction"], 145 / 200)
        self.assertEqual(mu2["shared_grants_by_ue_count"], {"2": 40, "3": 15, "4": 5})

    def test_csi_sweep_embeds_ftp3_summary_when_all_modes_include_ftp3(self):
        with tempfile.TemporaryDirectory() as tmp:
            sweep_dir = Path(tmp) / "dual_sweep"
            for srs, dmrs in CSI_MODES:
                mdir = sweep_dir / case_name(srs, dmrs)
                for seed in (42, 43):
                    row = _make_seed_record(
                        seed, [500_000, 1_500_000, 2_500_000, 3_500_000], srs=srs, dmrs=dmrs, with_ftp3=True
                    )
                    save_json(mdir / "seeds" / f"seed_{seed}.json", row)
            report = save_csi_report(sweep_dir)
            self.assertIn("ftp3", report)
            self.assertEqual(report["ftp3"]["traffic"], "ftp3")
            self.assertEqual(set(report["ftp3"]["cases"]), {case_name(*m) for m in CSI_MODES})
            self.assertEqual(len(report["ftp3"]["paired_system_goodput_changes"]), 4)
            self.assertIn("rce", report["ftp3"]["srs_quantile_changes"])
            saved = _strict_json_load(sweep_dir / "summary.json")
            self.assertIn("ftp3", saved)

            # Full-buffer-only sweep must omit top-level "ftp3".
            fb_dir = Path(tmp) / "fb_sweep"
            for srs, dmrs in CSI_MODES:
                mdir = fb_dir / case_name(srs, dmrs)
                save_json(
                    mdir / "seeds" / "seed_42.json",
                    _make_seed_record(42, [500_000, 1_500_000, 2_500_000, 3_500_000], srs=srs, dmrs=dmrs),
                )
            fb_report = save_csi_report(fb_dir)
            self.assertNotIn("ftp3", fb_report)

    def test_summarize_single_run_surfaces_power_basis_and_target_capped_backward_compat(self):
        # Legacy records without power_statistics_basis or power_target_capped_attempts omit those keys.
        legacy = _make_seed_record(42, [1_000_000, 2_000_000, 3_000_000, 4_000_000], with_diagnostics=True)
        legacy_sum = summarize_single_run([legacy])
        self.assertNotIn("power_statistics_basis", legacy_sum)
        self.assertNotIn("power_capped_attempts", legacy_sum)
        self.assertNotIn("power_target_capped_attempts", legacy_sum)
        self.assertNotIn("power_target_capped_fraction", legacy_sum)

        # Modern records surface power_statistics_basis, power_capped_*, and power_target_capped_*.
        r42 = _make_seed_record(42, [1_000_000, 2_000_000, 3_000_000, 4_000_000], with_diagnostics=True)
        r43 = _make_seed_record(43, [1_000_000, 2_000_000, 3_000_000, 4_000_000], with_diagnostics=True)
        for row, rad_cap, tgt_cap in ((r42, 1, 3), (r43, 2, 4)):
            fb = row["cases"]["full_buffer"]
            fb["power_statistics_basis"] = "radiated_after_precoding"
            fb["measurement_counts"]["power_capped_attempts"] = rad_cap
            fb["measurement_counts"]["power_target_capped_attempts"] = tgt_cap
            row["payload_sha256"] = seed_payload_sha256(row)

        summary = summarize_single_run([r42, r43])
        # Each seed has 4 initial + 1 retry = 5 all_attempts -> 10 total across 2 seeds.
        self.assertEqual(summary["power_statistics_basis"], "radiated_after_precoding")
        self.assertEqual(summary["power_capped_attempts"], 3)
        self.assertAlmostEqual(summary["power_capped_fraction"], 0.3)
        self.assertEqual(summary["power_target_capped_attempts"], 7)
        self.assertAlmostEqual(summary["power_target_capped_fraction"], 0.7)
        json.dumps(summary, allow_nan=False)

        # Zero-attempt record produces None fractions and finite JSON.
        zero_row = _make_seed_record(42, [0, 0, 0, 0])
        zero_fb = zero_row["cases"]["full_buffer"]
        zero_fb["power_statistics_basis"] = "radiated_after_precoding"
        zero_fb["measurement_counts"] = {"power_capped_attempts": 0, "power_target_capped_attempts": 0}
        zero_row["payload_sha256"] = seed_payload_sha256(zero_row)
        zero_sum = summarize_single_run([zero_row])
        self.assertEqual(zero_sum["power_statistics_basis"], "radiated_after_precoding")
        self.assertEqual(zero_sum["power_target_capped_attempts"], 0)
        self.assertIsNone(zero_sum["power_target_capped_fraction"])
        json.dumps(zero_sum, allow_nan=False)

        # Conflicting power_statistics_basis across seeds raises ValueError.
        r43_bad = copy.deepcopy(r43)
        r43_bad["cases"]["full_buffer"]["power_statistics_basis"] = "open_loop_target"
        with self.assertRaisesRegex(ValueError, "power_statistics_basis"):
            summarize_single_run([r42, r43_bad])

    def test_api_codebook_validation_alignment_and_candidate_tpmis_prewarm(self):
        import torch
        from sls.api import SimulationConfig, _prewarm_device_caches, preset_config
        from sls.r19_ul_codebook import _cached_candidate_tpmis, candidate_tpmis

        # Validation aligns with validate_codebook_config (rejects mode1 + fullyAndPartialAndNonCoherent first).
        with self.assertRaisesRegex(ValueError, "3GPP TS 38.212"):
            SimulationConfig(
                device="cpu",
                precoding="codebook",
                codebook_subset="fullyAndPartialAndNonCoherent",
                full_power_mode="mode1",
            )
        with self.assertRaisesRegex(ValueError, "3GPP TS 38.212"):
            SimulationConfig(device="cpu", precoding="svd", full_power_mode="mode1")

        # _prewarm_device_caches warms _cached_candidate_tpmis for all ranks 1..4 when precoding == "codebook".
        _cached_candidate_tpmis.cache_clear()
        cfg = preset_config("high_fidelity", device="cpu")
        _prewarm_device_caches(object(), cfg, 21)
        for rank in (1, 2, 3, 4):
            before_hits = _cached_candidate_tpmis.cache_info().hits
            candidate_tpmis(rank, subset=cfg.codebook_subset, full_power_mode=cfg.full_power_mode, device=torch.device("cpu"))
            self.assertEqual(_cached_candidate_tpmis.cache_info().hits, before_hits + 1)


if __name__ == "__main__":
    unittest.main()
