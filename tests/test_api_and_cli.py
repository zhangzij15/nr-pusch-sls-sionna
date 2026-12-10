"""Tests for the high-level SimulationConfig API, presets, caching, and CLI."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from sls import (
    CSI_MODES,
    PRESETS,
    SimulationConfig,
    case_name,
    cli_main,
    preset_config,
    resolve_device,
    run_csi_sweep,
    run_simulation,
)
from sls.engine import resumable_seed


REPO_ROOT = Path(__file__).resolve().parents[1]


class ApiAndCliTest(unittest.TestCase):
    def test_resolve_device_normalizes_auto_and_bare_cuda(self):
        self.assertEqual(resolve_device("cpu"), "cpu")
        self.assertEqual(resolve_device("  cpu "), "cpu")
        self.assertEqual(resolve_device("cuda"), "cuda:0")
        self.assertEqual(resolve_device("cuda:0"), "cuda:0")
        self.assertEqual(resolve_device("cuda:2"), "cuda:2")
        with patch.object(torch.cuda, "is_available", return_value=True):
            self.assertEqual(resolve_device("auto"), "cuda:0")
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(resolve_device("auto"), "cpu")
        for bad in ("", "   ", "tpu", "cuda:-1", "cuda:abc", "mps", 0, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_device(bad)

    def test_simulation_config_validation_and_properties(self):
        cfg = SimulationConfig(device="cpu", first_seed=10, seeds=3, floor_probe_ms=400.0)
        self.assertTrue(cfg.only_full)
        self.assertEqual(list(cfg.seed_range), [10, 11, 12])
        self.assertEqual(cfg.probe_slots, 800)
        self.assertEqual(cfg.network_config().users_per_sector, 10)

        dual = SimulationConfig(
            device="cpu",
            traffic_modes=("ftp3", "full_buffer"),
            floor_probe_ms=None,
            trace_slots=0,
        )
        self.assertEqual(dual.traffic_modes, ("full_buffer", "ftp3"))
        self.assertFalse(dual.only_full)
        self.assertIsNone(dual.probe_slots)

        invalid_kwargs = [
            dict(seeds=0),
            dict(first_seed=-1),
            dict(first_seed=2**64 - 1, seeds=2),
            dict(warmup_slots=-1),
            dict(measurement_slots=0),
            dict(trace_slots=-5),
            dict(trace_slots=7, warmup_slots=10),
            dict(trace_slots=10, warmup_slots=7),
            dict(floor_probe_ms=-1.0),
            dict(floor_probe_ms=float("nan")),
            dict(channel_model="rayleigh"),
            dict(srs_csi="exact"),
            dict(dmrs_csi="noisy"),
            dict(srs_model="ideal"),
            dict(dmrs_model="mmse"),
            dict(mu_prediction="oracle"),
            dict(rank_policy="snr"),
            dict(min_mcs=1),
            dict(min_mcs=False),
            dict(users_per_sector=True),
            dict(p0_dbm=float("inf")),
            dict(mu_irc="yes"),
            dict(traffic_modes="full_buffer"),
            dict(traffic_modes=("ftp3",)),
            dict(traffic_modes=("full_buffer", "full_buffer")),
            dict(outdoor_only=False, outdoor_mixed_speeds=True),
            dict(pf_admission=False, rank1_rescue=True, mu_irc=False, mu_prediction="single_user"),
            dict(channel_model="four-group", srs_model="pilot_ls", mu_irc=False, mu_prediction="single_user"),
            dict(mu_irc=True, dmrs_model="legacy_ls", mu_prediction="single_user"),
            dict(mu_irc=True, rank_policy="headroom", mu_prediction="single_user"),
            dict(mu_irc=False, mu_prediction="receiver"),
            dict(mu_irc=True, srs_model="fixed_nmse", mu_prediction="receiver"),
            dict(dmrs_symbols=3),
            dict(dmrs_symbols=2, mu_irc=False, mu_prediction="single_user"),
            dict(precoding="zf"),
            dict(precoding="svd", codebook_subset="nonCoherent"),
            dict(precoding="svd", full_power_mode="mode1"),
            dict(precoding="codebook", codebook_subset="unknown"),
            dict(precoding="codebook", full_power_mode="mode2"),
            dict(ruu_mode="quadratic"),
            dict(ruu_mode="linear", mu_irc=False, mu_prediction="single_user"),
        ]
        for kwargs in invalid_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SimulationConfig(device="cpu", **kwargs)

    def test_presets_and_preset_config_overrides(self):
        self.assertEqual(set(PRESETS), {"smoke", "quick", "outdoor_4mode", "mixed_210ue", "high_fidelity"})
        smoke = preset_config("smoke", device="cpu", seeds=2, only_full=False)
        self.assertEqual(smoke.seeds, 2)
        self.assertEqual(smoke.traffic_modes, ("full_buffer", "ftp3"))
        self.assertFalse(smoke.only_full)
        self.assertEqual(PRESETS["outdoor_4mode"].seeds, 10)
        self.assertEqual(PRESETS["outdoor_4mode"].users_per_sector, 10)
        self.assertEqual(PRESETS["mixed_210ue"].traffic_modes, ("full_buffer", "ftp3"))
        hifi = PRESETS["high_fidelity"]
        self.assertEqual(
            (hifi.dmrs_symbols, hifi.ruu_mode, hifi.precoding, hifi.codebook_subset, hifi.full_power_mode),
            (2, "linear", "codebook", "partialAndNonCoherent", "mode1"),
        )
        self.assertEqual(hifi.network_config().re_per_prb, 144)
        with self.assertRaises(ValueError):
            preset_config("nonexistent_preset")
        with self.assertRaises(ValueError):
            preset_config("smoke", only_full=True, traffic_modes=("full_buffer",))

    def test_run_simulation_resume_cache_hit_and_mismatch_rejection(self):
        dev = resolve_device("auto")
        cfg = preset_config("smoke", device=dev, warmup_slots=5, measurement_slots=10, srs_csi="rce", dmrs_csi="rce")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "single_run"
            first = run_simulation(cfg, out, resume=True, generate_report=True, verbose=False)
            self.assertEqual(len(first["records"]), 1)
            for fname in ("configuration.json", "summary.json", "ue_thp_ecdf.csv", "ue_thp_cdf.png", "README.md"):
                self.assertTrue((out / fname).is_file(), msg=f"missing {fname}")
            seed_file = out / "seeds" / "seed_42.json"
            self.assertTrue(seed_file.is_file())
            self.assertTrue((out / "ue_thp_cdf.png").read_bytes().startswith(b"\x89PNG"))

            # Identical resume run must reuse cached seed without invoking simulate().
            with patch("sls.api.simulate", side_effect=AssertionError("expected cache hit")):
                second = run_simulation(cfg, out, resume=True, generate_report=True, verbose=False)
            self.assertEqual(
                second["records"][0]["cases"]["full_buffer"]["ue_bits"],
                first["records"][0]["cases"]["full_buffer"]["ue_bits"],
            )

            # Tampering with payload_sha256 must invalidate resumable_seed.
            tampered = json.loads(seed_file.read_text(encoding="utf8"))
            tampered["cases"]["full_buffer"]["ue_bits"][0] += 1
            seed_file.write_text(json.dumps(tampered), encoding="utf8")
            self.assertIsNone(
                resumable_seed(
                    seed_file,
                    42,
                    tampered["signature"],
                    "rce",
                    "rce",
                    "pilot_ls",
                    only_full=True,
                    num_users=cfg.network_config().num_users,
                )
            )
            # Changed radio config (p0_dbm) must miss cache and re-simulate cleanly.
            alt_cfg = preset_config(
                "smoke", device=dev, warmup_slots=5, measurement_slots=10, p0_dbm=-92.0, srs_csi="rce", dmrs_csi="rce"
            )
            recomputed = run_simulation(alt_cfg, out, resume=True, generate_report=False, verbose=False)
            self.assertEqual(recomputed["configuration"]["network"]["p0_dbm"], -92.0)

    def test_run_csi_sweep_smoke_and_report_only_cli(self):
        dev = resolve_device("auto")
        cfg = preset_config("smoke", device=dev, warmup_slots=5, measurement_slots=10)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sweep"
            result = run_csi_sweep(cfg, out, resume=True, generate_report=True, verbose=False)
            self.assertEqual(set(result["modes"]), {case_name(*m) for m in CSI_MODES})
            for fname in ("ue_thp_cdf.png", "ue_thp_ecdf.csv", "summary.json", "README.md"):
                self.assertTrue((out / fname).is_file(), msg=f"missing top-level {fname}")
            fps = set()
            for srs, dmrs in CSI_MODES:
                mdir = out / case_name(srs, dmrs)
                self.assertTrue((mdir / "configuration.json").is_file())
                self.assertTrue((mdir / "seeds" / "seed_42.json").is_file())
                self.assertTrue((mdir / "summary.json").is_file())
                seed_data = json.loads((mdir / "seeds" / "seed_42.json").read_text(encoding="utf8"))
                fps.add(seed_data["drop_fingerprint_sha256"])
            self.assertEqual(len(fps), 1, "All 4 CSI modes must share the exact same channel drop fingerprint")
            summary = json.loads((out / "summary.json").read_text(encoding="utf8"))
            self.assertGreater(summary["ecdf_steps_verified"], 0)
            self.assertEqual(len(summary["paired_system_goodput_changes"]), 4)

            # Regenerate reports via --report-only for both 4-mode sweep and single-mode subdir.
            (out / "README.md").unlink()
            self.assertEqual(cli_main(["--report-only", "--output", str(out)]), 0)
            self.assertTrue((out / "README.md").is_file())
            single_dir = out / case_name("ice", "ice")
            (single_dir / "README.md").unlink()
            self.assertEqual(cli_main(["--report-only", "--output", str(single_dir)]), 0)
            self.assertTrue((single_dir / "README.md").is_file())

    def test_cli_entrypoints_flags_and_error_handling(self):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        help_proc = subprocess.run(
            [sys.executable, "-B", "-m", "sls", "--help"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(help_proc.returncode, 0, help_proc.stderr)
        self.assertIn("--preset", help_proc.stdout)
        self.assertIn("--csi-sweep", help_proc.stdout)
        self.assertIn("--parallel-backend", help_proc.stdout)

        list_proc = subprocess.run(
            [sys.executable, "-B", "run_pusch_sls.py", "--list-presets"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(list_proc.returncode, 0, list_proc.stderr)
        for name in PRESETS:
            self.assertIn(name, list_proc.stdout)

        with self.assertRaises(SystemExit) as ctx1:
            cli_main(["--report-only"])
        self.assertEqual(ctx1.exception.code, 2)

        with self.assertRaises(SystemExit) as ctx2:
            cli_main(["--preset", "smoke", "--floor-probe-ms", "100", "--no-floor-probe"])
        self.assertEqual(ctx2.exception.code, 2)

        # Verify CLI end-to-end execution with --preset smoke and smart dependent-flag defaults.
        dev = resolve_device("auto")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cli_smoke"
            rc = cli_main(
                [
                    "--preset",
                    "smoke",
                    "--warmup-slots",
                    "5",
                    "--measure-slots",
                    "10",
                    "--device",
                    dev,
                    "--output",
                    str(out),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out / "summary.json").is_file())
            self.assertTrue((out / "ue_thp_cdf.png").is_file())

            # Coupled defaults: --no-mu-irc and --no-outdoor-only should produce a valid config.
            captured = []

            def fake_run(cfg, output_dir, **_kwargs):
                captured.append(cfg)
                return {"configuration": {}, "records": [], "summary": {}}

            with patch("sls.api.run_simulation", side_effect=fake_run):
                self.assertEqual(
                    cli_main(["--preset", "smoke", "--no-mu-irc", "--no-outdoor-only", "--output", str(out)]),
                    0,
                )
            self.assertEqual(len(captured), 1)
            self.assertFalse(captured[0].mu_irc)
            self.assertEqual(captured[0].mu_prediction, "single_user")
            self.assertFalse(captured[0].outdoor_only)
            self.assertFalse(captured[0].outdoor_mixed_speeds)

            # High-fidelity CLI smoke run (2-sym DMRS + linear Ruu + 3GPP codebook mode1) + --precoding svd override.
            hf_out = Path(tmp) / "cli_hifi"
            rc_hf = cli_main(
                [
                    "--preset",
                    "high_fidelity",
                    "--seeds",
                    "1",
                    "--users-per-sector",
                    "2",
                    "--warmup-slots",
                    "5",
                    "--measure-slots",
                    "10",
                    "--trace-slots",
                    "0",
                    "--no-floor-probe",
                    "--device",
                    dev,
                    "--output",
                    str(hf_out),
                ]
            )
            self.assertEqual(rc_hf, 0)
            hf_cfg = json.loads((hf_out / "configuration.json").read_text(encoding="utf8"))
            self.assertEqual(hf_cfg["dmrs_symbols"], 2)
            self.assertEqual(hf_cfg["ruu_mode"], "linear")
            self.assertEqual(hf_cfg["precoding"], "codebook")
            self.assertEqual(hf_cfg["codebook_subset"], "partialAndNonCoherent")
            self.assertEqual(hf_cfg["full_power_mode"], "mode1")
            self.assertEqual(hf_cfg["network"]["re_per_prb"], 144)
            readme = (hf_out / "README.md").read_text(encoding="utf8")
            self.assertIn("2-symbol (144 RE/PRB)", readme)
            self.assertIn("`linear`", readme)
            with patch("sls.api.run_simulation", side_effect=fake_run):
                self.assertEqual(
                    cli_main(["--preset", "high_fidelity", "--precoding", "svd", "--output", str(hf_out)]),
                    0,
                )
            self.assertEqual(captured[-1].precoding, "svd")
            self.assertEqual(captured[-1].full_power_mode, "full")

        for bad_argv in (
            ["--preset", "smoke", "--csi-sweep", "--workers", "0"],
            ["--preset", "smoke", "--csi-sweep", "--workers", "5"],
            ["--preset", "smoke", "--parallel-backend", "invalid"],
            ["--preset", "smoke", "--torch-threads", "0"],
        ):
            with self.subTest(argv=bad_argv), self.assertRaises(SystemExit) as ctx:
                cli_main(bad_argv)
            self.assertEqual(ctx.exception.code, 2)

    def test_run_csi_sweep_parallel_workers_matches_serial_bit_for_bit(self):
        dev = resolve_device("auto")
        cfg = preset_config(
            "high_fidelity",
            device=dev,
            seeds=1,
            users_per_sector=2,
            warmup_slots=5,
            measurement_slots=10,
            trace_slots=0,
            floor_probe_ms=None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_serial = Path(tmp) / "serial"
            out_parallel = Path(tmp) / "parallel"
            for bad_workers in (0, 5, True):
                with self.subTest(workers=bad_workers), self.assertRaises(ValueError):
                    run_csi_sweep(cfg, out_serial, workers=bad_workers, generate_report=False, verbose=False)
            with self.assertRaises(ValueError):
                run_csi_sweep(cfg, out_serial, workers=2, torch_threads=0, generate_report=False, verbose=False)

            res_serial = run_csi_sweep(
                cfg, out_serial, resume=False, generate_report=False, verbose=False, workers=1
            )
            res_parallel = run_csi_sweep(
                cfg, out_parallel, resume=False, generate_report=False, verbose=False, workers=2, torch_threads=2
            )
            for srs, dmrs in CSI_MODES:
                key = case_name(srs, dmrs)
                a = dict(res_serial["records"][key][0])
                b = dict(res_parallel["records"][key][0])
                for volatile in ("runtime_seconds", "payload_sha256"):
                    a.pop(volatile, None)
                    b.pop(volatile, None)
                self.assertEqual(a, b, msg=f"Parallel workers=2 diverged from serial on {key}")

            # Cache produced by workers=2 must be 100% resumable by workers=1 without re-simulating.
            with patch("sls.api.simulate", side_effect=AssertionError("expected cache hit across worker counts")):
                resumed = run_csi_sweep(
                    cfg, out_parallel, resume=True, generate_report=False, verbose=False, workers=1
                )
            for srs, dmrs in CSI_MODES:
                key = case_name(srs, dmrs)
                self.assertEqual(
                    resumed["records"][key][0]["cases"]["full_buffer"]["ue_bits"],
                    res_serial["records"][key][0]["cases"]["full_buffer"]["ue_bits"],
                )

    def test_prewarm_populates_srs_and_dmrs_caches_with_hits(self):
        from sls.api import _prewarm_device_caches
        from sls.engine import BANDS
        from sls.r19_dmrs import dmrs_ls_projections, dmrs_pilot_symbols
        from sls.r19_srs_pilots import full_hop_filters, overlapping_noise_roots

        full_hop_filters.cache_clear()
        overlapping_noise_roots.cache_clear()
        dmrs_pilot_symbols.cache_clear()
        dmrs_ls_projections.cache_clear()

        cfg = preset_config("smoke", device="cpu")
        _prewarm_device_caches(object(), cfg, 21)
        widths = tuple(int(b) for b in BANDS)
        dev = torch.device("cpu")

        before_fh = full_hop_filters.cache_info().hits
        full_hop_filters(widths, 0, 1, 21, dev)
        self.assertEqual(full_hop_filters.cache_info().hits, before_fh + 1)

        before_ov = overlapping_noise_roots.cache_info().hits
        overlapping_noise_roots(widths, 3, 4, 0, 21, dev)
        self.assertEqual(overlapping_noise_roots.cache_info().hits, before_ov + 1)

        before_dp = dmrs_pilot_symbols.cache_info().hits
        dmrs_pilot_symbols(widths, 21, 3, dev)
        self.assertEqual(dmrs_pilot_symbols.cache_info().hits, before_dp + 1)

        before_dl = dmrs_ls_projections.cache_info().hits
        dmrs_ls_projections(widths, 21, 3, dev)
        self.assertEqual(dmrs_ls_projections.cache_info().hits, before_dl + 1)

    def test_in_memory_ftp3_schema_and_report_only_regenerates_per_mode_reports(self):
        cfg = preset_config(
            "smoke",
            device="cpu",
            warmup_slots=5,
            measurement_slots=10,
            only_full=False,
        )
        # In-memory run_simulation(output_dir=None) and generate_report=False must include "ftp3".
        mem = run_simulation(cfg, output_dir=None, verbose=False)
        self.assertIn("ftp3", mem["summary"])
        self.assertEqual(mem["summary"]["ftp3"]["traffic"], "ftp3")

        with tempfile.TemporaryDirectory() as tmp:
            out_single = Path(tmp) / "single_noreport"
            no_rep = run_simulation(cfg, out_single, generate_report=False, verbose=False)
            self.assertIn("ftp3", no_rep["summary"])

            out_sweep = Path(tmp) / "dual_sweep"
            sweep = run_csi_sweep(cfg, out_sweep, generate_report=True, verbose=False, workers=2)
            self.assertIn("ftp3", sweep["summary"])
            # Delete all per-mode READMEs and top-level README, then verify --report-only recreates all of them.
            (out_sweep / "README.md").unlink()
            for mode in CSI_MODES:
                (out_sweep / case_name(*mode) / "README.md").unlink()
            self.assertEqual(cli_main(["--report-only", "--output", str(out_sweep)]), 0)
            self.assertTrue((out_sweep / "README.md").is_file())
            for mode in CSI_MODES:
                self.assertTrue((out_sweep / case_name(*mode) / "README.md").is_file())

    def test_execute_modes_restores_torch_threads_and_cancels_futures_on_error(self):
        import threading

        cfg = preset_config("smoke", device="cpu", warmup_slots=5, measurement_slots=10)
        prev_threads = torch.get_num_threads()
        alt_threads = 1 if prev_threads != 1 else 2
        started = []
        first_seen = threading.Event()

        def failing_simulate(*args, **kwargs):
            started.append((args[14], args[15]))
            if len(started) == 1:
                first_seen.set()
                raise RuntimeError("injected-worker-failure")
            first_seen.wait(timeout=2.0)
            raise RuntimeError("injected-worker-failure-2")

        try:
            with tempfile.TemporaryDirectory() as tmp:
                with (
                    patch("sls.api.draw_channel", return_value=object()),
                    patch("sls.api.drop_fingerprint", return_value="b" * 64),
                    patch("sls.api._prewarm_device_caches"),
                    patch("sls.api.simulate", side_effect=failing_simulate),
                    self.assertRaisesRegex(RuntimeError, "injected-worker-failure"),
                ):
                    run_csi_sweep(
                        cfg,
                        Path(tmp) / "fail_sweep",
                        resume=False,
                        generate_report=False,
                        verbose=False,
                        workers=2,
                        torch_threads=alt_threads,
                    )
            self.assertEqual(torch.get_num_threads(), prev_threads)
            self.assertLessEqual(len(started), 2)
        finally:
            torch.set_num_threads(prev_threads)


if __name__ == "__main__":
    unittest.main()
