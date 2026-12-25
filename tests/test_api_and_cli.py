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
    def test_receive_array_cli_and_config(self):
        from sls.api import _default_output_dir, _seed_signature_prefix

        defaults = preset_config("smoke", device="cpu")
        self.assertEqual(defaults.num_rx_ant, 256)
        prefixes, outputs = set(), set()
        for ports in (32, 64, 128, 256):
            with self.subTest(ports=ports), patch("sls.api.run_simulation") as run:
                run.return_value = {"configuration": {}, "records": [], "summary": {}}
                self.assertEqual(cli_main(["--preset", "smoke", "--device", "cpu",
                                           "--num-rx-ant", str(ports)]), 0)
                cfg = run.call_args.args[0]
                self.assertEqual(cfg.network_config().num_rx_ant, ports)
                outputs.add(_default_output_dir("smoke", cfg, False))
                prefixes.add(tuple(_seed_signature_prefix(cfg, "id")))
        self.assertEqual(len(outputs), 4)
        self.assertEqual(len(prefixes), 4)
        for invalid in (True, 64.0, 48, 512):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                preset_config("smoke", num_rx_ant=invalid)

    def test_receive_panel_changed_on_resume(self):
        from sls.reporting import load_seed_records

        with tempfile.TemporaryDirectory() as tmp:
            for ports, panel in ((32, [4, 4, 2]), (64, [8, 4, 2])):
                cfg = preset_config("smoke", device="cpu", num_rx_ant=ports, users_per_sector=1,
                                    warmup_slots=5, measurement_slots=10)
                data = run_simulation(cfg, tmp, resume=True, generate_report=False, verbose=False)
                self.assertEqual(data["configuration"]["bs_panel"], panel)
                self.assertEqual(data["summary"]["num_rx_ant"], ports)
                self.assertEqual(load_seed_records(tmp)[0]["channel"]["rx_panel"], panel)
            with patch("sls.api.draw_channel", side_effect=AssertionError("cache miss")):
                run_simulation(cfg, tmp, resume=True, generate_report=False, verbose=False)

    def test_interrupted_replacement_keeps_completed_run_and_fresh_checkpoints(self):
        from dataclasses import replace
        from sls.reporting import load_seed_records

        cfg = preset_config("smoke", device="cpu", users_per_sector=1, warmup_slots=5, measurement_slots=10)
        users = cfg.network_config().num_users
        seed = dict(
            seed=42, srs_csi=cfg.srs_csi, dmrs_csi=cfg.dmrs_csi, srs_model=cfg.srs_model,
            measurement_seconds=0.005, warmup_seconds=0.0025, runtime_seconds=0.1, device="cpu",
            channel={"seed": 42, "users": users},
            cases={"full_buffer": {"ue_bits": [0] * users, "radio_counts": []}},
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("sls.api.draw_channel"),
            patch("sls.api.drop_fingerprint", return_value="a" * 64),
            patch("sls.api.BandLink"),
        ):
            out = Path(tmp) / "completed"
            with patch("sls.api.simulate", return_value=seed):
                row = run_simulation(cfg, out, generate_report=False, verbose=False)["records"][0]
            before = {p: p.read_bytes() for p in out.rglob("*.json")}
            changed = replace(cfg, seeds=2, p0_dbm=-80.0)
            fresh = Path(tmp) / "fresh"
            for directory in (fresh, out):
                with (
                    patch("sls.api.simulate", side_effect=[dict(row), RuntimeError("second seed")]),
                    self.assertRaisesRegex(RuntimeError, "second seed"),
                ):
                    run_simulation(changed, directory, generate_report=False, verbose=False)
            self.assertTrue((fresh / "seeds" / "seed_42.json").is_file())
            with patch("sls.api.simulate", side_effect=AssertionError("expected a cache hit")):
                run_simulation(replace(changed, seeds=1), fresh, generate_report=False, verbose=False)
            self.assertEqual(before, {p: p.read_bytes() for p in out.rglob("*.json")})
            self.assertEqual(load_seed_records(out)[0]["payload_sha256"], row["payload_sha256"])

    def test_reject_mixed_single_and_sweep_output_layout(self):
        from sls.reporting import save_csi_report, save_single_report

        cfg = preset_config("smoke", device="cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "seeds").mkdir()
            with self.assertRaisesRegex(ValueError, "single"):
                run_csi_sweep(cfg, root, verbose=False)
            for mode in CSI_MODES:
                (root / case_name(*mode)).mkdir()
            with self.assertRaisesRegex(ValueError, "sweep"):
                run_simulation(cfg, root, verbose=False)
            with self.assertRaisesRegex(ValueError, "sweep"):
                cli_main(["--output", tmp, "--report-only"])
            with self.assertRaisesRegex(ValueError, "sweep"):
                save_single_report(root)
            with self.assertRaisesRegex(ValueError, "single"):
                save_csi_report(root)

    def test_locked_manifest_rolls_back_replacement_for_every_mode(self):
        from sls.engine import save_json
        from sls.result_io import simulation_outputs

        with tempfile.TemporaryDirectory() as tmp:
            dirs = {mode: Path(tmp) / case_name(*mode) for mode in CSI_MODES}
            configs = {}
            for (srs, dmrs), directory in dirs.items():
                config = dict(srs_csi=srs, dmrs_csi=dmrs, seed_signature_prefix=["old"])
                save_json(directory / "configuration.json", config)
                save_json(directory / "seeds" / "seed_42.json", {"value": "old"})
                configs[srs, dmrs] = dict(config, seed_signature_prefix=["new"])
            before = {p: p.read_bytes() for p in Path(tmp).rglob("*.json")}
            replace = os.replace

            def fail_last_manifest(src, dst):
                if Path(dst) == dirs[CSI_MODES[-1]] / "configuration.json":
                    raise PermissionError("manifest locked")
                replace(src, dst)

            with (
                patch("os.link", side_effect=OSError("no hard links")),
                patch("os.replace", side_effect=fail_last_manifest),
                self.assertRaisesRegex(PermissionError, "manifest locked"),
                simulation_outputs(dirs, configs, save_json) as work,
            ):
                for directory in work.values():
                    for seed in (42, 43):
                        save_json(directory / "seeds" / f"seed_{seed}.json", {"value": "new"})
            self.assertEqual({p: p.read_bytes() for p in Path(tmp).rglob("*.json")}, before)

    def test_resolve_device_normalizes_auto_and_bare_cuda(self):
        self.assertEqual(resolve_device("cpu"), "cpu")
        self.assertEqual(resolve_device("  cpu "), "cpu")
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=3),
        ):
            self.assertEqual(resolve_device("auto"), "cuda:0")
            self.assertEqual(resolve_device("cuda"), "cuda:0")
            self.assertEqual(resolve_device("cuda:0"), "cuda:0")
            self.assertEqual(resolve_device("cuda:2"), "cuda:2")
            with self.assertRaisesRegex(ValueError, "out of range"):
                resolve_device("cuda:3")
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=1),
        ):
            self.assertEqual(resolve_device("cuda:0"), "cuda:0")
            for oob in ("cuda:1", "cuda:2", "cuda:99"):
                with self.subTest(oob=oob), self.assertRaisesRegex(ValueError, "out of range"):
                    resolve_device(oob)
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(resolve_device("auto"), "cpu")
            self.assertEqual(resolve_device("cuda"), "cuda:0")
            self.assertEqual(resolve_device("cuda:2"), "cuda:2")
            for overflow in ("cuda:128", "cuda:999"):
                with self.subTest(overflow=overflow), self.assertRaises(ValueError):
                    resolve_device(overflow)
        for bad in ("", "   ", "tpu", "cuda:-1", "cuda:abc", "cuda:00", "cuda:01", "cuda:\u0660", "mps", 0, None):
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
        self.assertNotIn("usage: run_pusch_sls.py", help_proc.stdout)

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

    def test_physical_numeric_bounds_in_simulation_config_and_sim_config(self):
        from sls.config import SimConfig

        # Boundary values must be accepted.
        valid_sim = SimulationConfig(
            device="cpu",
            floor_probe_ms=0.0,
            noise_figure_db=0.0,
            max_power_dbm=-40.0,
            p0_dbm=-200.0,
            alpha=0.0,
        )
        self.assertEqual(valid_sim.probe_slots, 0)
        valid_hi = SimulationConfig(
            device="cpu",
            floor_probe_ms=1e9,
            noise_figure_db=50.0,
            max_power_dbm=60.0,
            p0_dbm=40.0,
            alpha=1.0,
        )
        self.assertGreater(valid_hi.probe_slots, 0)
        self.assertEqual(SimConfig(olla_step_db=20.0, noise_figure_db=50.0, max_power_dbm=60.0, p0_dbm=40.0).olla_step_db, 20.0)

        for kwargs in (
            dict(floor_probe_ms=1e308),
            dict(floor_probe_ms=1e9 + 1.0),
            dict(noise_figure_db=-0.1),
            dict(noise_figure_db=-5000.0),
            dict(noise_figure_db=50.1),
            dict(noise_figure_db=5000.0),
            dict(max_power_dbm=-1e308),
            dict(max_power_dbm=-40.1),
            dict(max_power_dbm=60.1),
            dict(p0_dbm=-200.1),
            dict(p0_dbm=40.1),
            dict(alpha=-0.01),
            dict(alpha=1.01),
        ):
            with self.subTest(cls="SimulationConfig", kwargs=kwargs), self.assertRaises(ValueError):
                SimulationConfig(device="cpu", **kwargs)

        for kwargs in (
            dict(noise_figure_db=-1.0),
            dict(noise_figure_db=50.1),
            dict(max_power_dbm=-40.1),
            dict(max_power_dbm=60.1),
            dict(p0_dbm=-200.1),
            dict(p0_dbm=40.1),
            dict(alpha=-0.1),
            dict(alpha=1.1),
            dict(olla_step_db=0.0),
            dict(olla_step_db=20.1),
            dict(bler_target=0.0),
            dict(bler_target=1.0),
        ):
            with self.subTest(cls="SimConfig", kwargs=kwargs), self.assertRaises(ValueError):
                SimConfig(**kwargs)

    def test_empty_and_whitespace_output_rejected_without_touching_cwd_readme(self):
        cfg = preset_config("smoke", device="cpu", users_per_sector=1, warmup_slots=5, measurement_slots=10)
        for bad_out in ("", "   "):
            with self.subTest(api="run_simulation", bad_out=bad_out), self.assertRaises(ValueError):
                run_simulation(cfg, bad_out, verbose=False)
            with self.subTest(api="run_csi_sweep", bad_out=bad_out), self.assertRaises(ValueError):
                run_csi_sweep(cfg, bad_out, verbose=False)

        with tempfile.TemporaryDirectory() as tmp:
            cwd_dir = Path(tmp)
            readme = cwd_dir / "README.md"
            original_text = "# ORIGINAL PROJECT README\n"
            readme.write_text(original_text, encoding="utf8")
            prev_cwd = os.getcwd()
            try:
                os.chdir(cwd_dir)
                for argv in (
                    ["--preset", "smoke", "--device", "cpu", "--users-per-sector", "1", "--warmup-slots", "5", "--measure-slots", "10", "--output", ""],
                    ["--preset", "smoke", "--device", "cpu", "--users-per-sector", "1", "--warmup-slots", "5", "--measure-slots", "10", "--output", "   "],
                    ["--report-only", "--output", ""],
                    ["--report-only", "--output", "   "],
                ):
                    with self.subTest(argv=argv), self.assertRaises(ValueError):
                        cli_main(argv)
            finally:
                os.chdir(prev_cwd)
            self.assertEqual(readme.read_text(encoding="utf8"), original_text)

    def test_execute_modes_does_not_clobber_existing_configuration_on_device_or_runtime_error(self):
        from sls.reporting import load_seed_records

        cfg_ok = preset_config(
            "smoke", device="cpu", users_per_sector=1, warmup_slots=5, measurement_slots=10, srs_csi="rce", dmrs_csi="rce"
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "existing_run"
            run_simulation(cfg_ok, out, resume=False, generate_report=True, verbose=False)
            orig_cfg_bytes = (out / "configuration.json").read_bytes()

            # 1. Attempting a run with unavailable CUDA device must fail before touching disk.
            with patch.object(torch.cuda, "is_available", return_value=False):
                cfg_cuda = preset_config(
                    "smoke", device="cuda:0", users_per_sector=1, warmup_slots=5, measurement_slots=10, p0_dbm=-80.0
                )
                with self.assertRaisesRegex(ValueError, "CUDA"):
                    run_simulation(cfg_cuda, out, resume=True, generate_report=False, verbose=False)
            self.assertEqual((out / "configuration.json").read_bytes(), orig_cfg_bytes)
            self.assertEqual([r["seed"] for r in load_seed_records(out)], [42])

            # 2. A failed simulation with changed config must not clobber existing configuration.json.
            cfg_alt = preset_config(
                "smoke", device="cpu", users_per_sector=1, warmup_slots=5, measurement_slots=10, p0_dbm=-80.0
            )
            with (
                patch("sls.api.simulate", side_effect=RuntimeError("boom")),
                self.assertRaisesRegex(RuntimeError, "boom"),
            ):
                run_simulation(cfg_alt, out, resume=True, generate_report=False, verbose=False)
            self.assertEqual((out / "configuration.json").read_bytes(), orig_cfg_bytes)
            self.assertEqual([r["seed"] for r in load_seed_records(out)], [42])

    def test_report_only_nonexistent_and_corrupt_paths_leave_zero_dirs_and_zero_partial_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_single = root / "no_such_single"
            with self.assertRaises(FileNotFoundError):
                cli_main(["--report-only", "--output", str(missing_single)])
            self.assertFalse(missing_single.exists())

            missing_sweep = root / "no_such_sweep"
            with self.assertRaises(FileNotFoundError):
                cli_main(["--report-only", "--csi-sweep", "--output", str(missing_sweep)])
            self.assertFalse(missing_sweep.exists())

            # Corrupt 4th mode in an existing sweep: --report-only must fail BEFORE overwriting mode 1 README.md.
            cfg = preset_config("smoke", device="cpu", users_per_sector=1, warmup_slots=5, measurement_slots=10)
            sweep_dir = root / "sweep_corrupt"
            run_csi_sweep(cfg, sweep_dir, resume=False, generate_report=True, verbose=False)
            m1_readme = sweep_dir / case_name("ice", "ice") / "README.md"
            sentinel = "# SENTINEL UNTOUCHED\n"
            m1_readme.write_text(sentinel, encoding="utf8")
            m4_seed = sweep_dir / case_name("rce", "rce") / "seeds" / "seed_42.json"
            row = json.loads(m4_seed.read_text(encoding="utf8"))
            del row["payload_sha256"]
            m4_seed.write_text(json.dumps(row), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "payload_sha256"):
                cli_main(["--report-only", "--output", str(sweep_dir)])
            self.assertEqual(m1_readme.read_text(encoding="utf8"), sentinel)

    def test_run_csi_sweep_generate_report_false_matches_unified_summary_schema(self):
        cfg = preset_config(
            "smoke", device="cpu", users_per_sector=1, warmup_slots=5, measurement_slots=10, only_full=False
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_false = Path(tmp) / "sweep_false"
            out_true = Path(tmp) / "sweep_true"
            res_false = run_csi_sweep(cfg, out_false, resume=False, generate_report=False, verbose=False)
            res_true = run_csi_sweep(cfg, out_true, resume=False, generate_report=True, verbose=False)

            sum_false = res_false["summary"]
            sum_true = res_true["summary"]
            self.assertEqual(set(sum_false.keys()) | {"ecdf_steps_verified"}, set(sum_true.keys()))
            self.assertEqual(set(sum_false["cases"].keys()), {case_name(*m) for m in CSI_MODES})
            self.assertEqual(len(sum_false["paired_system_goodput_changes"]), 4)
            self.assertIn("ice", sum_false["srs_quantile_changes"])
            self.assertIn("rce", sum_false["srs_quantile_changes"])
            self.assertIn("ftp3", sum_false)
            self.assertEqual(set(sum_false["ftp3"].keys()), set(sum_true["ftp3"].keys()))
            self.assertFalse((out_false / "summary.json").exists())

    def test_calibrate_r19_edge_bler_atomic_write_validation_and_lf_hash(self):
        import importlib.util

        script_path = REPO_ROOT / "tools" / "calibrate_r19_edge_bler.py"
        spec = importlib.util.spec_from_file_location("calibrate_r19_edge_bler_mod", script_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # LF-normalized source_sha256 matches both LF and CRLF copies and r19_edge_awgn.json.
        expected_hash = mod._source_sha256(script_path)
        data_json = json.loads((REPO_ROOT / "sls" / "data" / "r19_edge_awgn.json").read_text(encoding="utf8"))
        self.assertEqual(data_json["settings"]["source_sha256"], expected_hash)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lf_copy = root / "lf.py"
            crlf_copy = root / "crlf.py"
            lf_bytes = script_path.read_bytes().replace(b"\r\n", b"\n")
            lf_copy.write_bytes(lf_bytes)
            crlf_copy.write_bytes(lf_bytes.replace(b"\n", b"\r\n"))
            self.assertEqual(mod._source_sha256(lf_copy), expected_hash)
            self.assertEqual(mod._source_sha256(crlf_copy), expected_hash)

            # Device validation supports auto/cpu/cuda/cuda:<idx> and rejects invalid strings.
            self.assertEqual(mod._resolve_device("cpu"), "cpu")
            with (
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "device_count", return_value=2),
            ):
                self.assertEqual(mod._resolve_device("auto"), "cuda:0")
                self.assertEqual(mod._resolve_device("cuda"), "cuda:0")
                self.assertEqual(mod._resolve_device("cuda:1"), "cuda:1")
                with self.assertRaises(ValueError):
                    mod._resolve_device("cuda:2")
            with patch.object(torch.cuda, "is_available", return_value=False):
                self.assertEqual(mod._resolve_device("auto"), "cpu")
            for bad_dev in ("", "   ", "tpu", "cuda:00", "cuda:\u0660", "cuda:999"):
                with self.subTest(bad_dev=bad_dev), self.assertRaises(ValueError):
                    mod._resolve_device(bad_dev)

            # Unrelated .tmp sibling file must NOT be touched or deleted during calibration writes.
            unrelated_tmp = root / "my_run.tmp"
            unrelated_tmp.write_text("KEEP ME SAFE", encoding="utf8")
            out_json = root / "my_run.json"
            calls = []

            def fake_measure(re_prb, rank, mcs, device, blocks):
                calls.append((re_prb, rank, mcs, device, blocks))
                if len(calls) == 1:
                    return {
                        "mcs": mcs,
                        "rank": rank,
                        "re_per_prb": re_prb,
                        "holdout": [1.0, 10, 1024],
                    }
                return None

            with patch.object(mod, "measure", side_effect=fake_measure):
                mod.main(["--output", str(out_json), "--device", "cpu", "--blocks", "24"])
            self.assertTrue(unrelated_tmp.is_file())
            self.assertEqual(unrelated_tmp.read_text(encoding="utf8"), "KEEP ME SAFE")
            written = json.loads(out_json.read_text(encoding="utf8"))
            self.assertEqual(written["settings"]["source_sha256"], expected_hash)
            self.assertEqual(len(written["curves"]), 1)

            # --output cal.tmp must write cleanly without self-aliasing.
            cal_tmp = root / "cal.tmp"
            calls.clear()
            with patch.object(mod, "measure", side_effect=fake_measure):
                mod.main(["--output", str(cal_tmp), "--device", "cpu", "--blocks", "24"])
            self.assertTrue(cal_tmp.is_file())
            self.assertEqual(len(json.loads(cal_tmp.read_text(encoding="utf8"))["curves"]), 1)

            # Directory, empty output, malformed JSON, non-dict JSON, and NaN JSON must raise ValueError.
            with self.assertRaises(ValueError):
                mod.main(["--output", str(root), "--device", "cpu"])
            with self.assertRaises(ValueError):
                mod.main(["--output", "   ", "--device", "cpu"])
            for idx, bad_text in enumerate(("", "[]", "{}", '{"settings": {}, "curves": [1]}', '{"settings": {"x": NaN}, "curves": []}')):
                bad_file = root / f"bad_{idx}.json"
                bad_file.write_text(bad_text, encoding="utf8")
                with self.subTest(bad_text=bad_text), self.assertRaises(ValueError):
                    mod.main(["--output", str(bad_file), "--device", "cpu"])

    def test_round2_preflight_output_paths_and_run_simulation_config_type_guard(self):
        cfg = preset_config("smoke", device="cpu", users_per_sector=1, warmup_slots=5, measurement_slots=10)

        # 1. Non-SimulationConfig passed to run_simulation / run_csi_sweep raises ValueError before accessing attributes.
        for bad_cfg in (None, {}, "smoke", 123):
            with self.subTest(api="run_simulation", bad_cfg=bad_cfg), self.assertRaises(ValueError):
                run_simulation(bad_cfg, output_dir=None, verbose=False)
            with self.subTest(api="run_csi_sweep", bad_cfg=bad_cfg), self.assertRaises(ValueError):
                run_csi_sweep(bad_cfg, output_dir="unused", verbose=False)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blocker_file = root / "blocker.txt"
            blocker_file.write_text("file", encoding="utf8")

            # Prepare invalid single-run targets.
            seeds_is_file = root / "seeds_is_file"
            seeds_is_file.mkdir()
            (seeds_is_file / "seeds").write_text("not a dir", encoding="utf8")

            cfg_is_dir = root / "cfg_is_dir"
            (cfg_is_dir / "configuration.json").mkdir(parents=True)

            target_seed_is_dir = root / "target_seed_is_dir"
            (target_seed_is_dir / "seeds" / "seed_42.json").mkdir(parents=True)

            bad_single_targets = [
                ("nul_byte", f"{root / 'run'}\x00evil"),
                ("mdir_is_file", blocker_file),
                ("mdir_trailing_dot_file", f"{blocker_file}/."),
                ("parent_is_file", blocker_file / "sub" / "run"),
                ("seeds_is_file", seeds_is_file),
                ("config_is_dir", cfg_is_dir),
                ("target_seed_is_dir", target_seed_is_dir),
            ]
            with (
                patch("sls.api.draw_channel", side_effect=AssertionError("should not draw_channel on invalid target")),
                patch("sls.api.simulate", side_effect=AssertionError("should not simulate on invalid target")),
            ):
                for label, bad_target in bad_single_targets:
                    for resume_flag in (True, False):
                        with self.subTest(label=label, resume=resume_flag), self.assertRaises(ValueError):
                            run_simulation(cfg, bad_target, resume=resume_flag, generate_report=False, verbose=False)

                # Sweep mode: 4th mode dir is a regular file -> fails BEFORE creating/simulating any mode.
                bad_sweep = root / "bad_sweep"
                bad_sweep.mkdir()
                (bad_sweep / case_name("rce", "rce")).write_text("blocker", encoding="utf8")
                with self.assertRaises(ValueError):
                    run_csi_sweep(cfg, bad_sweep, resume=False, generate_report=False, verbose=False)
                self.assertFalse((bad_sweep / case_name("ice", "ice")).exists())

            # Valid nonexistent output_dir must NOT be created prematurely by pre-flight if draw_channel fails.
            fresh_dir = root / "never_created" / "child"
            with (
                patch("sls.api.draw_channel", side_effect=RuntimeError("abort_before_sim")),
                self.assertRaisesRegex(RuntimeError, "abort_before_sim"),
            ):
                run_simulation(cfg, fresh_dir, resume=False, generate_report=False, verbose=False)
            self.assertFalse(fresh_dir.parent.exists())

    def test_round2_sim_config_tdd_pattern_and_ftp_upper_bounds(self):
        from sls.config import SimConfig

        # Upper boundary values are accepted.
        ok = SimConfig(tdd_pattern="DDDSU", ftp_lambda_per_ue=1e5, ftp_file_bytes=10**12)
        self.assertEqual(ok.ftp_lambda_per_ue, 1e5)
        self.assertEqual(ok.ftp_file_bytes, 10**12)

        for kwargs in (
            dict(tdd_pattern=None),
            dict(tdd_pattern=123),
            dict(tdd_pattern=["D", "U"]),
            dict(tdd_pattern=("U",)),
            dict(ftp_lambda_per_ue=1e5 + 1.0),
            dict(ftp_lambda_per_ue=1e9),
            dict(ftp_file_bytes=10**12 + 1),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SimConfig(**kwargs)

    def test_round2_calibrate_r19_edge_bler_hardening(self):
        import importlib.util

        script_path = REPO_ROOT / "tools" / "calibrate_r19_edge_bler.py"
        spec = importlib.util.spec_from_file_location("calibrate_r19_edge_bler_r2", script_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # 1. _resolve_device fails fast when CUDA is requested and unavailable.
        with patch.object(torch.cuda, "is_available", return_value=False):
            for cuda_dev in ("cuda", "cuda:0", "cuda:1"):
                with self.subTest(cuda_dev=cuda_dev), self.assertRaisesRegex(ValueError, "CUDA"):
                    mod._resolve_device(cuda_dev)

        # 2. measure() rejects invalid re_per_prb and blocks (<= 0, bool, float) up front.
        for bad_args in (
            (0, 1, 3, "cpu", 24),
            (-144, 1, 3, "cpu", 24),
            (True, 1, 3, "cpu", 24),
            (144.0, 1, 3, "cpu", 24),
            (144, 1, 3, "cpu", 0),
            (144, 1, 3, "cpu", -5),
            (144, 1, 3, "cpu", True),
            (144, 1, 3, "cpu", 24.0),
        ):
            with self.subTest(measure_args=bad_args), self.assertRaises(ValueError):
                mod.measure(*bad_args)

        # CLI --blocks <= 0 rejected.
        for bad_blocks in ("0", "-10", "23"):
            with self.subTest(cli_blocks=bad_blocks), self.assertRaises(SystemExit) as ctx:
                mod.main(["--output", "unused.json", "--device", "cpu", "--blocks", bad_blocks])
            self.assertEqual(ctx.exception.code, 2)

        # 3. _load_existing_calibration accepts the real calibration dataset.
        real_cal = mod._load_existing_calibration(REPO_ROOT / "sls" / "data" / "r19_edge_awgn.json")
        self.assertEqual(len(real_cal["curves"]), 76)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing_file = root / "regular.json"
            existing_file.write_text("{}", encoding="utf8")

            # 4. _validate_output_path rejects NUL bytes, trailing /. aliasing a regular file, and file parents.
            for bad_out in (
                f"{root / 'out'}\x00.json",
                f"{existing_file}/.",
                f"{existing_file}\\.",
                ".",
                "..",
                f"{existing_file}/sub/out.json",
                existing_file / "nested" / "out.json",
            ):
                with self.subTest(bad_out=bad_out), self.assertRaises(ValueError):
                    mod._validate_output_path(bad_out)

            # 5. _load_existing_calibration rejects unhashable keys, bool keys, stubbed curves, and malformed holdout.
            valid_curve = {
                "re_per_prb": 144,
                "rank": 1,
                "mcs": 3,
                "midpoint_db": -2.8,
                "logit_slope_per_db": 7.0,
                "holdout": [-2.5, 100, 1024],
            }
            bad_curves_cases = [
                ("unhashable_re", [dict(valid_curve, re_per_prb=[144])]),
                ("bool_rank", [dict(valid_curve, rank=True)]),
                ("bool_mcs", [dict(valid_curve, mcs=False)]),
                ("float_re", [dict(valid_curve, re_per_prb=144.0)]),
                ("stubbed_missing_fields", [{"re_per_prb": 144, "rank": 1, "mcs": 3}]),
                ("missing_holdout", [{k: v for k, v in valid_curve.items() if k != "holdout"}]),
                ("non_positive_slope", [dict(valid_curve, logit_slope_per_db=0.0)]),
                ("bool_midpoint", [dict(valid_curve, midpoint_db=True)]),
                ("holdout_dict", [dict(valid_curve, holdout={"db": -2.5})]),
                ("holdout_bool_err", [dict(valid_curve, holdout=[-2.5, True, 1024])]),
                ("holdout_err_gt_n", [dict(valid_curve, holdout=[-2.5, 2000, 1024])]),
                ("holdout_zero_n", [dict(valid_curve, holdout=[-2.5, 0, 0])]),
                ("duplicate_key", [valid_curve, dict(valid_curve)]),
            ]
            for label, curves_payload in bad_curves_cases:
                cal_file = root / f"cal_{label}.json"
                cal_file.write_text(json.dumps({"settings": {}, "curves": curves_payload}), encoding="utf8")
                with self.subTest(bad_curve=label), self.assertRaises(ValueError):
                    mod._load_existing_calibration(cal_file)

    def test_round3_report_target_preflight_bool_flags_and_cli_coupled_overrides(self):
        cfg = preset_config("smoke", device="cpu", users_per_sector=1, warmup_slots=5, measurement_slots=10)

        # 1. Non-boolean resume / generate_report / verbose flags must raise ValueError.
        for kw in ({"resume": 1}, {"generate_report": "yes"}, {"verbose": 0}):
            with self.subTest(api="run_simulation", kw=kw), self.assertRaises(ValueError):
                run_simulation(cfg, output_dir=None, **kw)
            with self.subTest(api="run_csi_sweep", kw=kw), self.assertRaises(ValueError):
                run_csi_sweep(cfg, output_dir="unused", **kw)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 2. Pre-flight must reject report target directory collisions BEFORE draw_channel/simulate when generate_report=True.
            single_readme_dir = root / "single_readme_dir"
            (single_readme_dir / "README.md").mkdir(parents=True)
            sweep_top_dir = root / "sweep_top_dir"
            (sweep_top_dir / "summary.json").mkdir(parents=True)
            sweep_mode_dir = root / "sweep_mode_dir"
            (sweep_mode_dir / case_name("rce", "rce") / "ue_thp_cdf.png").mkdir(parents=True)

            with (
                patch("sls.api.draw_channel", side_effect=AssertionError("must not draw_channel on blocked report target")),
                patch("sls.api.simulate", side_effect=AssertionError("must not simulate on blocked report target")),
            ):
                with self.assertRaisesRegex(ValueError, "directory"):
                    run_simulation(cfg, single_readme_dir, generate_report=True, verbose=False)
                with self.assertRaisesRegex(ValueError, "directory"):
                    run_csi_sweep(cfg, sweep_top_dir, generate_report=True, verbose=False)
                with self.assertRaisesRegex(ValueError, "directory"):
                    run_csi_sweep(cfg, sweep_mode_dir, generate_report=True, verbose=False)

            # 3. --report-only on a sweep with a blocked top-level or 4th-mode report target must NOT overwrite mode 1.
            valid_sweep = root / "valid_sweep"
            run_csi_sweep(cfg, valid_sweep, resume=False, generate_report=True, verbose=False)
            m1_readme = valid_sweep / case_name("ice", "ice") / "README.md"
            sentinel = "# KEEP MODE 1 INTACT\n"
            m1_readme.write_text(sentinel, encoding="utf8")
            top_readme = valid_sweep / "README.md"
            top_readme.unlink()
            top_readme.mkdir()
            with self.assertRaisesRegex(ValueError, "directory"):
                cli_main(["--report-only", "--output", str(valid_sweep)])
            self.assertEqual(m1_readme.read_text(encoding="utf8"), sentinel)

            # 4. CLI coupled auto-overrides for --channel-model four-group, --mu-prediction single_user, and full codebook subset.
            captured = []

            def fake_run(c, output_dir, **_kwargs):
                captured.append(c)
                return {"configuration": {}, "records": [], "summary": {}}

            out_cli = root / "cli_coupled"
            with patch("sls.api.run_simulation", side_effect=fake_run):
                self.assertEqual(
                    cli_main(["--preset", "smoke", "--channel-model", "four-group", "--output", str(out_cli)]),
                    0,
                )
                self.assertEqual(
                    cli_main(["--preset", "high_fidelity", "--mu-prediction", "single_user", "--output", str(out_cli)]),
                    0,
                )
                self.assertEqual(
                    cli_main(
                        [
                            "--preset",
                            "high_fidelity",
                            "--codebook-subset",
                            "fullyAndPartialAndNonCoherent",
                            "--output",
                            str(out_cli),
                        ]
                    ),
                    0,
                )
            self.assertEqual(
                (captured[0].channel_model, captured[0].mu_irc, captured[0].srs_model, captured[0].mu_prediction),
                ("four-group", False, "fixed_nmse", "single_user"),
            )
            self.assertEqual((captured[1].mu_prediction, captured[1].dmrs_symbols), ("single_user", 1))
            self.assertEqual(
                (captured[2].precoding, captured[2].codebook_subset, captured[2].full_power_mode),
                ("codebook", "fullyAndPartialAndNonCoherent", "full"),
            )

            # Explicit contradictory CLI flags must still fail cleanly with exit code 2.
            for bad_argv in (
                ["--preset", "smoke", "--channel-model", "four-group", "--mu-irc"],
                ["--preset", "high_fidelity", "--codebook-subset", "fullyAndPartialAndNonCoherent", "--full-power-mode", "mode1"],
            ):
                with self.subTest(bad_argv=bad_argv), self.assertRaises(SystemExit) as ctx:
                    cli_main(bad_argv)
                self.assertEqual(ctx.exception.code, 2)

    def test_round4_zero_visible_gpus_windows_paths_cli_cascades_and_traffic_case_hardening(self):
        import importlib.util
        import numpy as np
        from sls.config import SimConfig
        from sls.engine import TrafficCase

        script_path = REPO_ROOT / "tools" / "calibrate_r19_edge_bler.py"
        spec = importlib.util.spec_from_file_location("calibrate_r19_edge_bler_r4", script_path)
        cal_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cal_mod)

        # 1. CUDA_VISIBLE_DEVICES="" on Windows + PyTorch reports is_available()==True and device_count()==0.
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=0),
        ):
            self.assertEqual(resolve_device("auto"), "cpu")
            self.assertEqual(cal_mod._resolve_device("auto"), "cpu")
            self.assertEqual(preset_config("smoke").device, "cpu")
            with self.assertRaisesRegex(ValueError, "out of range"):
                resolve_device("cuda:0")
            with self.assertRaisesRegex(ValueError, "out of range"):
                cal_mod._resolve_device("cuda:0")
            captured_zero_gpu = []
            with (
                tempfile.TemporaryDirectory() as tmp_dev,
                patch("sls.api.run_simulation", side_effect=lambda c, o, **_k: captured_zero_gpu.append(c) or {}),
            ):
                self.assertEqual(cli_main(["--preset", "smoke", "--output", str(Path(tmp_dev) / "out")]), 0)
            self.assertEqual(captured_zero_gpu[0].device, "cpu")

        # 2. CLI single-flag downward/upward auto-cascades + strict contradiction rejection.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_cli = root / "cli_r4"
            captured = []

            def fake_run(c, output_dir, **_kwargs):
                captured.append(c)
                return {"configuration": {}, "records": [], "summary": {}}

            with patch("sls.api.run_simulation", side_effect=fake_run):
                for argv in (
                    ["--preset", "smoke", "--no-pf-admission", "--output", str(out_cli)],
                    ["--preset", "smoke", "--no-rank1-rescue", "--output", str(out_cli)],
                    ["--preset", "smoke", "--dmrs-model", "legacy_ls", "--output", str(out_cli)],
                    ["--preset", "smoke", "--rank-policy", "goodput", "--output", str(out_cli)],
                    ["--preset", "smoke", "--rank-policy", "headroom", "--output", str(out_cli)],
                    ["--preset", "high_fidelity", "--no-pf-admission", "--output", str(out_cli)],
                    ["--preset", "high_fidelity", "--no-rank1-rescue", "--output", str(out_cli)],
                    ["--preset", "high_fidelity", "--dmrs-model", "legacy_ls", "--output", str(out_cli)],
                    ["--preset", "high_fidelity", "--rank-policy", "goodput", "--output", str(out_cli)],
                    ["--preset", "smoke", "--codebook-subset", "partialAndNonCoherent", "--output", str(out_cli)],
                ):
                    with self.subTest(argv=argv):
                        self.assertEqual(cli_main(argv), 0)

            self.assertEqual(
                (captured[0].pf_admission, captured[0].rank1_rescue, captured[0].mu_irc, captured[0].mu_prediction),
                (False, False, False, "single_user"),
            )
            self.assertEqual(
                (captured[1].pf_admission, captured[1].rank1_rescue, captured[1].mu_irc, captured[1].mu_prediction),
                (True, False, False, "single_user"),
            )
            self.assertEqual((captured[2].dmrs_model, captured[2].mu_irc), ("legacy_ls", False))
            self.assertEqual((captured[3].rank_policy, captured[3].mu_irc), ("goodput", False))
            self.assertEqual((captured[4].rank_policy, captured[4].mu_irc), ("headroom", False))
            self.assertEqual(
                (captured[5].pf_admission, captured[5].rank1_rescue, captured[5].mu_irc, captured[5].dmrs_symbols, captured[5].ruu_mode),
                (False, False, False, 1, "flat"),
            )
            self.assertEqual(
                (captured[9].precoding, captured[9].codebook_subset, captured[9].full_power_mode),
                ("codebook", "partialAndNonCoherent", "full"),
            )

            for bad_argv in (
                ["--preset", "smoke", "--no-pf-admission", "--rank1-rescue"],
                ["--preset", "smoke", "--no-rank1-rescue", "--mu-irc"],
                ["--preset", "smoke", "--dmrs-model", "legacy_ls", "--mu-irc"],
                ["--preset", "smoke", "--rank-policy", "goodput", "--mu-irc"],
                ["--preset", "smoke", "--precoding", "svd", "--codebook-subset", "nonCoherent"],
            ):
                with self.subTest(contradiction=bad_argv), self.assertRaises(SystemExit) as ctx:
                    cli_main(bad_argv)
                self.assertEqual(ctx.exception.code, 2)

            # 3. Windows reserved device names & illegal path syntax rejected during preflight BEFORE simulation/read.
            if os.name == "nt":
                cfg_cpu = preset_config("smoke", device="cpu", users_per_sector=1, warmup_slots=5, measurement_slots=5)
                bad_paths = ("CON", "NUL", "AUX", "PRN", "COM1", "LPT1", str(root / "CON.json"), str(root / "bad?name"), "C::bad")
                with (
                    patch("sls.api.draw_channel", side_effect=AssertionError("must not draw_channel on invalid path")),
                    patch("sls.api.simulate", side_effect=AssertionError("must not simulate on invalid path")),
                ):
                    for bp in bad_paths:
                        with self.subTest(api_bad_path=bp), self.assertRaises(ValueError):
                            run_simulation(cfg_cpu, bp, verbose=False)
                        with self.subTest(cal_bad_path=bp), self.assertRaises(ValueError):
                            cal_mod._validate_output_path(bp)

        # 4. TrafficCase accepts CPU/CUDA torch.Tensor and list serving, and rejects bad window or serving range.
        net = SimConfig(num_rings=0, users_per_sector=1)
        tc_tensor = TrafficCase("full_buffer", 42, torch.tensor([0, 1, 2]), 0, 5, network=net)
        tc_list = TrafficCase("full_buffer", 42, [0, 1, 2], 0, 5, network=net)
        np.testing.assert_array_equal(tc_tensor.mac.sector, tc_list.mac.sector)
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            tc_cuda = TrafficCase("full_buffer", 42, torch.tensor([0, 1, 2], device="cuda:0"), 0, 5, network=net)
            np.testing.assert_array_equal(tc_cuda.mac.sector, np.array([0, 1, 2]))
        for bad_tc in (
            dict(serving=np.array([0, 1, 2]), start=5, end=5),
            dict(serving=np.array([0, 1, 2]), start=10, end=5),
            dict(serving=np.array([0, 1, 2]), start=-1, end=5),
            dict(serving=np.array([0, 1, 2]), start=True, end=5),
            dict(serving=np.array([0, 1, 99]), start=0, end=5),
            dict(serving=[True, False, True], start=0, end=5),
        ):
            with self.subTest(bad_tc=bad_tc), self.assertRaises(ValueError):
                TrafficCase("full_buffer", 42, bad_tc["serving"], bad_tc["start"], bad_tc["end"], network=net)

    def test_simulation_hash_falls_back_to_sionna_no_rt_with_identical_digest(self):
        from importlib.metadata import PackageNotFoundError, version as real_version
        from sls.engine import simulation_hash

        try:
            installed_ver = real_version("sionna")
        except PackageNotFoundError:
            installed_ver = real_version("sionna-no-rt")

        def fake_sionna(name):
            if name == "sionna":
                return installed_ver
            return real_version(name)

        def fake_no_rt(name):
            if name == "sionna":
                raise PackageNotFoundError("sionna")
            if name == "sionna-no-rt":
                return installed_ver
            return real_version(name)

        opts = (True, True, "pilot_ls", "receiver", 0)
        kw = dict(
            dmrs_symbols=2,
            precoding="codebook",
            codebook_subset="partialAndNonCoherent",
            full_power_mode="mode1",
            ruu_mode="linear",
        )
        with patch("importlib.metadata.version", side_effect=fake_sionna):
            digest_full = simulation_hash(*opts, **kw)
        with patch("importlib.metadata.version", side_effect=fake_no_rt):
            digest_no_rt = simulation_hash(*opts, **kw)
        self.assertEqual(digest_full, digest_no_rt)


if __name__ == "__main__":
    unittest.main()
