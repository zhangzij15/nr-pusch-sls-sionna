"""Reporting, ECDF plotting, and paired bootstrap statistics for R19 PUSCH SLS runs."""

import csv
import hashlib
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import tempfile

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import FixedFormatter, FixedLocator, PercentFormatter


CSI_MODES = (("ice", "ice"), ("ice", "rce"), ("rce", "ice"), ("rce", "rce"))
_STYLES = (
    ("#0072B2", "-", "o"),
    ("#D55E00", "--", "s"),
    ("#008767", "-.", "^"),
    ("#8D559B", ":", "D"),
)


def case_name(srs: str, dmrs: str) -> str:
    return f"srs_{srs}_dmrs_{dmrs}"


def parameter_text(value: float) -> str:
    """Format numeric parameters compactly while normalizing -0.0 to '0'."""
    if value == 0:
        value = 0.0
    short = f"{value:g}"
    return short if float(short) == value else repr(float(value))


def power_signature(max_dbm: float, noise_figure_db: float) -> str:
    return f"power={parameter_text(max_dbm)},nf={parameter_text(noise_figure_db)}"


def _reject_nonfinite_json(token: str):
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def _load_strict_json(path: Path):
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"Unable to read JSON file {path.name}: {exc}") from exc
    try:
        return json.loads(text, parse_constant=_reject_nonfinite_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path.name}: {exc}") from exc


def _load_optional_config(directory: Path) -> dict:
    cfg_path = directory / "configuration.json"
    if not cfg_path.exists():
        return {}
    cfg = _load_strict_json(cfg_path)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected a JSON object in {cfg_path.name}")
    return cfg


def _validate_output_dir(output_dir: str | Path) -> Path:
    if isinstance(output_dir, os.PathLike):
        raw = os.fspath(output_dir)
    elif isinstance(output_dir, str):
        raw = output_dir
    else:
        raise ValueError("output_dir must be a non-empty path")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("output_dir must be a non-empty path")
    return Path(raw)


def _require_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _require_positive_int(value, name: str) -> int:
    val = _require_int(value, name)
    if val < 1:
        raise ValueError(f"{name} must be a positive integer")
    return val


def _require_positive_finite(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a positive finite number")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return val


def seed_payload_sha256(record: dict) -> str:
    """Compute a whitespace-independent SHA-256 checksum over a seed record."""
    payload = {k: v for k, v in record.items() if k != "payload_sha256"}
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf8")).hexdigest()


def read_seed(path: str | Path) -> dict:
    """Read and checksum-verify a single saved seed JSON record."""
    path = Path(path)
    row = _load_strict_json(path)
    if not isinstance(row, dict):
        raise ValueError(f"Expected a seed record dict in {path.name}")
    checksum = row.get("payload_sha256")
    if not isinstance(checksum, str) or not checksum:
        raise ValueError(f"Missing payload_sha256 checksum in {path.name}")
    if checksum != seed_payload_sha256(row):
        raise ValueError(f"Seed payload checksum mismatch in {path.name}")
    return row


def load_seed_records(directory: str | Path) -> list[dict]:
    """Load and cross-check all seed records for a run directory."""
    directory = _validate_output_dir(directory)
    cfg_path = directory / "configuration.json"
    has_config = cfg_path.exists()
    config = _load_optional_config(directory)
    seeds_dir = directory / "seeds"

    has_seed_first = "seed_first" in config
    has_seeds = "seeds" in config
    if has_seed_first != has_seeds:
        raise ValueError("configuration.json must specify both 'seed_first' and 'seeds' or neither")
    if has_seed_first:
        seed_first = _require_int(config["seed_first"], "seed_first")
        num_seeds = _require_positive_int(config["seeds"], "seeds")
        if seed_first < 0 or seed_first + num_seeds > 2**64:
            raise ValueError("Configured seed range must fit within uint64")
        seed_paths = [(seed, seeds_dir / f"seed_{seed}.json") for seed in range(seed_first, seed_first + num_seeds)]
    else:
        found = sorted(seeds_dir.glob("seed_*.json")) if seeds_dir.is_dir() else []
        if not found:
            raise FileNotFoundError(f"No seed records found under {seeds_dir.name}")
        seed_paths = [(None, p) for p in found]

    expected = [
        config.get(k)
        for k in ("simulation_sha256", "warmup_slots", "measurement_slots", "device", "channel_model")
    ]
    declared = config.get("seed_signature_prefix")
    if declared is not None:
        if not isinstance(declared, list):
            raise ValueError("seed_signature_prefix in configuration.json must be a list")
        if "srs_csi" in config and "dmrs_csi" in config:
            declared = list(declared) + [f"srs-{config['srs_csi']}", f"dmrs-{config['dmrs_csi']}"]

    rows = []
    seen_seeds = set()
    ref_meta = None
    for expected_seed, path in seed_paths:
        row = read_seed(path)
        seed_val = _require_int(row.get("seed"), "seed")
        if expected_seed is not None and seed_val != expected_seed:
            raise ValueError(f"Seed {expected_seed} does not match the configured run or sibling seeds")
        if seed_val in seen_seeds:
            raise ValueError(f"Duplicate seed identifier {seed_val} under {seeds_dir.name}")
        seen_seeds.add(seed_val)

        has_signature = "signature" in row
        signature = row.get("signature")
        if has_signature and not isinstance(signature, list):
            raise ValueError(f"Seed {seed_val} signature must be a list")
        if (declared is not None or any(v is not None for v in expected)) and not isinstance(signature, list):
            raise ValueError(f"Seed {seed_val} does not match the configured run or sibling seeds")

        sec = _require_positive_finite(row.get("measurement_seconds"), f"measurement_seconds (seed {seed_val})")
        cases = row.get("cases")
        if not isinstance(cases, dict) or "full_buffer" not in cases or not isinstance(cases["full_buffer"], dict):
            raise ValueError(f"Seed {seed_val} is missing valid cases['full_buffer']")
        fb_bits = cases["full_buffer"].get("ue_bits")
        if not isinstance(fb_bits, list) or not fb_bits:
            raise ValueError(f"Seed {seed_val} is missing non-empty full_buffer.ue_bits")
        num_ues = len(fb_bits)
        case_keys = frozenset(cases.keys())

        if has_config:
            if (
                (declared is not None and signature != declared)
                or any(
                    value is not None and (not isinstance(signature, list) or len(signature) <= i or signature[i] != value)
                    for i, value in enumerate(expected)
                )
                or any(row.get(k) != config[k] for k in ("srs_csi", "dmrs_csi", "srs_model") if k in config)
                or row.get("dmrs_symbols", 1) != config.get("dmrs_symbols", 1)
                or row.get("precoding", "svd") != config.get("precoding", "svd")
                or row.get("codebook_subset", "fullyAndPartialAndNonCoherent")
                != config.get("codebook_subset", "fullyAndPartialAndNonCoherent")
                or row.get("full_power_mode", "full") != config.get("full_power_mode", "full")
                or row.get("ruu_mode", "flat") != config.get("ruu_mode", "flat")
            ):
                raise ValueError(f"Seed {seed_val} does not match the configured run or sibling seeds")

        meta = (
            has_signature,
            signature,
            row.get("srs_csi"),
            row.get("dmrs_csi"),
            row.get("srs_model"),
            row.get("dmrs_symbols", 1),
            row.get("precoding", "svd"),
            row.get("codebook_subset", "fullyAndPartialAndNonCoherent"),
            row.get("full_power_mode", "full"),
            row.get("ruu_mode", "flat"),
            sec,
            num_ues,
            case_keys,
        )
        if ref_meta is None:
            ref_meta = meta
        elif meta != ref_meta:
            raise ValueError(f"Seed {seed_val} does not match the configured run or sibling seeds")
        rows.append(row)
    return sorted(rows, key=lambda r: int(r["seed"]))


def _ratio(num: float, den: float) -> float | None:
    return float(num) / float(den) if den else None


def _fmt(val: float | None, spec: str = ".3f") -> str:
    return "—" if val is None else format(val, spec)


def step_points(rates) -> tuple[np.ndarray, np.ndarray]:
    """Return unique sorted values and cumulative sample counts for an ECDF."""
    arr = np.asarray(rates, dtype=float).ravel()
    if arr.size == 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=np.int64)
    if not np.isfinite(arr).all():
        raise ValueError("ECDF rates must be finite")
    x, counts = np.unique(arr, return_counts=True)
    return x, counts.cumsum()


def ecdf_quantiles(rates, probs=(0.05, 0.25, 0.50, 0.75, 0.95)) -> dict[str, float | None]:
    """Return step-function ECDF quantiles using inverted_cdf."""
    arr = np.asarray(rates, dtype=float).ravel()
    labels = [f"p{int(round(100 * p))}" for p in probs]
    if arr.size == 0:
        return {label: None for label in labels}
    if not np.isfinite(arr).all():
        raise ValueError("ECDF rates must be finite")
    qs = np.quantile(arr, probs, method="inverted_cdf")
    return {label: float(q) for label, q in zip(labels, qs, strict=True)}


def _radio_summary(cases: list[dict]) -> dict:
    init_tx = init_nack = retry_tx = retry_nack = 0
    init_mcs_sum = all_mcs_sum = 0
    init_ranks = np.zeros(4, dtype=np.int64)
    all_ranks = np.zeros(4, dtype=np.int64)
    for case in cases:
        for entry in case.get("radio_counts", ()):
            n = int(entry["tbs_count"])
            e = int(entry["nacks"])
            mcs = int(entry["mcs"])
            rank = int(entry["rank"])
            if n < 0 or e < 0 or e > n or not 0 <= mcs <= 28 or not 1 <= rank <= 4:
                raise ValueError("Invalid radio_counts entry")
            all_mcs_sum += mcs * n
            all_ranks[rank - 1] += n
            if entry["attempt"] == "initial":
                init_tx += n
                init_nack += e
                init_mcs_sum += mcs * n
                init_ranks[rank - 1] += n
            elif entry["attempt"] == "retry":
                retry_tx += n
                retry_nack += e
            else:
                raise ValueError(f"Unknown attempt type: {entry['attempt']!r}")
    all_tx = init_tx + retry_tx
    all_nack = init_nack + retry_nack
    return {
        "initial_attempts": init_tx,
        "initial_nacks": init_nack,
        "initial_bler": _ratio(init_nack, init_tx),
        "retry_attempts": retry_tx,
        "retry_nacks": retry_nack,
        "retry_bler": _ratio(retry_nack, retry_tx),
        "all_attempts": all_tx,
        "all_nacks": all_nack,
        "all_attempt_bler": _ratio(all_nack, all_tx),
        "mean_initial_mcs": _ratio(init_mcs_sum, init_tx),
        "mean_all_mcs": _ratio(all_mcs_sum, all_tx),
        "initial_rank_shares": {str(i + 1): _ratio(int(init_ranks[i]), init_tx) for i in range(4)},
        "all_rank_shares": {str(i + 1): _ratio(int(all_ranks[i]), all_tx) for i in range(4)},
    }


def _finite_values(sequences) -> np.ndarray:
    vals = [float(v) for seq in sequences for v in seq if v is not None and np.isfinite(float(v))]
    return np.asarray(vals, dtype=float)


def _optional_diagnostics(rows: list[dict], traffic: str) -> dict:
    cases = [r["cases"][traffic] for r in rows]
    extra = {}

    if all("occupied_cell_band_slots" in c.get("measurement_counts", {}) for c in cases):
        occupied = shared = shared_ue_att = used_prbs = ruu_matrices = ruu_dof = 0
        all_tx = 0
        group_counts = {2: 0, 3: 0, 4: 0}
        has_group_counts = False
        refs = []
        for c in cases:
            m = c["measurement_counts"]
            occupied += int(m["occupied_cell_band_slots"])
            shared += int(m.get("mu_shared_cell_band_slots", 0))
            shared_ue_att += int(m.get("mu_shared_ue_attempts", 0))
            used_prbs += int(m.get("used_prb_slots", 0))
            if any(f"mu_shared_groups_{size}" in m for size in (2, 3, 4)):
                has_group_counts = True
                for size in (2, 3, 4):
                    group_counts[size] += int(m.get(f"mu_shared_groups_{size}", 0))
            all_tx += int(np.asarray(c.get("ue_attempt_rank_counts", 0)).sum())
            inf = c.get("interference", {})
            ruu_matrices += int(inf.get("ruu_matrix_count", 0))
            ruu_dof += int(inf.get("ruu_residual_dof_total", 0))
            if "mu_reference" in inf:
                arr = np.asarray(inf["mu_reference"], dtype=float)
                if arr.size:
                    arr = arr.reshape(-1, 4)
                    arr = arr[np.isfinite(arr).all(axis=1)]
                    if arr.size:
                        refs.append(arr)
        pair_slots = group_counts[2] if has_group_counts else shared
        paired_ue_att = 2 * pair_slots if has_group_counts else shared_ue_att
        mu_info = {
            "occupied_cell_band_slots": occupied,
            "shared_cell_band_slots": shared,
            "simultaneous_pair_fraction": _ratio(pair_slots, occupied),
            "paired_ue_attempts": paired_ue_att,
            "paired_ue_attempt_fraction": _ratio(paired_ue_att, all_tx),
            "simultaneous_mu_fraction": _ratio(shared, occupied),
            "shared_ue_attempts": shared_ue_att,
            "shared_ue_attempt_fraction": _ratio(shared_ue_att, all_tx),
            "used_prb_slots": used_prbs,
            "ruu_matrix_count": ruu_matrices,
            "ruu_residual_dof_total": ruu_dof,
            "matched_mu_sample_count": sum(len(a) for a in refs),
        }
        if has_group_counts:
            mu_info["shared_grants_by_ue_count"] = {str(k): v for k, v in group_counts.items()}
        if refs:
            sinr_db = np.concatenate(refs, axis=0)
            loss = sinr_db[:, :-1] - sinr_db[:, 1:]
            names = ("full_oracle_minus_beam_oracle", "beam_oracle_minus_ice_ruu", "ice_ruu_minus_rce_ruu")
            mu_info["matched_receiver_losses_db"] = {
                name: {
                    "p5_p50_p95_db": np.quantile(delta, [0.05, 0.50, 0.95]).tolist(),
                    "negative_fraction": float((delta < 0).mean()),
                }
                for name, delta in zip(names, loss.T, strict=True)
            }
        extra["mu_scheduling"] = mu_info

    if all("same_grant_forecast_error" in c for c in cases):
        total = sum(int(c["same_grant_forecast_error"]["total_layer_frequency_points"]) for c in cases)
        points = sum(int(c["same_grant_forecast_error"]["previous_su"]["points"]) for c in cases)
        fc = {"points": points, "total_layer_frequency_points": total}
        for model in ("previous_su", "matched_mu"):
            sampled = [
                c["same_grant_forecast_error"][model]
                for c in cases
                if c["same_grant_forecast_error"][model]["points"]
                and c["same_grant_forecast_error"][model]["mean_abs_db"] is not None
            ]
            model_points = sum(int(s["points"]) for s in sampled)
            fc[model] = {
                "sample_weighted_mean_abs_db": (
                    sum(s["points"] * s["mean_abs_db"] for s in sampled) / model_points
                    if model_points and sampled
                    else None
                ),
                "mean_seed_signed_p5_p50_p95_db": (
                    np.mean([s["signed_p5_p50_p95_db"] for s in sampled], axis=0).tolist() if sampled else []
                ),
            }
        extra["same_grant_forecast_error"] = fc

    oracle_pts = [p for c in cases for p in c.get("interference", {}).get("mu_oracle", ())]
    if oracle_pts:
        triples = np.array(
            [[p["receiver_rate"], p["precoder_logdet"], p["optimal_logdet"]] for p in oracle_pts],
            dtype=float,
        )
        gaps = np.diff(triples, axis=1)
        semi = [float(p["semiunitarity_error"]) for p in oracle_pts]
        extra["same_grant_oracle"] = {
            "points": len(oracle_pts),
            "mean_rates_bps_hz": triples.mean(axis=0).tolist(),
            "min_gaps_bps_hz": gaps.min(axis=0).tolist(),
            "max_semiunitarity_error": max(semi),
            "all_bounds_satisfied": bool(np.all(gaps >= -1e-3)),
        }

    srs_list = [c.get("interference", {}).get("srs_estimation") for c in cases]
    if all(isinstance(d, dict) for d in srs_list):
        ls = _finite_values(d.get("ue_ls_nmse_db", ()) for d in srs_list)
        est = _finite_values(d.get("ue_nmse_db", ()) for d in srs_list)
        foreign = _finite_values(d.get("ue_foreign_ls_nmse_db", ()) for d in srs_list)
        reports = sum(int(d["reports"]) for d in srs_list)
        capped = sum(int(d["power_capped_reports"]) for d in srs_list)
        extra["srs_estimation"] = {
            "ues": int(est.size),
            "reports": reports,
            "power_capped_reports": capped,
            "power_capped_fraction": _ratio(capped, reports),
            "ls_nmse_p5_p50_p95_db": np.quantile(ls, [0.05, 0.50, 0.95]).tolist() if ls.size else [],
            "estimate_nmse_p5_p50_p95_db": np.quantile(est, [0.05, 0.50, 0.95]).tolist() if est.size else [],
            "foreign_ls_p5_p50_p95_db": np.quantile(foreign, [0.05, 0.50, 0.95]).tolist() if foreign.size else [],
        }

    return extra


def _rates_matrix(rows: list[dict], traffic: str) -> np.ndarray:
    mats = []
    for row in rows:
        sec = _require_positive_finite(row.get("measurement_seconds"), f"measurement_seconds (seed {row.get('seed')})")
        cases = row.get("cases")
        if not isinstance(cases, dict) or traffic not in cases or not isinstance(cases[traffic], dict):
            raise ValueError(f"Missing {traffic} case at seed {row.get('seed')}")
        bits = np.asarray(cases[traffic]["ue_bits"])
        if bits.ndim != 1 or bits.size == 0 or bits.dtype.kind not in "ui" or np.any(bits < 0):
            raise ValueError(f"Invalid {traffic}.ue_bits at seed {row.get('seed')}")
        mats.append(bits.astype(float) / (1e6 * sec))
    if len({m.size for m in mats}) != 1:
        raise ValueError("All seeds must have the same number of UEs")
    return np.stack(mats, axis=0)


def summarize_single_run(rows: list[dict], *, traffic: str = "full_buffer", config: dict | None = None) -> dict:
    """Aggregate UE throughput, BLER, rank, speed, and optional MU/SRS diagnostics."""
    if not rows:
        raise ValueError("Expected at least one seed record")
    if config is not None and not isinstance(config, dict):
        raise ValueError("config must be a dict or None")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each seed record must be a dict")
        _require_int(row.get("seed"), "seed")
    ordered = sorted(rows, key=lambda r: int(r["seed"]))
    seeds = [int(r["seed"]) for r in ordered]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seed records must have unique seed identifiers")
    rates = _rates_matrix(ordered, traffic)
    cases = [r["cases"][traffic] for r in ordered]
    radio = _radio_summary(cases)

    per_seed = []
    for row, seed_rates, case in zip(ordered, rates, cases, strict=True):
        s_radio = _radio_summary([case])
        rt = row.get("runtime_seconds", 0.0)
        if isinstance(rt, bool) or not isinstance(rt, Real) or not math.isfinite(float(rt)) or float(rt) < 0.0:
            raise ValueError(f"runtime_seconds must be finite and nonnegative (seed {row.get('seed')})")
        per_seed.append({
            "seed": int(row["seed"]),
            "system_mbps": float(seed_rates.sum()),
            "mean_ue_mbps": float(seed_rates.mean()),
            "zero_rate_ues": int((seed_rates == 0).sum()),
            "quantiles_mbps": ecdf_quantiles(seed_rates),
            "initial_attempts": s_radio["initial_attempts"],
            "initial_bler": s_radio["initial_bler"],
            "all_attempt_bler": s_radio["all_attempt_bler"],
            "runtime_seconds": float(rt),
        })

    speed_groups = {}
    if all(isinstance(r.get("ue_metadata"), dict) and "speed_kmh" in r["ue_metadata"] for r in ordered):
        speed_rows = []
        for r in ordered:
            arr = np.asarray(r["ue_metadata"]["speed_kmh"], dtype=float)
            if arr.ndim != 1 or arr.size != rates.shape[1]:
                raise ValueError(
                    f"ue_metadata.speed_kmh length ({arr.size if arr.ndim == 1 else arr.shape}) "
                    f"does not match ues_per_seed ({rates.shape[1]}) at seed {r.get('seed')}"
                )
            if not np.isfinite(arr).all():
                raise ValueError(f"ue_metadata.speed_kmh must be finite at seed {r.get('seed')}")
            speed_rows.append(arr)
        speeds = np.stack(speed_rows, axis=0)
        for kmh in sorted({float(v) for v in np.unique(speeds)}):
            grp = rates[speeds == kmh]
            key = parameter_text(kmh)
            q = ecdf_quantiles(grp, (0.05, 0.50, 0.95))
            speed_groups[key] = {
                "ues": int(grp.size),
                "mean_ue_mbps": float(grp.mean()) if grp.size else None,
                "p5_mbps": q["p5"],
                "median_ue_mbps": q["p50"],
                "p95_mbps": q["p95"],
            }

    power_extra = {}
    if all("power_statistics_basis" in c for c in cases):
        bases = {c["power_statistics_basis"] for c in cases}
        if len(bases) != 1:
            raise ValueError(f"Inconsistent power_statistics_basis across seeds: {sorted(bases)}")
        power_extra["power_statistics_basis"] = next(iter(bases))
    if all("power_capped_attempts" in c.get("measurement_counts", {}) for c in cases):
        power_capped = sum(int(c["measurement_counts"]["power_capped_attempts"]) for c in cases)
        power_extra["power_capped_attempts"] = power_capped
        power_extra["power_capped_fraction"] = _ratio(power_capped, radio["all_attempts"])
    if all("power_target_capped_attempts" in c.get("measurement_counts", {}) for c in cases):
        target_capped = sum(int(c["measurement_counts"]["power_target_capped_attempts"]) for c in cases)
        power_extra["power_target_capped_attempts"] = target_capped
        power_extra["power_target_capped_fraction"] = _ratio(target_capped, radio["all_attempts"])

    zero_ues = int((rates == 0).sum())
    summary = {
        "traffic": traffic,
        "seeds": seeds,
        "num_seeds": len(seeds),
        "ues": int(rates.size),
        "ues_per_seed": int(rates.shape[1]),
        "zero_rate_ues": zero_ues,
        "zero_rate_fraction": _ratio(zero_ues, rates.size),
        "quantiles_mbps": ecdf_quantiles(rates),
        "mean_ue_mbps": float(rates.mean()),
        "system_mbps": float(rates.sum(axis=1).mean()),
        "system_mbps_per_seed": [float(v) for v in rates.sum(axis=1)],
        **radio,
        **power_extra,
        "speed_groups": speed_groups,
        "per_seed": per_seed,
        **_optional_diagnostics(ordered, traffic),
    }
    srs_csi = config.get("srs_csi") if config is not None else None
    dmrs_csi = config.get("dmrs_csi") if config is not None else None
    if srs_csi is None and "srs_csi" in ordered[0]:
        srs_csi = ordered[0]["srs_csi"]
    if dmrs_csi is None and "dmrs_csi" in ordered[0]:
        dmrs_csi = ordered[0]["dmrs_csi"]
    if srs_csi is not None or dmrs_csi is not None:
        summary["srs_csi"] = srs_csi
        summary["dmrs_csi"] = dmrs_csi
    return summary


def paired_bootstrap_change(base, variant, seeds=None, *, draws: int = 4000, rng_seed: int = 41803) -> dict:
    """Compute paired relative/absolute system throughput change and 95% drop-level bootstrap CI."""
    draws = _require_positive_int(draws, "draws")
    base = np.asarray(base, dtype=float)
    variant = np.asarray(variant, dtype=float)
    if base.ndim != 1 or base.size == 0 or variant.shape != base.shape:
        raise ValueError("Expected nonempty 1D paired arrays of equal length")
    if not (np.isfinite(base).all() and np.isfinite(variant).all()):
        raise ValueError("Paired throughput arrays must be finite")
    n = base.size
    seed_list = list(range(n)) if seeds is None else list(seeds)
    if len(seed_list) != n:
        raise ValueError("Length of seeds must match paired array length")
    delta = float(variant.mean() - base.mean())
    base_mean = float(base.mean())
    change = float(variant.mean() / base_mean - 1.0) if base_mean > 0 else None
    if n == 1:
        delta_ci = [delta, delta]
        change_ci = [change, change] if change is not None else None
    else:
        idx = np.random.default_rng(rng_seed).integers(0, n, size=(draws, n))
        b_boot = base[idx].mean(axis=1)
        v_boot = variant[idx].mean(axis=1)
        delta_ci = np.quantile(v_boot - b_boot, [0.025, 0.975]).tolist()
        change_ci = (
            np.quantile(v_boot / b_boot - 1.0, [0.025, 0.975]).tolist()
            if np.all(b_boot > 0)
            else None
        )
    return {
        "num_seeds": n,
        "delta_mbps": delta,
        "delta_95ci_mbps": delta_ci,
        "change": change,
        "change_95ci": change_ci,
        "change_by_seed": {
            str(s): (float(v / b - 1.0) if b > 0 else None)
            for s, b, v in zip(seed_list, base, variant, strict=True)
        },
        "delta_by_seed_mbps": {
            str(s): float(v - b) for s, b, v in zip(seed_list, base, variant, strict=True)
        },
    }


def srs_quantile_changes(curves: dict, seeds=None, *, draws: int = 4000, rng_seed: int = 41803) -> dict:
    """Compute paired drop-resampled P5/P50/P95 shifts when switching SRS ICE -> RCE."""
    draws = _require_positive_int(draws, "draws")
    result = {}
    for dmrs in ("ice", "rce"):
        ice = np.asarray(curves[case_name("ice", dmrs)], dtype=float)
        rce = np.asarray(curves[case_name("rce", dmrs)], dtype=float)
        if ice.ndim == 1:
            ice = ice[None, :]
        if rce.ndim == 1:
            rce = rce[None, :]
        if ice.ndim != 2 or ice.shape != rce.shape or ice.shape[0] < 1 or ice.shape[1] < 1:
            raise ValueError("Expected paired 2D (seeds, ues) arrays for SRS quantile comparison")
        if not (np.isfinite(ice).all() and np.isfinite(rce).all()):
            raise ValueError("SRS quantile comparison arrays must be finite")
        n_seeds = ice.shape[0]
        if seeds is not None and len(list(seeds)) != n_seeds:
            raise ValueError("Length of seeds must match curve seed axis")
        base = np.quantile(ice, [0.05, 0.50, 0.95], method="inverted_cdf")
        variant = np.quantile(rce, [0.05, 0.50, 0.95], method="inverted_cdf")
        if n_seeds == 1:
            result[dmrs] = {}
            for i, key in enumerate(("p5", "p50", "p95")):
                d = float(variant[i] - base[i])
                c = float(variant[i] / base[i] - 1.0) if base[i] > 0 else None
                result[dmrs][key] = {
                    "delta_mbps": d,
                    "delta_95ci_mbps": [d, d],
                    "change": c,
                    "change_95ci": [c, c] if c is not None else None,
                }
            continue
        idx = np.random.default_rng(rng_seed).integers(0, n_seeds, size=(draws, n_seeds))
        effects, refs = [], []
        for batch in np.array_split(idx, min(20, draws)):
            a = np.quantile(ice[batch].reshape(len(batch), -1), [0.05, 0.50, 0.95], axis=1, method="inverted_cdf")
            b = np.quantile(rce[batch].reshape(len(batch), -1), [0.05, 0.50, 0.95], axis=1, method="inverted_cdf")
            effects.append(b - a)
            refs.append(a)
        diff = np.concatenate(effects, axis=1)
        ref = np.concatenate(refs, axis=1)
        result[dmrs] = {}
        for i, key in enumerate(("p5", "p50", "p95")):
            result[dmrs][key] = {
                "delta_mbps": float(variant[i] - base[i]),
                "delta_95ci_mbps": np.quantile(diff[i], [0.025, 0.975]).tolist(),
                "change": float(variant[i] / base[i] - 1.0) if base[i] > 0 else None,
                "change_95ci": (
                    np.quantile(diff[i] / ref[i], [0.025, 0.975]).tolist()
                    if np.all(ref[i] > 0)
                    else None
                ),
            }
    return result


def _add_p5_zoom_inset(
    ax,
    curve_records: list[tuple[str, str, np.ndarray, np.ndarray, float, str, str, str]],
    *,
    xmax: float,
) -> None:
    """Add a 0-10% cell-edge zoom inset highlighting the 5% (P5) UE region when clear."""
    if not curve_records or xmax <= 0.0:
        return
    p10_vals = [float(np.quantile(rates, 0.10, method="inverted_cdf")) for _, _, rates, _, _, _, _, _ in curve_records]
    max_p10 = max(p10_vals, default=0.0)
    if max_p10 <= 0.0:
        return
    zx_max = min(0.42 * xmax, max(1.0, 1.12 * max_p10))
    zy_max = 0.10
    if zx_max <= 0.0 or zx_max >= 0.42 * xmax:
        return

    # Verify the lower-right inset area is clear of curves before adding the zoom box.
    inset_bounds = (0.50, 0.105, 0.485, 0.445)
    x_left_data = (-0.007 + 1.007 * inset_bounds[0]) * xmax
    y_top_data = -0.008 + 1.020 * (inset_bounds[1] + inset_bounds[3])
    for _, _, rates, _, _, _, _, _ in curve_records:
        if float(np.mean(rates <= x_left_data)) < y_top_data + 0.03:
            return

    # Highlight the zoomed region on the main axes.
    ax.add_patch(
        Rectangle(
            (0.0, 0.0),
            zx_max,
            zy_max,
            facecolor="#F1F5F9",
            edgecolor="none",
            alpha=0.70,
            zorder=1,
        )
    )
    ax.add_patch(
        Rectangle(
            (0.0, 0.0),
            zx_max,
            zy_max,
            facecolor="none",
            edgecolor="#475569",
            lw=0.95,
            ls="--",
            zorder=5,
        )
    )

    axins = ax.inset_axes(list(inset_bounds))
    axins.set_facecolor("white")
    axins.axhline(0.05, color="#334155", ls="--", lw=0.95, alpha=0.75, zorder=2)

    p5_entries = []
    for srs, dmrs, rates, step_xy, p5_val, color, ls, marker in curve_records:
        x_step, p_step = step_xy
        axins.step(
            np.r_[0.0, x_step, xmax],
            np.r_[0.0, p_step, 1.0],
            where="post",
            color=color,
            ls=ls,
            lw=1.75,
            zorder=4,
        )
        axins.plot(
            [p5_val, p5_val],
            [0.0, 0.05],
            color=color,
            ls=":",
            lw=0.9,
            alpha=0.7,
            zorder=3,
        )
        (handle,) = axins.plot(
            [p5_val],
            [0.05],
            color=color,
            ls=ls,
            lw=1.5,
            marker=marker,
            ms=5.2,
            markerfacecolor="white",
            markeredgewidth=1.35,
            zorder=6,
        )
        p5_entries.append((p5_val, handle, f"{srs.upper()}/{dmrs.upper()}: {p5_val:.2f}"))

    axins.text(
        0.985 * zx_max,
        0.0525,
        "5% (P5)",
        ha="right",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
        color="#334155",
        zorder=7,
    )
    axins.set_xlim(-0.02 * zx_max, zx_max)
    axins.set_ylim(-0.002, zy_max + 0.004)
    axins.yaxis.set_major_locator(FixedLocator([0.0, 0.025, 0.05, 0.075, 0.10]))
    axins.yaxis.set_major_formatter(FixedFormatter(["0%", "2.5%", "5%", "7.5%", "10%"]))
    axins.tick_params(labelsize=7.5, length=3, pad=2, colors="#334155")
    axins.set_xlabel("Goodput (Mbit/s)", fontsize=7.5, labelpad=2, color="#334155")
    axins.set_title("Cell-edge zoom (0–10% CDF)", fontsize=8.5, fontweight="bold", color="#1E293B", pad=4)
    axins.grid(alpha=0.22, lw=0.65)
    for spine in axins.spines.values():
        spine.set_edgecolor("#475569")
        spine.set_linewidth(0.9)

    p5_entries.sort(key=lambda item: item[0], reverse=True)
    leg = axins.legend(
        [item[1] for item in p5_entries],
        [item[2] for item in p5_entries],
        title="P5 (Mbit/s)",
        title_fontsize=7.2,
        fontsize=7.0,
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.92,
        handlelength=1.8,
        handletextpad=0.5,
        borderpad=0.35,
        labelspacing=0.25,
    )
    leg.get_title().set_fontweight("bold")
    leg.get_title().set_color("#1E293B")
    leg.get_frame().set_linewidth(0.75)

    for (xy_main, xy_ins) in (((zx_max, zy_max), (0.0, 1.0)), ((zx_max, 0.0), (0.0, 0.0))):
        con = ConnectionPatch(
            xyA=xy_main,
            coordsA=ax.transData,
            xyB=xy_ins,
            coordsB=axins.transAxes,
            color="#64748B",
            lw=0.85,
            ls="--",
            alpha=0.65,
            zorder=2,
        )
        ax.add_artist(con)


def _render_ecdf_and_plot(
    csv_path: Path,
    png_path: Path,
    ordered_items: list[tuple[str, str, np.ndarray]],
    *,
    title: str,
    pilot_srs: bool,
):
    fig = Figure(figsize=(8.2, 5.1), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    max_rate = max((float(arr.max()) if arr.size else 0.0 for _, _, arr in ordered_items), default=0.0)
    xmax = max(1.0, 1.02 * max_rate)
    curve_records = []
    with csv_path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("srs_csi", "dmrs_csi", "ue_goodput_mbps", "ues_at_or_below", "ues_total", "cdf"))
        for i, (srs, dmrs, rates) in enumerate(ordered_items):
            color, ls, marker = _STYLES[i % len(_STYLES)]
            x, count = step_points(rates)
            p = count / rates.size
            writer.writerows((srs, dmrs, float(v), int(n), int(rates.size), float(f)) for v, n, f in zip(x, count, p, strict=True))
            marks = 1 + np.searchsorted(p, np.arange(0.065 + i * 0.047, 0.99, 0.20))
            marks = np.unique(marks[marks < len(x) + 1]).tolist()
            srs_lbl = "ICE at sounding" if srs == "ice" else ("pilot RCE" if pilot_srs else "RCE (-15 dB NMSE)")
            ax.step(
                np.r_[0.0, x, xmax],
                np.r_[0.0, p, 1.0],
                where="post",
                color=color,
                ls=ls,
                lw=1.65,
                marker=marker,
                markevery=marks if marks else None,
                ms=4.8,
                markerfacecolor="white",
                markeredgewidth=1.2,
                label=f"SRS {srs_lbl}  /  DMRS {dmrs.upper()}",
            )
            p5_val = float(np.quantile(rates, 0.05, method="inverted_cdf")) if rates.size else 0.0
            curve_records.append((srs, dmrs, rates, (x, p), p5_val, color, ls, marker))
    ax.set(
        xlim=(-0.007 * xmax, xmax),
        ylim=(-0.008, 1.012),
        xlabel="UE uplink goodput (Mbit/s)",
        ylabel="Cumulative share of UEs",
    )
    ax.set_title(title, loc="left", fontsize=10, pad=10)
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(alpha=0.20, lw=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    _add_p5_zoom_inset(ax, curve_records, xmax=xmax)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=min(2, len(ordered_items)),
        frameon=False,
        handlelength=3.0,
        columnspacing=2.2,
        fontsize=9,
    )
    fig.savefig(png_path, dpi=220, format="png")


def _write_ecdf_and_plot(out: Path, ordered_items: list[tuple[str, str, np.ndarray]], *, title: str, pilot_srs: bool):
    _render_ecdf_and_plot(
        out / "ue_thp_ecdf.csv",
        out / "ue_thp_cdf.png",
        ordered_items,
        title=title,
        pilot_srs=pilot_srs,
    )


def _verify_ecdf_csv(csv_path: Path, curves: dict) -> int:
    modes = [m for m in CSI_MODES if case_name(*m) in curves]
    if not modes:
        raise ValueError("curves must contain at least one srs_<mode>_dmrs_<mode> entry")
    with csv_path.open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        checked = 0
        for srs, dmrs in modes:
            ordered = np.sort(np.asarray(curves[case_name(srs, dmrs)], dtype=float).ravel())
            count = 0
            for value in np.unique(ordered):
                row = next(reader, None)
                if row is None:
                    raise ValueError(f"Unexpected end of CSV while checking {srs}/{dmrs}")
                count = int(np.searchsorted(ordered, value, side="right"))
                if (
                    (row["srs_csi"], row["dmrs_csi"]) != (srs, dmrs)
                    or not np.isclose(float(row["ue_goodput_mbps"]), value, rtol=0.0, atol=1e-12)
                    or int(row["ues_at_or_below"]) != count
                    or int(row["ues_total"]) != ordered.size
                    or not np.isclose(float(row["cdf"]), count / ordered.size, rtol=0.0, atol=1e-12)
                ):
                    raise ValueError(f"CSV ECDF disagrees with raw UE rates for {srs}/{dmrs}")
                checked += 1
            if count != ordered.size:
                raise ValueError(f"Incomplete ECDF for {srs}/{dmrs}")
        if next(reader, None) is not None:
            raise ValueError("Unexpected trailing rows in ue_thp_ecdf.csv")
    return checked


def verify_saved_ecdf(output_dir: str | Path, curves: dict) -> int:
    """Verify every exported CSV ECDF step against raw per-UE throughput arrays."""
    out = _validate_output_dir(output_dir)
    return _verify_ecdf_csv(out / "ue_thp_ecdf.csv", curves)


def _paired_contrasts(curves: dict[str, np.ndarray], seeds: list[int]) -> list[dict]:
    contrasts = []
    for a, b in ((CSI_MODES[0], CSI_MODES[2]), (CSI_MODES[1], CSI_MODES[3]),
                 (CSI_MODES[0], CSI_MODES[1]), (CSI_MODES[2], CSI_MODES[3])):
        ref_key, var_key = case_name(*a), case_name(*b)
        contrasts.append({
            "reference": ref_key,
            "variant": var_key,
            **paired_bootstrap_change(curves[ref_key].sum(axis=1), curves[var_key].sum(axis=1), seeds),
        })
    return contrasts


def summarize_csi_sweep_records(
    loaded_rows: dict[str, list[dict]],
    configs: dict[str, dict] | None = None,
    *,
    traffic: str = "full_buffer",
) -> tuple[dict, dict[str, np.ndarray]]:
    """Validate and aggregate all four paired SRS x DMRS modes from in-memory seed records."""
    configs_map = {} if configs is None else dict(configs)
    cases, curves, norm_configs, fingerprints, ordered_loaded = {}, {}, {}, {}, {}
    expected_seeds = None
    expected_ues = None
    expected_sec = None
    expected_has_sig = None
    expected_base_sig = None
    expected_seed_core = None
    expected_base_cfg = None

    for srs, dmrs in CSI_MODES:
        key = case_name(srs, dmrs)
        rows = loaded_rows.get(key)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Missing seed records for mode {key}")
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"Expected seed record dict in {key}")
            _require_int(row.get("seed"), "seed")
        rows = sorted(rows, key=lambda r: int(r["seed"]))
        cfg = configs_map.get(key)
        if cfg is None:
            cfg = {}
        if not isinstance(cfg, dict):
            raise ValueError(f"Expected configuration dict for mode {key}")
        if "srs_csi" in cfg and cfg["srs_csi"] != srs:
            raise ValueError(f"Configuration srs_csi mismatch in {key}: expected {srs!r}, got {cfg['srs_csi']!r}")
        if "dmrs_csi" in cfg and cfg["dmrs_csi"] != dmrs:
            raise ValueError(f"Configuration dmrs_csi mismatch in {key}: expected {dmrs!r}, got {cfg['dmrs_csi']!r}")

        for row in rows:
            s_key = str(int(row["seed"]))
            if (row.get("srs_csi"), row.get("dmrs_csi")) != (srs, dmrs):
                raise ValueError(
                    f"Mode identity mismatch in {key} at seed {s_key}: "
                    f"expected ({srs!r}, {dmrs!r}), got ({row.get('srs_csi')!r}, {row.get('dmrs_csi')!r})"
                )
            fp = row.get("drop_fingerprint_sha256")
            if not isinstance(fp, str) or not fp.strip():
                raise ValueError(f"Missing or invalid drop_fingerprint_sha256 at seed {s_key} in {key}")
            if s_key in fingerprints and fingerprints[s_key] != fp:
                raise ValueError(f"Unpaired channel drop fingerprint at seed {s_key} in {key}")
            fingerprints[s_key] = fp

            has_sig = "signature" in row
            sig = row.get("signature")
            if has_sig:
                if not isinstance(sig, list):
                    raise ValueError(f"Seed signature must be a list in {key} at seed {s_key}")
                if len(sig) < 2 or sig[-2:] != [f"srs-{srs}", f"dmrs-{dmrs}"]:
                    raise ValueError(f"Seed signature mode tags mismatch in {key} at seed {s_key}")
                base_sig = sig[:-2]
            else:
                base_sig = None
            if expected_has_sig is None:
                expected_has_sig = has_sig
                expected_base_sig = base_sig
            elif has_sig != expected_has_sig or base_sig != expected_base_sig:
                raise ValueError(f"Incompatible base simulation signature in {key} at seed {s_key}")

            sec = _require_positive_finite(row.get("measurement_seconds"), f"measurement_seconds ({key}, seed {s_key})")
            if expected_sec is None:
                expected_sec = sec
            elif sec != expected_sec:
                raise ValueError(f"Incompatible measurement_seconds in {key} at seed {s_key}")

            seed_core = (
                row.get("srs_model"),
                row.get("dmrs_symbols", 1),
                row.get("precoding", "svd"),
                row.get("codebook_subset", "fullyAndPartialAndNonCoherent"),
                row.get("full_power_mode", "full"),
                row.get("ruu_mode", "flat"),
            )
            if expected_seed_core is None:
                expected_seed_core = seed_core
            elif seed_core != expected_seed_core:
                raise ValueError(f"Incompatible base simulation settings in {key} at seed {s_key}")

        if "seed_signature_prefix" in cfg:
            if not isinstance(cfg["seed_signature_prefix"], list):
                raise ValueError(f"seed_signature_prefix must be a list in {key}/configuration.json")
            if cfg["seed_signature_prefix"] != expected_base_sig:
                raise ValueError(f"configuration.json seed_signature_prefix mismatch in {key}")

        base_cfg = {k: v for k, v in cfg.items() if k not in ("srs_csi", "dmrs_csi", "srs_nmse_db")}
        if expected_base_cfg is None:
            expected_base_cfg = base_cfg
        elif base_cfg != expected_base_cfg:
            raise ValueError(f"Incompatible base configuration across CSI sweep modes at {key}")

        summary = summarize_single_run(rows, traffic=traffic, config=cfg or None)
        seeds = summary["seeds"]
        if expected_seeds is None:
            expected_seeds = seeds
        elif seeds != expected_seeds:
            raise ValueError(f"Seed list mismatch in {key}: expected {expected_seeds}, got {seeds}")
        if expected_ues is None:
            expected_ues = summary["ues_per_seed"]
        elif summary["ues_per_seed"] != expected_ues:
            raise ValueError(f"UE count mismatch in {key}: expected {expected_ues}, got {summary['ues_per_seed']}")
        cases[key] = summary
        curves[key] = _rates_matrix(rows, traffic)
        norm_configs[key] = cfg
        ordered_loaded[key] = rows

    data = {
        "traffic": traffic,
        "seeds": expected_seeds,
        "configurations": norm_configs,
        "cases": cases,
        "paired_system_goodput_changes": _paired_contrasts(curves, expected_seeds),
        "srs_quantile_changes": srs_quantile_changes(curves, expected_seeds),
        "drop_fingerprint_sha256": fingerprints,
    }
    if traffic == "full_buffer":
        ftp3_flags = [
            "ftp3" in row["cases"]
            for srs, dmrs in CSI_MODES
            for row in ordered_loaded[case_name(srs, dmrs)]
        ]
        if any(ftp3_flags) and not all(ftp3_flags):
            raise ValueError("Inconsistent ftp3 traffic presence across CSI sweep modes or seeds")
        if all(ftp3_flags):
            ftp3_cases = {
                key: summarize_single_run(ordered_loaded[key], traffic="ftp3", config=norm_configs[key] or None)
                for key in cases
            }
            ftp3_curves = {key: _rates_matrix(ordered_loaded[key], "ftp3") for key in cases}
            data["ftp3"] = {
                "traffic": "ftp3",
                "seeds": expected_seeds,
                "cases": ftp3_cases,
                "paired_system_goodput_changes": _paired_contrasts(ftp3_curves, expected_seeds),
                "srs_quantile_changes": srs_quantile_changes(ftp3_curves, expected_seeds),
            }
    return data, curves


def summarize_csi_sweep(output_dir: str | Path, *, traffic: str = "full_buffer") -> tuple[dict, dict[str, np.ndarray]]:
    """Load and summarize all four paired SRS x DMRS CSI-sweep subdirectories."""
    out = _validate_output_dir(output_dir)
    configs, loaded_rows = {}, {}
    for srs, dmrs in CSI_MODES:
        key = case_name(srs, dmrs)
        mdir = out / key
        configs[key] = _load_optional_config(mdir)
        loaded_rows[key] = load_seed_records(mdir)
    return summarize_csi_sweep_records(loaded_rows, configs, traffic=traffic)


def _md_table(headers: list[str], rows: list[list]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return lines


def _config_badge_line(cfg: dict) -> str:
    dmrs_sym = cfg.get("dmrs_symbols", 1)
    re_prb = 12 * (14 - dmrs_sym)
    ruu_mode = cfg.get("ruu_mode", "flat")
    precoding = cfg.get("precoding", "svd")
    prec_txt = (
        f"codebook (`{cfg.get('codebook_subset', 'fullyAndPartialAndNonCoherent')}`, `{cfg.get('full_power_mode', 'full')}`)"
        if precoding == "codebook"
        else "wideband SVD"
    )
    return f"DMRS: `{dmrs_sym}-symbol ({re_prb} RE/PRB)` | Ruu: `{ruu_mode}` | Precoding: {prec_txt}"


def _make_temp_path(directory: Path, target_name: str) -> Path:
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=directory,
        prefix=f".{target_name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        return Path(handle.name)


def _commit_report_artifacts(
    out: Path,
    ordered_items: list[tuple[str, str, np.ndarray]],
    curves: dict[str, np.ndarray],
    summary: dict,
    readme_builder,
    *,
    title: str,
    pilot_srs: bool,
) -> dict:
    # Validate strict JSON serializability BEFORE creating output_dir or writing any files.
    json.dumps(summary, ensure_ascii=False, allow_nan=False)
    out.mkdir(parents=True, exist_ok=True)
    tmp_csv = _make_temp_path(out, "ue_thp_ecdf.csv")
    tmp_png = _make_temp_path(out, "ue_thp_cdf.png")
    tmp_json = _make_temp_path(out, "summary.json")
    tmp_readme = _make_temp_path(out, "README.md")
    temps = [tmp_csv, tmp_png, tmp_json, tmp_readme]
    try:
        _render_ecdf_and_plot(tmp_csv, tmp_png, ordered_items, title=title, pilot_srs=pilot_srs)
        summary["ecdf_steps_verified"] = _verify_ecdf_csv(tmp_csv, curves)
        json_payload = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        tmp_json.write_text(json_payload, encoding="utf8")
        tmp_readme.write_text(readme_builder(summary), encoding="utf8")
        os.replace(tmp_csv, out / "ue_thp_ecdf.csv")
        os.replace(tmp_png, out / "ue_thp_cdf.png")
        os.replace(tmp_json, out / "summary.json")
        os.replace(tmp_readme, out / "README.md")
    finally:
        for tmp_path in temps:
            tmp_path.unlink(missing_ok=True)
    return summary


def save_csi_report(output_dir: str | Path, *, traffic: str = "full_buffer") -> dict:
    """Write ue_thp_cdf.png, ue_thp_ecdf.csv, summary.json, and README.md for a 4-mode CSI sweep."""
    out = _validate_output_dir(output_dir)
    data, curves = summarize_csi_sweep(out, traffic=traffic)
    first_cfg = next(iter(data["configurations"].values()), {})
    pilot_srs = first_cfg.get("srs_model", "pilot_ls") == "pilot_ls"
    n_ues = next(iter(curves.values())).size
    title = f"NR Rel-19 UMa 256R×4T UL  ·  {len(data['seeds'])} seed(s)  ·  {n_ues:,} UE samples per curve"
    ordered_items = [(srs, dmrs, curves[case_name(srs, dmrs)]) for srs, dmrs in CSI_MODES]

    headline_rows = []
    for srs, dmrs in CSI_MODES:
        c = data["cases"][case_name(srs, dmrs)]
        q = c["quantiles_mbps"]
        headline_rows.append([
            f"{srs.upper()} / {dmrs.upper()}",
            _fmt(q["p5"]),
            _fmt(q["p50"]),
            _fmt(q["p95"]),
            _fmt(c["mean_ue_mbps"]),
            _fmt(c["system_mbps"], ".2f"),
            c["zero_rate_ues"],
            _fmt(c["initial_bler"], ".3%"),
            _fmt(c["all_attempt_bler"], ".3%"),
        ])

    contrast_rows = []
    for item in data["paired_system_goodput_changes"]:
        ci = item["change_95ci"]
        ci_txt = f"[{ci[0]:+.2%}, {ci[1]:+.2%}]" if ci is not None else "—"
        contrast_rows.append([
            item["reference"],
            item["variant"],
            _fmt(item["change"], "+.2%"),
            ci_txt,
            f"{item['delta_mbps']:+.2f}",
        ])

    def _build_readme(final_data: dict) -> str:
        lines = [
            "# 5G NR Rel-19 Uplink PUSCH CSI Sweep Summary",
            "",
            f"Seeds: `{final_data['seeds'][0]}..{final_data['seeds'][-1]}` ({len(final_data['seeds'])} drop(s), {n_ues:,} UE samples per curve, traffic `{traffic}`).",
            _config_badge_line(first_cfg),
            "",
            "![UE Uplink Goodput CDF](ue_thp_cdf.png)",
            "",
            "## Headline UE & System Goodput",
            "",
            *_md_table(
                ["SRS / DMRS", "UE P5", "UE P50", "UE P95", "UE Mean", "System (Mbps)", "Zero-Rate UEs", "Init BLER", "All BLER"],
                headline_rows,
            ),
            "",
            "## Paired System Goodput Contrasts (95% Drop Bootstrap CI)",
            "",
            *_md_table(["Reference", "Variant", "Rel. Change", "95% CI", "Delta (Mbps)"], contrast_rows),
            "",
            f"Verified ECDF steps exported to `ue_thp_ecdf.csv`: **{final_data['ecdf_steps_verified']:,}**.",
            "",
        ]
        return "\n".join(lines)

    return _commit_report_artifacts(
        out,
        ordered_items,
        curves,
        data,
        _build_readme,
        title=title,
        pilot_srs=pilot_srs,
    )


def save_single_report(output_dir: str | Path, rows: list[dict] | None = None, *, traffic: str = "full_buffer") -> dict:
    """Write ue_thp_cdf.png, ue_thp_ecdf.csv, summary.json, and README.md for a single-mode run."""
    out = _validate_output_dir(output_dir)
    if rows is None:
        rows = load_seed_records(out)
    cfg = _load_optional_config(out)
    summary = summarize_single_run(rows, traffic=traffic, config=cfg or None)
    ordered_rows = sorted(rows, key=lambda r: int(r["seed"]))
    srs_vals = {r["srs_csi"] for r in ordered_rows if "srs_csi" in r}
    dmrs_vals = {r["dmrs_csi"] for r in ordered_rows if "dmrs_csi" in r}
    if len(srs_vals) > 1 or len(dmrs_vals) > 1:
        raise ValueError("Inconsistent srs_csi or dmrs_csi across seeds")
    raw_srs = summary["srs_csi"] if "srs_csi" in summary else ordered_rows[0].get("srs_csi", "rce")
    raw_dmrs = summary["dmrs_csi"] if "dmrs_csi" in summary else ordered_rows[0].get("dmrs_csi", "ice")
    if not isinstance(raw_srs, str) or not isinstance(raw_dmrs, str) or (raw_srs, raw_dmrs) not in CSI_MODES:
        raise ValueError(f"Unsupported CSI mode ({raw_srs!r}, {raw_dmrs!r}); expected one of {CSI_MODES}")
    srs, dmrs = raw_srs, raw_dmrs
    rates = _rates_matrix(ordered_rows, traffic)
    curves = {case_name(srs, dmrs): rates}
    if traffic != "ftp3":
        ftp3_flags = ["ftp3" in row.get("cases", {}) for row in ordered_rows]
        if any(ftp3_flags) and not all(ftp3_flags):
            raise ValueError("Inconsistent ftp3 traffic presence across seeds")
        if all(ftp3_flags):
            summary["ftp3"] = summarize_single_run(ordered_rows, traffic="ftp3", config=cfg or None)

    pilot_srs = (cfg.get("srs_model") or ordered_rows[0].get("srs_model")) == "pilot_ls"
    title = f"NR Rel-19 UMa 256R×4T UL ({srs.upper()}/{dmrs.upper()})  ·  {rates.size:,} UE samples"

    q = summary["quantiles_mbps"]
    rows_md = [[
        f"{srs.upper()} / {dmrs.upper()}",
        _fmt(q["p5"]),
        _fmt(q["p50"]),
        _fmt(q["p95"]),
        _fmt(summary["mean_ue_mbps"]),
        _fmt(summary["system_mbps"], ".2f"),
        summary["zero_rate_ues"],
        _fmt(summary["initial_bler"], ".3%"),
        _fmt(summary["all_attempt_bler"], ".3%"),
    ]]

    def _build_readme(final_summary: dict) -> str:
        lines = [
            "# 5G NR Rel-19 Uplink PUSCH Single-Mode Summary",
            "",
            f"Mode: SRS `{srs.upper()}` / DMRS `{dmrs.upper()}` | Seeds: `{final_summary['seeds'][0]}..{final_summary['seeds'][-1]}` ({final_summary['num_seeds']} drop(s), {final_summary['ues']:,} UE samples).",
            _config_badge_line(cfg),
            "",
            "![UE Uplink Goodput CDF](ue_thp_cdf.png)",
            "",
            *_md_table(
                ["SRS / DMRS", "UE P5", "UE P50", "UE P95", "UE Mean", "System (Mbps)", "Zero-Rate UEs", "Init BLER", "All BLER"],
                rows_md,
            ),
            "",
            f"Verified ECDF steps exported to `ue_thp_ecdf.csv`: **{final_summary['ecdf_steps_verified']:,}**.",
            "",
        ]
        return "\n".join(lines)

    return _commit_report_artifacts(
        out,
        [(srs, dmrs, rates)],
        curves,
        summary,
        _build_readme,
        title=title,
        pilot_srs=pilot_srs,
    )
