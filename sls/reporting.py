"""Reporting, ECDF plotting, and paired bootstrap statistics for R19 PUSCH SLS runs."""

import csv
from contextlib import nullcontext
import hashlib
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path, PureWindowsPath
import re

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import FixedFormatter, FixedLocator, PercentFormatter

from sls.r19_array import recorded_rx_ant
from sls.result_io import check_cases, check_layout, load_strict_json, staged_outputs


CSI_MODES = (("ice", "ice"), ("ice", "rce"), ("rce", "ice"), ("rce", "rce"))
_ECDF_HEADERS = ("srs_csi", "dmrs_csi", "ue_goodput_mbps", "ues_at_or_below", "ues_total", "cdf")
_SEED_FILENAME_RE = re.compile(r"seed_(0|[1-9][0-9]*)\.json", re.ASCII)
_WIN_RESERVED_DEVICE_RE = re.compile(
    r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[1-9\xb9\xb2\xb3]|LPT[1-9\xb9\xb2\xb3])",
    re.IGNORECASE,
)
_ENUM_CHOICES: dict[str, tuple[str, ...]] = {
    "srs_csi": ("ice", "rce"),
    "dmrs_csi": ("ice", "rce"),
    "srs_model": ("pilot_ls", "fixed_nmse"),
    "precoding": ("svd", "codebook"),
    "codebook_subset": ("fullyAndPartialAndNonCoherent", "partialAndNonCoherent", "nonCoherent"),
    "full_power_mode": ("full", "mode1"),
    "ruu_mode": ("flat", "linear"),
}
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


def _load_optional_config(directory: Path) -> dict:
    cfg_path = directory / "configuration.json"
    try:
        exists = cfg_path.exists()
    except OSError as exc:
        raise ValueError(f"Unable to inspect {cfg_path.name}: {exc}") from exc
    if not exists:
        return {}
    cfg = load_strict_json(cfg_path)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected a JSON object in {cfg_path.name}")
    return cfg


def _validate_windows_component(comp: str, label: str) -> None:
    if comp in ("", ".", ".."):
        return
    if any(ch in '<>:"|?*' for ch in comp):
        raise ValueError(f"Invalid Windows path component {comp!r} in {label}")
    if comp[-1] in (" ", "."):
        raise ValueError(f"Windows path component {comp!r} must not end with a space or period")
    stem = comp.split(".", 1)[0].rstrip(" .")
    if _WIN_RESERVED_DEVICE_RE.fullmatch(stem):
        raise ValueError(f"Reserved Windows device name {comp!r} is not allowed in {label}")


def _validate_path_syntax(raw: str, label: str = "output_dir") -> None:
    if "\x00" in raw:
        raise ValueError(f"{label} must not contain NUL bytes")
    if os.name == "nt":
        if any(ord(ch) < 32 for ch in raw):
            raise ValueError(f"{label} must not contain ASCII control characters")
        norm = raw.replace("/", "\\")
        if norm.startswith("\\\\.\\"):
            raise ValueError(f"Windows device namespace path {raw!r} is not allowed in {label}")
        if norm.startswith("\\\\?\\"):
            rest = norm[4:]
            if rest.upper().startswith("UNC\\"):
                unc_parts = rest[4:].split("\\")
                if len(unc_parts) < 2 or not unc_parts[0] or not unc_parts[1]:
                    raise ValueError(f"Invalid Windows UNC path {raw!r} in {label}")
                _validate_windows_component(unc_parts[0], label)
                _validate_windows_component(unc_parts[1], label)
            elif not re.match(r"^[A-Za-z]:(?:\\|$)", rest):
                raise ValueError(f"Windows device namespace path {raw!r} is not allowed in {label}")
        win_path = PureWindowsPath(raw)
        if win_path.drive.startswith("\\\\") and not norm.startswith("\\\\?\\"):
            for comp in (p for p in win_path.drive.lstrip("\\").split("\\") if p):
                _validate_windows_component(comp, label)
        components = win_path.parts[1:] if (win_path.drive or win_path.root) else win_path.parts
        for comp in components:
            _validate_windows_component(comp, label)


def _validate_enum_value(key: str, val, context: str) -> str:
    if not isinstance(val, str):
        raise ValueError(f"{context} {key} must be a string")
    allowed = _ENUM_CHOICES.get(key)
    if allowed is not None and val not in allowed:
        if key in ("srs_csi", "dmrs_csi"):
            raise ValueError(f"Unsupported CSI mode {key}={val!r} in {context}; expected one of {allowed}")
        raise ValueError(f"Unsupported {key}={val!r} in {context}; expected one of {allowed}")
    return val


def _validate_output_dir(output_dir: str | Path) -> Path:
    if isinstance(output_dir, os.PathLike):
        raw = os.fspath(output_dir)
    elif isinstance(output_dir, str):
        raw = output_dir
    else:
        raise ValueError("output_dir must be a non-empty path")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("output_dir must be a non-empty path")
    _validate_path_syntax(raw, "output_dir")
    return Path(raw)


def _require_int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _require_nonneg_int(value, name: str) -> int:
    val = _require_int(value, name)
    if val < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return val


def _require_positive_int(value, name: str) -> int:
    val = _require_int(value, name)
    if val < 1:
        raise ValueError(f"{name} must be a positive integer")
    return val


def _require_uint64_int(value, name: str) -> int:
    val = _require_int(value, name)
    if not 0 <= val < 2**64:
        raise ValueError(f"{name} must fit within uint64")
    return val


def _require_dmrs_symbols(value, name: str = "dmrs_symbols") -> int:
    val = _require_int(value, name)
    if val not in (1, 2):
        raise ValueError(f"{name} must be 1 or 2")
    return val


def _require_finite_real(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        val = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number")
    return val


def _require_nonneg_finite(value, name: str) -> float:
    val = _require_finite_real(value, name)
    if val < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return val


def _require_positive_finite(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a positive finite number")
    try:
        val = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a positive finite number") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return val


def _strict_key(key):
    if isinstance(key, (bool, np.bool_)):
        return (0, bool(key))
    if isinstance(key, Integral):
        return (1, int(key))
    if isinstance(key, Real):
        try:
            return (2, float(key))
        except OverflowError:
            return (2, key)
    return (3, type(key), key)


def _strict_equal(a, b) -> bool:
    """Type-aware recursive equality that never equates bool with int/float."""
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return isinstance(a, (bool, np.bool_)) and isinstance(b, (bool, np.bool_)) and bool(a) == bool(b)
    if isinstance(a, Integral) or isinstance(b, Integral):
        return isinstance(a, Integral) and isinstance(b, Integral) and int(a) == int(b)
    if isinstance(a, Real) or isinstance(b, Real):
        if not (isinstance(a, Real) and isinstance(b, Real)):
            return False
        try:
            return float(a) == float(b)
        except OverflowError:
            return bool(a == b)
    if isinstance(a, dict) or isinstance(b, dict):
        if not (isinstance(a, dict) and isinstance(b, dict)) or len(a) != len(b):
            return False
        a_map = {_strict_key(k): v for k, v in a.items()}
        b_map = {_strict_key(k): v for k, v in b.items()}
        if a_map.keys() != b_map.keys():
            return False
        return all(_strict_equal(a_map[k], b_map[k]) for k in a_map)
    if isinstance(a, list) or isinstance(b, list):
        if not (isinstance(a, list) and isinstance(b, list)) or len(a) != len(b):
            return False
        return all(_strict_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, tuple) or isinstance(b, tuple):
        if not (isinstance(a, tuple) and isinstance(b, tuple)) or len(a) != len(b):
            return False
        return all(_strict_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, frozenset) or isinstance(b, frozenset):
        return isinstance(a, frozenset) and isinstance(b, frozenset) and a == b
    return type(a) is type(b) and a == b


def _validate_ue_bits(raw_bits, label: str) -> np.ndarray:
    if isinstance(raw_bits, np.ndarray):
        if raw_bits.ndim != 1 or raw_bits.size == 0:
            raise ValueError(f"Invalid {label}")
        if raw_bits.dtype == np.bool_:
            raise ValueError(f"Invalid {label}: booleans are not allowed")
        if raw_bits.dtype.kind in "ui":
            if np.any(raw_bits < 0):
                raise ValueError(f"Invalid {label}: negative values are not allowed")
            arr = raw_bits.astype(float)
            if not np.isfinite(arr).all():
                raise ValueError(f"Invalid {label}: values must be finite")
            return arr
        if raw_bits.dtype != object:
            raise ValueError(f"Invalid {label}: elements must be non-negative integers")
        raw_seq = raw_bits.tolist()
    elif isinstance(raw_bits, (list, tuple)):
        raw_seq = raw_bits
    else:
        raise ValueError(f"Invalid {label}: expected a non-empty sequence of non-negative integers")
    if not raw_seq:
        raise ValueError(f"Invalid {label}: sequence must be non-empty")
    cleaned = []
    for item in raw_seq:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, Integral):
            raise ValueError(f"Invalid {label}: elements must be non-negative integers")
        ival = int(item)
        if ival < 0:
            raise ValueError(f"Invalid {label}: negative values are not allowed")
        cleaned.append(ival)
    try:
        arr = np.asarray(cleaned, dtype=float)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {label}: {exc}") from exc
    if not np.isfinite(arr).all():
        raise ValueError(f"Invalid {label}: values must be finite")
    return arr


def _validate_finite_real_vector(raw, label: str, expected_len: int | None = None) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            raise ValueError(f"{label} shape ({raw.shape}) must be 1D")
        if raw.dtype == np.bool_:
            raise ValueError(f"{label} must contain finite real numbers, not booleans")
        if raw.dtype.kind in "iuf":
            arr = raw.astype(float)
        elif raw.dtype == object:
            vals = [_require_finite_real(v, label) for v in raw.tolist()]
            arr = np.asarray(vals, dtype=float)
        else:
            raise ValueError(f"{label} must contain finite real numbers")
    elif isinstance(raw, (list, tuple)):
        vals = [_require_finite_real(v, label) for v in raw]
        arr = np.asarray(vals, dtype=float)
    else:
        raise ValueError(f"{label} must be a 1D sequence of finite real numbers")
    if expected_len is not None and arr.size != expected_len:
        raise ValueError(f"{label} length ({arr.size}) does not match expected length ({expected_len})")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} must be finite")
    return arr


def _sum_nonneg_int_nested(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must not contain booleans")
    if isinstance(value, Integral):
        val = int(value)
        if val < 0:
            raise ValueError(f"{name} must be non-negative")
        return val
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            raise ValueError(f"{name} must not contain booleans")
        if value.dtype.kind in "ui":
            if np.any(value < 0):
                raise ValueError(f"{name} must be non-negative")
            return int(value.sum())
        if value.dtype == object:
            return _sum_nonneg_int_nested(value.tolist(), name)
        raise ValueError(f"{name} must contain non-negative integers")
    if isinstance(value, (list, tuple)):
        return sum(_sum_nonneg_int_nested(item, name) for item in value)
    raise ValueError(f"{name} must contain non-negative integers")


def seed_payload_sha256(record: dict) -> str:
    """Compute a whitespace-independent SHA-256 checksum over a seed record."""
    payload = {k: v for k, v in record.items() if k != "payload_sha256"}
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf8")).hexdigest()


def read_seed(path: str | Path) -> dict:
    """Read and checksum-verify a single saved seed JSON record."""
    path = Path(path)
    row = load_strict_json(path)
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
    try:
        has_config = cfg_path.exists()
    except OSError as exc:
        raise ValueError(f"Unable to inspect {cfg_path.name}: {exc}") from exc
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

        def _configured_seed_paths():
            for seed in range(seed_first, seed_first + num_seeds):
                yield seed, seeds_dir / f"seed_{seed}.json"

        seed_paths = _configured_seed_paths()
    else:
        found = sorted(seeds_dir.glob("seed_*.json")) if seeds_dir.is_dir() else []
        if not found:
            raise FileNotFoundError(f"No seed records found under {seeds_dir.name}")

        def _discovered_seed_paths():
            for path in found:
                match = _SEED_FILENAME_RE.fullmatch(path.name)
                if match is None:
                    raise ValueError(f"Invalid seed filename {path.name!r} under {seeds_dir.name}")
                filename_seed = int(match.group(1))
                if not 0 <= filename_seed < 2**64:
                    raise ValueError(f"Seed filename {path.name!r} exceeds uint64 range")
                yield filename_seed, path

        seed_paths = _discovered_seed_paths()

    if has_config:
        if config.get("warmup_slots") is not None:
            _require_nonneg_int(config["warmup_slots"], "configuration.json warmup_slots")
        if config.get("measurement_slots") is not None:
            _require_positive_int(config["measurement_slots"], "configuration.json measurement_slots")
        cfg_dmrs_symbols = _require_dmrs_symbols(config.get("dmrs_symbols", 1), "configuration.json dmrs_symbols")
        for key in ("srs_csi", "dmrs_csi", "srs_model", "precoding", "codebook_subset", "full_power_mode", "ruu_mode"):
            if key in config:
                _validate_enum_value(key, config[key], "configuration.json")
    else:
        cfg_dmrs_symbols = 1

    expected = [
        config.get(k)
        for k in ("simulation_sha256", "warmup_slots", "measurement_slots", "device", "channel_model")
    ]
    declared_prefix = config.get("seed_signature_prefix")
    if declared_prefix is not None and not isinstance(declared_prefix, list):
        raise ValueError("seed_signature_prefix in configuration.json must be a list")

    rows = []
    seen_seeds = set()
    ref_meta = None
    for expected_seed, path in seed_paths:
        row = read_seed(path)
        seed_val = _require_uint64_int(row.get("seed"), "seed")
        if seed_val != expected_seed:
            raise ValueError(f"Seed {seed_val} in {path.name} does not match expected seed {expected_seed}")
        if seed_val in seen_seeds:
            raise ValueError(f"Duplicate seed identifier {seed_val} under {seeds_dir.name}")
        seen_seeds.add(seed_val)

        has_signature = "signature" in row
        signature = row.get("signature")
        if has_signature and not isinstance(signature, list):
            raise ValueError(f"Seed {seed_val} signature must be a list")
        if (declared_prefix is not None or any(v is not None for v in expected)) and not isinstance(signature, list):
            raise ValueError(f"Seed {seed_val} does not match the configured run or sibling seeds")

        sec = _require_positive_finite(row.get("measurement_seconds"), f"measurement_seconds (seed {seed_val})")
        has_warmup_sec = "warmup_seconds" in row
        warmup_sec = (
            _require_nonneg_finite(row["warmup_seconds"], f"warmup_seconds (seed {seed_val})")
            if has_warmup_sec
            else None
        )
        dmrs_sym = _require_dmrs_symbols(row.get("dmrs_symbols", 1), f"dmrs_symbols (seed {seed_val})")
        for key in ("srs_csi", "dmrs_csi", "srs_model", "precoding", "codebook_subset", "full_power_mode", "ruu_mode"):
            if key in row:
                _validate_enum_value(key, row[key], f"seed {seed_val}")

        cases = row.get("cases")
        if not isinstance(cases, dict) or not cases:
            raise ValueError(f"Seed {seed_val} is missing valid cases dict")
        check_cases(config, row)
        valid_traffic = [k for k in ("full_buffer", "ftp3") if k in cases]
        if not valid_traffic:
            raise ValueError(f"Seed {seed_val} is missing a valid traffic case ('full_buffer' or 'ftp3')")
        num_ues = None
        for tname in valid_traffic:
            case_obj = cases[tname]
            if not isinstance(case_obj, dict):
                raise ValueError(f"Seed {seed_val} is missing valid cases[{tname!r}]")
            raw_bits = case_obj.get("ue_bits")
            if not isinstance(raw_bits, list):
                raise ValueError(f"Seed {seed_val} is missing non-empty {tname}.ue_bits")
            bits_arr = _validate_ue_bits(raw_bits, f"{tname}.ue_bits (seed {seed_val})")
            if num_ues is None:
                num_ues = int(bits_arr.size)
            elif int(bits_arr.size) != num_ues:
                raise ValueError(f"Seed {seed_val} has inconsistent UE counts across traffic cases")
        case_keys = frozenset(cases.keys())

        if has_config:
            expected_declared = None
            if declared_prefix is not None:
                eff_srs = config["srs_csi"] if "srs_csi" in config else row.get("srs_csi")
                eff_dmrs = config["dmrs_csi"] if "dmrs_csi" in config else row.get("dmrs_csi")
                expected_declared = (
                    list(declared_prefix) + [f"srs-{eff_srs}", f"dmrs-{eff_dmrs}"]
                    if eff_srs is not None and eff_dmrs is not None
                    else declared_prefix
                )
            if (
                (expected_declared is not None and not _strict_equal(signature, expected_declared))
                or any(
                    value is not None
                    and (not isinstance(signature, list) or len(signature) <= i or not _strict_equal(signature[i], value))
                    for i, value in enumerate(expected)
                )
                or any(
                    not _strict_equal(row.get(k), config[k])
                    for k in ("srs_csi", "dmrs_csi", "srs_model")
                    if k in config
                )
                or dmrs_sym != cfg_dmrs_symbols
                or not _strict_equal(row.get("precoding", "svd"), config.get("precoding", "svd"))
                or not _strict_equal(
                    row.get("codebook_subset", "fullyAndPartialAndNonCoherent"),
                    config.get("codebook_subset", "fullyAndPartialAndNonCoherent"),
                )
                or not _strict_equal(row.get("full_power_mode", "full"), config.get("full_power_mode", "full"))
                or not _strict_equal(row.get("ruu_mode", "flat"), config.get("ruu_mode", "flat"))
            ):
                raise ValueError(f"Seed {seed_val} does not match the configured run or sibling seeds")

        meta = (
            recorded_rx_ant(config, row),
            has_signature,
            signature,
            row.get("srs_csi"),
            row.get("dmrs_csi"),
            row.get("srs_model"),
            dmrs_sym,
            row.get("precoding", "svd"),
            row.get("codebook_subset", "fullyAndPartialAndNonCoherent"),
            row.get("full_power_mode", "full"),
            row.get("ruu_mode", "flat"),
            sec,
            (has_warmup_sec, warmup_sec),
            num_ues,
            case_keys,
        )
        if ref_meta is None:
            ref_meta = meta
        elif not _strict_equal(meta, ref_meta):
            raise ValueError(f"Seed {seed_val} does not match the configured run or sibling seeds")
        rows.append(row)
    return sorted(rows, key=lambda r: int(r["seed"]))


def _ratio(num: float, den: float) -> float | None:
    return float(num) / float(den) if den else None


def _fmt(val: float | None, spec: str = ".3f") -> str:
    return "—" if val is None else format(val, spec)


def _has_bool_nested(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            return True
        if value.dtype == object:
            return _has_bool_nested(value.tolist())
        return False
    if isinstance(value, (list, tuple)):
        return any(_has_bool_nested(item) for item in value)
    return False


def _as_numeric_float_array(values, label: str) -> np.ndarray:
    if _has_bool_nested(values):
        raise ValueError(f"{label} must contain real numbers, not booleans")
    try:
        return np.asarray(values, dtype=float)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain real numbers: {exc}") from exc


def step_points(rates) -> tuple[np.ndarray, np.ndarray]:
    """Return unique sorted values and cumulative sample counts for an ECDF."""
    arr = _as_numeric_float_array(rates, "ECDF rates").ravel()
    if arr.size == 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=np.int64)
    if not np.isfinite(arr).all():
        raise ValueError("ECDF rates must be finite")
    x, counts = np.unique(arr, return_counts=True)
    return x, counts.cumsum()


def ecdf_quantiles(rates, probs=(0.05, 0.25, 0.50, 0.75, 0.95)) -> dict[str, float | None]:
    """Return step-function ECDF quantiles using inverted_cdf."""
    arr = _as_numeric_float_array(rates, "ECDF rates").ravel()
    prob_arr = _as_numeric_float_array(probs, "Quantiles")
    if prob_arr.ndim != 1 or prob_arr.size == 0:
        raise ValueError("Quantiles must be a non-empty 1D sequence in [0, 1]")
    if not np.isfinite(prob_arr).all() or np.any((prob_arr < 0.0) | (prob_arr > 1.0)):
        raise ValueError("Quantiles must be in the range [0, 1]")
    labels = [f"p{int(round(100 * float(p)))}" for p in prob_arr]
    if len(set(labels)) != len(labels):
        raise ValueError("Quantile probabilities map to duplicate percentile labels")
    if arr.size == 0:
        return {label: None for label in labels}
    if not np.isfinite(arr).all():
        raise ValueError("ECDF rates must be finite")
    qs = np.quantile(arr, prob_arr, method="inverted_cdf")
    return {label: float(q) for label, q in zip(labels, qs, strict=True)}


def _radio_summary(cases: list[dict]) -> dict:
    init_tx = init_nack = retry_tx = retry_nack = 0
    init_mcs_sum = all_mcs_sum = 0
    init_ranks = [0, 0, 0, 0]
    all_ranks = [0, 0, 0, 0]
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Invalid traffic case entry")
        if "radio_counts" in case:
            radio_counts = case["radio_counts"]
            if not isinstance(radio_counts, (list, tuple)):
                raise ValueError("radio_counts must be a sequence")
        else:
            radio_counts = ()
        for entry in radio_counts:
            if not isinstance(entry, dict):
                raise ValueError("Invalid radio_counts entry")
            for req_key in ("tbs_count", "nacks", "mcs", "rank", "attempt"):
                if req_key not in entry:
                    raise ValueError(f"Invalid radio_counts entry: missing {req_key!r}")
            n = _require_int(entry["tbs_count"], "radio_counts.tbs_count")
            e = _require_int(entry["nacks"], "radio_counts.nacks")
            mcs = _require_int(entry["mcs"], "radio_counts.mcs")
            rank = _require_int(entry["rank"], "radio_counts.rank")
            if n < 0 or e < 0 or e > n or not 0 <= mcs <= 28 or not 1 <= rank <= 4:
                raise ValueError("Invalid radio_counts entry")
            attempt = entry["attempt"]
            if not isinstance(attempt, str):
                raise ValueError(f"Unknown attempt type: {attempt!r}")
            all_mcs_sum += mcs * n
            all_ranks[rank - 1] += n
            if attempt == "initial":
                init_tx += n
                init_nack += e
                init_mcs_sum += mcs * n
                init_ranks[rank - 1] += n
            elif attempt == "retry":
                retry_tx += n
                retry_nack += e
            else:
                raise ValueError(f"Unknown attempt type: {attempt!r}")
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
        "initial_rank_shares": {str(i + 1): _ratio(init_ranks[i], init_tx) for i in range(4)},
        "all_rank_shares": {str(i + 1): _ratio(all_ranks[i], all_tx) for i in range(4)},
    }


def _finite_values(sequences, label: str = "diagnostic values") -> np.ndarray:
    vals = []
    for seq in sequences:
        if isinstance(seq, np.ndarray):
            if seq.dtype == np.bool_:
                raise ValueError(f"{label} must not contain booleans")
            items = seq.ravel().tolist()
        elif isinstance(seq, (list, tuple)):
            items = seq
        else:
            raise ValueError(f"{label} must be a sequence")
        for v in items:
            if v is None:
                continue
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, Real):
                raise ValueError(f"{label} must contain numeric values or None")
            try:
                fv = float(v)
            except OverflowError:
                continue
            if math.isfinite(fv):
                vals.append(fv)
    return np.asarray(vals, dtype=float)


def _parse_mu_reference(raw_ref) -> np.ndarray:
    if isinstance(raw_ref, np.ndarray):
        if raw_ref.size == 0:
            return np.empty((0, 4), dtype=float)
        if raw_ref.dtype == np.bool_ or raw_ref.dtype.kind not in "iuf":
            raise ValueError("Invalid interference.mu_reference values")
        if raw_ref.ndim != 2 or raw_ref.shape[1] != 4:
            raise ValueError("Invalid interference.mu_reference shape")
        return raw_ref.astype(float)
    if not isinstance(raw_ref, (list, tuple)):
        raise ValueError("interference.mu_reference must be a sequence of 4-element rows")
    if not raw_ref:
        return np.empty((0, 4), dtype=float)
    rows = []
    for item in raw_ref:
        if not isinstance(item, (list, tuple)) or len(item) != 4:
            raise ValueError("Each interference.mu_reference entry must have 4 numeric values")
        row_vals = []
        for elem in item:
            if isinstance(elem, (bool, np.bool_)) or not isinstance(elem, Real):
                raise ValueError("interference.mu_reference entries must be numeric")
            try:
                row_vals.append(float(elem))
            except OverflowError as exc:
                raise ValueError("interference.mu_reference entries must be finite numeric values") from exc
        rows.append(row_vals)
    return np.asarray(rows, dtype=float)


def _optional_diagnostics(rows: list[dict], traffic: str) -> dict:
    cases = [r["cases"][traffic] for r in rows]
    for c in cases:
        if "measurement_counts" in c and not isinstance(c["measurement_counts"], dict):
            raise ValueError("measurement_counts must be a dict")
        if "interference" in c and not isinstance(c["interference"], dict):
            raise ValueError("interference must be a dict")
        if "same_grant_forecast_error" in c and not isinstance(c["same_grant_forecast_error"], dict):
            raise ValueError("same_grant_forecast_error must be a dict")
    extra = {}

    if all("occupied_cell_band_slots" in c.get("measurement_counts", {}) for c in cases):
        occupied = shared = shared_ue_att = used_prbs = ruu_matrices = ruu_dof = 0
        all_tx = 0
        group_counts = {2: 0, 3: 0, 4: 0}
        has_group_counts = False
        refs = []
        for c in cases:
            m = c["measurement_counts"]
            occupied += _require_nonneg_int(m["occupied_cell_band_slots"], "occupied_cell_band_slots")
            shared += _require_nonneg_int(m.get("mu_shared_cell_band_slots", 0), "mu_shared_cell_band_slots")
            shared_ue_att += _require_nonneg_int(m.get("mu_shared_ue_attempts", 0), "mu_shared_ue_attempts")
            used_prbs += _require_nonneg_int(m.get("used_prb_slots", 0), "used_prb_slots")
            if any(f"mu_shared_groups_{size}" in m for size in (2, 3, 4)):
                has_group_counts = True
                for size in (2, 3, 4):
                    group_counts[size] += _require_nonneg_int(
                        m.get(f"mu_shared_groups_{size}", 0), f"mu_shared_groups_{size}"
                    )
            all_tx += _sum_nonneg_int_nested(c.get("ue_attempt_rank_counts", 0), "ue_attempt_rank_counts")
            inf = c.get("interference", {})
            ruu_matrices += _require_nonneg_int(inf.get("ruu_matrix_count", 0), "ruu_matrix_count")
            ruu_dof += _require_nonneg_int(inf.get("ruu_residual_dof_total", 0), "ruu_residual_dof_total")
            if "mu_reference" in inf:
                arr = _parse_mu_reference(inf["mu_reference"])
                if arr.size:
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
        total = 0
        points = 0
        for c in cases:
            fe = c["same_grant_forecast_error"]
            if "total_layer_frequency_points" not in fe:
                raise ValueError("same_grant_forecast_error is missing 'total_layer_frequency_points'")
            total += _require_nonneg_int(fe["total_layer_frequency_points"], "total_layer_frequency_points")
            for model in ("previous_su", "matched_mu"):
                sub = fe.get(model)
                if not isinstance(sub, dict):
                    raise ValueError(f"same_grant_forecast_error[{model!r}] must be a dict")
                if "points" not in sub or "mean_abs_db" not in sub:
                    raise ValueError(f"same_grant_forecast_error[{model!r}] is missing required fields")
                sub_pts = _require_nonneg_int(sub["points"], f"same_grant_forecast_error.{model}.points")
                if sub["mean_abs_db"] is not None:
                    _require_finite_real(sub["mean_abs_db"], f"same_grant_forecast_error.{model}.mean_abs_db")
                if model == "previous_su":
                    points += sub_pts
        fc = {"points": points, "total_layer_frequency_points": total}
        for model in ("previous_su", "matched_mu"):
            sampled = []
            for c in cases:
                sub = c["same_grant_forecast_error"][model]
                sub_pts = _require_nonneg_int(sub["points"], f"same_grant_forecast_error.{model}.points")
                if sub_pts and sub["mean_abs_db"] is not None:
                    if "signed_p5_p50_p95_db" not in sub:
                        raise ValueError(f"same_grant_forecast_error[{model!r}] is missing 'signed_p5_p50_p95_db'")
                    quantiles = _validate_finite_real_vector(
                        sub["signed_p5_p50_p95_db"],
                        f"same_grant_forecast_error.{model}.signed_p5_p50_p95_db",
                        expected_len=3,
                    )
                    sampled.append((sub_pts, float(sub["mean_abs_db"]), quantiles))
            model_points = sum(pts for pts, _, _ in sampled)
            fc[model] = {
                "sample_weighted_mean_abs_db": (
                    sum(pts * mean_abs for pts, mean_abs, _ in sampled) / model_points
                    if model_points and sampled
                    else None
                ),
                "mean_seed_signed_p5_p50_p95_db": (
                    np.mean([q for _, _, q in sampled], axis=0).tolist() if sampled else []
                ),
            }
        extra["same_grant_forecast_error"] = fc

    oracle_pts = []
    for c in cases:
        inf = c.get("interference", {})
        if "mu_oracle" in inf:
            mo = inf["mu_oracle"]
            if not isinstance(mo, (list, tuple)):
                raise ValueError("interference.mu_oracle must be a list")
            for p in mo:
                if not isinstance(p, dict):
                    raise ValueError("Each interference.mu_oracle entry must be a dict")
                for req_key in ("receiver_rate", "precoder_logdet", "optimal_logdet", "semiunitarity_error"):
                    if req_key not in p:
                        raise ValueError(f"interference.mu_oracle entry missing {req_key!r}")
                oracle_pts.append((
                    _require_finite_real(p["receiver_rate"], "mu_oracle.receiver_rate"),
                    _require_finite_real(p["precoder_logdet"], "mu_oracle.precoder_logdet"),
                    _require_finite_real(p["optimal_logdet"], "mu_oracle.optimal_logdet"),
                    _require_finite_real(p["semiunitarity_error"], "mu_oracle.semiunitarity_error"),
                ))
    if oracle_pts:
        triples = np.array([[a, b, c] for a, b, c, _ in oracle_pts], dtype=float)
        gaps = np.diff(triples, axis=1)
        semi = [s for _, _, _, s in oracle_pts]
        extra["same_grant_oracle"] = {
            "points": len(oracle_pts),
            "mean_rates_bps_hz": triples.mean(axis=0).tolist(),
            "min_gaps_bps_hz": gaps.min(axis=0).tolist(),
            "max_semiunitarity_error": max(semi),
            "all_bounds_satisfied": bool(np.all(gaps >= -1e-3)),
        }

    srs_list = []
    for c in cases:
        inf = c.get("interference", {})
        if "srs_estimation" in inf:
            srs_est = inf["srs_estimation"]
            if srs_est is not None and not isinstance(srs_est, dict):
                raise ValueError("interference.srs_estimation must be a dict")
            srs_list.append(srs_est)
        else:
            srs_list.append(None)
    if all(isinstance(d, dict) for d in srs_list):
        ls = _finite_values((d.get("ue_ls_nmse_db", ()) for d in srs_list), "srs_estimation.ue_ls_nmse_db")
        est = _finite_values((d.get("ue_nmse_db", ()) for d in srs_list), "srs_estimation.ue_nmse_db")
        foreign = _finite_values(
            (d.get("ue_foreign_ls_nmse_db", ()) for d in srs_list), "srs_estimation.ue_foreign_ls_nmse_db"
        )
        reports = 0
        capped = 0
        for d in srs_list:
            if "reports" not in d or "power_capped_reports" not in d:
                raise ValueError("interference.srs_estimation is missing 'reports' or 'power_capped_reports'")
            reports += _require_nonneg_int(d["reports"], "srs_estimation.reports")
            capped += _require_nonneg_int(d["power_capped_reports"], "srs_estimation.power_capped_reports")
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
    if not isinstance(traffic, str) or not traffic:
        raise ValueError("traffic must be a non-empty string")
    mats = []
    for row in rows:
        sec = _require_positive_finite(row.get("measurement_seconds"), f"measurement_seconds (seed {row.get('seed')})")
        cases = row.get("cases")
        if not isinstance(cases, dict) or traffic not in cases or not isinstance(cases[traffic], dict):
            raise ValueError(f"Missing {traffic} case at seed {row.get('seed')}")
        bits = _validate_ue_bits(cases[traffic].get("ue_bits"), f"{traffic}.ue_bits at seed {row.get('seed')}")
        rate_row = bits / (1e6 * sec)
        if not np.isfinite(rate_row).all():
            raise ValueError(f"Non-finite UE rates for {traffic} at seed {row.get('seed')}")
        mats.append(rate_row)
    if len({m.size for m in mats}) != 1:
        raise ValueError("All seeds must have the same number of UEs")
    return np.stack(mats, axis=0)


def _resolve_run_csi_modes(ordered_rows: list[dict], config: dict | None) -> tuple[str | None, str | None]:
    resolved = {}
    for key in ("srs_csi", "dmrs_csi"):
        present = [key in r for r in ordered_rows]
        if any(present) and not all(present):
            raise ValueError(f"Inconsistent {key} presence across seeds")
        row_vals = set()
        for r in ordered_rows:
            if key in r:
                val = _validate_enum_value(key, r[key], f"seed {r.get('seed')}")
                row_vals.add(val)
        if len(row_vals) > 1:
            raise ValueError(f"Inconsistent {key} across seeds: {sorted(row_vals)}")
        row_val = next(iter(row_vals), None)
        cfg_val = None
        if config is not None and key in config:
            cfg_val = _validate_enum_value(key, config[key], "config")
            if row_val is not None and cfg_val != row_val:
                raise ValueError(f"Configuration {key}={cfg_val!r} disagrees with seed records {key}={row_val!r}")
        resolved[key] = cfg_val if cfg_val is not None else row_val
    return resolved["srs_csi"], resolved["dmrs_csi"]


def summarize_single_run(rows: list[dict], *, traffic: str = "full_buffer", config: dict | None = None) -> dict:
    """Aggregate UE throughput, BLER, rank, speed, and optional MU/SRS diagnostics."""
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("Expected at least one seed record")
    if config is not None and not isinstance(config, dict):
        raise ValueError("config must be a dict or None")
    if config is not None:
        if "dmrs_symbols" in config:
            _require_dmrs_symbols(config["dmrs_symbols"], "config.dmrs_symbols")
        for enum_key in ("srs_model", "precoding", "codebook_subset", "full_power_mode", "ruu_mode"):
            if enum_key in config:
                _validate_enum_value(enum_key, config[enum_key], "config")
    # Direct API callers can supply records without going through load_seed_records().
    defaults = {
        "dmrs_symbols": 1, "srs_model": None, "precoding": "svd", "ruu_mode": "flat",
        "codebook_subset": "fullyAndPartialAndNonCoherent", "full_power_mode": "full",
    }
    ref_sec = None
    ref_warmup = None
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each seed record must be a dict")
        seed_val = _require_uint64_int(row.get("seed"), "seed")
        sec = _require_positive_finite(row.get("measurement_seconds"), f"measurement_seconds (seed {seed_val})")
        if ref_sec is None:
            ref_sec = sec
        elif sec != ref_sec:
            raise ValueError("Inconsistent measurement_seconds across seeds")
        has_warmup = "warmup_seconds" in row
        warmup_val = (
            _require_nonneg_finite(row["warmup_seconds"], f"warmup_seconds (seed {seed_val})")
            if has_warmup
            else None
        )
        warmup_meta = (has_warmup, warmup_val)
        if ref_warmup is None:
            ref_warmup = warmup_meta
        elif not _strict_equal(warmup_meta, ref_warmup):
            raise ValueError("Inconsistent warmup_seconds across seeds")
        if "dmrs_symbols" in row:
            _require_dmrs_symbols(row["dmrs_symbols"], f"dmrs_symbols (seed {seed_val})")
        for enum_key in ("srs_model", "precoding", "codebook_subset", "full_power_mode", "ruu_mode"):
            if enum_key in row:
                _validate_enum_value(enum_key, row[enum_key], f"seed {seed_val}")
        check_cases(config or {}, row)
        if recorded_rx_ant(config or {}, row) != recorded_rx_ant(config or {}, rows[0]):
            raise ValueError("Inconsistent num_rx_ant across seeds")
        for field, default in defaults.items():
            actual = row.get(field, default)
            if not _strict_equal(actual, rows[0].get(field, default)):
                raise ValueError(f"Inconsistent {field} across seeds")
            if config and field in config and actual is not None and not _strict_equal(actual, config[field]):
                raise ValueError(f"Seed {seed_val} disagrees with configured {field}")
        if "signature" in row and not isinstance(row["signature"], list):
            raise ValueError(f"Seed {seed_val} signature must be a list")
        if not _strict_equal(row.get("signature"), rows[0].get("signature")):
            raise ValueError("Inconsistent simulation signature across seeds")
    ordered = sorted(rows, key=lambda r: int(r["seed"]))
    seeds = [int(r["seed"]) for r in ordered]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seed records must have unique seed identifiers")
    srs_csi, dmrs_csi = _resolve_run_csi_modes(ordered, config)
    if config and "seed_signature_prefix" in config:
        prefix = config["seed_signature_prefix"]
        if not isinstance(prefix, list):
            raise ValueError("seed_signature_prefix must be a list")
        expected = prefix
        if srs_csi is not None and dmrs_csi is not None:
            expected = prefix + [f"srs-{srs_csi}", f"dmrs-{dmrs_csi}"]
        if not _strict_equal(ordered[0].get("signature"), expected):
            raise ValueError("Seed signature does not match the configured run")
    rates = _rates_matrix(ordered, traffic)
    cases = [r["cases"][traffic] for r in ordered]
    radio = _radio_summary(cases)

    per_seed = []
    seed_all_attempts = []
    for row, seed_rates, case in zip(ordered, rates, cases, strict=True):
        s_radio = _radio_summary([case])
        seed_all_attempts.append(s_radio["all_attempts"])
        rt = _require_nonneg_finite(
            row.get("runtime_seconds", 0.0),
            f"runtime_seconds (seed {row.get('seed')})",
        )
        per_seed.append({
            "seed": int(row["seed"]),
            "system_mbps": float(seed_rates.sum()),
            "mean_ue_mbps": float(seed_rates.mean()),
            "zero_rate_ues": int((seed_rates == 0).sum()),
            "quantiles_mbps": ecdf_quantiles(seed_rates),
            "initial_attempts": s_radio["initial_attempts"],
            "initial_bler": s_radio["initial_bler"],
            "all_attempt_bler": s_radio["all_attempt_bler"],
            "runtime_seconds": rt,
        })

    for r in ordered:
        if "ue_metadata" in r and r["ue_metadata"] is not None and not isinstance(r["ue_metadata"], dict):
            raise ValueError(f"ue_metadata must be a dict (seed {r.get('seed')})")
        if isinstance(r.get("ue_metadata"), dict) and "speed_kmh" in r["ue_metadata"]:
            _validate_finite_real_vector(
                r["ue_metadata"]["speed_kmh"],
                f"ue_metadata.speed_kmh (seed {r.get('seed')})",
                expected_len=rates.shape[1],
            )
    speed_groups = {}
    if all(isinstance(r.get("ue_metadata"), dict) and "speed_kmh" in r["ue_metadata"] for r in ordered):
        speed_rows = [
            _validate_finite_real_vector(
                r["ue_metadata"]["speed_kmh"],
                f"ue_metadata.speed_kmh (seed {r.get('seed')})",
                expected_len=rates.shape[1],
            )
            for r in ordered
        ]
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

    for c in cases:
        if "measurement_counts" in c and not isinstance(c["measurement_counts"], dict):
            raise ValueError("measurement_counts must be a dict")
        if "power_statistics_basis" in c:
            basis = c["power_statistics_basis"]
            if not isinstance(basis, str) or not basis.strip():
                raise ValueError("power_statistics_basis must be a non-empty string")
    power_extra = {}
    if all("power_statistics_basis" in c for c in cases):
        bases = {c["power_statistics_basis"] for c in cases}
        if len(bases) != 1:
            raise ValueError(f"Inconsistent power_statistics_basis across seeds: {sorted(bases)}")
        power_extra["power_statistics_basis"] = next(iter(bases))
    has_power_capped = ["power_capped_attempts" in c.get("measurement_counts", {}) for c in cases]
    can_infer_power_capped = [
        has_cap
        or (
            att == 0
            and (
                "power_statistics_basis" in c
                or "power_target_capped_attempts" in c.get("measurement_counts", {})
            )
        )
        for c, att, has_cap in zip(cases, seed_all_attempts, has_power_capped, strict=True)
    ]
    if all(can_infer_power_capped) and (any(has_power_capped) or "power_statistics_basis" in power_extra):
        power_capped = sum(
            _require_nonneg_int(c["measurement_counts"]["power_capped_attempts"], "power_capped_attempts")
            if has_cap
            else 0
            for c, has_cap in zip(cases, has_power_capped, strict=True)
        )
        power_extra["power_capped_attempts"] = power_capped
        power_extra["power_capped_fraction"] = _ratio(power_capped, radio["all_attempts"])
    has_target_capped = ["power_target_capped_attempts" in c.get("measurement_counts", {}) for c in cases]
    can_infer_target_capped = [
        has_tgt or (att == 0 and "power_statistics_basis" in c)
        for c, att, has_tgt in zip(cases, seed_all_attempts, has_target_capped, strict=True)
    ]
    if all(can_infer_target_capped) and (any(has_target_capped) or "power_statistics_basis" in power_extra):
        target_capped = sum(
            _require_nonneg_int(
                c["measurement_counts"]["power_target_capped_attempts"], "power_target_capped_attempts"
            )
            if has_tgt
            else 0
            for c, has_tgt in zip(cases, has_target_capped, strict=True)
        )
        power_extra["power_target_capped_attempts"] = target_capped
        power_extra["power_target_capped_fraction"] = _ratio(target_capped, radio["all_attempts"])

    zero_ues = int((rates == 0).sum())
    summary = {
        "num_rx_ant": recorded_rx_ant(config or {}, ordered[0]),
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
    if srs_csi is not None:
        summary["srs_csi"] = srs_csi
    if dmrs_csi is not None:
        summary["dmrs_csi"] = dmrs_csi
    return summary


def _validate_seed_labels(seeds, expected_len: int) -> list:
    if seeds is None:
        return list(range(expected_len))
    if isinstance(seeds, (str, bytes)):
        raise ValueError("seeds must be a sequence of unique seed identifiers")
    seed_list = list(seeds)
    if len(seed_list) != expected_len:
        raise ValueError("Length of seeds must match paired array length")
    for item in seed_list:
        if isinstance(item, (bool, np.bool_)):
            raise ValueError("seeds must not contain booleans")
    keys = [str(s) for s in seed_list]
    if len(set(keys)) != len(keys):
        raise ValueError("seeds must contain unique identifiers")
    return seed_list


def paired_bootstrap_change(base, variant, seeds=None, *, draws: int = 4000, rng_seed: int = 41803) -> dict:
    """Compute paired relative/absolute system throughput change and 95% drop-level bootstrap CI."""
    draws = _require_positive_int(draws, "draws")
    rng_seed = _require_nonneg_int(rng_seed, "rng_seed")
    base = _as_numeric_float_array(base, "base")
    variant = _as_numeric_float_array(variant, "variant")
    if base.ndim != 1 or base.size == 0 or variant.shape != base.shape:
        raise ValueError("Expected nonempty 1D paired arrays of equal length")
    if not (np.isfinite(base).all() and np.isfinite(variant).all()):
        raise ValueError("Paired throughput arrays must be finite")
    n = base.size
    seed_list = _validate_seed_labels(seeds, n)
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
    if not isinstance(curves, dict):
        raise ValueError("curves must be a dict")
    draws = _require_positive_int(draws, "draws")
    rng_seed = _require_nonneg_int(rng_seed, "rng_seed")
    result = {}
    for dmrs in ("ice", "rce"):
        ice_key = case_name("ice", dmrs)
        rce_key = case_name("rce", dmrs)
        if ice_key not in curves or rce_key not in curves:
            raise ValueError(f"curves must contain both {ice_key!r} and {rce_key!r}")
        ice = _as_numeric_float_array(curves[ice_key], f"curves[{ice_key}]")
        rce = _as_numeric_float_array(curves[rce_key], f"curves[{rce_key}]")
        if ice.ndim == 1:
            ice = ice[None, :]
        if rce.ndim == 1:
            rce = rce[None, :]
        if ice.ndim != 2 or ice.shape != rce.shape or ice.shape[0] < 1 or ice.shape[1] < 1:
            raise ValueError("Expected paired 2D (seeds, ues) arrays for SRS quantile comparison")
        if not (np.isfinite(ice).all() and np.isfinite(rce).all()):
            raise ValueError("SRS quantile comparison arrays must be finite")
        n_seeds = ice.shape[0]
        if seeds is not None:
            _validate_seed_labels(seeds, n_seeds)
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
        writer.writerow(_ECDF_HEADERS)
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
    if not isinstance(curves, dict):
        raise ValueError("curves must be a dict")
    modes = [m for m in CSI_MODES if case_name(*m) in curves]
    if not modes:
        raise ValueError("curves must contain at least one srs_<mode>_dmrs_<mode> entry")
    try:
        csv_exists = csv_path.exists()
    except OSError as exc:
        raise ValueError(f"Invalid ECDF CSV path {csv_path}: {exc}") from exc
    if csv_exists and csv_path.is_dir():
        raise ValueError(f"ECDF CSV path is a directory, not a file: {csv_path}")
    if csv_exists and not csv_path.is_file():
        raise ValueError(f"ECDF CSV path is not a regular file: {csv_path}")
    with csv_path.open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or tuple(reader.fieldnames) != _ECDF_HEADERS:
            raise ValueError(
                f"Invalid CSV header in {csv_path.name}: expected {list(_ECDF_HEADERS)}, got {reader.fieldnames!r}"
            )
        checked = 0
        for srs, dmrs in modes:
            ordered = np.sort(_as_numeric_float_array(curves[case_name(srs, dmrs)], f"curves[{srs}/{dmrs}]").ravel())
            if ordered.size == 0 or not np.isfinite(ordered).all():
                raise ValueError(f"Invalid curve values for {srs}/{dmrs}")
            count = 0
            for value in np.unique(ordered):
                row = next(reader, None)
                if row is None:
                    raise ValueError(f"Unexpected end of CSV while checking {srs}/{dmrs}")
                if None in row:
                    raise ValueError(f"Unexpected extra column(s) in {csv_path.name} while checking {srs}/{dmrs}")
                if any(row[col] is None for col in _ECDF_HEADERS):
                    raise ValueError(f"Short CSV row in {csv_path.name} while checking {srs}/{dmrs}")
                count = int(np.searchsorted(ordered, value, side="right"))
                try:
                    rate_val = float(row["ue_goodput_mbps"])
                    at_or_below = int(row["ues_at_or_below"])
                    total_ues = int(row["ues_total"])
                    cdf_val = float(row["cdf"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid numeric value in {csv_path.name} for {srs}/{dmrs}: {exc}") from exc
                if (
                    not math.isfinite(rate_val)
                    or not math.isfinite(cdf_val)
                    or (row["srs_csi"], row["dmrs_csi"]) != (srs, dmrs)
                    or not np.isclose(rate_val, value, rtol=0.0, atol=1e-12)
                    or at_or_below != count
                    or total_ues != ordered.size
                    or not np.isclose(cdf_val, count / ordered.size, rtol=0.0, atol=1e-12)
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
    if not isinstance(loaded_rows, dict):
        raise ValueError("loaded_rows must be a dict")
    if configs is not None and not isinstance(configs, dict):
        raise ValueError("configs must be a dict or None")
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
            _require_uint64_int(row.get("seed"), "seed")
        rows = sorted(rows, key=lambda r: int(r["seed"]))
        cfg = configs_map.get(key)
        if cfg is None:
            cfg = {}
        if not isinstance(cfg, dict):
            raise ValueError(f"Expected configuration dict for mode {key}")
        if "dmrs_symbols" in cfg:
            _require_dmrs_symbols(cfg["dmrs_symbols"], f"{key}/configuration.json dmrs_symbols")
        for enum_key in ("srs_model", "precoding", "codebook_subset", "full_power_mode", "ruu_mode"):
            if enum_key in cfg:
                _validate_enum_value(enum_key, cfg[enum_key], f"{key}/configuration.json")
        if "srs_csi" in cfg and (not isinstance(cfg["srs_csi"], str) or cfg["srs_csi"] != srs):
            raise ValueError(f"Configuration srs_csi mismatch in {key}: expected {srs!r}, got {cfg['srs_csi']!r}")
        if "dmrs_csi" in cfg and (not isinstance(cfg["dmrs_csi"], str) or cfg["dmrs_csi"] != dmrs):
            raise ValueError(f"Configuration dmrs_csi mismatch in {key}: expected {dmrs!r}, got {cfg['dmrs_csi']!r}")

        for row in rows:
            s_key = str(int(row["seed"]))
            row_srs = row.get("srs_csi")
            row_dmrs = row.get("dmrs_csi")
            if not isinstance(row_srs, str) or not isinstance(row_dmrs, str) or (row_srs, row_dmrs) != (srs, dmrs):
                raise ValueError(
                    f"Mode identity mismatch in {key} at seed {s_key}: "
                    f"expected ({srs!r}, {dmrs!r}), got ({row_srs!r}, {row_dmrs!r})"
                )
            fp = row.get("drop_fingerprint_sha256")
            if not isinstance(fp, str) or re.fullmatch("[0-9a-f]{64}", fp) is None:
                raise ValueError(f"Missing or invalid drop_fingerprint_sha256 at seed {s_key} in {key}")
            if s_key in fingerprints and fingerprints[s_key] != fp:
                raise ValueError(f"Unpaired channel drop fingerprint at seed {s_key} in {key}")
            fingerprints[s_key] = fp

            has_sig = "signature" in row
            sig = row.get("signature")
            if has_sig:
                if not isinstance(sig, list):
                    raise ValueError(f"Seed signature must be a list in {key} at seed {s_key}")
                if len(sig) < 2 or not _strict_equal(sig[-2:], [f"srs-{srs}", f"dmrs-{dmrs}"]):
                    raise ValueError(f"Seed signature mode tags mismatch in {key} at seed {s_key}")
                base_sig = sig[:-2]
            else:
                base_sig = None
            if expected_has_sig is None:
                expected_has_sig = has_sig
                expected_base_sig = base_sig
            elif has_sig != expected_has_sig or not _strict_equal(base_sig, expected_base_sig):
                raise ValueError(f"Incompatible base simulation signature in {key} at seed {s_key}")

            sec = _require_positive_finite(row.get("measurement_seconds"), f"measurement_seconds ({key}, seed {s_key})")
            if expected_sec is None:
                expected_sec = sec
            elif sec != expected_sec:
                raise ValueError(f"Incompatible measurement_seconds in {key} at seed {s_key}")

            has_warmup_sec = "warmup_seconds" in row
            warmup_sec = (
                _require_nonneg_finite(row["warmup_seconds"], f"warmup_seconds ({key}, seed {s_key})")
                if has_warmup_sec
                else None
            )
            dmrs_sym = _require_dmrs_symbols(row.get("dmrs_symbols", 1), f"dmrs_symbols ({key}, seed {s_key})")
            for field in ("srs_model", "precoding", "codebook_subset", "full_power_mode", "ruu_mode"):
                if field in row:
                    _validate_enum_value(field, row[field], f"{key} seed {s_key}")
            seed_core = (
                recorded_rx_ant(cfg, row),
                row.get("srs_model"),
                dmrs_sym,
                row.get("precoding", "svd"),
                row.get("codebook_subset", "fullyAndPartialAndNonCoherent"),
                row.get("full_power_mode", "full"),
                row.get("ruu_mode", "flat"),
                (has_warmup_sec, warmup_sec),
            )
            if expected_seed_core is None:
                expected_seed_core = seed_core
            elif not _strict_equal(seed_core, expected_seed_core):
                raise ValueError(f"Incompatible base simulation settings in {key} at seed {s_key}")

        if "seed_signature_prefix" in cfg:
            if not isinstance(cfg["seed_signature_prefix"], list):
                raise ValueError(f"seed_signature_prefix must be a list in {key}/configuration.json")
            if not _strict_equal(cfg["seed_signature_prefix"], expected_base_sig):
                raise ValueError(f"configuration.json seed_signature_prefix mismatch in {key}")

        base_cfg = {k: v for k, v in cfg.items() if k not in ("srs_csi", "dmrs_csi", "srs_nmse_db")}
        if expected_base_cfg is None:
            expected_base_cfg = base_cfg
        elif not _strict_equal(base_cfg, expected_base_cfg):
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
        "num_rx_ant": next(iter(cases.values()))["num_rx_ant"],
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


def _load_csi_sweep_inputs(out: Path) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    check_layout(out, is_sweep=True)
    configs, loaded_rows = {}, {}
    for srs, dmrs in CSI_MODES:
        key = case_name(srs, dmrs)
        mdir = out / key
        configs[key] = _load_optional_config(mdir)
        loaded_rows[key] = load_seed_records(mdir)
    return configs, loaded_rows


def summarize_csi_sweep(output_dir: str | Path, *, traffic: str = "full_buffer") -> tuple[dict, dict[str, np.ndarray]]:
    """Load and summarize all four paired SRS x DMRS CSI-sweep subdirectories."""
    out = _validate_output_dir(output_dir)
    configs, loaded_rows = _load_csi_sweep_inputs(out)
    return summarize_csi_sweep_records(loaded_rows, configs, traffic=traffic)


def _md_table(headers: list[str], rows: list[list]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return lines


def _effective_report_meta(cfg: dict, seed_row: dict | None) -> dict:
    meta = {"num_rx_ant": recorded_rx_ant(cfg, seed_row)}
    for key in ("srs_model", "dmrs_symbols", "ruu_mode", "precoding", "codebook_subset", "full_power_mode"):
        if key in cfg:
            meta[key] = cfg[key]
        elif seed_row is not None and key in seed_row:
            meta[key] = seed_row[key]
    return meta


def _config_badge_line(cfg: dict) -> str:
    dmrs_sym = _require_dmrs_symbols(cfg.get("dmrs_symbols", 1), "dmrs_symbols")
    re_prb = 12 * (14 - dmrs_sym)
    if "srs_model" in cfg:
        _validate_enum_value("srs_model", cfg["srs_model"], "report metadata")
    ruu_mode = _validate_enum_value("ruu_mode", cfg.get("ruu_mode", "flat"), "report metadata")
    precoding = _validate_enum_value("precoding", cfg.get("precoding", "svd"), "report metadata")
    codebook_subset = _validate_enum_value(
        "codebook_subset", cfg.get("codebook_subset", "fullyAndPartialAndNonCoherent"), "report metadata"
    )
    full_power_mode = _validate_enum_value("full_power_mode", cfg.get("full_power_mode", "full"), "report metadata")
    prec_txt = (
        f"codebook (`{codebook_subset}`, `{full_power_mode}`)"
        if precoding == "codebook"
        else "wideband SVD"
    )
    return f"BS: {cfg.get('num_rx_ant', 256)}R | DMRS: `{dmrs_sym}-symbol ({re_prb} RE/PRB)` | Ruu: `{ruu_mode}` | Precoding: {prec_txt}"


_REPORT_ARTIFACTS = ("ue_thp_ecdf.csv", "ue_thp_cdf.png", "summary.json", "README.md")
_SINGLE_TITLE = "# 5G NR Rel-19 Uplink PUSCH Single-Mode Summary"
_SWEEP_TITLE = "# 5G NR Rel-19 Uplink PUSCH CSI Sweep Summary"


def _preflight_report_dir(out: Path) -> None:
    for candidate in (out, *out.parents):
        try:
            exists = candidate.exists()
        except OSError as exc:
            raise ValueError(f"Invalid output directory {out}: {exc}") from exc
        if exists and not candidate.is_dir():
            raise ValueError(f"Output path cannot traverse or overwrite non-directory: {candidate}")
    if out.exists():
        for fname in _REPORT_ARTIFACTS:
            target = out / fname
            try:
                t_exists = target.exists()
            except OSError as exc:
                raise ValueError(f"Invalid report target path {target}: {exc}") from exc
            if t_exists and target.is_dir():
                raise ValueError(f"Report target path is a directory, not a file: {target}")
            if t_exists and not target.is_file():
                raise ValueError(f"Report target path is not a regular file: {target}")
        readme = out / "README.md"
        if readme.is_file():
            with readme.open("rb") as handle:
                title = handle.readline(128).rstrip(b"\r\n")
            if title not in (_SINGLE_TITLE.encode(), _SWEEP_TITLE.encode()):
                raise ValueError(f"Refusing to overwrite unrelated README.md in {out}. Use a separate output directory.")


def _commit_report_artifacts(
    out: Path,
    ordered_items: list[tuple[str, str, np.ndarray]],
    curves: dict[str, np.ndarray],
    summary: dict,
    readme_builder,
    *,
    title: str,
    pilot_srs: bool,
    stage=None,
) -> dict:
    # Validate target paths, strict JSON serializability, and README generation BEFORE creating out or writing files.
    _preflight_report_dir(out)
    json.dumps(summary, ensure_ascii=False, allow_nan=False)
    expected_steps = sum(int(step_points(rates)[0].size) for _, _, rates in ordered_items)
    preview_summary = {**summary, "ecdf_steps_verified": expected_steps}
    readme_text = readme_builder(preview_summary)
    if not isinstance(readme_text, str):
        raise ValueError("readme_builder must return a string")

    with staged_outputs() if stage is None else nullcontext(stage) as staging:
        folder = staging(out)
        tmp_csv, tmp_png, tmp_json, tmp_readme = (folder / name for name in _REPORT_ARTIFACTS)
        _render_ecdf_and_plot(tmp_csv, tmp_png, ordered_items, title=title, pilot_srs=pilot_srs)
        verified_steps = _verify_ecdf_csv(tmp_csv, curves)
        summary["ecdf_steps_verified"] = verified_steps
        json_payload = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        tmp_json.write_text(json_payload, encoding="utf8")
        final_readme = readme_text if verified_steps == expected_steps else readme_builder(summary)
        tmp_readme.write_text(final_readme, encoding="utf8")
    return summary


def save_csi_report(output_dir: str | Path, *, traffic: str = "full_buffer", _stage=None) -> dict:
    """Write ue_thp_cdf.png, ue_thp_ecdf.csv, summary.json, and README.md for a 4-mode CSI sweep."""
    out = _validate_output_dir(output_dir)
    configs, loaded_rows = _load_csi_sweep_inputs(out)
    data, curves = summarize_csi_sweep_records(loaded_rows, configs, traffic=traffic)
    first_key = case_name(*CSI_MODES[0])
    first_cfg = data["configurations"].get(first_key, {})
    first_row = loaded_rows[first_key][0]
    badge_cfg = _effective_report_meta(first_cfg, first_row)
    pilot_srs = badge_cfg.get("srs_model", "pilot_ls") == "pilot_ls"
    n_ues = next(iter(curves.values())).size
    title = f"NR Rel-19 UMa {badge_cfg['num_rx_ant']}R×4T UL  ·  {len(data['seeds'])} seed(s)  ·  {n_ues:,} UE samples per curve"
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
            _SWEEP_TITLE,
            "",
            f"Seeds: `{final_data['seeds'][0]}..{final_data['seeds'][-1]}` ({len(final_data['seeds'])} drop(s), {n_ues:,} UE samples per curve, traffic `{traffic}`).",
            _config_badge_line(badge_cfg),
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
        stage=_stage,
    )


def save_single_report(
    output_dir: str | Path, rows: list[dict] | None = None, *, traffic: str = "full_buffer", _stage=None
) -> dict:
    """Write ue_thp_cdf.png, ue_thp_ecdf.csv, summary.json, and README.md for a single-mode run."""
    out = _validate_output_dir(output_dir)
    check_layout(out, is_sweep=False)
    if rows is None:
        rows = load_seed_records(out)
    cfg = _load_optional_config(out)
    summary = summarize_single_run(rows, traffic=traffic, config=cfg or None)
    ordered_rows = sorted(rows, key=lambda r: int(r["seed"]))
    raw_srs = summary["srs_csi"] if summary.get("srs_csi") is not None else "rce"
    raw_dmrs = summary["dmrs_csi"] if summary.get("dmrs_csi") is not None else "ice"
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

    badge_cfg = _effective_report_meta(cfg, ordered_rows[0])
    pilot_srs = badge_cfg.get("srs_model", "pilot_ls") == "pilot_ls"
    title = f"NR Rel-19 UMa {badge_cfg['num_rx_ant']}R×4T UL ({srs.upper()}/{dmrs.upper()})  ·  {rates.size:,} UE samples"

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
            _SINGLE_TITLE,
            "",
            f"Mode: SRS `{srs.upper()}` / DMRS `{dmrs.upper()}` | Seeds: `{final_summary['seeds'][0]}..{final_summary['seeds'][-1]}` ({final_summary['num_seeds']} drop(s), {final_summary['ues']:,} UE samples).",
            _config_badge_line(badge_cfg),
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
        stage=_stage,
    )
