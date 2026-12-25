"""Measure 13-PRB PUSCH RV0 transport-block CRC curves and independent holdouts."""
import argparse
import hashlib
import json
import math
from numbers import Integral, Real
import os
import re
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PureWindowsPath

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import log_ndtr
from sionna.phy.fec.ldpc import LDPC5GEncoder
from sionna.phy.mapping import Mapper, Demapper
from sionna.phy.nr import TBEncoder, TBDecoder
from sionna.phy.nr.utils import calculate_tb_size, decode_mcs_index


# Exact 10% standard-normal quantile Phi^{-1}(0.1) for probit waterfall fitting.
_PROBIT_10 = -1.2815515655446004
_HALF_LOG_2PI = 0.5 * np.log(2.0 * np.pi)

# All 13-PRB single-layer grants (MCS 3..28), all 13-PRB multi-rank BG2 grants,
# near-seam rank-2 QPSK grants (MCS 7, 9), and all multi-rank MCS-28 grants
# (effR > 948/1024) for 144 and 156 data RE/PRB.
EDGE_CASES = (
    [(1, m) for m in range(3, 29)]
    + [(2, m) for m in (3, 4, 5, 6, 7, 9, 28)]
    + [(3, m) for m in (3, 4, 28)]
    + [(4, m) for m in (3, 28)]
)


def _probit_nll_and_grad(theta, x, errors, counts, center):
    dx = x - center
    z = theta[0] - theta[1] * dx
    lp = log_ndtr(z)
    lq = log_ndtr(-z)
    passes = counts - errors
    nll = -float(np.sum(np.where(errors > 0, errors * lp, 0.0) + np.where(passes > 0, passes * lq, 0.0)))
    log_pdf = -0.5 * z * z - _HALF_LOG_2PI
    gz = (-np.where(errors > 0, errors * np.exp(log_pdf - lp), 0.0)
          + np.where(passes > 0, passes * np.exp(log_pdf - lq), 0.0))
    grad = np.array([float(np.sum(gz)), -float(np.sum(gz * dx))], dtype=np.float64)
    return nll, grad


def _require_strict_int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _require_finite_real(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number")
    return val


def measure(re_per_prb, rank, mcs, device, blocks):
    re_per_prb = _require_strict_int(re_per_prb, "re_per_prb")
    rank = _require_strict_int(rank, "rank")
    mcs = _require_strict_int(mcs, "mcs")
    blocks = _require_strict_int(blocks, "blocks")
    if re_per_prb <= 0:
        raise ValueError("re_per_prb must be a positive integer")
    if not 1 <= rank <= 4:
        raise ValueError("rank must be in 1..4")
    if not 0 <= mcs <= 28:
        raise ValueError("mcs must be in 0..28")
    if blocks <= 0:
        raise ValueError("blocks must be a positive integer")
    qm, rate = decode_mcs_index(torch.tensor(mcs), 1, is_pusch=True, transform_precoding=False, device="cpu")
    qm, rate = int(qm), float(rate)
    total = 13 * re_per_prb * rank * qm
    tbs, cb, ncb, _, _, lengths = calculate_tb_size(
        torch.tensor(qm), torch.tensor(rate), num_coded_bits=total, num_layers=rank, device="cpu")
    tbs, cb, ncb = int(tbs), int(cb), int(ncb)
    if 20 * cb > 19 * int(lengths.max()):
        return None
    graph = "bg2" if (tbs <= 292 or (tbs <= 3824 and rate <= .67) or rate <= .25) else "bg1"
    encoder = TBEncoder(tbs, total, rate, qm, num_layers=rank, channel_type="PUSCH", device=device)
    if encoder.ldpc_encoder._bg != graph:
        # Sionna 2.2.1 infers BG from the effective CB rate. TS 38.212 6.2.2 uses A and R.
        encoder._encoder = LDPC5GEncoder(cb, int(lengths.max()), num_bits_per_symbol=1, bg=graph, device=device)
    assert encoder.tb_size == tbs and encoder.num_cbs == ncb and encoder.k_padding == 0
    decoder = TBDecoder(encoder, num_bp_iter=20, cn_update="boxplus-phi", device=device)
    mapper, demapper = Mapper("qam", qm, device=device), Demapper("app", "qam", qm, device=device)

    def observe(db, count, stage):
        key = f"edge-v2/{re_per_prb}/{rank}/{mcs}/{db:.8f}/{stage}"
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
        generator = torch.Generator(device=device).manual_seed(seed)
        variance = torch.tensor(10**(-db/10), device=device)
        errors = 0
        for i in range(0, count, 32):
            n = min(32, count-i)
            bits = torch.randint(2, (n, tbs), dtype=torch.float32, generator=generator, device=device)
            symbols = mapper(encoder(bits))
            noise = torch.randn(symbols.shape, dtype=symbols.dtype, device=device, generator=generator)
            _, crc = decoder(demapper(symbols + variance.sqrt() * noise, variance))
            errors += int((~crc).sum())
        return errors

    lo, hi = -9., 30.
    for _ in range(8):
        db = (lo + hi) / 2
        if observe(db, 24, "pilot") > 6:
            lo = db
        else:
            hi = db
    center = (lo + hi) / 2
    points = []
    for delta in (-.8, -.45, -.22, -.08, .06, .18, .32, .55, .9):
        db = round(center + delta, 3)
        points.append([db, observe(db, blocks, "fit"), blocks])
    x, errors, counts = np.asarray(points, dtype=np.float64).T
    fit = minimize(
        _probit_nll_and_grad, [0., 4.], args=(x, errors, counts, center),
        jac=True, method="L-BFGS-B", bounds=[(None, None), (.05, 50.)],
    )
    if not fit.success or errors[0] <= .5*blocks or errors[-1] >= .1*blocks:
        raise RuntimeError(f"Insufficient waterfall for {re_per_prb}/{rank}/{mcs}: {points}")
    probit_slope = float(fit.x[1])
    midpoint = center + float(fit.x[0]) / probit_slope
    threshold = midpoint - _PROBIT_10 / probit_slope
    # Refine the 10% admission boundary locally using a 5-point probit fit.
    # AWGN LDPC waterfalls are nearly linear in probit space (Phi^{-1}(BLER)),
    # avoiding the systematic logit-concavity underestimation near 10% BLER.
    local = []
    n_local = max(1024, 5 * blocks)
    for z_step in (-0.5, -0.25, 0.0, 0.25, 0.5):
        db = threshold + z_step / probit_slope
        local.append([db, observe(db, n_local, "boundary"), n_local])
    lx, le, ln = np.asarray(local, dtype=np.float64).T
    local_fit = minimize(
        _probit_nll_and_grad, [_PROBIT_10, probit_slope], args=(lx, le, ln, threshold),
        jac=True, method="L-BFGS-B", bounds=[(None, None), (.05, 50.)],
    )
    if not local_fit.success:
        raise RuntimeError(f"Boundary fit failed for {re_per_prb}/{rank}/{mcs}")
    threshold += float(local_fit.x[0] - _PROBIT_10) / float(local_fit.x[1])
    if threshold <= midpoint:
        raise RuntimeError("10% threshold must exceed the 50% midpoint")
    slope = float(np.log(9.) / (threshold - midpoint))
    holdout_n = max(1024, 5 * blocks)
    holdout_errors = observe(threshold, holdout_n, "final-holdout")
    return dict(mcs=mcs, rank=rank, re_per_prb=re_per_prb, qm=qm, coded_bits=total, tbs_bits=tbs,
                cb_bits=cb, num_cb=ncb, bg=graph, observations=points, boundary_observations=local, midpoint_db=midpoint,
                logit_slope_per_db=slope, holdout=[threshold, holdout_errors, holdout_n])


def _reject_nonfinite(token: str):
    raise ValueError(f"Non-finite JSON constant in calibration file: {token}")


def _resolve_device(device: str) -> str:
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a non-empty string")
    value = device.strip()
    if value == "auto":
        return "cuda:0" if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else "cpu"
    if value == "cpu":
        return "cpu"
    if value == "cuda":
        value = "cuda:0"
    elif not re.fullmatch(r"cuda:(?:0|[1-9][0-9]*)", value, re.ASCII):
        raise ValueError(f"Unsupported device {device!r}; expected 'auto', 'cpu', 'cuda', or 'cuda:<index>'")
    idx = int(value.split(":", 1)[1])
    if idx > 127:
        raise ValueError(f"CUDA device index {idx} out of valid range")
    if not torch.cuda.is_available():
        raise ValueError(f"CUDA device {value!r} requested, but CUDA is not available")
    count = torch.cuda.device_count()
    if idx >= count:
        raise ValueError(f"CUDA device index {idx} out of range (available: {count})")
    return value


_WIN_RESERVED_DEVICE_RE = re.compile(
    r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[1-9\xb9\xb2\xb3]|LPT[1-9\xb9\xb2\xb3])",
    re.IGNORECASE,
)


def _validate_output_path(raw_output: str | Path) -> Path:
    if isinstance(raw_output, os.PathLike):
        raw_str = os.fspath(raw_output)
    elif isinstance(raw_output, str):
        raw_str = raw_output
    else:
        raise ValueError("--output must be a file path")
    if not isinstance(raw_str, str) or not raw_str.strip():
        raise ValueError("--output must be a non-empty file path")
    if "\x00" in raw_str:
        raise ValueError("--output must not contain NUL bytes")
    if raw_str.endswith(("/", "\\")):
        raise ValueError(f"--output must be a file path, not a directory: {raw_str}")
    tail = re.split(r"[/\\]", raw_str)[-1]
    if tail in ("", ".", ".."):
        raise ValueError(f"--output must be a file path, not a directory: {raw_str}")
    if os.name == "nt":
        if any(ord(ch) < 32 for ch in raw_str):
            raise ValueError("--output must not contain ASCII control characters")
        win_path = PureWindowsPath(raw_str)
        components = win_path.parts[1:] if (win_path.drive or win_path.root) else win_path.parts
        for comp in components:
            if comp in ("", ".", ".."):
                continue
            if any(ch in '<>:"|?*' for ch in comp):
                raise ValueError(f"Invalid Windows path component {comp!r} in --output: {raw_str!r}")
            if comp[-1] in (" ", "."):
                raise ValueError(f"Windows path component {comp!r} must not end with a space or period")
            stem = comp.split(".", 1)[0].rstrip(" .")
            if _WIN_RESERVED_DEVICE_RE.fullmatch(stem):
                raise ValueError(f"Reserved Windows device name {comp!r} is not allowed in --output: {raw_str!r}")
    path = Path(raw_str)
    try:
        exists = path.exists()
    except OSError as exc:
        raise ValueError(f"Invalid --output path {raw_str!r}: {exc}") from exc
    if exists and path.is_dir():
        raise ValueError(f"--output path is a directory, not a file: {path}")
    if exists and not path.is_file():
        raise ValueError(f"--output path exists and is not a regular file: {path}")
    for parent in path.parents:
        try:
            p_exists = parent.exists()
        except OSError as exc:
            raise ValueError(f"Invalid parent path {parent} for --output: {exc}") from exc
        if p_exists and not parent.is_dir():
            raise ValueError(f"Parent path of --output is not a directory: {parent}")
    return path


def _sionna_version() -> str:
    try:
        return version("sionna")
    except PackageNotFoundError:
        return version("sionna-no-rt")


def _source_sha256(path: Path | None = None) -> str:
    target = Path(__file__) if path is None else Path(path)
    return hashlib.sha256(target.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _strict_settings_equal(a, b) -> bool:
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return isinstance(a, (bool, np.bool_)) and isinstance(b, (bool, np.bool_)) and bool(a) == bool(b)
    if isinstance(a, dict) or isinstance(b, dict):
        return (
            isinstance(a, dict)
            and isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_strict_settings_equal(a[k], b[k]) for k in a)
        )
    if isinstance(a, list) or isinstance(b, list):
        return (
            isinstance(a, list)
            and isinstance(b, list)
            and len(a) == len(b)
            and all(_strict_settings_equal(x, y) for x, y in zip(a, b, strict=True))
        )
    if isinstance(a, Integral) or isinstance(b, Integral):
        return isinstance(a, Integral) and isinstance(b, Integral) and int(a) == int(b)
    return type(a) is type(b) and a == b


def _validate_curve_entry(row, path: Path) -> tuple[int, int, int]:
    if not isinstance(row, dict):
        raise ValueError(f"Malformed curve entry in existing calibration file {path}")
    re_prb = _require_strict_int(row.get("re_per_prb"), "re_per_prb")
    rank = _require_strict_int(row.get("rank"), "rank")
    mcs = _require_strict_int(row.get("mcs"), "mcs")
    if re_prb <= 0 or not 1 <= rank <= 4 or not 0 <= mcs <= 28:
        raise ValueError(f"Out-of-range curve key in existing calibration file {path}")
    _require_finite_real(row.get("midpoint_db"), "midpoint_db")
    slope = _require_finite_real(row.get("logit_slope_per_db"), "logit_slope_per_db")
    if slope <= 0.0:
        raise ValueError(f"logit_slope_per_db must be positive in existing calibration file {path}")
    holdout = row.get("holdout")
    if not isinstance(holdout, list) or len(holdout) != 3:
        raise ValueError(f"Malformed holdout entry in existing calibration file {path}")
    _require_finite_real(holdout[0], "holdout[0]")
    errs = _require_strict_int(holdout[1], "holdout[1]")
    total = _require_strict_int(holdout[2], "holdout[2]")
    if total <= 0 or not 0 <= errs <= total:
        raise ValueError(f"Invalid holdout counts in existing calibration file {path}")
    return (re_prb, rank, mcs)


def _load_existing_calibration(path: Path) -> dict:
    try:
        raw_text = path.read_text(encoding="utf8")
    except OSError as exc:
        raise ValueError(f"Unable to read existing calibration file {path}: {exc}") from exc
    try:
        data = json.loads(raw_text, parse_constant=_reject_nonfinite)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in existing calibration file {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("settings"), dict) or not isinstance(data.get("curves"), list):
        raise ValueError(
            f"Malformed calibration file {path}: expected a JSON object with 'settings' dict and 'curves' list"
        )
    seen = set()
    for row in data["curves"]:
        key = _validate_curve_entry(row, path)
        if key in seen:
            raise ValueError(f"Duplicate curve entry {key} in existing calibration file {path}")
        seen.add(key)
    return data


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--blocks", type=int, default=192)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if isinstance(args.blocks, bool) or args.blocks < 24:
        parser.error("--blocks must be at least 24")
    device = _resolve_device(args.device)
    output_path = _validate_output_path(args.output)
    torch.set_num_threads(2)
    settings = dict(prbs=13, blocks_per_point=args.blocks, device=device, iterations=20,
                    sionna=_sionna_version(), torch=str(torch.__version__),
                    source_sha256=_source_sha256(),
                    procedure="PUSCH RV0 TB CRC, APP QAM, boxplus-phi BP; 5-point probit boundary fit; disjoint pilot, fit and holdout seeds.")
    data = _load_existing_calibration(output_path) if output_path.exists() else dict(settings=settings, curves=[])
    if not _strict_settings_equal(data["settings"], settings):
        raise ValueError("Existing calibration has different settings")
    done = {(r["re_per_prb"], r["rank"], r["mcs"]) for r in data["curves"]}
    for rank, mcs in EDGE_CASES:
        for re_prb in (144, 156):
            if (re_prb, rank, mcs) in done:
                continue
            row = measure(re_prb, rank, mcs, device, args.blocks)
            if row is not None:
                data["curves"].append(row)
                _write_json_atomic(output_path, data)
                print(re_prb, rank, mcs, row["holdout"], flush=True)


if __name__ == "__main__":
    main()
