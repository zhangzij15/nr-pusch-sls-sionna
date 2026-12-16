"""Measured low-rate NR BG2 code-block error curves versus QPSK data-RE Es/N0."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent / "data" / "low_mcs_awgn.json"
DATA_144 = Path(__file__).resolve().parent / "data" / "low_mcs_awgn_144.json"
BETA = (1.60, 1.61, 1.63)  # Sionna's Table 1 EESM constants (linear units)
LIFTING = tuple(sorted(i * 2**j for i in (2, 3, 5, 7, 9, 11, 13, 15) for j in range(8) if i * 2**j <= 384))


def _require_int(value, message):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(message)
    return int(value)


def _normalize_re_per_prb(re_per_prb):
    if (isinstance(re_per_prb, (bool, np.bool_)) or not isinstance(re_per_prb, (int, np.integer))
            or int(re_per_prb) not in (156, 144)):
        raise ValueError("Low-MCS calibration tables exist only for 156 or 144 data RE/PRB")
    return int(re_per_prb)


def source_files(dmrs_symbols=1):
    """Files that enter the low-MCS simulation resume fingerprint."""
    if (isinstance(dmrs_symbols, (bool, np.bool_)) or not isinstance(dmrs_symbols, (int, np.integer))
            or int(dmrs_symbols) not in (1, 2)):
        raise ValueError("DMRS length must be one or two symbols")
    if int(dmrs_symbols) == 2:
        return Path(__file__).resolve(), DATA, DATA_144
    return Path(__file__).resolve(), DATA


def bg2_lifted_size(cb_bits):
    """Lift CRC-inclusive K' to BG2 K=10 Zc, including filler bits (TS 38.212)."""
    k = _require_int(cb_bits, "Expected a BG2 code block of 1..3840 bits")
    if not 0 < k <= 3840:
        raise ValueError("Expected a BG2 code block of 1..3840 bits")
    kb = 10 if k > 640 else 9 if k > 560 else 8 if k > 192 else 6
    return 10 * next(z for z in LIFTING if kb * z >= k)


def low_mcs_beta(mcs):
    m = _require_int(mcs, "Low-rate calibration covers MCS 0, 1 and 2")
    if m not in (0, 1, 2):
        raise ValueError("Low-rate calibration covers MCS 0, 1 and 2")
    return BETA[m]


def _load_table(path, result):
    data = json.loads(path.read_text(encoding="utf8"))
    for row in data["curves"]:
        if row["mcs"] == 3:  # independent check of the curve-family boundary
            continue
        grid = np.array([p[0] for p in row["observations"]], dtype=float)
        p = np.asarray(row["cbler"], dtype=float)
        if (
            len(p) < 2
            or p.shape != grid.shape
            or not np.isfinite(grid).all()
            or not np.isfinite(p).all()
            or (np.any(np.diff(grid) <= 0) or np.any(np.diff(p) > 0) or p[0] > 1 or p[-1] < 0)
        ):
            raise ValueError("Invalid AWGN calibration points")
        grid.setflags(write=False)
        p.setflags(write=False)
        result[row["mcs"]][row["cb_bits"], row["coded_bits"]] = (grid, p)


@lru_cache(maxsize=4)
def _tables(re_per_prb=156):
    re_per_prb = _normalize_re_per_prb(re_per_prb)
    result = {m: {} for m in range(3)}
    _load_table(DATA, result)
    if re_per_prb == 144:
        _load_table(DATA_144, result)
    return result


def low_mcs_source_sizes(mcs, re_per_prb=156):
    """Measured K' sizes, before insertion of filler bits and including CRC."""
    low_mcs_beta(mcs)
    return tuple(sorted({k for k, e in _tables(_normalize_re_per_prb(re_per_prb))[int(mcs)]}))


@lru_cache(maxsize=16384)
def _low_mcs_source_grant_cached(mcs, cb_bits, coded_bits, re_per_prb):
    candidates = _tables(re_per_prb)[mcs]
    if coded_bits is not None and (cb_bits, coded_bits) in candidates:
        return cb_bits, coded_bits

    def distance(pair):
        k, e = pair
        size_delta = np.log(k / cb_bits)
        rate_delta = 0.0 if coded_bits is None else np.log((e / k) / (coded_bits / cb_bits))
        return size_delta**2 + 4 * rate_delta**2

    return min(candidates, key=distance)


def low_mcs_source_grant(mcs, cb_bits, coded_bits=None, re_per_prb=156):
    """Return measured (K', E); for unmeasured grants match size and effective rate."""
    low_mcs_beta(mcs)
    m = int(mcs)
    re_per_prb = _normalize_re_per_prb(re_per_prb)
    k = _require_int(cb_bits, "Expected K' in 1..3840 and a positive rate-matched E")
    if not 0 < k <= 3840:
        raise ValueError("Expected K' in 1..3840 and a positive rate-matched E")
    e = None
    if coded_bits is not None:
        e = _require_int(coded_bits, "Expected K' in 1..3840 and a positive rate-matched E")
        if e <= 0:
            raise ValueError("Expected K' in 1..3840 and a positive rate-matched E")
    return _low_mcs_source_grant_cached(m, k, e, re_per_prb)


def low_mcs_curve(mcs, cb_bits, coded_bits=None, re_per_prb=156):
    """Return read-only SNR-in-dB and measured isotonic CBLER knots for a code block."""
    re_per_prb = _normalize_re_per_prb(re_per_prb)
    source = low_mcs_source_grant(mcs, cb_bits, coded_bits, re_per_prb=re_per_prb)
    return _tables(re_per_prb)[int(mcs)][source]


def low_mcs_cbler(mcs, cb_bits, snr_db, coded_bits=None, re_per_prb=156):
    """Interpolate CBLER linearly in dB with 1/0 on either side of sampled support."""
    x, p = low_mcs_curve(mcs, cb_bits, coded_bits, re_per_prb=re_per_prb)
    return np.interp(snr_db, x, p, left=1.0, right=0.0)
