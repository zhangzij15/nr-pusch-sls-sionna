"""Measured low-rate NR BG2 code-block error curves versus QPSK data-RE Es/N0."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent / "data" / "low_mcs_awgn.json"
BETA = (1.60, 1.61, 1.63)  # Sionna's Table 1 EESM constants (linear units)
LIFTING = tuple(sorted(i * 2**j for i in (2, 3, 5, 7, 9, 11, 13, 15) for j in range(8) if i * 2**j <= 384))


def source_files():
    """Files that enter the low-MCS simulation resume fingerprint."""
    return Path(__file__).resolve(), DATA


def bg2_lifted_size(cb_bits):
    """Lift CRC-inclusive K' to BG2 K=10 Zc, including filler bits (TS 38.212)."""
    k = int(cb_bits)
    if not 0 < k <= 3840 or k != cb_bits:
        raise ValueError("Expected a BG2 code block of 1..3840 bits")
    kb = 10 if k > 640 else 9 if k > 560 else 8 if k > 192 else 6
    return 10 * next(z for z in LIFTING if kb * z >= k)


def low_mcs_beta(mcs):
    if mcs not in (0, 1, 2):
        raise ValueError("Low-rate calibration covers MCS 0, 1 and 2")
    return BETA[int(mcs)]


@lru_cache(maxsize=1)
def _tables():
    data = json.loads(DATA.read_text(encoding="utf8"))
    result = {m: {} for m in range(3)}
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
    return result


def low_mcs_source_sizes(mcs):
    """Measured K' sizes, before insertion of filler bits and including CRC."""
    low_mcs_beta(mcs)
    return tuple(sorted({k for k, e in _tables()[mcs]}))


@lru_cache(maxsize=16384)
def low_mcs_source_grant(mcs, cb_bits, coded_bits=None):
    """Return measured (K', E); for unmeasured grants match size and effective rate."""
    low_mcs_beta(mcs)
    if (
        not 0 < cb_bits <= 3840
        or cb_bits != int(cb_bits)
        or coded_bits is not None
        and (not np.isfinite(coded_bits) or coded_bits <= 0)
    ):
        raise ValueError("Expected K' in 1..3840 and a positive rate-matched E")
    candidates = _tables()[mcs]
    if coded_bits is not None and (cb_bits, coded_bits) in candidates:
        return int(cb_bits), int(coded_bits)

    def distance(pair):
        k, e = pair
        size_delta = np.log(k / cb_bits)
        rate_delta = 0.0 if coded_bits is None else np.log((e / k) / (coded_bits / cb_bits))
        return size_delta**2 + 4 * rate_delta**2

    return min(candidates, key=distance)


def low_mcs_curve(mcs, cb_bits, coded_bits=None):
    """Return read-only SNR-in-dB and measured isotonic CBLER knots for a code block."""
    source = low_mcs_source_grant(mcs, cb_bits, coded_bits)
    return _tables()[mcs][source]


def low_mcs_cbler(mcs, cb_bits, snr_db, coded_bits=None):
    """Interpolate CBLER linearly in dB with 1/0 on either side of sampled support."""
    x, p = low_mcs_curve(mcs, cb_bits, coded_bits)
    return np.interp(snr_db, x, p, left=1.0, right=0.0)
