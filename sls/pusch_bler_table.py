"""Sionna's Table 1 lookup supplemented with measured, large-block PUSCH AWGN anchors."""
from functools import lru_cache
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sionna.sys import PHYAbstraction


DATA = Path(__file__).parent / "data" / "pusch_cb_awgn.json"
MAX_BG2_CB_BITS = 3840
_MAX_FLOAT32_SINR = 1e30  # +300 dB, safely below float32 max and far above the 60 dB grid top
_EXPECTED_GRANT_MCS = {
    1: frozenset(range(3, 29)),
    2: frozenset((3, 4, 5, 6, 7, 9, 28)),
    3: frozenset((3, 4, 28)),
    4: frozenset((3, 28)),
}


@lru_cache(maxsize=1)
def _edge_grant_curves():
    return tuple(json.loads((DATA.parent / "r19_edge_awgn.json").read_text(encoding="utf8"))["curves"])


@lru_cache(maxsize=8)
def _measured_grant_profiles(re_per_prb, rank):
    profiles = sorted((r for r in _edge_grant_curves() if r["re_per_prb"] == re_per_prb and r["rank"] == rank),
                      key=lambda r: r["mcs"])
    seen = set()
    for row in profiles:
        if (row["mcs"] in seen or row["coded_bits"] != 13 * re_per_prb * rank * row["qm"]
                or row["cb_bits"] <= 0 or row["tbs_bits"] <= 0 or row.get("num_cb", 1) <= 0
                or not np.isfinite([row["midpoint_db"], row["logit_slope_per_db"]]).all()
                or row["logit_slope_per_db"] <= 0):
            raise ValueError(f"Invalid exact-grant PUSCH calibration for rank {rank}, MCS {row['mcs']}")
        seen.add(row["mcs"])
    if seen != _EXPECTED_GRANT_MCS[rank]:
        raise ValueError("Incomplete exact-grant PUSCH calibration")
    return tuple(profiles)


def measured_grant_profiles(re_per_prb=156, rank=1):
    """Exact 13-PRB transport-block BLER fits for the requested data layout and rank."""
    if isinstance(re_per_prb, (bool, np.bool_)) or not isinstance(re_per_prb, (int, np.integer)):
        raise ValueError("Measured exact-grant PUSCH calibration exists only for 156 or 144 data RE/PRB")
    re_val = int(re_per_prb)
    if re_val not in (156, 144):
        raise ValueError("Measured exact-grant PUSCH calibration exists only for 156 or 144 data RE/PRB")
    if isinstance(rank, (bool, np.bool_)) or not isinstance(rank, (int, np.integer)):
        raise ValueError("rank must be an integer in 1..4")
    rank_val = int(rank)
    if rank_val not in _EXPECTED_GRANT_MCS:
        raise ValueError("rank must be an integer in 1..4")
    return _measured_grant_profiles(re_val, rank_val)


def measured_grant_mask(profile, mcs, cb_size, num_cb, tbs, coded_bits, layers=1):
    """Match a measured codeword exactly, using NumPy arrays or on-device tensors."""
    return ((mcs == profile["mcs"]) & (layers == profile.get("rank", 1)) & (num_cb == profile.get("num_cb", 1))
            & (cb_size == profile["cb_bits"]) & (tbs == profile["tbs_bits"])
            & (coded_bits == profile["coded_bits"]))


@lru_cache(maxsize=2)
def _load_anchors(re_per_prb):
    from .r19_low_mcs import DATA as single, DATA_144 as double
    qpsk_data = double if re_per_prb == 144 else single
    large = json.loads(DATA.read_text(encoding="utf8"))["curves"]
    seam = [row for row in json.loads(qpsk_data.read_text(encoding="utf8"))["curves"] if row["mcs"] == 3]
    result = {}
    for row in [*large, *seam]:
        result.setdefault(row["mcs"], []).append(row)
    for mcs in range(3, 29):
        sizes = {row["cb_bits"] for row in result.get(mcs, ())}
        seam_sizes = {944, 2344, 3840} if re_per_prb == 144 else {1048, 2536, 3840}
        expected = seam_sizes if mcs == 3 else ({3840, 4096, 8448} if mcs <= 22 else {3840, 8448})
        if sizes != expected:
            raise ValueError(f"Incomplete measured PUSCH code-block calibration for MCS {mcs}")
    return result


def _anchors(re_per_prb=156):
    if isinstance(re_per_prb, (bool, np.bool_)) or not isinstance(re_per_prb, (int, np.integer)):
        raise ValueError("re_per_prb must be an integer")
    return _load_anchors(144 if int(re_per_prb) == 144 else 156)


def source_support(mcs, native, re_per_prb=156):
    """Measured sizes and SNRs. Values beyond these intervals are model extrapolations."""
    rows = _anchors(re_per_prb)[mcs]
    original = [k for k in native["CBS"] if mcs != 3 or k <= 500]
    return (sorted(set(original) | {row["cb_bits"] for row in rows}),
            sorted(set(native["SNR_db"]) | {p[0] for row in rows for p in row["observations"]}))


def _extend_native_tail(curves, db, knots):
    """Continue a nonzero upper boundary using its last measured CBLER decay in log space."""
    above = db > knots[-1] + 1.e-8
    if not np.any(above):
        return
    end = np.abs(db - knots[-1]).argmin()
    for curve in curves:
        p = curve[end]
        if p == 0 or not np.isfinite(p):
            continue
        for prev_db in reversed(knots[:-1]):
            prev = np.interp(prev_db, db[:end+1], curve[:end+1])
            if prev > p:
                slope = np.log(p / prev) / (knots[-1] - prev_db)
                curve[above] = p * np.exp(slope * (db[above] - knots[-1]))
                break
        else:
            raise ValueError("A positive packed CBLER tail has no measured negative slope")


class PuschTable1(PHYAbstraction):
    """Use one forward grid for selection, decoding, inverse lookup and cached admission."""

    def __init__(self, eesm, device, re_per_prb=156):
        if (isinstance(re_per_prb, (bool, np.bool_)) or not isinstance(re_per_prb, (int, np.integer))
                or int(re_per_prb) <= 0):
            raise ValueError("re_per_prb must be a positive integer")
        self.re_per_prb = int(re_per_prb)
        table = files("sionna.sys").joinpath("bler_tables", "PDSCH_table1.json")
        super().__init__(sinr_effective_fun=eesm, load_bler_tables_from=str(table),
                         snr_db_interp_min_max_delta=(-5., 60.01, .1), precision="single", device=device)

    def get_bler(self, mcs_index, mcs_table_index, mcs_category, cb_size, snr_eff):
        if not isinstance(snr_eff, torch.Tensor):
            snr_eff = torch.as_tensor(snr_eff, dtype=torch.float64, device=self.device)
        if snr_eff.is_floating_point():
            if snr_eff.dtype not in (torch.float32, torch.float64):
                snr_eff = snr_eff.to(torch.float32)
            snr_eff = torch.where(
                torch.isfinite(snr_eff) & (snr_eff > _MAX_FLOAT32_SINR),
                snr_eff.new_full((), _MAX_FLOAT32_SINR),
                snr_eff,
            )
        return super().get_bler(mcs_index, mcs_table_index, mcs_category, cb_size, snr_eff)

    def _interpolate_bler(self):
        super()._interpolate_bler()
        db, sizes = self._snr_dbs_interp, self._cbs_interp
        entries = self.bler_table["category"][1]["index"][1]["MCS"]
        for mcs, entry in entries.items():
            curve = self._bler_table_interp_np[1, 0, mcs]
            _extend_native_tail(curve, db, entry["SNR_db"])
            # For 3 the same QPSK link calibration as MCS 0..2 has measurements
            # at K'=1048 and 2536. Retain the native small-block measurements.
            edge = 500 if mcs == 3 else 2000
            edge_curve = np.array([np.interp(edge, sizes, col) for col in curve.T])
            anchors = {edge: edge_curve}
            for row in _anchors(self.re_per_prb)[mcs]:
                if "cbler" in row:
                    x = [p[0] for p in row["observations"]]
                    anchors[row["cb_bits"]] = np.interp(db, x, row["cbler"], left=1., right=0.)
                else:
                    anchors[row["cb_bits"]] = expit((row["midpoint_db"] - db) * row["logit_slope_per_db"])
            # Interpolate probabilities between neighboring measured block lengths.
            # At the BG2/BG1 transition each graph uses its own measured boundary.
            knots = np.array(sorted(anchors))
            rows = np.stack([anchors[k] for k in knots])
            selected = sizes > edge
            requested = sizes[selected].clip(max=knots[-1])
            if 4096 in anchors and 3840 in anchors:
                requested = np.where((requested > MAX_BG2_CB_BITS) & (requested < 4096), 4096, requested)
            upper = np.searchsorted(knots, requested, side="left").clip(1)
            weight = (requested - knots[upper-1]) / (knots[upper] - knots[upper-1])
            curve[selected] = (1-weight[:, None])*rows[upper-1] + weight[:, None]*rows[upper]
        self._bler_table_interp = torch.as_tensor(self._bler_table_interp_np, dtype=self.dtype, device=self.device)

    def get_idx_from_grid(self, val, which):
        idx = super().get_idx_from_grid(val, which)
        if which == "cbs":
            # A code block above the BG2 maximum uses BG1. Keep CBS
            # quantization on the appropriate side of the calibrated boundary.
            first_bg1 = int(np.searchsorted(self._cbs_interp, MAX_BG2_CB_BITS, side="right"))
            if 0 < first_bg1 < len(self._cbs_interp):
                size = torch.as_tensor(val, dtype=self.dtype, device=self.device)
                idx = torch.where(size > MAX_BG2_CB_BITS, idx.clamp_min(first_bg1), idx.clamp_max(first_bg1 - 1))
        return idx

    def _interpolate_snr(self):
        # Invert the same quantized CBLER grid. Report the first feasible
        # SNR cell even for the few nonmonotone small-CBS Monte Carlo rows.
        database = self._bler_table_interp_np
        inverse = np.full((*database.shape[:-1], len(self._blers_interp)), np.inf)
        for mcs in _anchors(self.re_per_prb):
            for size, row in enumerate(database[1, 0, mcs]):
                first = np.searchsorted(-np.minimum.accumulate(row), -self._blers_interp)
                valid = first < len(row)
                inverse[1, 0, mcs, size, valid] = self._snr_dbs_interp[first[valid]]
        self._snr_table_interp_np = inverse
        self._snr_table_interp = torch.as_tensor(inverse, dtype=self.dtype, device=self.device)


def tbler_from_cbler(cbler, blocks):
    """Combine independent code blocks without cancelling small tail probabilities."""
    p = cbler.double()
    success_log = torch.where(blocks > 0, blocks*torch.log1p(-p), 0.)
    return torch.where((p >= 0) & (p <= 1), -torch.expm1(success_log), torch.inf).to(cbler.dtype)


def center_grant_sinr(sinr):
    """Center very strong grants before EESM exponentiation, once per UE, across all MCS."""
    if sinr.ndim < 2 or sinr.shape[1] == 0 or sinr.flatten(1).shape[1] == 0:
        raise ValueError("center_grant_sinr requires at least one PRB (shape[1] >= 1)")
    minimum = torch.where(sinr > 0, sinr, torch.inf).flatten(1).amin(1)
    shift = torch.where(minimum.isfinite(), (minimum - 500.).clamp_min(0.), 0.)
    shape = (-1,) + (1,) * (sinr.ndim - 1)
    return torch.where(sinr > 0, sinr - shift.view(shape), 0.), shift
