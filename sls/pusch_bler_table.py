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


@lru_cache(maxsize=4)
def measured_grant_profiles(re_per_prb=156):
    """Independent AWGN fits for the three calibrated single-code-block grants."""
    if (isinstance(re_per_prb, bool) or not isinstance(re_per_prb, (int, np.integer))
            or int(re_per_prb) not in (156, 144)):
        raise ValueError("Measured exact-grant PUSCH calibration exists only for 156 or 144 data RE/PRB")
    re_per_prb = int(re_per_prb)
    name = "r19_grant_awgn.json" if re_per_prb == 156 else "r19_grant_awgn_144.json"
    data = json.loads((DATA.parent / name).read_text(encoding="utf8"))
    profiles = tuple(data["curves"])
    if sorted(row["mcs"] for row in profiles) != [4, 14, 19]:
        raise ValueError("Incomplete exact-grant PUSCH calibration")
    for row in profiles:
        if (row["coded_bits"] != 13 * re_per_prb * row["qm"] or row["cb_bits"] <= 0 or row["tbs_bits"] <= 0
                or not np.isfinite([row["midpoint_db"], row["logit_slope_per_db"]]).all()
                or row["logit_slope_per_db"] <= 0):
            raise ValueError(f"Invalid exact-grant PUSCH calibration for MCS {row['mcs']}")
    return profiles


def measured_grant_mask(profile, mcs, cb_size, num_cb, tbs, coded_bits, layers=1):
    """Match a measured codeword exactly, using NumPy arrays or on-device tensors."""
    return ((mcs == profile["mcs"]) & (layers == 1) & (num_cb == 1)
            & (cb_size == profile["cb_bits"]) & (tbs == profile["tbs_bits"])
            & (coded_bits == profile["coded_bits"]))


@lru_cache(maxsize=1)
def _anchors():
    from .r19_low_mcs import DATA as qpsk_data
    large = json.loads(DATA.read_text(encoding="utf8"))["curves"]
    seam = [row for row in json.loads(qpsk_data.read_text(encoding="utf8"))["curves"] if row["mcs"] == 3]
    result = {}
    for row in [*large, *seam]:
        result.setdefault(row["mcs"], []).append(row)
    for mcs in range(3, 29):
        sizes = {row["cb_bits"] for row in result.get(mcs, ())}
        expected = {1048, 2536, 3840} if mcs == 3 else ({3840, 4096, 8448} if mcs <= 22 else {3840, 8448})
        if sizes != expected:
            raise ValueError(f"Incomplete measured PUSCH code-block calibration for MCS {mcs}")
    return result


def source_support(mcs, native):
    """Measured sizes and SNRs. Values beyond these intervals are model extrapolations."""
    rows = _anchors()[mcs]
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

    def __init__(self, eesm, device):
        table = files("sionna.sys").joinpath("bler_tables", "PDSCH_table1.json")
        super().__init__(sinr_effective_fun=eesm, load_bler_tables_from=str(table),
                         snr_db_interp_min_max_delta=(-5., 60.01, .1), precision="single", device=device)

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
            for row in _anchors()[mcs]:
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
        for mcs in _anchors():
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
    minimum = torch.where(sinr > 0, sinr, torch.inf).flatten(1).amin(1)
    shift = torch.where(minimum.isfinite(), (minimum - 500.).clamp_min(0.), 0.)
    shape = (-1,) + (1,) * (sinr.ndim - 1)
    return torch.where(sinr > 0, sinr - shift.view(shape), 0.), shift
