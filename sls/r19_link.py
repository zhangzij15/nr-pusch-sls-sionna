"""One-codeword PUSCH abstraction over frequency, spatial layers and time."""
import numpy as np
import torch
from scipy.special import expit
from sionna.phy.nr.utils import calculate_tb_size, decode_mcs_index
from sionna.sys import EESM
from .link_adapt import encodable_code_rate
from .pusch_bler_table import PuschTable1, measured_grant_mask, measured_grant_profiles, tbler_from_cbler
from .r19_dmrs import slot_data_layout


def _fitted_bler(linear_sinr, midpoint, slope):
    with np.errstate(divide="ignore"):
        return expit((midpoint - 10*np.log10(linear_sinr)) * slope)


def _low_tbler(probabilities, counts, axis):
    """Require all code blocks to pass, retaining small error probabilities."""
    p = np.where(counts > 0, probabilities.clip(0., 1.), 0.)
    with np.errstate(divide="ignore"):
        return -np.expm1((counts * np.log1p(-p)).sum(axis=axis))


def _fitted_threshold(midpoint, slope, target):
    # Search the ordered bit patterns of positive float64 values. Algebraic
    # inversion alone can put the boundary one or more ulps on the wrong side.
    lo = 0
    hi = int(np.float64(np.finfo(float).max).view(np.int64))
    while lo < hi:
        mid = (lo+hi)//2
        gamma = np.int64(mid).view(np.float64)
        if _fitted_bler(gamma, midpoint, slope) <= target:
            hi = mid
        else:
            lo = mid+1
    return np.int64(lo).view(np.float64)


class BandLink:
    """EESM per candidate MCS for Table 1 CP-OFDM PUSCH on CPU.

    Each frequency sample represents the lower or upper half of one grant.
    An odd final PRB belongs to the upper half. All data symbols and all
    layers of the granted PRBs carry a single TB, with equal weight per RE.
    MCS 0..2 use measured BG2 QPSK link curves. MCS 3..28 use the
    Sionna category-1 curves supplemented by measured large NR code blocks
    and exact 13-PRB single-layer curves for MCS 4, 14 and 19.
    """

    def __init__(self, band_prbs=(65, 65, 65, 65, 13), target=.1, *, min_mcs=0, dmrs_symbols=1):
        widths = np.asarray(band_prbs)
        if widths.ndim != 1 or not widths.size or widths.dtype.kind not in "iu" or (widths < 1).any():
            raise ValueError("band_prbs must give the positive integer width of every band")
        if not 0 < target < 1:
            raise ValueError("target must be in (0,1)")
        if (isinstance(min_mcs, bool) or not isinstance(min_mcs, (int, np.integer))
                or min_mcs not in (0, 3)):
            raise ValueError("min_mcs must be 0 (full Table 1) or 3 (legacy)")
        self.target = target
        self.min_mcs = int(min_mcs)
        _, self.data_weights = slot_data_layout(dmrs_symbols)
        self.dmrs_symbols = int(dmrs_symbols)
        self.re_per_prb = 12 * (14 - self.dmrs_symbols)
        self.widths = widths.copy()
        self.weights = np.column_stack((widths // 2, widths - widths // 2)) / widths[:, None]
        self.mcs = np.arange(self.min_mcs, 29)
        self.columns = np.arange(len(self.mcs))
        candidate = torch.tensor(self.mcs, dtype=torch.int32, device="cpu")
        eesm = EESM(sinr_eff_max_db=60., precision="double", device="cpu")
        self.beta = np.asarray(eesm.beta_table["index"][1], dtype=float)[self.mcs]
        phy = PuschTable1(eesm, "cpu")
        order, rate = decode_mcs_index(candidate, table_index=1, is_pusch=True, transform_precoding=False,
                                       device="cpu")
        self.modulation_order = np.zeros(29, dtype=int)
        self.modulation_order[self.mcs] = order.numpy()
        ranks = torch.arange(1, 5, device="cpu")[None, :, None]
        g = self.re_per_prb * torch.tensor(widths, device="cpu")[:, None, None] * ranks * order
        tbs, cb, ncb, _, _, cw_lengths = calculate_tb_size(
            order.expand_as(g), rate.expand_as(g), num_coded_bits=g.int(),
            num_layers=ranks.expand_as(g), device="cpu")
        self.tbs = tbs.long().numpy()
        self.cb_size = cb.long().numpy()
        self.num_cb = ncb.long().numpy()
        native = candidate >= 3
        cbs_index = phy.get_idx_from_grid(cb[..., native], "cbs").long()
        curves = phy.bler_table_interp[1, 0, candidate[native].long(), cbs_index, :]
        encodable = encodable_code_rate(cb, cw_lengths)[..., native, None]
        tblers = tbler_from_cbler(curves, ncb[..., native, None])
        self.tbler = torch.where(encodable, tblers, torch.inf).numpy()
        self.snr_min, _, self.snr_step = phy.snr_db_interp_min_max_delta
        self._add_measured_grants()
        # Evaluate all quantization boundaries once with Sionna float32 dB
        # conversion. searchsorted below reproduces torch.round ties.
        from sionna.phy.utils import lin_to_db
        n = self.tbler.shape[-1] - 1
        boundary_db = self.snr_min + (torch.arange(n, dtype=torch.float64) + .5) * self.snr_step
        center = torch.pow(10., boundary_db / 10).float().contiguous().view(torch.int32)
        lo, hi = center - 128, center + 128
        for _ in range(9):
            mid = (lo + hi) // 2
            db = lin_to_db(mid.contiguous().view(torch.float32), precision="single")
            go_down = phy.get_idx_from_grid(db, "snr") > torch.arange(n)
            hi, lo = torch.where(go_down, mid, hi), torch.where(go_down, lo, mid + 1)
        self.snr_boundaries = hi.contiguous().view(torch.float32).numpy()
        if self.min_mcs == 0:
            self._add_low_mcs(cw_lengths.numpy())

    def _add_measured_grants(self):
        # Scope the override to the same resource allocation as the measured
        # codeword: CBS alone does not determine its rate-matching length.
        self.measured_thresholds = {}
        self.measured_band = (self.widths == 13) & (self.re_per_prb in (156, 144))
        bands = np.flatnonzero(self.measured_band)
        self._grant_midpoint = np.zeros(29)
        self._grant_slope = np.zeros(29)
        if not bands.size:
            return
        db = self.snr_min + np.arange(self.tbler.shape[-1]) * self.snr_step
        for row in measured_grant_profiles(self.re_per_prb):
            mcs = row["mcs"]
            col = mcs-self.min_mcs
            matched = measured_grant_mask(row, mcs, self.cb_size[bands, 0, col], self.num_cb[bands, 0, col],
                                          self.tbs[bands, 0, col],
                                          self.widths[bands]*self.re_per_prb*self.modulation_order[mcs])
            if not np.all(matched):
                raise ValueError(f"Measured AWGN grant does not match 13 PRB/rank 1/MCS {mcs}")
            # A single code block carries the entire TB. Both min_mcs modes
            # share this native-grid array, starting at absolute MCS 3.
            midpoint, slope = row["midpoint_db"], row["logit_slope_per_db"]
            self.tbler[bands, 0, mcs-3] = expit((midpoint-db)*slope)
            self._grant_midpoint[mcs], self._grant_slope[mcs] = midpoint, slope
            self.measured_thresholds[mcs] = _fitted_threshold(midpoint, slope, self.target)

    def _add_low_mcs(self, cw_lengths):
        from .r19_low_mcs import low_mcs_beta, low_mcs_curve

        # TS 38.212 section 5.4.2.1 distributes the rate-matched bits in
        # multiples of rank*Qm across CBs. There are at most two distinct E.
        shape = (*self.tbs.shape[:2], 3, 2)
        self.low_counts = np.zeros(shape, dtype=np.int64)
        profiles = {}
        groups = {}
        for band in range(len(self.widths)):
            for index in range(self.tbs.shape[1]):
                for mcs in range(3):
                    c = self.num_cb[band, index, mcs]
                    k = self.cb_size[band, index, mcs]  # CRC included, before filler
                    lengths, counts = np.unique(cw_lengths[band, index, mcs, :c], return_counts=True)
                    for kind, (e, count) in enumerate(zip(lengths, counts)):
                        key = int(mcs), int(k), int(e)
                        if key not in profiles:
                            x, y = low_mcs_curve(*key, re_per_prb=self.re_per_prb)
                            x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
                            if (x.ndim != 1 or len(x) < 2 or y.shape != x.shape
                                    or not np.isfinite(x).all() or not np.isfinite(y).all()
                                    or not (np.diff(x) > 0.).all() or ((y < 0.) | (y > 1.)).any()):
                                raise ValueError(f"Invalid low-MCS code-block calibration for {key}")
                            profiles[key] = x, y
                        where = band, index, mcs, kind
                        self.low_counts[where] = count
                        groups[where] = key

        self.beta[:3] = [low_mcs_beta(m) for m in range(3)]
        # The union preserves every measured knot. Adjacent floating-point
        # knots retain the below-/above-support convention even if the actual
        # first/last measured probability differs from 1/0.
        knots = []
        for x, _ in profiles.values():
            knots.extend((np.nextafter(x[:1], -np.inf), x, np.nextafter(x[-1:], np.inf)))
        self.low_db = np.unique(np.concatenate(knots))
        self.low_cbler = np.zeros((*shape, len(self.low_db)))
        for where, key in groups.items():
            x, y = profiles[key]
            self.low_cbler[where] = np.interp(self.low_db, x, y, left=1., right=0.)

        # A first-feasible double-precision linear level per profile lets
        # PF perform exactly the same admission test as the interpolator.
        p = _low_tbler(self.low_cbler, self.low_counts[..., None], axis=-2)
        feasible = p <= self.target
        self.low_has_cell = feasible.any(axis=-1)
        self.low_upper_intervals = not (self.low_cbler[..., 1:] > self.low_cbler[..., :-1]).any()
        self.low_threshold = np.full(self.low_has_cell.shape, np.inf)
        if self.low_upper_intervals:
            b, r, m = np.nonzero(self.low_has_cell)
            lo = np.zeros(len(b), dtype=np.int64)
            hi = np.full(len(b), np.array(np.finfo(float).max).view(np.int64), dtype=np.int64)
            while (lo < hi).any():
                mid = lo + (hi - lo) // 2
                ok = self._low_probability(mid.view(float), b, r, m) <= self.target
                hi = np.where(ok, mid, hi)
                lo = np.where(ok, lo, mid + 1)
            self.low_threshold[b, r, m] = hi.view(float)

    def _low_probability(self, levels, bands, rank_indices, mcs):
        """Interpolate each CB's error rate in dB; then require every CB to pass."""
        with np.errstate(divide="ignore"):
            db = (10. * np.log10(levels)).clip(self.low_db[0], self.low_db[-1])
        hi = np.searchsorted(self.low_db, db, side="right").clip(1, len(self.low_db) - 1)
        lo = hi - 1
        x0, x1 = self.low_db[lo], self.low_db[hi]
        left = self.low_cbler[bands, rank_indices, mcs, :, lo]
        right = self.low_cbler[bands, rank_indices, mcs, :, hi]
        p = ((x1 - db)[..., None]*left + (db - x0)[..., None]*right) / (x1 - x0)[..., None]
        return _low_tbler(p, self.low_counts[bands, rank_indices, mcs], axis=-1)

    def _inputs(self, x, bands, ranks):
        x = np.asarray(x, dtype=np.float64)
        bands, ranks = np.asarray(bands), np.asarray(ranks)
        shape = (bands.size, 2, 4)
        if (bands.ndim != 1 or ranks.shape != bands.shape or x.shape not in (shape, (*shape, len(self.data_weights)))
                or bands.dtype.kind not in "iu" or ranks.dtype.kind not in "iu"
                or (bands < -1).any() or (bands >= len(self.widths)).any()):
            raise ValueError("expected SINR [UE,2,4] or [UE,2,4,3], one integer band and rank per UE")
        active = bands >= 0
        if ((ranks[active] < 1) | (ranks[active] > 4)).any():
            raise ValueError("a granted UE must have one to four layers")
        mask = np.arange(4)[None, :] < ranks[:, None]
        used = active[:, None, None] & mask[:, None, :]
        if x.ndim == 4:
            used = used[..., None]
        if np.any(used & (~np.isfinite(x) | (x < 0))):
            raise ValueError("allocated SINR must be finite and nonnegative")
        return np.where(used, x, 0.), bands, ranks, active

    def _effective(self, x, bands, ranks, beta):
        # Work in float64, including a zero-SINR stream in the EESM mean.
        # beta is [UE, candidates] or [1,candidates] for batch broadcasting.
        used_layer = (np.arange(4) < ranks[:, None])[:, None, :, None]
        present = used_layer & (self.weights[bands, :, None, None] > 0.)
        whole_slot = x.ndim == 4
        if not whole_slot:
            x = x[..., None]
        minimum = np.where(present, x, np.inf).min(axis=(1, 2, 3))
        shift = np.maximum(minimum - 500., 0.)
        centered = np.maximum(x - shift[:, None, None, None], 0.)
        terms = np.exp(-centered[..., None] / beta[:, None, None, None, :])
        per_frequency = (terms * used_layer[..., None]).sum(axis=2)
        if whole_slot:
            per_frequency = (per_frequency * self.data_weights[None, None, :, None]).sum(axis=2)
        else:
            per_frequency = per_frequency[:, :, 0]
        weighted = per_frequency * self.weights[bands, :, None]
        mean = weighted.sum(axis=1) / ranks[:, None]
        with np.errstate(divide="ignore"):
            return np.clip(shift[:, None] - beta * np.log(mean), .001, 1.e6)

    def _prob(self, effective, bands, ranks, col):
        # The native Sionna grid has columns 3..28 and float32 input rounding.
        cells = np.searchsorted(self.snr_boundaries, effective.astype(np.float32), side="right")
        if self.min_mcs == 3:
            probability = self.tbler[bands[:, None], ranks[:, None] - 1, col, cells]
        else:
            mcs = np.broadcast_to(col, effective.shape)
            probability = np.empty(effective.shape, dtype=float)
            low = mcs < 3
            ue, j = np.nonzero(~low)
            probability[ue, j] = self.tbler[bands[ue], ranks[ue] - 1, mcs[ue, j] - 3, cells[ue, j]]
            ue, j = np.nonzero(low)
            probability[ue, j] = self._low_probability(effective[ue, j], bands[ue], ranks[ue] - 1, mcs[ue, j])
        if self.measured_thresholds:
            # Only three grant profiles have continuous fits. Avoid evaluating
            # logarithms for any other scheduler candidate or HARQ process.
            rows = np.flatnonzero(self.measured_band[bands] & (ranks == 1))
            if rows.size:
                candidates = np.broadcast_to(col, effective.shape)[rows] + self.min_mcs
                i, j = np.nonzero(self._grant_slope[candidates])
                if i.size:
                    mcs = candidates[i, j]
                    ue = rows[i]
                    probability = probability.astype(float, copy=False)
                    probability[ue, j] = _fitted_bler(effective[ue, j], self._grant_midpoint[mcs],
                                                       self._grant_slope[mcs])
        return probability

    def select(self, pred, bands, ranks, offset_db=None, *, floor_probe=None, return_floor=False):
        """Choose the highest MCS meeting the OLLA-adjusted predicted BLER.

        A floor probe permits the lowest MCS when only the unadjusted prediction meets
        the target. Pass a boolean mask per UE to limit those probes to their
        scheduled opportunities. The default permits the original fallback
        on every opportunity. The mask has no effect on a feasible MCS.
        With return_floor=True, also return which UEs used this fallback.
        """
        x, bands, ranks, active = self._inputs(pred, bands, ranks)
        selected = np.full(bands.size, -1, dtype=np.int32)
        if return_floor:
            used_floor = np.zeros(bands.size, dtype=bool)
        if offset_db is not None:
            offset = np.asarray(offset_db, dtype=float)
            if offset.shape != bands.shape or not np.isfinite(offset).all():
                raise ValueError("pass one finite OLLA offset in dB per UE")
        if floor_probe is not None:
            floor_probe = np.asarray(floor_probe)
            if floor_probe.shape != bands.shape or floor_probe.dtype.kind != "b":
                raise ValueError("pass one boolean floor_probe flag per UE")
        if active.any():
            b, r = bands[active], ranks[active]
            eff = self._effective(x[active], b, r, self.beta[None])
            col = self.columns[None]
            original = self._prob(eff, b, r, col)
            adjusted = original if offset_db is None else self._prob(eff * 10**(offset[active, None]/10), b, r, col)
            best = np.where((adjusted <= self.target) & np.isfinite(original), self.mcs, -1).max(axis=1)
            if offset_db is not None:
                recover = (best < 0) & (original[:, 0] <= self.target)
                if floor_probe is not None:
                    recover &= floor_probe[active]
                best = np.where(recover, self.mcs[0], best)
                if return_floor:
                    used_floor[active] = recover
            selected[active] = best
        return (selected, used_floor) if return_floor else selected

    def probability(self, sinr, bands, ranks, mcs):
        x, bands, ranks, active = self._inputs(sinr, bands, ranks)
        mcs = np.asarray(mcs)
        if (mcs.shape != bands.shape or mcs.dtype.kind not in "iu"
                or ((mcs != -1) & (~active | (mcs < self.min_mcs) | (mcs > 28))).any()):
            raise ValueError(f"expected MCS {self.min_mcs}..28 on an admitted grant or -1")
        probability, bits = np.full(bands.size, -1.), np.zeros(bands.size, dtype=np.int64)
        tx = mcs >= self.min_mcs
        if tx.any():
            b, r, col = bands[tx], ranks[tx], mcs[tx] - self.min_mcs
            eff = self._effective(x[tx], b, r, self.beta[col, None])
            probability[tx] = self._prob(eff, b, r, col[:, None])[:, 0]
            if not np.isfinite(probability[tx]).all():
                raise ValueError("selected MCS has no physical BLER curve for this grant")
            bits[tx] = self.tbs[b, r - 1, col]
        return probability, bits
