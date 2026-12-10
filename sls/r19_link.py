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
        self._all_pos_weights = bool((self.weights > 0.).all())
        self._all_cols = self.columns[None]
        self._native_cols = np.arange(self.tbler.shape[2], dtype=int)[None, :]
        self._low_cols = np.arange(3, dtype=int)[None, :]
        self._grant_cols = np.flatnonzero(self._grant_slope[self.mcs])
        self._build_selection_tables()

    def _build_selection_tables(self):
        acceptable = self.tbler <= self.target
        finite_tbler = np.isfinite(self.tbler)
        encodable_native = finite_tbler.all(axis=-1)
        uniform_finite = np.array_equal(encodable_native, finite_tbler.any(axis=-1))
        upper_intervals = bool(uniform_finite and not (acceptable[..., :-1] & ~acceptable[..., 1:]).any())
        has_admissible = acceptable.any(axis=-1)
        boundaries = np.r_[np.float32(0.0), self.snr_boundaries]
        native = boundaries[acceptable.argmax(axis=-1)]
        midpoint = (np.nextafter(native, np.float32(0.)).astype(float) + native) * .5
        thresholds = np.where(midpoint.astype(np.float32) < native,
                              np.nextafter(midpoint, np.inf), midpoint)
        if self.min_mcs == 0:
            thresholds = np.concatenate((self.low_threshold, thresholds), axis=-1)
            has_admissible = np.concatenate((self.low_has_cell, has_admissible), axis=-1)
            encodable = np.concatenate((np.ones((len(self.widths), 4, 3), dtype=bool), encodable_native), axis=-1)
            upper_intervals = bool(upper_intervals and self.low_upper_intervals)
        else:
            encodable = encodable_native
        for mcs, edge in self.measured_thresholds.items():
            col = mcs - self.min_mcs
            thresholds[self.measured_band, 0, col] = edge
            has_admissible[self.measured_band, 0, col] = True
            encodable[self.measured_band, 0, col] = True
            if self._grant_slope[mcs] <= 0.:
                upper_intervals = False
        self._encodable = encodable
        self._valid_col = encodable & has_admissible
        self._thresholds = np.where(self._valid_col, thresholds, np.inf)
        self._upper_intervals = upper_intervals
        self._tbler_ref = self.tbler
        self._low_cbler_ref = getattr(self, "low_cbler", None)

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
        lo_lin = 10. ** (self.low_db[0] / 10.)
        while lo_lin > 0. and 10. * np.log10(lo_lin) > self.low_db[0]:
            lo_lin = float(np.nextafter(lo_lin, 0.))
        hi_lin = 10. ** (self.low_db[-1] / 10.)
        while np.isfinite(hi_lin) and 10. * np.log10(hi_lin) < self.low_db[-1]:
            hi_lin = float(np.nextafter(hi_lin, np.inf))
        self._low_lin_min = lo_lin
        self._low_lin_max = hi_lin
        low_left = _low_tbler(self.low_cbler[..., 0], self.low_counts, axis=-1)
        low_right = _low_tbler(self.low_cbler[..., -1], self.low_counts, axis=-1)
        self._low_unit_endpoints = bool(np.all(low_left == 1.) and np.all(low_right == 0.))

    def _low_probability_interior(self, levels, bands, rank_indices, mcs):
        with np.errstate(divide="ignore"):
            db = (10. * np.log10(levels)).clip(self.low_db[0], self.low_db[-1])
        hi = np.searchsorted(self.low_db, db, side="right").clip(1, len(self.low_db) - 1)
        lo = hi - 1
        x0, x1 = self.low_db[lo], self.low_db[hi]
        left = self.low_cbler[bands, rank_indices, mcs, :, lo]
        right = self.low_cbler[bands, rank_indices, mcs, :, hi]
        p = ((x1 - db)[..., None]*left + (db - x0)[..., None]*right) / (x1 - x0)[..., None]
        return _low_tbler(p, self.low_counts[bands, rank_indices, mcs], axis=-1)

    def _low_probability(self, levels, bands, rank_indices, mcs):
        """Interpolate each CB's error rate in dB; then require every CB to pass."""
        if (getattr(self, "_low_unit_endpoints", False)
                and self.low_cbler is getattr(self, "_low_cbler_ref", self.low_cbler)):
            below = levels <= self._low_lin_min
            above = levels >= self._low_lin_max
            interior = ~(below | above)
            if not interior.any():
                return np.where(below, 1., 0.)
            if not interior.all():
                out = np.where(below, 1., 0.)
                b_arr, r_arr, m_arr = np.broadcast_arrays(bands, rank_indices, mcs)
                out[interior] = self._low_probability_interior(
                    levels[interior], b_arr[interior], r_arr[interior], m_arr[interior])
                return out
        return self._low_probability_interior(levels, bands, rank_indices, mcs)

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

    def _effective_rank(self, xr, bands, rank, beta, whole_slot):
        w = self.weights[bands]
        if whole_slot:
            if self._all_pos_weights:
                minimum = xr.min(axis=(1, 2, 3))
            else:
                minimum = np.where((w > 0.)[:, :, None, None], xr, np.inf).min(axis=(1, 2, 3))
            shift = np.maximum(minimum - 500., 0.)
            centered = np.maximum(xr - shift[:, None, None, None], 0.)
            terms = np.exp(-centered[..., None] / beta[:, None, None, None, :])
            per_frequency = terms[:, :, 0] if rank == 1 else terms.sum(axis=2)
            per_frequency = (per_frequency * self.data_weights[None, None, :, None]).sum(axis=2)
        else:
            if self._all_pos_weights:
                minimum = xr.min(axis=(1, 2))
            else:
                minimum = np.where((w > 0.)[:, :, None], xr, np.inf).min(axis=(1, 2))
            shift = np.maximum(minimum - 500., 0.)
            centered = np.maximum(xr - shift[:, None, None], 0.)
            terms = np.exp(-centered[..., None] / beta[:, None, None, :])
            per_frequency = terms[:, :, 0] if rank == 1 else terms.sum(axis=2)
        weighted = per_frequency * w[:, :, None]
        mean = weighted.sum(axis=1) / rank
        with np.errstate(divide="ignore"):
            return np.clip(shift[:, None] - beta * np.log(mean), .001, 1.e6)

    def _effective(self, x, bands, ranks, beta):
        # Work in float64, including a zero-SINR stream in the EESM mean.
        # beta is [UE, candidates] or [1,candidates] for batch broadcasting.
        n = len(bands)
        if n == 0:
            return np.empty((0, beta.shape[1]), dtype=np.float64)
        whole_slot = x.ndim == 4
        r0 = int(ranks[0])
        if (ranks == r0).all():
            return self._effective_rank(x[:, :, :r0], bands, r0, beta, whole_slot)
        out = np.empty((n, beta.shape[1]), dtype=np.float64)
        single_beta = beta.shape[0] == 1
        for r in (1, 2, 3, 4):
            idx = np.flatnonzero(ranks == r)
            if idx.size:
                br = beta if single_beta else beta[idx]
                out[idx] = self._effective_rank(x[idx, :, :r], bands[idx], r, br, whole_slot)
        return out

    def _prob(self, effective, bands, ranks, col):
        # The native Sionna grid has columns 3..28 and float32 input rounding.
        n_rows, n_cols = effective.shape
        if n_rows == 0 or n_cols == 0:
            return np.empty(effective.shape, dtype=float)
        r_idx = ranks - 1
        full_table = (col is self._all_cols
                      or (col.shape == (1, len(self.columns)) and np.array_equal(col[0], self.columns)))
        if self.min_mcs == 3:
            cells = np.searchsorted(self.snr_boundaries, effective.astype(np.float32), side="right")
            probability = self.tbler[bands[:, None], r_idx[:, None], col, cells]
        elif full_table:
            probability = np.empty(effective.shape, dtype=float)
            cells_hi = np.searchsorted(self.snr_boundaries, effective[:, 3:].astype(np.float32), side="right")
            probability[:, 3:] = self.tbler[bands[:, None], r_idx[:, None], self._native_cols, cells_hi]
            probability[:, :3] = self._low_probability(
                effective[:, :3], bands[:, None], r_idx[:, None], self._low_cols)
        elif n_cols == 1:
            c = col[:, 0] if col.shape[0] == n_rows else np.broadcast_to(col[0, 0], (n_rows,))
            low = c < 3
            if not low.any():
                cells = np.searchsorted(self.snr_boundaries, effective[:, 0].astype(np.float32), side="right")
                probability = self.tbler[bands, r_idx, c - 3, cells][:, None]
            elif low.all():
                probability = self._low_probability(effective[:, 0], bands, r_idx, c)[:, None]
            else:
                probability = np.empty(effective.shape, dtype=float)
                hi_i = np.flatnonzero(~low)
                cells_hi = np.searchsorted(self.snr_boundaries, effective[hi_i, 0].astype(np.float32), side="right")
                probability[hi_i, 0] = self.tbler[bands[hi_i], r_idx[hi_i], c[hi_i] - 3, cells_hi]
                lo_i = np.flatnonzero(low)
                probability[lo_i, 0] = self._low_probability(effective[lo_i, 0], bands[lo_i], r_idx[lo_i], c[lo_i])
        else:
            mcs = np.broadcast_to(col, effective.shape)
            probability = np.empty(effective.shape, dtype=float)
            low = mcs < 3
            if not low.any():
                cells = np.searchsorted(self.snr_boundaries, effective.astype(np.float32), side="right")
                probability = self.tbler[bands[:, None], r_idx[:, None], mcs - 3, cells]
            elif low.all():
                probability = self._low_probability(effective, bands[:, None], r_idx[:, None], mcs)
            else:
                ue, j = np.nonzero(~low)
                cells_hi = np.searchsorted(self.snr_boundaries, effective[ue, j].astype(np.float32), side="right")
                probability[ue, j] = self.tbler[bands[ue], r_idx[ue], mcs[ue, j] - 3, cells_hi]
                ue, j = np.nonzero(low)
                probability[ue, j] = self._low_probability(effective[ue, j], bands[ue], r_idx[ue], mcs[ue, j])
        if self.measured_thresholds:
            # Only three grant profiles have continuous fits. Avoid evaluating
            # logarithms for any other scheduler candidate or HARQ process.
            rows = np.flatnonzero(self.measured_band[bands] & (ranks == 1))
            if rows.size:
                if full_table:
                    gc = self._grant_cols
                    mcs_g = self.mcs[gc]
                    probability = probability.astype(float, copy=False)
                    probability[rows[:, None], gc[None, :]] = _fitted_bler(
                        effective[rows[:, None], gc[None, :]],
                        self._grant_midpoint[mcs_g], self._grant_slope[mcs_g])
                elif n_cols == 1:
                    c_r = (col[rows, 0] if col.shape[0] == n_rows else np.broadcast_to(col[0, 0], (len(rows),)))
                    cand = c_r + self.min_mcs
                    hit = np.flatnonzero(self._grant_slope[cand])
                    if hit.size:
                        mcs_h = cand[hit]
                        ue = rows[hit]
                        probability = probability.astype(float, copy=False)
                        probability[ue, 0] = _fitted_bler(
                            effective[ue, 0], self._grant_midpoint[mcs_h], self._grant_slope[mcs_h])
                else:
                    candidates = np.broadcast_to(col, effective.shape)[rows] + self.min_mcs
                    i, j = np.nonzero(self._grant_slope[candidates])
                    if i.size:
                        mcs_h = candidates[i, j]
                        ue = rows[i]
                        probability = probability.astype(float, copy=False)
                        probability[ue, j] = _fitted_bler(
                            effective[ue, j], self._grant_midpoint[mcs_h], self._grant_slope[mcs_h])
        return probability

    def _min_max_sinr(self, x, bands, ranks):
        n = len(bands)
        whole_slot = x.ndim == 4
        axes = (1, 2, 3) if whole_slot else (1, 2)
        r0 = int(ranks[0])
        if (ranks == r0).all():
            xr = x[:, :, :r0]
            if self._all_pos_weights:
                return xr.min(axis=axes), xr.max(axis=axes)
            w_pos = self.weights[bands] > 0.
            w_mask = w_pos[:, :, None, None] if whole_slot else w_pos[:, :, None]
            return np.where(w_mask, xr, np.inf).min(axis=axes), np.where(w_mask, xr, -np.inf).max(axis=axes)
        min_x = np.empty(n, dtype=np.float64)
        max_x = np.empty(n, dtype=np.float64)
        for r in (1, 2, 3, 4):
            idx = np.flatnonzero(ranks == r)
            if not idx.size:
                continue
            xr = x[idx, :, :r]
            if self._all_pos_weights:
                min_x[idx] = xr.min(axis=axes)
                max_x[idx] = xr.max(axis=axes)
            else:
                w_pos = self.weights[bands[idx]] > 0.
                w_mask = w_pos[:, :, None, None] if whole_slot else w_pos[:, :, None]
                min_x[idx] = np.where(w_mask, xr, np.inf).min(axis=axes)
                max_x[idx] = np.where(w_mask, xr, -np.inf).max(axis=axes)
        return min_x, max_x

    def _select_core(self, pred, bands, ranks, offset_db=None, *, floor_probe=None, need_floor=False, need_prob=False):
        x, bands, ranks, active = self._inputs(pred, bands, ranks)
        selected = np.full(bands.size, -1, dtype=np.int32)
        used_floor = np.zeros(bands.size, dtype=bool) if (need_floor or need_prob) else None
        prob = np.full(bands.size, -1., dtype=np.float64) if need_prob else None
        if offset_db is not None:
            offset = np.asarray(offset_db, dtype=float)
            if offset.shape != bands.shape or not np.isfinite(offset).all():
                raise ValueError("pass one finite OLLA offset in dB per UE")
        if floor_probe is not None:
            floor_probe = np.asarray(floor_probe)
            if floor_probe.shape != bands.shape or floor_probe.dtype.kind != "b":
                raise ValueError("pass one boolean floor_probe flag per UE")
        if not active.any():
            return selected, used_floor, prob

        xa = x[active]
        b, r = bands[active], ranks[active]
        m = len(b)
        use_fast = (self._upper_intervals and self.tbler is self._tbler_ref
                    and (self.min_mcs != 0 or self.low_cbler is self._low_cbler_ref))
        if not use_fast:
            eff = self._effective(xa, b, r, self.beta[None])
            col = self._all_cols
            original = self._prob(eff, b, r, col)
            adjusted = original if offset_db is None else self._prob(eff * 10**(offset[active, None]/10), b, r, col)
            best_col = np.where((adjusted <= self.target) & np.isfinite(original), self.columns, -1).max(axis=1)
            recover = np.zeros(m, dtype=bool)
            if offset_db is not None:
                recover = (best_col < 0) & (original[:, 0] <= self.target)
                if floor_probe is not None:
                    recover &= floor_probe[active]
                best_col = np.where(recover, 0, best_col)
            selected[active] = np.where(best_col >= 0, best_col + self.min_mcs, -1)
            if need_floor or need_prob:
                used_floor[active] = recover
            if need_prob:
                sent = best_col >= 0
                if sent.any():
                    s_rows = np.flatnonzero(sent)
                    act_idx = np.flatnonzero(active)
                    prob[act_idx[s_rows]] = np.where(
                        recover[s_rows], original[s_rows, 0], adjusted[s_rows, best_col[s_rows]])
            return selected, used_floor, prob

        min_x, max_x = self._min_max_sinr(xa, b, r)
        lo_eff = np.clip(min_x, .001, 1.e6)
        hi_eff = np.clip(max_x, .001, 1.e6)
        if offset_db is None:
            lo_adj = lo_eff * (1. - 1.e-12)
            hi_adj = hi_eff * (1. + 1.e-12)
            scale = None
        else:
            scale = 10. ** (offset[active] / 10.)
            lo_adj = (lo_eff * (1. - 1.e-12)) * scale
            hi_adj = (hi_eff * (1. + 1.e-12)) * scale
        thr = self._thresholds[b, r - 1]
        vcol = self._valid_col[b, r - 1]
        definitely_ok = vcol & (lo_adj[:, None] >= thr)
        best_col = np.where(definitely_ok, self.columns, -1).max(axis=1)
        uncertain = vcol & (hi_adj[:, None] >= thr) & (self.columns[None, :] > best_col[:, None])
        if need_prob:
            eff_sel = np.empty(m, dtype=np.float64)
            has_eff = np.zeros(m, dtype=bool)
        if uncertain.any():
            u_rows, u_cols = np.nonzero(uncertain)
            eff_u = self._effective(xa[u_rows], b[u_rows], r[u_rows], self.beta[u_cols, None])[:, 0]
            adj_u = eff_u if scale is None else eff_u * scale[u_rows]
            ok_u = adj_u >= thr[u_rows, u_cols]
            if ok_u.any():
                ok_rows = u_rows[ok_u]
                ok_cols = u_cols[ok_u]
                best_col[ok_rows] = ok_cols
                if need_prob:
                    eff_sel[ok_rows] = eff_u[ok_u]
                    has_eff[ok_rows] = True
        recover = np.zeros(m, dtype=bool)
        if offset_db is not None:
            need_probe = best_col < 0
            if floor_probe is not None:
                need_probe &= floor_probe[active]
            if need_probe.any():
                p_idx = np.flatnonzero(need_probe)
                vcol0 = self._valid_col[b[p_idx], r[p_idx] - 1, 0]
                thr0 = self._thresholds[b[p_idx], r[p_idx] - 1, 0]
                def0 = vcol0 & (lo_eff[p_idx] * (1. - 1.e-12) >= thr0)
                poss0 = vcol0 & (hi_eff[p_idx] * (1. + 1.e-12) >= thr0)
                unc0 = poss0 & ~def0
                ok0 = def0.copy()
                if unc0.any():
                    u0 = p_idx[unc0]
                    eff0 = self._effective(xa[u0], b[u0], r[u0], self.beta[0:1, None])[:, 0]
                    pass0 = eff0 >= thr0[unc0]
                    ok0[unc0] = pass0
                    if need_prob and pass0.any():
                        eff_sel[u0[pass0]] = eff0[pass0]
                        has_eff[u0[pass0]] = True
                if ok0.any():
                    rec_idx = p_idx[ok0]
                    best_col[rec_idx] = 0
                    recover[rec_idx] = True
        selected[active] = np.where(best_col >= 0, best_col + self.min_mcs, -1)
        if need_floor or need_prob:
            used_floor[active] = recover
        if need_prob:
            sent = best_col >= 0
            if sent.any():
                missing_eff = sent & ~has_eff
                if missing_eff.any():
                    mi = np.flatnonzero(missing_eff)
                    mc = best_col[mi]
                    eff_sel[mi] = self._effective(xa[mi], b[mi], r[mi], self.beta[mc, None])[:, 0]
                s_idx = np.flatnonzero(sent)
                s_col = best_col[s_idx]
                if offset_db is None:
                    adj_sel = eff_sel[s_idx]
                else:
                    scale_sel = np.power(10., np.where(recover[s_idx], 0., offset[active][s_idx]) / 10.)
                    adj_sel = eff_sel[s_idx] * scale_sel
                p_sel = self._prob(adj_sel[:, None], b[s_idx], r[s_idx], s_col[:, None])[:, 0]
                act_idx = np.flatnonzero(active)
                prob[act_idx[s_idx]] = p_sel
        return selected, used_floor, prob

    def select(self, pred, bands, ranks, offset_db=None, *, floor_probe=None, return_floor=False):
        """Choose the highest MCS meeting the OLLA-adjusted predicted BLER.

        A floor probe permits the lowest MCS when only the unadjusted prediction meets
        the target. Pass a boolean mask per UE to limit those probes to their
        scheduled opportunities. The default permits the original fallback
        on every opportunity. The mask has no effect on a feasible MCS.
        With return_floor=True, also return which UEs used this fallback.
        """
        selected, used_floor, _ = self._select_core(
            pred, bands, ranks, offset_db, floor_probe=floor_probe, need_floor=return_floor, need_prob=False)
        return (selected, used_floor) if return_floor else selected

    def select_with_prob(self, pred, bands, ranks, offset_db=None, *, floor_probe=None):
        """Return (selected_mcs, used_floor, adjusted_tbler) reusing the selected EESM."""
        return self._select_core(
            pred, bands, ranks, offset_db, floor_probe=floor_probe, need_floor=True, need_prob=True)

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
