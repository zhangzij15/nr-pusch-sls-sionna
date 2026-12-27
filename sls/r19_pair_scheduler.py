"""Proportional-fair uplink scheduling on released joint-receiver forecasts."""

from dataclasses import dataclass

import numpy as np
import torch

from .harq import SchedulingForecast
from .r19_pf_admission import AdmissionCache


def _has_bool_item(value):
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, (list, tuple)):
        return any(_has_bool_item(item) for item in value)
    return False


def _validate_olla_offsets(offsets, expected_rows, *, min_cols=6, allow_2d=True):
    if isinstance(offsets, torch.Tensor):
        if offsets.dtype == torch.bool or offsets.is_complex():
            raise ValueError("pass finite OLLA offsets in dB")
        raw = offsets.detach().cpu().numpy()
    else:
        if _has_bool_item(offsets):
            raise ValueError("pass finite OLLA offsets in dB")
        raw = np.asarray(offsets)
    if raw.dtype.kind == "b":
        raise ValueError("pass finite OLLA offsets in dB")
    arr = np.asarray(raw, dtype=float)
    valid_1d = arr.ndim == 1 and arr.shape == (expected_rows,)
    valid_2d = allow_2d and arr.ndim == 2 and arr.shape[0] == expected_rows and arr.shape[1] >= min_cols
    if not (valid_1d or valid_2d) or not np.isfinite(arr).all():
        raise ValueError("pass finite OLLA offsets in dB")
    return arr


def _validate_floor_probe(probe, n_users):
    if probe is None:
        return None
    if isinstance(probe, torch.Tensor):
        if probe.dtype != torch.bool or probe.shape != (n_users,):
            raise ValueError("pass one boolean floor_probe flag per UE")
        return probe.detach().cpu().numpy()
    if isinstance(probe, (list, tuple)) and not all(isinstance(x, (bool, np.bool_)) for x in probe):
        raise ValueError("pass one boolean floor_probe flag per UE")
    arr = np.asarray(probe)
    if arr.shape != (n_users,) or arr.dtype.kind != "b":
        raise ValueError("pass one boolean floor_probe flag per UE")
    return arr


def _olla_scale(offsets):
    return np.power(10.0, np.clip(offsets, -300.0, 300.0) / 10.0)


@dataclass
class PairGrant:
    bands: np.ndarray
    ranks: np.ndarray
    ports: np.ndarray
    pred: np.ndarray
    mcs: np.ndarray
    floor: np.ndarray
    rescue: np.ndarray
    free: np.ndarray
    admissible: np.ndarray


class PairScheduler:
    """Compare single-user and actual two-user grants on expected delivered bits/PF history.

    Each sector greedily assigns one complete band at a time. Within that
    decision it compares all eligible users, partners, and allowed rank tuples.
    Cached SINR and EESM depend on released observations. MCS, probe eligibility,
    retransmission reservations, and proportional-fair weights update every slot.
    """

    def __init__(self, link, members):
        self.link = link
        self.members = np.asarray(members, dtype=int)
        self.cells, self.locals = self.members.shape
        self.present = self.members >= 0
        self.users = int(self.present.sum())
        if not np.array_equal(np.sort(self.members[self.present]), np.arange(self.users)):
            raise ValueError("each UE must belong to exactly one sector")
        self.nbands = len(link.widths)
        local = np.arange(self.locals)
        left, right = np.triu_indices(self.locals, k=1)
        self.left = np.r_[local, left]
        self.right = np.r_[local, right]
        self.pair = self.left != self.right
        self.groups = len(self.pair)
        self.index = np.empty((self.locals, self.locals), dtype=int)
        self.index[self.left, self.right] = self.index[self.right, self.left] = np.arange(self.groups)
        self.sector = np.empty(self.users, dtype=int)
        self.local = np.empty(self.users, dtype=int)
        cells, local_ids = np.nonzero(self.present)
        self.sector[self.members[self.present]] = cells
        self.local[self.members[self.present]] = local_ids

        self.rank = np.zeros((self.groups, 4, 2), dtype=int)
        self.rank[~self.pair, :, 0] = [1, 2, 3, 4]
        self.rank[self.pair] = [[1, 1], [1, 2], [2, 1], [2, 2]]
        shape = (self.cells, self.nbands, self.groups, 4, 2)
        self.grid = np.zeros((*shape, 2, 4), dtype=np.float32)
        self.row = np.full(shape, -1, dtype=int)
        self.seen = None
        self._last_available = None
        self._last_cov_ver = None
        self._last_cov_obj = None
        self._last_cov_source_id = None
        self._last_user_epoch = None
        self._all_groups = None
        self._group_coh_u = None
        self._group_coh_v = None
        self._has_deferred_ages = False
        self._breaks_t = None
        self._init_chase()
        admission = AdmissionCache(link)
        self.monotone = admission.upper_intervals
        edges = admission.thresholds
        if edges.dtype == np.float32:
            mid = (np.nextafter(edges, np.float32(0)).astype(float) + edges) * .5
            edges = np.where(mid.astype(np.float32) < edges, np.nextafter(mid, np.inf), mid)
        self.edges = np.where(admission.has_admissible_cell, edges, np.inf)
        self._col0 = np.zeros((1, 1), dtype=int)
        enc_native = np.isfinite(link.tbler).all(axis=-1)
        if link.min_mcs == 0:
            self.encodable = np.concatenate((np.ones((self.nbands, 4, 3), dtype=bool), enc_native), axis=-1)
        else:
            self.encodable = enc_native
        self._valid_edges = np.where(self.encodable, self.edges, np.inf)
        self._all_valid_edges = bool(np.isfinite(self._valid_edges).all())

    @property
    def raw(self):
        if not len(self.band):
            return np.empty((0, len(self.link.mcs)))
        return self.link._prob(self.eff, self.band, self.layers, self.link.columns[None])

    def _init_chase(self):
        self.past_grid = np.zeros((self.users, 2, 4))
        self.past_effective = np.zeros(self.users)
        self.past_adjusted = np.zeros(self.users)
        self.past_bler = np.ones(self.users)

    def _record_cache_meta(self, predictor, available):
        self._last_available = available.copy()
        ue = getattr(predictor, "user_epoch", None)
        self._last_user_epoch = None if ue is None else np.asarray(ue, dtype=np.int64).copy()
        cov = getattr(predictor, "covariance", None)
        self._last_cov_obj = cov
        self._last_cov_source_id = getattr(cov, "source_id", None)
        cbv = getattr(cov, "cb_version", None)
        self._last_cov_ver = None if cbv is None else np.asarray(cbv, dtype=np.int64).copy()

    def _refresh(self, receiver, *, active_ues=None):
        predictor = receiver.mu_prediction
        stamp = (predictor, predictor.epoch)
        use_aging = bool(getattr(predictor, "use_aging", False))
        cov = getattr(predictor, "covariance", None)
        if self.seen == stamp and cov is self._last_cov_obj:
            if use_aging and (predictor.age_epoch != self.age_epoch or self._has_deferred_ages):
                self._update_ages(predictor, active_ues=active_ues)
            return

        available = np.asarray(receiver.available)
        # Incremental refresh when only a subset of (cell, band) covariances or UE SRS reports changed.
        if (self.seen is not None and self.seen[0] is predictor
                and self._last_available is not None and np.array_equal(available, self._last_available)
                and self._all_groups is not None and len(self.owner) > 0):
            ue = getattr(predictor, "user_epoch", None)
            if ue is not None and self._last_user_epoch is not None:
                cbv = getattr(cov, "cb_version", None)
                cbv = None if cbv is None else np.asarray(cbv, dtype=np.int64)
                dirty_ub = (ue != self._last_user_epoch)
                cov_src = getattr(cov, "source_id", None)
                same_cov_source = (cov_src is not None and cov_src == self._last_cov_source_id)
                if (same_cov_source and cbv is not None and self._last_cov_ver is not None
                        and cbv.shape == self._last_cov_ver.shape == (self.cells, self.nbands)):
                    dirty_cb = (cbv != self._last_cov_ver)
                elif cov is self._last_cov_obj:
                    dirty_cb = np.zeros((self.cells, self.nbands), dtype=bool)
                else:
                    dirty_cb = np.ones((self.cells, self.nbands), dtype=bool)
                if dirty_cb.any():
                    dirty_ub = dirty_ub | dirty_cb[self.sector]
                c, b, g, u, v = self._all_groups
                dirty_g = dirty_ub[u, b] | ((v >= 0) & dirty_ub[v, b])
                if not dirty_g.all():
                    updated_g = dirty_g.copy()
                    if dirty_g.any():
                        cd, bd, gd, ud, vd = c[dirty_g], b[dirty_g], g[dirty_g], u[dirty_g], v[dirty_g]
                        if use_aging:
                            st_d = predictor.evaluate(ud, vd, bd, return_states=True)
                            self.states[dirty_g] = st_d
                            self.grid[cd, bd, gd] = predictor.mix(st_d, ud, vd, bd)
                            self._group_coh_u[dirty_g] = predictor.coherence[ud, bd]
                            self._group_coh_v[dirty_g] = np.where(
                                vd >= 0, predictor.coherence[vd.clip(min=0), bd], 1.0)
                        else:
                            self.grid[cd, bd, gd] = predictor.evaluate(ud, vd, bd)
                    if use_aging:
                        cur_u = predictor.coherence[u, b]
                        cur_v = np.where(v >= 0, predictor.coherence[v.clip(min=0), b], 1.0)
                        stale = (~dirty_g) & ((cur_u != self._group_coh_u) | (cur_v != self._group_coh_v))
                        if active_ues is not None:
                            active_g = active_ues[u] & ((v < 0) | active_ues[v])
                            age_upd = stale & active_g
                            self._has_deferred_ages = bool((stale & ~active_g).any())
                        else:
                            age_upd = stale
                            self._has_deferred_ages = False
                        if age_upd.any():
                            ca, ba, ga, ua, va = c[age_upd], b[age_upd], g[age_upd], u[age_upd], v[age_upd]
                            self.grid[ca, ba, ga] = predictor.mix(self.states[age_upd], ua, va, ba)
                            self._group_coh_u[age_upd] = cur_u[age_upd]
                            self._group_coh_v[age_upd] = cur_v[age_upd]
                            updated_g |= age_upd
                        self.coherence, self.age_epoch = predictor.coherence, predictor.age_epoch
                    if updated_g.any():
                        rows = self.row[c[updated_g], b[updated_g], g[updated_g]].ravel()
                        self._link_rows(rows[rows >= 0])
                    self._record_cache_meta(predictor, available)
                    self.seen = stamp
                    return

        if self.users:
            by_band = (available[self.members] & self.present[:, :, None]).transpose(0, 2, 1)
        else:
            by_band = np.zeros((self.cells, self.nbands, self.locals), dtype=bool)
        valid = by_band[:, :, self.left] & by_band[:, :, self.right]
        c, b, g = np.nonzero(valid)
        self.grid.fill(0)
        u = self.members[c, self.left[g]]
        v = np.where(self.pair[g], self.members[c, self.right[g]], -1)
        self._all_groups = (c, b, g, u, v)
        if use_aging:
            self.groups_at = (c, b, g, u, v)
            self.states = predictor.evaluate(u, v, b, return_states=True)
            self.grid[c, b, g] = predictor.mix(self.states, u, v, b)
            self.coherence, self.age_epoch = predictor.coherence, predictor.age_epoch
            self._group_coh_u = predictor.coherence[u, b].copy()
            self._group_coh_v = np.where(v >= 0, predictor.coherence[v.clip(min=0), b], 1.0).astype(
                predictor.coherence.dtype, copy=False)
            self._has_deferred_ages = False
        elif len(b):
            self.grid[c, b, g] = predictor.evaluate(u, v, b)
        c, b, g, mode, side = np.nonzero(valid[..., None, None] & (self.rank > 0))
        self.row.fill(-1)
        self.row[c, b, g, mode, side] = np.arange(len(b))
        self.grid_indices = np.ravel_multi_index((c, b, g, mode, side), self.row.shape)
        self.band, self.layers = b, self.rank[g, mode, side]
        self.context = self.layers - 1 + 4 * self.pair[g]
        self.owner = self.members[c, np.where(side == 0, self.left[g], self.right[g])]
        # Solo comparison for a fixed HARQ rank (paired ranks are limited to two).
        solo_g = np.where(side == 0, self.left[g], self.right[g])
        self.solo_row = self.row[c, b, solo_g, self.layers - 1, 0]
        self.eff = np.empty((len(b), len(self.link.mcs)))
        self.raw0 = np.empty(len(b))
        self.breaks = np.empty_like(self.eff) if self.monotone else None
        self._breaks_t = torch.from_numpy(self.breaks) if self.monotone else None
        self._link_rows(np.arange(len(b)))
        self._record_cache_meta(predictor, available)
        self.seen = stamp

    def _update_ages(self, predictor, *, active_ues=None):
        c, b, g, u, v = self.groups_at
        if not len(b):
            self.coherence, self.age_epoch = predictor.coherence, predictor.age_epoch
            self._has_deferred_ages = False
            return
        cur_u = predictor.coherence[u, b]
        cur_v = np.where(v >= 0, predictor.coherence[v.clip(min=0), b], 1.0)
        stale = (cur_u != self._group_coh_u) | (cur_v != self._group_coh_v)
        if active_ues is not None:
            active_g = active_ues[u] & ((v < 0) | active_ues[v])
            used = stale & active_g
            self._has_deferred_ages = bool((stale & ~active_g).any())
        else:
            used = stale
            self._has_deferred_ages = False
        if used.any():
            cu, bu, gu, uu, vu = c[used], b[used], g[used], u[used], v[used]
            self.grid[cu, bu, gu] = predictor.mix(self.states[used], uu, vu, bu)
            self._group_coh_u[used] = cur_u[used]
            self._group_coh_v[used] = cur_v[used]
            rows = self.row[cu, bu, gu].ravel()
            self._link_rows(rows[rows >= 0])
        self.coherence, self.age_epoch = predictor.coherence, predictor.age_epoch

    def _link_rows(self, rows):
        if not len(rows):
            return
        grid_flat = self.grid.reshape(-1, 2, 4)
        for i in range(0, len(rows), 4096):
            s = rows[i:i + 4096]
            b_s, r_s = self.band[s], self.layers[s]
            x = grid_flat[self.grid_indices[s]].astype(float)
            eff = self.link._effective(x, b_s, r_s, self.link.beta[None])
            self.eff[s] = eff
            self.raw0[s] = self.link._prob(eff[:, :1], b_s, r_s, self._col0)[:, 0]
            if self.monotone:
                # For every column m store the first multiplicative OLLA scale
                # admitting any column >= m. The sorted row supports binary search.
                if self._all_valid_edges:
                    threshold = self._valid_edges[b_s, r_s - 1]
                    ratio = threshold / eff
                    bits = ratio.view(np.int64)
                    if ((bits > 0) & (bits < 0x7ff0000000000000)).all():
                        lower = (bits - 1).view(np.float64)
                        ratio = np.where(eff * lower >= threshold, lower, ratio)
                        step_up = eff * ratio < threshold
                        if step_up.any():
                            ratio[step_up] = (ratio[step_up].view(np.int64) + 1).view(np.float64)
                    else:
                        lower = np.nextafter(ratio, 0.)
                        ratio = np.where(eff * lower >= threshold, lower, ratio)
                        ratio = np.where(eff * ratio < threshold, np.nextafter(ratio, np.inf), ratio)
                else:
                    threshold = self.edges[b_s, r_s - 1]
                    valid_col = np.isfinite(threshold) & self.encodable[b_s, r_s - 1]
                    ratio = np.divide(threshold, eff, out=np.full_like(threshold, np.inf), where=valid_col)
                    bits = ratio.view(np.int64)
                    pos_finite = valid_col & (bits > 0) & (bits < 0x7ff0000000000000)
                    if np.all(pos_finite | ~valid_col | (bits == 0)):
                        lower = np.where(pos_finite, bits - 1, 0).view(np.float64)
                        ratio = np.where(valid_col & (eff * lower >= threshold), lower, ratio)
                        step_up = valid_col & (eff * ratio < threshold)
                        if step_up.any():
                            ratio[step_up] = (ratio[step_up].view(np.int64) + 1).view(np.float64)
                    else:
                        lower = np.where(valid_col, np.nextafter(ratio, 0.), 0.)
                        ratio = np.where(valid_col & (eff * lower >= threshold), lower, ratio)
                        ratio = np.where(valid_col & (eff * ratio < threshold), np.nextafter(ratio, np.inf), ratio)
                self.breaks[s] = np.minimum.accumulate(ratio[:, ::-1], axis=1)[:, ::-1]

    def _select(self, offsets, probe, available_bits=None, *, active_mask=None):
        offsets_arr = _validate_olla_offsets(offsets, self.users, min_cols=6)
        probe_arr = _validate_floor_probe(probe, self.users)
        scale_in = _olla_scale(offsets_arr)
        n = len(self.owner)
        if active_mask is not None and not active_mask.all():
            col = np.full(n, -1, dtype=int)
            floor = np.zeros(n, dtype=bool)
            expected = np.zeros(n, dtype=float)
            act = np.flatnonzero(active_mask)
            if not act.size:
                return col, floor, expected
            owner_a = self.owner[act]
            scale = scale_in[owner_a, self.context[act]] if scale_in.ndim == 2 else scale_in[owner_a]
            band_a = self.band[act]
            layers_a = self.layers[act]
            raw0_a = self.raw0[act]
            if self.monotone:
                if np.isfinite(scale).all():
                    br_t = torch.from_numpy(np.ascontiguousarray(self.breaks[act]))
                    sc_t = torch.from_numpy(np.ascontiguousarray(scale))[:, None]
                    col_a = (torch.searchsorted(br_t, sc_t, right=True)[:, 0] - 1).numpy()
                else:
                    br_a = self.breaks[act]
                    m_c = len(self.link.mcs)
                    ra = np.arange(len(act))
                    col_a = np.full(len(act), -1, dtype=int)
                    step = 1 << (m_c.bit_length() - 1)
                    while step:
                        trial = col_a + step
                        inside = trial < m_c
                        ok = scale >= br_a[ra, np.minimum(trial, m_c - 1)]
                        col_a = np.where(inside & ok, trial, col_a)
                        step //= 2
            else:
                p = self.link._prob(self.eff[act] * scale[:, None], band_a, layers_a, self.link.columns[None])
                col_a = np.where((p <= self.link.target) & self.encodable[band_a, layers_a - 1],
                                 self.link.columns, -1).max(1)
            floor_a = (col_a < 0) & (raw0_a <= self.link.target)
            if probe_arr is not None:
                floor_a &= probe_arr[owner_a]
            col_a = np.where(floor_a, 0, col_a)
            normal_tx = (col_a >= 0) & ~floor_a
            p_a = np.zeros(len(act), dtype=float)
            if normal_tx.any():
                nt = np.flatnonzero(normal_tx)
                jn = col_a[nt]
                p_a[nt] = self.link._prob((self.eff[act[nt], jn] * scale[nt])[:, None],
                                          band_a[nt], layers_a[nt], jn[:, None])[:, 0]
            if floor_a.any():
                p_a[floor_a] = raw0_a[floor_a]
            j = col_a.clip(min=0)
            payload = self.link.tbs[band_a, layers_a - 1, j]
            if available_bits is not None:
                payload = np.minimum(payload, available_bits[owner_a])
            col[act] = col_a
            floor[act] = floor_a
            expected[act] = payload * np.where(col_a >= 0, 1. - p_a, 0.)
            return col, floor, expected

        scale = scale_in[self.owner, self.context] if scale_in.ndim == 2 else scale_in[self.owner]
        if self.monotone:
            if np.isfinite(scale).all() and self._breaks_t is not None:
                sc_t = torch.from_numpy(np.ascontiguousarray(scale))[:, None]
                col = (torch.searchsorted(self._breaks_t, sc_t, right=True)[:, 0] - 1).numpy()
            else:
                rows = np.arange(n)
                col = np.full(n, -1, dtype=int)
                step = 1 << (len(self.link.mcs).bit_length() - 1)
                while step:
                    trial = col + step
                    inside = trial < len(self.link.mcs)
                    ok = scale >= self.breaks[rows, np.minimum(trial, len(self.link.mcs) - 1)]
                    col = np.where(inside & ok, trial, col)
                    step //= 2
        else:
            p = self.link._prob(self.eff * scale[:, None], self.band, self.layers, self.link.columns[None])
            col = np.where((p <= self.link.target) & self.encodable[self.band, self.layers - 1],
                           self.link.columns, -1).max(1)
        floor = (col < 0) & (self.raw0 <= self.link.target)
        if probe_arr is not None:
            floor &= probe_arr[self.owner]
        col = np.where(floor, 0, col)
        normal_tx = (col >= 0) & ~floor
        p = np.zeros(n, dtype=float)
        if normal_tx.any():
            nt = np.flatnonzero(normal_tx)
            jn = col[nt]
            p[nt] = self.link._prob((self.eff[nt, jn] * scale[nt])[:, None],
                                    self.band[nt], self.layers[nt], jn[:, None])[:, 0]
        if floor.any():
            p[floor] = self.raw0[floor]
        j = col.clip(min=0)
        payload = self.link.tbs[self.band, self.layers - 1, j]
        if available_bits is not None:
            payload = np.minimum(payload, available_bits[self.owner])
        expected = payload * np.where(col >= 0, 1. - p, 0.)
        return col, floor, expected

    def _combined_forecast(self, users, levels, bands, ranks, columns, scale):
        # Combine corresponding frequency/layer observations before EESM. The
        # context's OLLA adjustment acts only on this round's effective-SINR
        # increment; older rounds retain their original solo/MU calibration.
        combined = self.past_grid[users] + levels
        eff = self.link._effective(combined, bands, ranks, self.link.beta[columns, None])[:, 0]
        adjusted = self.past_adjusted[users] + scale * np.maximum(0., eff - self.past_effective[users])
        p = self.link._prob(adjusted[:, None], bands, ranks, columns[:, None])[:, 0]
        marginal = np.minimum(self.past_bler[users], p)
        return combined, eff, adjusted, marginal

    def nack_forecasts(self, users, levels, bands, ranks, mcs, offsets):
        """Save only causal grant forecasts for TBs that need another round."""
        users = np.asarray(users)
        offsets_arr = _validate_olla_offsets(offsets, len(users), allow_2d=False)
        if not len(users):
            return {}
        combined, eff, adjusted, marginal = self._combined_forecast(
            users, levels, bands, ranks, mcs - self.link.min_mcs, _olla_scale(offsets_arr))
        # A NACK contradicting a predicted zero error probability cannot be
        # conditioned on. Discard that forecast and score the next round cold.
        return {ue: SchedulingForecast(combined[i], eff[i], adjusted[i], marginal[i])
                for i, ue in enumerate(users) if marginal[i] > 0.}

    def allocate(self, receiver, history, eligible, retry, retry_rank, retry_port, offset_db, probe,
                 *, scheduled_retries=(), available_bits=None):
        offset_db = _validate_olla_offsets(offset_db, self.users, min_cols=6)
        probe = _validate_floor_probe(probe, self.users)
        history = np.asarray(history)
        retry = np.asarray(retry, dtype=bool)
        has_retry = retry.any(axis=1)
        fresh = np.asarray(eligible, dtype=bool) & ~has_retry
        self._refresh(receiver, active_ues=fresh | has_retry)
        bands = np.where(has_retry, retry.argmax(axis=1), -1)
        ranks, ports = np.asarray(retry_rank).copy(), np.asarray(retry_port).copy()
        fixed = np.full(self.users, -1, dtype=int)
        retry_bits = np.zeros(self.users, dtype=np.int64) if available_bits is not None else None
        self.past_grid.fill(0.)
        self.past_effective.fill(0.)
        self.past_adjusted.fill(0.)
        self.past_bler.fill(1.)
        for ue, tb in scheduled_retries:
            fixed[ue] = tb.mcs
            if retry_bits is not None:
                retry_bits[ue] = tb.token.bits
            forecast = getattr(tb, "scheduling_forecast", None)
            if forecast is not None:
                self.past_grid[ue] = forecast.sinr
                self.past_effective[ue] = forecast.effective
                self.past_adjusted[ue] = forecast.adjusted
                self.past_bler[ue] = forecast.marginal_bler
        if self.users:
            reservations = retry[self.members] & self.present[:, :, None]
            n_retry = reservations.sum(axis=1)
            wide = (reservations & (ranks[self.members] > 2)[:, :, None]).any(axis=1)
            space = (n_retry < 2) & ~wide
            free = fresh & (np.asarray(receiver.available) & space[self.sector]).any(axis=1)
        else:
            free = np.zeros(0, dtype=bool)
        pred = np.zeros((self.users, 2, 4), dtype=np.float32)
        mcs = fixed.copy()
        floor = np.zeros(self.users, dtype=bool)
        rescue = np.zeros_like(floor)
        admissible = np.zeros_like(floor)
        decision = PairGrant(bands, ranks, ports, pred, mcs, floor, rescue, free, admissible)
        if not len(self.owner):
            return decision

        fresh_row = fresh[self.owner]
        col, probing, bits = self._select(offset_db, probe, available_bits, active_mask=fresh_row)
        weight = bits / history[self.owner]
        # The reserved TB goes out either way. Its incremental PF contribution
        # is the difference in conditional delivery probability on the NACK.
        locked = retry[self.owner, self.band] & (self.layers == ranks[self.owner])
        weight[locked] = 0.
        idx = np.flatnonzero(locked & (fixed[self.owner] >= 0) & (self.context >= 4))
        if len(idx):
            ue, band, rank = self.owner[idx], self.band[idx], self.layers[idx]
            j = fixed[ue] - self.link.min_mcs
            solo_rows, inv = np.unique(self.solo_row[idx], return_inverse=True)

            def marginal(rows):
                u = self.owner[rows]
                offset = offset_db[u]
                if offset.ndim == 2:
                    offset = offset[np.arange(len(u)), self.context[rows]]
                levels = self.grid.reshape(-1, 2, 4)[self.grid_indices[rows]]
                return self._combined_forecast(u, levels, self.band[rows], self.layers[rows],
                                               fixed[u] - self.link.min_mcs, _olla_scale(offset))[-1]

            difference = (marginal(solo_rows)[inv] - marginal(idx)) / self.past_bler[ue]
            payload = self.link.tbs[band, rank - 1, j] if retry_bits is None else retry_bits[ue]
            weight[idx] = payload * difference / history[ue]
        ok = (fresh_row & (col >= 0)) | locked
        # Negative indices reference an explicit invalid sentinel.
        ok_grid = np.r_[ok, False][self.row]
        weight_grid = np.r_[weight, 0.][self.row]
        score = weight_grid[..., 0] + weight_grid[..., 1]
        feasible = ok_grid[..., 0] & (ok_grid[..., 1] | ~self.pair[None, None, :, None])
        by_band = reservations.transpose(0, 2, 1)
        group_retries = by_band[:, :, self.left].astype(int) + (by_band[:, :, self.right] & self.pair)
        # Compare only groups containing all reserved retransmissions AND one
        # fresh transmission. Idle/retry-only baseline has zero incremental PF.
        permitted = ((group_retries == n_retry[..., None]) &
                     (n_retry[..., None] < 1 + self.pair) & space[..., None])
        feasible &= permitted[..., None]
        viable = feasible.any(axis=3)
        cell, _, group = np.nonzero(viable)
        for local in (self.left, self.right):
            admissible[self.members[cell, local[group]]] = True
        admissible &= fresh
        feasible &= score > 0.
        if probing.any():
            # Prefer a jointly feasible normal grant, then fewer probes and
            # lower probe ranks for the same user group. A change of rank by
            # one UE can make its peer inadmissible, so apply this preference
            # only after both sides and any HARQ commitments are evaluated.
            probe_grid = np.r_[probing & ~locked, False][self.row]
            count = probe_grid.sum(axis=4)
            rank_cost = (probe_grid * (self.rank - 1)).sum(axis=4)
            cost = np.where(feasible, 8 * count + rank_cost, 100)
            feasible &= cost == cost.min(axis=3, keepdims=True)
        score = np.where(feasible, score, -np.inf)
        best_mode = score.argmax(axis=3)
        best = np.take_along_axis(score, best_mode[..., None], axis=3)[..., 0]
        cells = np.arange(self.cells)
        for _ in range(self.nbands):
            b, g = np.divmod(best.reshape(self.cells, -1).argmax(axis=1), self.groups)
            use = np.isfinite(best[cells, b, g])
            if not np.any(use):
                break
            c, b, g = cells[use], b[use], g[use]
            mode = best_mode[c, b, g]
            left, right = self.left[g], self.right[g]
            a, d = self.members[c, left], self.members[c, right]
            # Preserve an occupied half even when the retry is the second
            # user in the canonical sorted pair.
            first_port = np.where(has_retry[a], ports[a], np.where(has_retry[d], 2 - ports[d], 0))
            bands[a], ranks[a], ports[a] = b, self.rank[g, mode, 0], first_port
            pair = self.pair[g]
            bands[d[pair]], ranks[d[pair]], ports[d[pair]] = (
                b[pair], self.rank[g[pair], mode[pair], 1], 2 - first_port[pair])
            best[c, b, :] = -np.inf
            conflict = ((self.left == left[:, None]) | (self.right == left[:, None]) |
                        (self.left == right[:, None]) | (self.right == right[:, None]))
            i, group = np.nonzero(conflict)
            best[c[i], :, group] = -np.inf

        # Reconstruct the realized group for every grant, including bands
        # with only committed retransmissions, using the same cached forecast.
        u = np.flatnonzero(bands >= 0)
        key = self.sector[u] * self.nbands + bands[u]
        low = np.full(self.cells * self.nbands, self.locals, dtype=int)
        high = np.full_like(low, -1)
        np.minimum.at(low, key, self.local[u])
        np.maximum.at(high, key, self.local[u])
        c, b = self.sector[u], bands[u]
        g = self.index[low[key], high[key]]
        a, d = self.members[c, low[key]], self.members[c, high[key]]
        mode = np.where(self.pair[g], (ranks[a] - 1) * 2 + ranks[d] - 1, ranks[a] - 1)
        side = (self.local[u] != low[key]).astype(int)
        pred[u] = self.grid[c, b, g, mode, side]
        new = ~has_retry[u]
        if new.any():
            u, c, b, g, mode, side = (x[new] for x in (u, c, b, g, mode, side))
            row = self.row[c, b, g, mode, side]
            mcs[u] = self.link.mcs[col[row]]
            floor[u] = probing[row]
            # A rank-one recovery means no normal higher rank admitted the
            # same UE at this band and peer rank. Normal rank-one wins by PF
            # against feasible higher ranks are excluded.
            alt = self.row[c, b, g, :, side]
            alt_r = self.rank[g, :, side]
            peer_r = self.rank[g, :, 1 - side]
            higher = (alt_r > 1) & (peer_r == peer_r[np.arange(len(u)), mode, None])
            normal = (col[alt] >= 0) & ~probing[alt]
            rescue[u] = (ranks[u] == 1) & ~(higher & normal).any(axis=1)
        return decision
