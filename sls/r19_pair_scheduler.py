"""Proportional-fair uplink scheduling on released joint-receiver forecasts."""

from dataclasses import dataclass

import numpy as np

from .harq import SchedulingForecast
from .r19_pf_admission import AdmissionCache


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

    def _refresh(self, receiver):
        predictor = receiver.mu_prediction
        stamp = (predictor, predictor.epoch)
        if self.seen == stamp:
            if getattr(predictor, "use_aging", False) and predictor.age_epoch != self.age_epoch:
                self._update_ages(predictor)
            return
        available = np.asarray(receiver.available)
        by_band = (available[self.members] & self.present[:, :, None]).transpose(0, 2, 1)
        valid = by_band[:, :, self.left] & by_band[:, :, self.right]
        c, b, g = np.nonzero(valid)
        self.grid.fill(0)
        u = self.members[c, self.left[g]]
        v = np.where(self.pair[g], self.members[c, self.right[g]], -1)
        if getattr(predictor, "use_aging", False):
            self.groups_at = c, b, g, u, v
            self.states = predictor.evaluate(u, v, b, return_states=True)
            self.grid[c, b, g] = predictor.mix(self.states, u, v, b)
            self.coherence, self.age_epoch = predictor.coherence, predictor.age_epoch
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
        self._link_rows(np.arange(len(b)))
        self.seen = stamp

    def _update_ages(self, predictor):
        c, b, g, u, v = self.groups_at
        changed = predictor.coherence != self.coherence
        used = changed[u, b] | ((v >= 0) & changed[v, b])
        if used.any():
            c, b, g, u, v = (a[used] for a in self.groups_at)
            self.grid[c, b, g] = predictor.mix(self.states[used], u, v, b)
            rows = self.row[c, b, g].ravel()
            self._link_rows(rows[rows >= 0])
        self.coherence, self.age_epoch = predictor.coherence, predictor.age_epoch

    def _link_rows(self, rows):
        if not len(rows):
            return
        grid_flat = self.grid.reshape(-1, 2, 4)
        for i in range(0, len(rows), 1024):
            s = rows[i:i+1024]
            b_s, r_s = self.band[s], self.layers[s]
            x = grid_flat[self.grid_indices[s]].astype(float)
            eff = self.link._effective(x, b_s, r_s, self.link.beta[None])
            self.eff[s] = eff
            self.raw0[s] = self.link._prob(eff[:, :1], b_s, r_s, self._col0)[:, 0]
            if self.monotone:
                # For every column m store the first multiplicative OLLA scale
                # admitting any column >= m. The sorted row supports binary search.
                threshold = self.edges[b_s, r_s - 1]
                valid_col = np.isfinite(threshold) & self.encodable[b_s, r_s - 1]
                ratio = np.divide(threshold, eff, out=np.full_like(threshold, np.inf), where=valid_col)
                # Match the multiplication in BandLink.select at floating-point ties.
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

    def _select(self, offsets, probe, available_bits=None):
        scale = np.power(10., np.asarray(offsets, dtype=float) / 10)
        scale = scale[self.owner, self.context] if scale.ndim == 2 else scale[self.owner]
        n = len(self.owner)
        rows = np.arange(n)
        if self.monotone:
            # A vectorized upper_bound on a short fixed-width row.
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
        if probe is not None:
            floor &= np.asarray(probe, dtype=bool)[self.owner]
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
        if not len(users):
            return {}
        combined, eff, adjusted, marginal = self._combined_forecast(
            users, levels, bands, ranks, mcs - self.link.min_mcs, np.power(10., offsets/10.))
        # A NACK contradicting a predicted zero error probability cannot be
        # conditioned on. Discard that forecast and score the next round cold.
        return {ue: SchedulingForecast(combined[i], eff[i], adjusted[i], marginal[i])
                for i, ue in enumerate(users) if marginal[i] > 0.}

    def allocate(self, receiver, history, eligible, retry, retry_rank, retry_port, offset_db, probe,
                 *, scheduled_retries=(), available_bits=None):
        self._refresh(receiver)
        history = np.asarray(history)
        retry = np.asarray(retry, dtype=bool)
        has_retry = retry.any(axis=1)
        fresh = np.asarray(eligible, dtype=bool) & ~has_retry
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
        reservations = retry[self.members] & self.present[:, :, None]
        n_retry = reservations.sum(axis=1)
        wide = (reservations & (ranks[self.members] > 2)[:, :, None]).any(axis=1)
        space = (n_retry < 2) & ~wide
        free = fresh & (np.asarray(receiver.available) & space[self.sector]).any(axis=1)
        pred = np.zeros((self.users, 2, 4), dtype=np.float32)
        mcs = fixed.copy()
        floor = np.zeros(self.users, dtype=bool)
        rescue = np.zeros_like(floor)
        admissible = np.zeros_like(floor)
        decision = PairGrant(bands, ranks, ports, pred, mcs, floor, rescue, free, admissible)
        if not len(self.owner):
            return decision

        col, probing, bits = self._select(offset_db, probe, available_bits)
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
                offset = np.asarray(offset_db)[u]
                if offset.ndim == 2:
                    offset = offset[np.arange(len(u)), self.context[rows]]
                levels = self.grid.reshape(-1, 2, 4)[self.grid_indices[rows]]
                return self._combined_forecast(u, levels, self.band[rows], self.layers[rows],
                                               fixed[u] - self.link.min_mcs, np.power(10., offset/10.))[-1]
            difference = (marginal(solo_rows)[inv] - marginal(idx)) / self.past_bler[ue]
            payload = self.link.tbs[band, rank - 1, j] if retry_bits is None else retry_bits[ue]
            weight[idx] = payload * difference / history[ue]
        ok = (fresh[self.owner] & (col >= 0)) | locked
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
