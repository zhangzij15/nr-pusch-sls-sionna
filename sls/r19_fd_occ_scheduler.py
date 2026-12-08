"""Four-layer PF grants with individually assigned Type 1 DM-RS ports."""

from dataclasses import dataclass, fields
from itertools import combinations, product

import numpy as np

from .r19_pair_scheduler import PairGrant, PairScheduler


_MAX_USERS = 4
_SHARED_RANKS = {n: [r for r in product((1, 2), repeat=n) if sum(r) <= 4] for n in (2, 3, 4)}


@dataclass
class _Options:
    bands: np.ndarray
    users: np.ndarray
    ranks: np.ndarray
    ports: np.ndarray
    prediction: np.ndarray
    mcs: np.ndarray
    probe: np.ndarray
    weights: np.ndarray


def _allocate_ports(users, ranks, locked):
    """Preserve retry ports, placing two-port allocations within one CDM group."""
    if len(users) == 1:
        return (locked.get(users[0], 0),)

    ports = [locked.get(ue, -1) for ue in users]
    mask = sum(((1 << rank) - 1) << port for rank, port in zip(ranks, ports) if port >= 0)
    for i in sorted(range(len(users)), key=lambda j: -ranks[j]):
        if ports[i] >= 0:
            continue
        width = (1 << ranks[i]) - 1
        starts = (0, 2) if ranks[i] == 2 else (0, 1, 2, 3)
        port = next((s for s in starts if not (mask & (width << s))), None)
        if port is None:
            return None
        ports[i] = port
        mask |= width << port
    return tuple(ports)


class FDOCCScheduler(PairScheduler):
    """Evaluate all solos and all shared ranks for a short per-band user list.

    The shortlist uses the four largest solo PF values on each cell/band.
    Committed HARQ retransmissions enter every candidate for that cell/band,
    even if their solo PF values are smaller than those of other users.
    """

    def __init__(self, link, members):
        self.link = link
        self.nbands = len(link.widths)
        self.members = np.asarray(members, dtype=int)
        present = self.members >= 0
        self.users = int(present.sum())
        if not np.array_equal(np.sort(self.members[present]), np.arange(self.users)):
            raise ValueError("each UE must belong to exactly one sector")
        self.sector = np.empty(self.users, dtype=int)
        cell, local = np.nonzero(present)
        self.sector[self.members[cell, local]] = cell
        self._init_chase()

    def _choices(self, receiver, groups, offsets, probe, history, retry, fixed_mcs, retry_bits, available_bits):
        bands = np.asarray([group[0] for group in groups], dtype=int)
        users = np.full((len(groups), _MAX_USERS), -1, dtype=int)
        ranks = np.zeros_like(users)
        ports = np.zeros_like(users)
        for i, (_, u, r, p) in enumerate(groups):
            users[i, :len(u)], ranks[i, :len(u)], ports[i, :len(u)] = u, r, p
        mcs = np.full_like(users, -1)
        floor = np.zeros_like(users, dtype=bool)
        weight = np.zeros_like(users, dtype=float)
        sinr = receiver.mu_prediction.evaluate_groups(users, ranks, bands)
        rows, positions = np.nonzero(ranks)
        owners = users[rows, positions]
        layer_count = ranks[rows, positions]
        offsets = np.asarray(offsets)
        if offsets.ndim == 2:
            shared = (ranks > 0).sum(1)[rows] > 1
            offset = offsets[owners, layer_count - 1 + 4 * shared]
        else:
            offset = offsets[owners]
        locked = retry[owners, bands[rows]]
        new = ~locked
        if new.any():
            i, j, u = rows[new], positions[new], owners[new]
            b, r, x = bands[i], layer_count[new], sinr[i, j]
            probe_mask = None if probe is None else np.asarray(probe)[u]
            choice, is_floor = self.link.select(x, b, r, offset[new], floor_probe=probe_mask, return_floor=True)
            mcs[i, j], floor[i, j] = choice, is_floor
            sent = choice >= 0
            s, t, u = i[sent], j[sent], u[sent]
            b, r, col = b[sent], r[sent], choice[sent] - self.link.min_mcs
            effective = self.link._effective(x[sent], b, r, self.link.beta[col, None])
            scale = np.power(10., np.where(is_floor, 0., offset[new])[sent] / 10.)
            p = self.link._prob(effective * scale[:, None], b, r, col[:, None])[:, 0]
            bits = self.link.tbs[b, r - 1, col]
            if available_bits is not None:
                bits = np.minimum(bits, available_bits[u])
            weight[s, t] = bits * (1. - p) / history[u]
        if locked.any():
            i, j, u = rows[locked], positions[locked], owners[locked]
            mcs[i, j] = fixed_mcs[u]
            scored = fixed_mcs[u] >= 0
            if scored.any():
                si, sj, su = i[scored], j[scored], u[scored]
                b, r = bands[si], layer_count[locked][scored]
                col = fixed_mcs[su] - self.link.min_mcs
                marginal = self._combined_forecast(su, sinr[si, sj], b, r, col,
                                                   np.power(10., offset[locked][scored] / 10.))[-1]
                bits = self.link.tbs[b, r - 1, col] if retry_bits is None else retry_bits[su]
                weight[si, sj] = bits * (1. - marginal / self.past_bler[su]) / history[su]
        return _Options(bands, users, ranks, ports, sinr, mcs, floor, weight)

    def _shared_candidates(self, ready, solo_value, retry, ranks, ports):
        groups, fallback = [], []
        free = np.zeros(self.users, dtype=bool)
        for cell, members in enumerate(self.members):
            members = members[members >= 0]
            for band in range(self.nbands):
                committed = np.sort(members[retry[members, band]])
                locked = {u: ports[u] for u in committed}
                if len(committed):
                    fallback.append(len(groups))
                    groups.append((band, tuple(committed), tuple(ranks[committed]), tuple(ports[committed])))
                capacity = 4 - ranks[committed].sum()
                if not capacity or np.any(ranks[committed] > 2):
                    continue
                fresh = members[ready[members, band]]
                order = np.lexsort((fresh, -solo_value[fresh, band]))
                shortlist = np.sort(fresh[order[:_MAX_USERS]])
                # Unlocked bands evaluate every ready UE solo; retry-locked
                # bands evaluate only shortlisted UEs for co-scheduling.
                free[shortlist if len(committed) else fresh] = True
                low = 1 if len(committed) else 2  # Solo opportunities are already scored.
                for count in range(low, min(capacity, len(shortlist)) + 1):
                    for new in combinations(shortlist, count):
                        users = tuple(sorted((*committed, *new)))
                        for choice in _SHARED_RANKS[len(users)]:
                            if any(rank != ranks[u] for u, rank in zip(users, choice) if u in locked):
                                continue
                            assignment = _allocate_ports(users, choice, locked)
                            if assignment is not None:
                                groups.append((band, users, choice, assignment))
        return groups, np.asarray(fallback, dtype=int), free

    def allocate(self, receiver, history, eligible, retry, retry_rank, retry_port, offset_db, probe,
                 *, scheduled_retries=(), available_bits=None):
        retry = np.asarray(retry, dtype=bool)
        has_retry = retry.any(1)
        ready = (np.asarray(receiver.available) & np.asarray(eligible)[:, None] & ~has_retry[:, None])
        fixed_mcs = np.full(self.users, -1, dtype=int)
        retry_bits = np.zeros(self.users, dtype=int) if available_bits is not None else None
        self.past_grid.fill(0.)
        self.past_effective.fill(0.)
        self.past_adjusted.fill(0.)
        self.past_bler.fill(1.)
        for ue, tb in scheduled_retries:
            fixed_mcs[ue] = tb.mcs
            if retry_bits is not None:
                retry_bits[ue] = tb.token.bits
            forecast = getattr(tb, "scheduling_forecast", None)
            if forecast is not None:
                self.past_grid[ue] = forecast.sinr
                self.past_effective[ue] = forecast.effective
                self.past_adjusted[ue] = forecast.adjusted
                self.past_bler[ue] = forecast.marginal_bler

        locked_bands = np.zeros((len(self.members), self.nbands), dtype=bool)
        r, b = np.nonzero(retry)
        locked_bands[self.sector[r], b] = True
        u, b = np.nonzero(ready)
        solo_groups = [(band, (ue,), (rank,), (0,)) for ue, band in zip(u, b) for rank in (1, 2, 3, 4)]
        score_args = offset_db, probe, history, retry, fixed_mcs, retry_bits, available_bits
        solo = self._choices(receiver, solo_groups, *score_args)
        solo_value = np.zeros_like(ready, dtype=float)
        solo_value[u, b] = solo.weights[:, 0].reshape(-1, 4).max(1)
        shared_groups, fallback, free = self._shared_candidates(ready, solo_value, retry, retry_rank, retry_port)
        shared = self._choices(receiver, shared_groups, *score_args)
        fallback += len(solo.bands)
        options = _Options(*(np.concatenate((getattr(solo, f.name), getattr(shared, f.name))) for f in fields(_Options)))

        bands = np.full(self.users, -1, dtype=int)
        ranks = np.zeros(self.users, dtype=int)
        ports = np.zeros(self.users, dtype=int)
        mcs = fixed_mcs.copy()
        pred = np.zeros((self.users, 2, 4), dtype=np.float32)
        floor = np.zeros(self.users, dtype=bool)
        rescue = np.zeros(self.users, dtype=bool)
        admissible = np.zeros(self.users, dtype=bool)

        present = options.ranks > 0
        keys = self.sector[options.users[:, 0]] * self.nbands + options.bands
        locked = present & has_retry[options.users]
        new = present & ~locked
        feasible = ((options.mcs >= 0) | ~new).all(1)
        solos_allowed = ~locked_bands[self.sector[solo.users[:, 0]], solo.bands]
        feasible[:len(solo.bands)] &= solos_allowed
        admissible[options.users[feasible[:, None] & new]] = True

        def commit(i):
            active = present[i]
            ids = options.users[i, active]
            bands[ids], ranks[ids], ports[ids] = options.bands[i], options.ranks[i, active], options.ports[i, active]
            mcs[ids], pred[ids], floor[ids] = options.mcs[i, active], options.prediction[i, active], options.probe[i, active]

        for i in fallback:
            commit(i)
        score = options.weights.sum(1)
        baseline = np.zeros(locked_bands.size)
        baseline[keys[fallback]] = score[fallback]
        score -= baseline[keys]
        viable = feasible & new.any(1) & (score > 0.)
        if options.probe.any():
            _, inverse = np.unique(np.column_stack((options.bands, options.users)), axis=0, return_inverse=True)
            count = options.probe.sum(1)
            cost = count * 8 + (options.ranks * options.probe).sum(1)
            best = np.full(len(inverse), np.inf)
            np.minimum.at(best, inverse[viable], cost[viable])
            viable &= cost == best[inverse]
        score[~viable] = -np.inf

        while np.isfinite(score).any():
            i = score.argmax()
            commit(i)
            same = (keys == keys[i]) & (options.users == options.users[i]).all(1)
            differences = options.ranks[same] != options.ranks[i]
            higher = differences & (options.ranks[same] > 1) & (differences.sum(1)[:, None] == 1)
            normal = (options.mcs[same] >= 0) & ~options.probe[same]
            selected = (options.ranks[i] == 1) & new[i] & higher.any(0) & ~(higher & normal).any(0)
            rescue[options.users[i, selected]] = True
            used = options.users[i, present[i]]
            score[(keys == keys[i]) | np.isin(options.users, used).any(1)] = -np.inf

        return PairGrant(bands, ranks, ports, pred, mcs, floor, rescue, free, admissible)
