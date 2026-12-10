"""Four-layer PF grants with individually assigned Type 1 DM-RS ports."""

from dataclasses import dataclass, fields
from itertools import combinations, product

import numpy as np

from .r19_pair_scheduler import PairGrant, PairScheduler


_MAX_USERS = 4
_SHARED_RANKS = {n: [r for r in product((1, 2), repeat=n) if sum(r) <= 4] for n in (2, 3, 4)}
_SOLO_RANKS = np.array([1, 2, 3, 4], dtype=int)
_SOLO_LAYER_MASK = (np.arange(4)[None, None, :] < _SOLO_RANKS[:, None, None]).astype(np.float32)
_OLDER_4 = np.array([[(state >> j) & 1 != 0 for j in range(4)] for state in range(16)], dtype=bool)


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


def _build_unlocked_template(size):
    idx_rows, rank_rows, port_rows = [], [], []
    shortlist = tuple(range(size))
    for count in range(2, size + 1):
        for new in combinations(shortlist, count):
            for choice in _SHARED_RANKS[count]:
                assignment = _allocate_ports(new, choice, {})
                if assignment is not None:
                    u_row = [size] * _MAX_USERS
                    r_row = [0] * _MAX_USERS
                    p_row = [0] * _MAX_USERS
                    u_row[:count] = new
                    r_row[:count] = choice
                    p_row[:count] = assignment
                    idx_rows.append(u_row)
                    rank_rows.append(r_row)
                    port_rows.append(p_row)
    return (np.asarray(idx_rows, dtype=int),
            np.asarray(rank_rows, dtype=int),
            np.asarray(port_rows, dtype=int))


_UNLOCKED_TEMPLATES = {n: _build_unlocked_template(n) for n in (2, 3, 4)}


def _empty_options():
    return _Options(
        np.empty(0, dtype=int),
        np.empty((0, _MAX_USERS), dtype=int),
        np.empty((0, _MAX_USERS), dtype=int),
        np.empty((0, _MAX_USERS), dtype=int),
        np.empty((0, _MAX_USERS, 2, 4), dtype=np.float32),
        np.empty((0, _MAX_USERS), dtype=int),
        np.empty((0, _MAX_USERS), dtype=bool),
        np.empty((0, _MAX_USERS), dtype=float),
    )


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
        self._cell_members = [m[m >= 0] for m in self.members]
        self._pack_shared_key = (self.users + 1 <= 1024) and (self.nbands <= 128)
        self._cache_stamp = None
        self._solo_states = {}
        self._solo_sinr = {}
        self._solo_link = {}
        self._shared_states = {}
        self._shared_sinr = {}
        self._init_chase()

    def _ensure_cache(self, receiver):
        predictor = receiver.mu_prediction
        epoch = getattr(predictor, "epoch", None)
        if epoch is None:
            self._cache_stamp = None
            return False
        stamp = (predictor, epoch)
        if self._cache_stamp != stamp:
            self._cache_stamp = stamp
            self._solo_states.clear()
            self._solo_sinr.clear()
            self._solo_link.clear()
            self._shared_states.clear()
            self._shared_sinr.clear()
        return True

    def _shared_keys(self, bands, users, ranks):
        if self._pack_shared_key:
            u_off = (users + 1).astype(np.int64)
            k = (((((((((bands.astype(np.int64) << 10) | u_off[:, 0]) << 10) | u_off[:, 1]) << 10
                      | u_off[:, 2]) << 10 | u_off[:, 3]) << 3 | ranks[:, 0]) << 3
                   | ranks[:, 1]) << 3 | ranks[:, 2]) << 3 | ranks[:, 3]
            return k.tolist()
        return [
            (int(bands[i]), int(users[i, 0]), int(users[i, 1]), int(users[i, 2]), int(users[i, 3]),
             int(ranks[i, 0]), int(ranks[i, 1]), int(ranks[i, 2]), int(ranks[i, 3]))
            for i in range(len(bands))
        ]

    def _eval_shared_sinr(self, predictor, bands, users, ranks):
        n = len(bands)
        if n == 0:
            return np.zeros((0, _MAX_USERS, 2, 4), dtype=np.float32)
        keys = self._shared_keys(bands, users, ranks)
        use_aging = bool(getattr(predictor, "use_aging", False))
        has_states = (use_aging and hasattr(predictor, "evaluate_group_states")
                      and hasattr(predictor, "mix_group_rates"))

        if has_states:
            states_cache = self._shared_states
            sinr_cache = self._shared_sinr
            miss_pos = []
            miss_keys = []
            miss_seen = set()
            for i, k in enumerate(keys):
                if k not in states_cache and k not in miss_seen:
                    miss_seen.add(k)
                    miss_pos.append(i)
                    miss_keys.append(k)
            if miss_pos:
                mp = np.asarray(miss_pos, dtype=int)
                computed = predictor.evaluate_group_states(users[mp], ranks[mp], bands[mp])
                for k, arr in zip(miss_keys, computed):
                    states_cache[k] = arr

            cur_coh = np.where(ranks > 0, predictor.coherence[users.clip(min=0), bands[:, None]], 1.)
            if predictor.coherence.dtype == np.float32:
                coh_u32 = cur_coh.astype(np.float32).view(np.uint32)
                c0 = ((coh_u32[:, 0].astype(np.uint64) << 32) | coh_u32[:, 1]).tolist()
                c1 = ((coh_u32[:, 2].astype(np.uint64) << 32) | coh_u32[:, 3]).tolist()
                tags = list(zip(c0, c1))
            else:
                tags = [tuple(row) for row in cur_coh.view(np.uint64).tolist()]

            mix_pos = []
            mix_keys = []
            mix_tags = []
            mix_seen = set()
            for i, k in enumerate(keys):
                tag = tags[i]
                cached = sinr_cache.get(k)
                if cached is None or cached[0] != tag:
                    if k not in mix_seen:
                        mix_seen.add(k)
                        mix_pos.append(i)
                        mix_keys.append(k)
                        mix_tags.append(tag)
            if mix_pos:
                n_mix = len(mix_pos)
                mp = np.asarray(mix_pos, dtype=int)
                mix_ranks = ranks[mp]
                mix_w = cur_coh[mp].astype(np.float64)
                n_states = np.fromiter((states_cache[k].shape[0] for k in mix_keys), dtype=int, count=n_mix)
                rates = np.zeros((n_mix, 2, 4), dtype=np.float64)
                for ns in (2, 4, 8, 16):
                    loc = np.flatnonzero(n_states == ns)
                    if not loc.size:
                        continue
                    s_blk = np.stack([states_cache[mix_keys[j]] for j in loc])
                    w_blk = mix_w[loc]
                    r_blk = np.zeros((len(loc), 2, 4), dtype=np.float64)
                    for state in range(ns):
                        sw = np.where(_OLDER_4[state], 1. - w_blk, w_blk).prod(axis=1)
                        act = sw != 0.0
                        if act.any():
                            r_blk[act] += sw[act, None, None] * s_blk[act, state]
                    rates[loc] = r_blk
                vals = predictor.mix_group_rates(rates)
                mixed_out = np.zeros((n_mix, _MAX_USERS, 2, 4), dtype=np.float32)
                m_rows, m_owners, m_layer = np.nonzero(np.arange(4) < mix_ranks[..., None])
                m_stream = (mix_ranks.cumsum(1) - mix_ranks)[m_rows, m_owners] + m_layer
                mixed_out[m_rows, m_owners, :, m_layer] = vals[m_rows, :, m_stream]
                for j, (k, tag) in enumerate(zip(mix_keys, mix_tags)):
                    sinr_cache[k] = (tag, mixed_out[j])

            return np.stack([sinr_cache[k][1] for k in keys])

        sinr_cache = self._shared_sinr
        if use_aging:
            cur_coh = np.where(ranks > 0, predictor.coherence[users.clip(min=0), bands[:, None]], 1.)
            if predictor.coherence.dtype == np.float32:
                coh_u32 = cur_coh.astype(np.float32).view(np.uint32)
                c0 = ((coh_u32[:, 0].astype(np.uint64) << 32) | coh_u32[:, 1]).tolist()
                c1 = ((coh_u32[:, 2].astype(np.uint64) << 32) | coh_u32[:, 3]).tolist()
                tags = list(zip(c0, c1))
            else:
                tags = [tuple(row) for row in cur_coh.view(np.uint64).tolist()]
        else:
            tags = None

        miss_pos = []
        miss_keys = []
        miss_tags = []
        miss_seen = set()
        for i, k in enumerate(keys):
            tag = None if tags is None else tags[i]
            cached = sinr_cache.get(k)
            if cached is None or cached[0] != tag:
                if k not in miss_seen:
                    miss_seen.add(k)
                    miss_pos.append(i)
                    miss_keys.append(k)
                    miss_tags.append(tag)
        if miss_pos:
            mp = np.asarray(miss_pos, dtype=int)
            computed = predictor.evaluate_groups(users[mp], ranks[mp], bands[mp])
            for j, (k, tag) in enumerate(zip(miss_keys, miss_tags)):
                sinr_cache[k] = (tag, computed[j])
        return np.stack([sinr_cache[k][1] for k in keys])

    def _solo_choices(self, receiver, u, b, offsets, probe, history, available_bits, use_cache):
        n_ub = len(u)
        if n_ub == 0:
            return _empty_options()
        n_solo = 4 * n_ub
        bands = np.repeat(b, 4)
        users = np.full((n_solo, _MAX_USERS), -1, dtype=int)
        users[:, 0] = np.repeat(u, 4)
        ranks = np.zeros((n_solo, _MAX_USERS), dtype=int)
        ranks[:, 0] = np.tile(_SOLO_RANKS, n_ub)
        ports = np.zeros((n_solo, _MAX_USERS), dtype=int)
        if not use_cache:
            empty_retry = np.zeros((self.users, self.nbands), dtype=bool)
            fixed_mcs = np.full(self.users, -1, dtype=int)
            return self._choices_arrays(
                receiver, bands, users, ranks, ports, offsets, probe, history,
                empty_retry, fixed_mcs, None, available_bits, use_cache=False)

        predictor = receiver.mu_prediction
        use_aging = bool(getattr(predictor, "use_aging", False))
        has_states = (use_aging and hasattr(predictor, "evaluate_group_states")
                      and hasattr(predictor, "mix_group_rates"))
        u_list = u.tolist()
        b_list = b.tolist()
        ub_keys = list(zip(u_list, b_list))

        if has_states:
            states_cache = self._solo_states
            sinr_cache = self._solo_sinr
            miss_idx = [i for i, k in enumerate(ub_keys) if k not in states_cache]
            if miss_idx:
                mi = np.asarray(miss_idx, dtype=int)
                nm = len(mi)
                mb = np.repeat(b[mi], 4)
                mu = np.full((4 * nm, _MAX_USERS), -1, dtype=int)
                mu[:, 0] = np.repeat(u[mi], 4)
                mr = np.zeros((4 * nm, _MAX_USERS), dtype=int)
                mr[:, 0] = np.tile(_SOLO_RANKS, nm)
                got = predictor.evaluate_group_states(mu, mr, mb)
                for j, idx in enumerate(miss_idx):
                    states_cache[ub_keys[idx]] = np.stack(got[4 * j:4 * j + 4])

            cohs = predictor.coherence[u, b].tolist()
            mix_idx = [i for i, k in enumerate(ub_keys)
                       if (k not in sinr_cache or sinr_cache[k][0] != cohs[i])]
            if mix_idx:
                s_blk = np.stack([states_cache[ub_keys[i]] for i in mix_idx])
                w0 = np.asarray([cohs[i] for i in mix_idx], dtype=np.float64)
                w1 = 1. - w0
                rate = np.zeros((len(mix_idx), 4, 2, 4), dtype=np.float64)
                act0 = w0 != 0.0
                if act0.any():
                    rate[act0] += w0[act0, None, None, None] * s_blk[act0, :, 0]
                act1 = w1 != 0.0
                if act1.any():
                    rate[act1] += w1[act1, None, None, None] * s_blk[act1, :, 1]
                vals = predictor.mix_group_rates(rate.reshape(-1, 2, 4)).reshape(len(mix_idx), 4, 2, 4)
                vals *= _SOLO_LAYER_MASK
                for j, i in enumerate(mix_idx):
                    sinr_cache[ub_keys[i]] = (cohs[i], vals[j])
        else:
            sinr_cache = self._solo_sinr
            cohs = predictor.coherence[u, b].tolist() if use_aging else [1.0] * n_ub
            miss_idx = [i for i, k in enumerate(ub_keys)
                        if (k not in sinr_cache or sinr_cache[k][0] != cohs[i])]
            if miss_idx:
                mi = np.asarray(miss_idx, dtype=int)
                nm = len(mi)
                mb = np.repeat(b[mi], 4)
                mu = np.full((4 * nm, _MAX_USERS), -1, dtype=int)
                mu[:, 0] = np.repeat(u[mi], 4)
                mr = np.zeros((4 * nm, _MAX_USERS), dtype=int)
                mr[:, 0] = np.tile(_SOLO_RANKS, nm)
                got = predictor.evaluate_groups(mu, mr, mb)[:, 0].reshape(nm, 4, 2, 4)
                for j, i in enumerate(miss_idx):
                    sinr_cache[ub_keys[i]] = (cohs[i], got[j].copy())

        sinr = np.zeros((n_solo, _MAX_USERS, 2, 4), dtype=np.float32)
        sinr_0 = np.stack([sinr_cache[k][1] for k in ub_keys])
        sinr[:, 0] = sinr_0.reshape(n_solo, 2, 4)

        offsets_arr = np.asarray(offsets)
        probe_arr = None if probe is None else np.asarray(probe)
        link_cache = self._solo_link
        link_keys = [None] * n_ub
        link_miss = []
        is_2d_off = offsets_arr.ndim == 2
        for i, k in enumerate(ub_keys):
            ui = u_list[i]
            off_k = tuple(offsets_arr[ui, :4].tolist()) if is_2d_off else float(offsets_arr[ui])
            pr_k = None if probe_arr is None else bool(probe_arr[ui])
            lk = (sinr_cache[k][0], off_k, pr_k)
            link_keys[i] = lk
            entry = link_cache.get(k)
            if entry is None or entry[0] != lk:
                link_miss.append(i)

        if link_miss:
            mi = np.asarray(link_miss, dtype=int)
            nm = len(mi)
            x_m = sinr_0[mi].reshape(4 * nm, 2, 4)
            b_m = np.repeat(b[mi], 4)
            r_m = np.tile(_SOLO_RANKS, nm)
            u_m = np.repeat(u[mi], 4)
            off_m = offsets_arr[u_m, r_m - 1] if is_2d_off else offsets_arr[u_m]
            pr_m = None if probe_arr is None else probe_arr[u_m]
            c_m, f_m, p_m = self.link.select_with_prob(x_m, b_m, r_m, off_m, floor_probe=pr_m)
            c_m = c_m.reshape(nm, 4)
            f_m = f_m.reshape(nm, 4)
            p_m = p_m.reshape(nm, 4)
            for j, i in enumerate(link_miss):
                link_cache[ub_keys[i]] = (link_keys[i], c_m[j].copy(), f_m[j].copy(), p_m[j].copy())

        mcs_0 = np.empty((n_ub, 4), dtype=int)
        floor_0 = np.empty((n_ub, 4), dtype=bool)
        p_0 = np.empty((n_ub, 4), dtype=float)
        for i, k in enumerate(ub_keys):
            _, ci, fi, pi = link_cache[k]
            mcs_0[i] = ci
            floor_0[i] = fi
            p_0[i] = pi

        mcs_flat = mcs_0.reshape(n_solo)
        floor_flat = floor_0.reshape(n_solo)
        p_flat = p_0.reshape(n_solo)

        mcs = np.full((n_solo, _MAX_USERS), -1, dtype=int)
        floor = np.zeros((n_solo, _MAX_USERS), dtype=bool)
        weight = np.zeros((n_solo, _MAX_USERS), dtype=float)
        mcs[:, 0] = mcs_flat
        floor[:, 0] = floor_flat
        sent = mcs_flat >= 0
        if sent.any():
            sb = bands[sent]
            sr = ranks[sent, 0]
            su = users[sent, 0]
            scol = mcs_flat[sent] - self.link.min_mcs
            bits = self.link.tbs[sb, sr - 1, scol]
            if available_bits is not None:
                bits = np.minimum(bits, available_bits[su])
            weight[sent, 0] = bits * (1. - p_flat[sent]) / history[su]
        return _Options(bands, users, ranks, ports, sinr, mcs, floor, weight)

    def _choices_arrays(self, receiver, bands, users, ranks, ports, offsets, probe, history, retry, fixed_mcs,
                        retry_bits, available_bits, *, use_cache=False):
        n = len(bands)
        if n == 0:
            return _empty_options()
        mcs = np.full_like(users, -1)
        floor = np.zeros_like(users, dtype=bool)
        weight = np.zeros_like(users, dtype=float)
        if use_cache:
            sinr = self._eval_shared_sinr(receiver.mu_prediction, bands, users, ranks)
        else:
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
            choice, is_floor, p_all = self.link.select_with_prob(x, b, r, offset[new], floor_probe=probe_mask)
            mcs[i, j], floor[i, j] = choice, is_floor
            sent = choice >= 0
            if sent.any():
                s, t, u_s = i[sent], j[sent], u[sent]
                b_s, r_s, col = b[sent], r[sent], choice[sent] - self.link.min_mcs
                bits = self.link.tbs[b_s, r_s - 1, col]
                if available_bits is not None:
                    bits = np.minimum(bits, available_bits[u_s])
                weight[s, t] = bits * (1. - p_all[sent]) / history[u_s]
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

    def _choices(self, receiver, groups, offsets, probe, history, retry, fixed_mcs, retry_bits, available_bits):
        bands = np.asarray([group[0] for group in groups], dtype=int)
        users = np.full((len(groups), _MAX_USERS), -1, dtype=int)
        ranks = np.zeros_like(users)
        ports = np.zeros_like(users)
        for i, (_, u, r, p) in enumerate(groups):
            users[i, :len(u)], ranks[i, :len(u)], ports[i, :len(u)] = u, r, p
        return self._choices_arrays(
            receiver, bands, users, ranks, ports, offsets, probe, history, retry, fixed_mcs,
            retry_bits, available_bits, use_cache=False)

    def _shared_candidates(self, ready, solo_value, retry, ranks, ports):
        band_blocks, user_blocks, rank_blocks, port_blocks = [], [], [], []
        fallback = []
        total = 0
        free = np.zeros(self.users, dtype=bool)
        for members in self._cell_members:
            if not members.size:
                continue
            cell_retry = retry[members]
            cell_ready = ready[members]
            for band in range(self.nbands):
                committed = np.sort(members[cell_retry[:, band]])
                n_comm = len(committed)
                if n_comm == 0:
                    fresh = members[cell_ready[:, band]]
                    if not fresh.size:
                        continue
                    free[fresh] = True
                    if fresh.size < 2:
                        continue
                    if fresh.size > _MAX_USERS:
                        order = np.lexsort((fresh, -solo_value[fresh, band]))
                        shortlist = np.sort(fresh[order[:_MAX_USERS]])
                    else:
                        shortlist = np.sort(fresh)
                    size = len(shortlist)
                    idx_t, rank_t, port_t = _UNLOCKED_TEMPLATES[size]
                    sl = np.empty(size + 1, dtype=int)
                    sl[:size] = shortlist
                    sl[size] = -1
                    m_blk = len(idx_t)
                    band_blocks.append(np.full(m_blk, band, dtype=int))
                    user_blocks.append(sl[idx_t])
                    rank_blocks.append(rank_t)
                    port_blocks.append(port_t)
                    total += m_blk
                    continue

                locked = {u: ports[u] for u in committed}
                loc_u, loc_r, loc_p = [], [], []
                fallback.append(total)
                u0 = [-1] * _MAX_USERS
                r0 = [0] * _MAX_USERS
                p0 = [0] * _MAX_USERS
                u0[:n_comm] = committed.tolist()
                r0[:n_comm] = ranks[committed].tolist()
                p0[:n_comm] = ports[committed].tolist()
                loc_u.append(u0)
                loc_r.append(r0)
                loc_p.append(p0)

                capacity = 4 - int(ranks[committed].sum())
                if capacity and not np.any(ranks[committed] > 2):
                    fresh = members[cell_ready[:, band]]
                    order = np.lexsort((fresh, -solo_value[fresh, band]))
                    shortlist = np.sort(fresh[order[:_MAX_USERS]])
                    free[shortlist] = True
                    for count in range(1, min(capacity, len(shortlist)) + 1):
                        for new in combinations(shortlist, count):
                            u_tup = tuple(sorted((*committed, *new)))
                            nu = len(u_tup)
                            for choice in _SHARED_RANKS[nu]:
                                if any(rank != ranks[u] for u, rank in zip(u_tup, choice) if u in locked):
                                    continue
                                assignment = _allocate_ports(u_tup, choice, locked)
                                if assignment is not None:
                                    ur = [-1] * _MAX_USERS
                                    rr = [0] * _MAX_USERS
                                    pr = [0] * _MAX_USERS
                                    ur[:nu] = u_tup
                                    rr[:nu] = choice
                                    pr[:nu] = assignment
                                    loc_u.append(ur)
                                    loc_r.append(rr)
                                    loc_p.append(pr)

                m_blk = len(loc_u)
                band_blocks.append(np.full(m_blk, band, dtype=int))
                user_blocks.append(np.asarray(loc_u, dtype=int))
                rank_blocks.append(np.asarray(loc_r, dtype=int))
                port_blocks.append(np.asarray(loc_p, dtype=int))
                total += m_blk

        if total == 0:
            return (np.empty(0, dtype=int),
                    np.empty((0, _MAX_USERS), dtype=int),
                    np.empty((0, _MAX_USERS), dtype=int),
                    np.empty((0, _MAX_USERS), dtype=int),
                    np.empty(0, dtype=int),
                    free)
        return (np.concatenate(band_blocks),
                np.concatenate(user_blocks, axis=0),
                np.concatenate(rank_blocks, axis=0),
                np.concatenate(port_blocks, axis=0),
                np.asarray(fallback, dtype=int),
                free)

    def allocate(self, receiver, history, eligible, retry, retry_rank, retry_port, offset_db, probe,
                 *, scheduled_retries=(), available_bits=None):
        use_cache = self._ensure_cache(receiver)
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
        solo = self._solo_choices(receiver, u, b, offset_db, probe, history, available_bits, use_cache)
        solo_value = np.zeros_like(ready, dtype=float)
        if len(u):
            solo_value[u, b] = solo.weights[:, 0].reshape(-1, 4).max(1)
        s_bands, s_users, s_ranks, s_ports, fallback, free = self._shared_candidates(
            ready, solo_value, retry, retry_rank, retry_port)
        shared = self._choices_arrays(
            receiver, s_bands, s_users, s_ranks, s_ports,
            offset_db, probe, history, retry, fixed_mcs, retry_bits, available_bits, use_cache=use_cache)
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

        if not len(options.bands):
            return PairGrant(bands, ranks, ports, pred, mcs, floor, rescue, free, admissible)

        present = options.ranks > 0
        keys = self.sector[options.users[:, 0]] * self.nbands + options.bands
        locked = present & has_retry[options.users]
        new = present & ~locked
        feasible = ((options.mcs >= 0) | ~new).all(1)
        if len(solo.bands):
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
            if self.users + 1 <= 4096 and self.nbands <= 32768:
                u_off = (options.users + 1).astype(np.int64)
                probe_keys = (((((options.bands.astype(np.int64) << 12) | u_off[:, 0]) << 12
                                | u_off[:, 1]) << 12 | u_off[:, 2]) << 12 | u_off[:, 3])
                _, inverse = np.unique(probe_keys, return_inverse=True)
            else:
                _, inverse = np.unique(np.column_stack((options.bands, options.users)), axis=0, return_inverse=True)
            count = options.probe.sum(1)
            cost = count * 8 + (options.ranks * options.probe).sum(1)
            best = np.full(len(inverse), np.inf)
            np.minimum.at(best, inverse[viable], cost[viable])
            viable &= cost == best[inverse]
        score[~viable] = -np.inf

        opt_cells = keys // self.nbands
        order = np.argsort(opt_cells, kind="stable")
        counts = np.bincount(opt_cells, minlength=len(self.members))
        starts = np.empty(len(counts) + 1, dtype=int)
        starts[0] = 0
        np.cumsum(counts, out=starts[1:])
        for cell in range(len(self.members)):
            lo, hi = starts[cell], starts[cell + 1]
            if lo == hi:
                continue
            idx = order[lo:hi]
            c_score = score[idx]
            if not np.isfinite(c_score).any():
                continue
            c_keys = keys[idx]
            c_users = options.users[idx]
            c_ranks = options.ranks[idx]
            c_mcs = options.mcs[idx]
            c_probe = options.probe[idx]
            c_present = present[idx]
            c_new = new[idx]
            while True:
                loc = int(c_score.argmax())
                if not np.isfinite(c_score[loc]):
                    break
                commit(idx[loc])
                r_loc = c_ranks[loc]
                u_loc = c_users[loc]
                k_loc = c_keys[loc]
                if ((r_loc == 1) & c_new[loc]).any():
                    same = ((c_keys == k_loc)
                            & (c_users[:, 0] == u_loc[0])
                            & (c_users[:, 1] == u_loc[1])
                            & (c_users[:, 2] == u_loc[2])
                            & (c_users[:, 3] == u_loc[3]))
                    differences = c_ranks[same] != r_loc
                    higher = differences & (c_ranks[same] > 1) & (differences.sum(1)[:, None] == 1)
                    normal = (c_mcs[same] >= 0) & ~c_probe[same]
                    selected = (r_loc == 1) & c_new[loc] & higher.any(0) & ~(higher & normal).any(0)
                    rescue[u_loc[selected]] = True
                used = u_loc[c_present[loc]]
                conflict = c_keys == k_loc
                for u_used in used:
                    conflict |= ((c_users[:, 0] == u_used)
                                 | (c_users[:, 1] == u_used)
                                 | (c_users[:, 2] == u_used)
                                 | (c_users[:, 3] == u_used))
                c_score[conflict] = -np.inf

        return PairGrant(bands, ranks, ports, pred, mcs, floor, rescue, free, admissible)
