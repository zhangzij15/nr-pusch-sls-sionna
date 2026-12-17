"""Four-layer PF grants with individually assigned Type 1 DM-RS ports."""

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

from .r19_dmrs import DOUBLE_GRANT_MASK
from .r19_pair_scheduler import (
    PairGrant,
    PairScheduler,
    _olla_scale,
    _validate_floor_probe,
    _validate_olla_offsets,
)


_MAX_USERS = 4
_RANK1_PORT_ORDER = (0, 2, 1, 3, 4, 6, 5, 7)
_SHARED_RANKS = {n: [r for r in product((1, 2, 3), repeat=n) if sum(r) <= 4] for n in (2, 3, 4)}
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
    """Preserve retry pilot sets and give fresh grants disjoint physical ports."""
    ports = [locked.get(ue, -1) for ue in users]
    mask = 0
    for tag, rank in zip(ports, ranks):
        if tag < 0:
            continue
        fixed = DOUBLE_GRANT_MASK[rank].get(tag)
        if fixed is None or mask & fixed:
            return None
        mask |= fixed
    for i in sorted(range(len(users)), key=lambda j: -ranks[j]):
        if ports[i] >= 0:
            continue
        options = DOUBLE_GRANT_MASK[ranks[i]]
        candidates = _RANK1_PORT_ORDER if ranks[i] == 1 else options
        tag = next((p for p in candidates if not mask & options[p]), None)
        if tag is None:
            return None
        ports[i] = tag
        mask |= options[tag]
    return tuple(ports)


def _rank_batches(ranked):
    """Partition solo-PF-ordered fresh UEs into <=4-UE batches without a singleton tail."""
    n = len(ranked)
    if n > _MAX_USERS and n % _MAX_USERS == 1:
        batches = [np.sort(ranked[j:j + _MAX_USERS]) for j in range(0, n - 5, _MAX_USERS)]
        batches.append(np.sort(ranked[-5:-2]))
        batches.append(np.sort(ranked[-2:]))
        return batches
    return [np.sort(ranked[j:j + _MAX_USERS]) for j in range(0, n, _MAX_USERS)]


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

    Each band evaluates groups of up to four fresh users in solo-PF order.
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
        self._cache_pred = None
        self._cache_epoch = None
        self._cache_cov_ver = None
        self._cache_cov_obj = None
        self._cache_cov_source_id = None
        self._cache_user_epoch = None

        # Direct fixed-size solo caches indexed by [user, band].
        ub = (self.users, self.nbands)
        self._solo_states_arr = None
        self._solo_states_valid = np.zeros(ub, dtype=bool)
        self._solo_sinr_arr = np.zeros((*ub, 4, 2, 4), dtype=np.float32)
        self._solo_sinr_coh = np.full(ub, -1.0, dtype=np.float64)
        self._solo_mcs_arr = np.full((*ub, 4), -1, dtype=np.int32)
        self._solo_floor_arr = np.zeros((*ub, 4), dtype=bool)
        self._solo_prob_arr = np.zeros((*ub, 4), dtype=np.float64)
        self._solo_link_coh = np.full(ub, -1.0, dtype=np.float64)
        self._solo_link_off = np.full((*ub, 4), np.nan, dtype=np.float64)
        self._solo_link_probe = np.full(ub, -1, dtype=np.int8)

        # Contiguous shared-candidate cache pools (key -> slot id).
        self._shared_slot = {}
        self._shared_keys_list = []
        self._shared_size = 0
        self._shared_cap = 0
        self._shared_sinr_buf = None
        self._shared_sinr_valid = None
        self._shared_slot_alive = None
        self._shared_coh_buf = None
        self._shared_meta_band = None
        self._shared_meta_users = None
        self._shared_st_ns = None
        self._shared_st_pos = None
        self._shared_st_buf = {2: None, 4: None, 8: None, 16: None}
        self._shared_st_size = {2: 0, 4: 0, 8: 0, 16: 0}
        self._init_chase()

    def _clear_shared_caches(self):
        sz = self._shared_size
        if sz > 0:
            self._shared_slot_alive[:sz] = False
            self._shared_sinr_valid[:sz] = False
            self._shared_st_ns[:sz] = 0
            self._shared_st_pos[:sz] = 0
        self._shared_slot.clear()
        self._shared_keys_list.clear()
        self._shared_size = 0
        for ns in (2, 4, 8, 16):
            self._shared_st_size[ns] = 0

    def _compact_shared_caches(self):
        sz = self._shared_size
        keep = np.flatnonzero(self._shared_slot_alive[:sz])
        n_keep = len(keep)
        if n_keep == 0:
            self._clear_shared_caches()
            return
        self._shared_sinr_buf[:n_keep] = self._shared_sinr_buf[keep]
        self._shared_sinr_valid[:n_keep] = self._shared_sinr_valid[keep]
        self._shared_slot_alive[:n_keep] = True
        self._shared_slot_alive[n_keep:sz] = False
        self._shared_sinr_valid[n_keep:sz] = False
        self._shared_coh_buf[:n_keep] = self._shared_coh_buf[keep]
        self._shared_meta_band[:n_keep] = self._shared_meta_band[keep]
        self._shared_meta_users[:n_keep] = self._shared_meta_users[keep]
        old_ns = self._shared_st_ns[keep]
        old_pos = self._shared_st_pos[keep]
        self._shared_st_ns[:n_keep] = old_ns
        self._shared_st_ns[n_keep:sz] = 0
        self._shared_st_pos[:sz] = 0
        for ns in (2, 4, 8, 16):
            loc = np.flatnonzero(old_ns == ns)
            k_ns = len(loc)
            if k_ns:
                buf = self._shared_st_buf[ns]
                buf[:k_ns] = buf[old_pos[loc]]
                self._shared_st_pos[loc] = np.arange(k_ns, dtype=np.int32)
            self._shared_st_size[ns] = k_ns
        old_keys = self._shared_keys_list
        new_keys = [old_keys[sid] for sid in keep.tolist()]
        self._shared_keys_list = new_keys
        self._shared_slot = {k: sid for sid, k in enumerate(new_keys)}
        self._shared_size = n_keep

    def _clear_all_caches(self):
        self._solo_states_valid.fill(False)
        self._solo_sinr_coh.fill(-1.0)
        self._solo_link_coh.fill(-1.0)
        self._clear_shared_caches()

    def _invalidate_dirty(self, dirty_ub):
        self._solo_states_valid[dirty_ub] = False
        self._solo_sinr_coh[dirty_ub] = -1.0
        self._solo_link_coh[dirty_ub] = -1.0
        sz = self._shared_size
        if sz > 0:
            su = self._shared_meta_users[:sz]
            sb = self._shared_meta_band[:sz]
            alive = self._shared_slot_alive[:sz]
            hit = alive & ((su >= 0) & dirty_ub[su.clip(min=0), sb[:, None]]).any(axis=1)
            if hit.any():
                if np.array_equal(hit, alive):
                    self._clear_shared_caches()
                else:
                    slot_map = self._shared_slot
                    keys_list = self._shared_keys_list
                    for sid in np.flatnonzero(hit):
                        slot_map.pop(keys_list[sid], None)
                    self._shared_slot_alive[:sz][hit] = False
                    self._shared_sinr_valid[:sz][hit] = False
                    if len(slot_map) == 0 or sz > 2 * max(len(slot_map), 1024):
                        self._compact_shared_caches()

    def _ensure_cache(self, receiver):
        predictor = receiver.mu_prediction
        epoch = getattr(predictor, "epoch", None)
        if epoch is None:
            self._cache_pred = None
            self._cache_epoch = None
            self._cache_cov_obj = None
            self._cache_cov_source_id = None
            self._cache_cov_ver = None
            self._cache_user_epoch = None
            return False
        if self._cache_pred is not predictor:
            self._clear_all_caches()
            self._cache_pred = predictor
            self._cache_epoch = epoch
            ue = getattr(predictor, "user_epoch", None)
            self._cache_user_epoch = None if ue is None else np.asarray(ue, dtype=np.int64).copy()
            cov = getattr(predictor, "covariance", None)
            self._cache_cov_obj = cov
            self._cache_cov_source_id = getattr(cov, "source_id", None)
            cbv = getattr(cov, "cb_version", None)
            self._cache_cov_ver = None if cbv is None else np.asarray(cbv, dtype=np.int64).copy()
            return True
        cov = getattr(predictor, "covariance", None)
        if self._cache_epoch == epoch and cov is self._cache_cov_obj:
            return True

        ue = getattr(predictor, "user_epoch", None)
        cbv = getattr(cov, "cb_version", None)
        cbv = None if cbv is None else np.asarray(cbv, dtype=np.int64)
        if ue is None or self._cache_user_epoch is None:
            self._clear_all_caches()
        else:
            dirty_ub = (ue != self._cache_user_epoch)
            n_cells = len(self.members)
            cov_src = getattr(cov, "source_id", None)
            same_cov_source = (cov_src is not None and cov_src == self._cache_cov_source_id)
            if (same_cov_source and cbv is not None and self._cache_cov_ver is not None
                    and cbv.shape == self._cache_cov_ver.shape == (n_cells, self.nbands)):
                dirty_cb = (cbv != self._cache_cov_ver)
            elif cov is self._cache_cov_obj:
                dirty_cb = np.zeros((n_cells, self.nbands), dtype=bool)
            else:
                dirty_cb = np.ones((n_cells, self.nbands), dtype=bool)
            if dirty_cb.any():
                dirty_ub = dirty_ub | dirty_cb[self.sector]
            if dirty_ub.all():
                self._clear_all_caches()
            elif dirty_ub.any():
                self._invalidate_dirty(dirty_ub)
        self._cache_epoch = epoch
        self._cache_user_epoch = None if ue is None else np.asarray(ue, dtype=np.int64).copy()
        self._cache_cov_obj = cov
        self._cache_cov_source_id = getattr(cov, "source_id", None)
        self._cache_cov_ver = None if cbv is None else np.asarray(cbv, dtype=np.int64).copy()
        return True

    def _grow_shared_slots(self, need_total):
        if need_total <= self._shared_cap:
            return
        new_cap = max(2048, need_total) if self._shared_cap == 0 else max(need_total, self._shared_cap * 2)
        sinr_new = np.empty((new_cap, _MAX_USERS, 2, 4), dtype=np.float32)
        valid_new = np.zeros(new_cap, dtype=bool)
        alive_new = np.zeros(new_cap, dtype=bool)
        coh_new = np.full((new_cap, _MAX_USERS), np.nan, dtype=np.float64)
        band_new = np.empty(new_cap, dtype=np.int32)
        users_new = np.empty((new_cap, _MAX_USERS), dtype=np.int32)
        st_ns_new = np.zeros(new_cap, dtype=np.int8)
        st_pos_new = np.zeros(new_cap, dtype=np.int32)
        sz = self._shared_size
        if sz:
            sinr_new[:sz] = self._shared_sinr_buf[:sz]
            valid_new[:sz] = self._shared_sinr_valid[:sz]
            alive_new[:sz] = self._shared_slot_alive[:sz]
            coh_new[:sz] = self._shared_coh_buf[:sz]
            band_new[:sz] = self._shared_meta_band[:sz]
            users_new[:sz] = self._shared_meta_users[:sz]
            st_ns_new[:sz] = self._shared_st_ns[:sz]
            st_pos_new[:sz] = self._shared_st_pos[:sz]
        self._shared_sinr_buf = sinr_new
        self._shared_sinr_valid = valid_new
        self._shared_slot_alive = alive_new
        self._shared_coh_buf = coh_new
        self._shared_meta_band = band_new
        self._shared_meta_users = users_new
        self._shared_st_ns = st_ns_new
        self._shared_st_pos = st_pos_new
        self._shared_cap = new_cap

    def _append_state_pool(self, ns, arrays):
        count = len(arrays)
        start = self._shared_st_size[ns]
        end = start + count
        buf = self._shared_st_buf[ns]
        if buf is None or end > buf.shape[0]:
            new_cap = max(512, end) if buf is None else max(end, buf.shape[0] * 2)
            new_buf = np.empty((new_cap, ns, 2, 4), dtype=np.float64)
            if start:
                new_buf[:start] = buf[:start]
            buf = new_buf
            self._shared_st_buf[ns] = buf
        buf[start:end] = np.stack(arrays, axis=0)
        self._shared_st_size[ns] = end
        return start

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

        slot_map = self._shared_slot
        sids = np.fromiter((slot_map.get(k, -1) for k in keys), dtype=np.intp, count=n)

        if has_states:
            miss_mask = sids < 0
            if miss_mask.any():
                miss_idx_all = np.flatnonzero(miss_mask)
                miss_pos = []
                miss_keys = []
                miss_seen = {}
                for i in miss_idx_all.tolist():
                    k = keys[i]
                    local = miss_seen.get(k)
                    if local is None:
                        local = len(miss_pos)
                        miss_seen[k] = local
                        miss_pos.append(i)
                        miss_keys.append(k)
                    sids[i] = -1 - local
                n_miss = len(miss_pos)
                mp = np.asarray(miss_pos, dtype=int)
                computed = predictor.evaluate_group_states(users[mp], ranks[mp], bands[mp])
                start = self._shared_size
                end = start + n_miss
                self._grow_shared_slots(end)
                self._shared_meta_band[start:end] = bands[mp]
                self._shared_meta_users[start:end] = users[mp]
                self._shared_slot_alive[start:end] = True
                self._shared_sinr_valid[start:end] = False
                # Group newly computed state arrays by ns in (2, 4, 8, 16)
                by_ns = {2: [], 4: [], 8: [], 16: []}
                for local, (k, arr) in enumerate(zip(miss_keys, computed)):
                    sid = start + local
                    slot_map[k] = sid
                    self._shared_keys_list.append(k)
                    ns = arr.shape[0]
                    by_ns[ns].append((sid, arr))
                for ns, items in by_ns.items():
                    if not items:
                        continue
                    pool_start = self._append_state_pool(ns, [a for _, a in items])
                    for offset, (sid, _) in enumerate(items):
                        self._shared_st_ns[sid] = ns
                        self._shared_st_pos[sid] = pool_start + offset
                self._shared_size = end
                neg = sids < 0
                sids[neg] = start + (-1 - sids[neg])

            cur_coh = np.where(ranks > 0, predictor.coherence[users.clip(min=0), bands[:, None]], 1.0).astype(
                np.float64, copy=False)
            need_mix = (~self._shared_sinr_valid[sids]) | (self._shared_coh_buf[sids] != cur_coh).any(axis=1)
            if need_mix.any():
                nm_pos = np.flatnonzero(need_mix)
                nm_sids = sids[nm_pos]
                if len(nm_sids) > 1:
                    u_sids, first_idx = np.unique(nm_sids, return_index=True)
                    mix_pos = nm_pos[first_idx]
                    mix_sids = u_sids
                else:
                    mix_pos = nm_pos
                    mix_sids = nm_sids
                n_mix = len(mix_sids)
                mix_ranks = ranks[mix_pos]
                mix_w = cur_coh[mix_pos]
                mix_ns = self._shared_st_ns[mix_sids]
                mix_st_pos = self._shared_st_pos[mix_sids]
                rates = np.zeros((n_mix, 2, 4), dtype=np.float64)
                for ns in (2, 4, 8, 16):
                    loc = np.flatnonzero(mix_ns == ns)
                    if not loc.size:
                        continue
                    s_blk = self._shared_st_buf[ns][mix_st_pos[loc]]  # [k, ns, 2, 4]
                    w_blk = mix_w[loc]  # [k, 4]
                    sw = np.where(_OLDER_4[:ns, None, :], 1.0 - w_blk[None, :, :], w_blk[None, :, :]).prod(axis=2)
                    # sw: [ns, k]; matmul [k, 1, ns] @ [k, ns, 8] -> [k, 2, 4]
                    rates[loc] = np.matmul(sw.T[:, None, :], s_blk.reshape(len(loc), ns, 8)).reshape(len(loc), 2, 4)
                vals = predictor.mix_group_rates(rates)
                mixed_out = np.zeros((n_mix, _MAX_USERS, 2, 4), dtype=np.float32)
                m_rows, m_owners, m_layer = np.nonzero(np.arange(4) < mix_ranks[..., None])
                m_stream = (mix_ranks.cumsum(1) - mix_ranks)[m_rows, m_owners] + m_layer
                mixed_out[m_rows, m_owners, :, m_layer] = vals[m_rows, :, m_stream]
                self._shared_sinr_buf[mix_sids] = mixed_out
                self._shared_coh_buf[mix_sids] = mix_w
                self._shared_sinr_valid[mix_sids] = True

            return self._shared_sinr_buf[sids]

        # Non-states path (non-aging or custom predictor without evaluate_group_states)
        cur_coh = (np.where(ranks > 0, predictor.coherence[users.clip(min=0), bands[:, None]], 1.0).astype(
            np.float64, copy=False) if use_aging else None)
        need_eval = sids < 0
        if not need_eval.all():
            hit_mask = ~need_eval
            hit_sids = sids[hit_mask]
            stale = ~self._shared_sinr_valid[hit_sids]
            if cur_coh is not None:
                stale |= (self._shared_coh_buf[hit_sids] != cur_coh[hit_mask]).any(axis=1)
            if stale.any():
                need_eval[np.flatnonzero(hit_mask)[stale]] = True
        if need_eval.any():
            ev_all = np.flatnonzero(need_eval)
            ev_pos = []
            ev_keys = []
            ev_seen = {}
            for i in ev_all.tolist():
                k = keys[i]
                if k not in ev_seen:
                    ev_seen[k] = len(ev_pos)
                    ev_pos.append(i)
                    ev_keys.append(k)
            mp = np.asarray(ev_pos, dtype=int)
            computed = predictor.evaluate_groups(users[mp], ranks[mp], bands[mp])
            new_keys = [k for k in ev_keys if k not in slot_map]
            if new_keys:
                self._grow_shared_slots(self._shared_size + len(new_keys))
            for j, (i, k) in enumerate(zip(ev_pos, ev_keys)):
                sid = slot_map.get(k)
                if sid is None:
                    sid = self._shared_size
                    self._shared_size += 1
                    slot_map[k] = sid
                    self._shared_keys_list.append(k)
                    self._shared_meta_band[sid] = bands[i]
                    self._shared_meta_users[sid] = users[i]
                    self._shared_slot_alive[sid] = True
                    self._shared_st_ns[sid] = 0
                    self._shared_st_pos[sid] = 0
                self._shared_sinr_buf[sid] = computed[j]
                if cur_coh is not None:
                    self._shared_coh_buf[sid] = cur_coh[i]
                self._shared_sinr_valid[sid] = True
            sids = np.fromiter((slot_map[k] for k in keys), dtype=np.intp, count=n)
        return self._shared_sinr_buf[sids]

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
        cur_coh = predictor.coherence[u, b].astype(np.float64, copy=False) if use_aging else np.ones(n_ub, dtype=np.float64)

        if has_states:
            if self._solo_states_arr is None:
                self._solo_states_arr = np.zeros((self.users, self.nbands, 4, 2, 2, 4), dtype=np.float64)
            miss_mask = ~self._solo_states_valid[u, b]
            if miss_mask.any():
                mi = np.flatnonzero(miss_mask)
                nm = len(mi)
                mb = np.repeat(b[mi], 4)
                mu = np.full((4 * nm, _MAX_USERS), -1, dtype=int)
                mu[:, 0] = np.repeat(u[mi], 4)
                mr = np.zeros((4 * nm, _MAX_USERS), dtype=int)
                mr[:, 0] = np.tile(_SOLO_RANKS, nm)
                got = predictor.evaluate_group_states(mu, mr, mb)
                stacked = np.stack(got, axis=0).reshape(nm, 4, 2, 2, 4)
                self._solo_states_arr[u[mi], b[mi]] = stacked
                self._solo_states_valid[u[mi], b[mi]] = True

            mix_mask = self._solo_sinr_coh[u, b] != cur_coh
            if mix_mask.any():
                mi = np.flatnonzero(mix_mask)
                um, bm = u[mi], b[mi]
                s_blk = self._solo_states_arr[um, bm]  # [nm, 4, 2_st, 2_f, 4_l]
                w0 = cur_coh[mi]
                w1 = 1.0 - w0
                rate = w0[:, None, None, None] * s_blk[:, :, 0] + w1[:, None, None, None] * s_blk[:, :, 1]
                vals = predictor.mix_group_rates(rate.reshape(-1, 2, 4)).reshape(len(mi), 4, 2, 4)
                vals *= _SOLO_LAYER_MASK
                self._solo_sinr_arr[um, bm] = vals
                self._solo_sinr_coh[um, bm] = w0
        else:
            miss_mask = self._solo_sinr_coh[u, b] != cur_coh
            if miss_mask.any():
                mi = np.flatnonzero(miss_mask)
                nm = len(mi)
                um, bm = u[mi], b[mi]
                mb = np.repeat(bm, 4)
                mu = np.full((4 * nm, _MAX_USERS), -1, dtype=int)
                mu[:, 0] = np.repeat(um, 4)
                mr = np.zeros((4 * nm, _MAX_USERS), dtype=int)
                mr[:, 0] = np.tile(_SOLO_RANKS, nm)
                got = predictor.evaluate_groups(mu, mr, mb)[:, 0].reshape(nm, 4, 2, 4)
                self._solo_sinr_arr[um, bm] = got
                self._solo_sinr_coh[um, bm] = cur_coh[mi]

        sinr_0 = self._solo_sinr_arr[u, b]
        sinr = np.zeros((n_solo, _MAX_USERS, 2, 4), dtype=np.float32)
        sinr[:, 0] = sinr_0.reshape(n_solo, 2, 4)

        offsets_arr = np.asarray(offsets, dtype=np.float64)
        probe_arr = None if probe is None else np.asarray(probe, dtype=bool)
        is_2d_off = offsets_arr.ndim == 2
        cur_off = offsets_arr[u, :4] if is_2d_off else np.broadcast_to(offsets_arr[u, None], (n_ub, 4))
        cur_pr = np.full(n_ub, 2, dtype=np.int8) if probe_arr is None else probe_arr[u].astype(np.int8)

        link_miss = ((self._solo_link_coh[u, b] != cur_coh)
                     | (self._solo_link_probe[u, b] != cur_pr)
                     | (self._solo_link_off[u, b] != cur_off).any(axis=1))
        if link_miss.any():
            mi = np.flatnonzero(link_miss)
            nm = len(mi)
            um, bm = u[mi], b[mi]
            x_m = sinr_0[mi].reshape(4 * nm, 2, 4)
            b_m = np.repeat(bm, 4)
            r_m = np.tile(_SOLO_RANKS, nm)
            u_m = np.repeat(um, 4)
            off_m = offsets_arr[u_m, r_m - 1] if is_2d_off else offsets_arr[u_m]
            pr_m = None if probe_arr is None else probe_arr[u_m]
            c_m, f_m, p_m = self.link.select_with_prob(x_m, b_m, r_m, off_m, floor_probe=pr_m)
            self._solo_mcs_arr[um, bm] = c_m.reshape(nm, 4)
            self._solo_floor_arr[um, bm] = f_m.reshape(nm, 4)
            self._solo_prob_arr[um, bm] = p_m.reshape(nm, 4)
            self._solo_link_coh[um, bm] = cur_coh[mi]
            self._solo_link_off[um, bm] = cur_off[mi]
            self._solo_link_probe[um, bm] = cur_pr[mi]

        mcs_flat = self._solo_mcs_arr[u, b].reshape(n_solo)
        floor_flat = self._solo_floor_arr[u, b].reshape(n_solo)
        p_flat = self._solo_prob_arr[u, b].reshape(n_solo)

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
                                                   _olla_scale(offset[locked][scored]))[-1]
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
        band_vals, band_counts = [], []
        user_blocks, rank_blocks, port_blocks = [], [], []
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
                fresh = members[cell_ready[:, band]]
                order = np.lexsort((fresh, -solo_value[fresh, band]))
                ranked = fresh[order]
                # Keep lower-priority groups available when a higher-priority UE
                # has already taken a different band. Bound each search to four UEs.
                batches = _rank_batches(ranked)
                if n_comm == 0:
                    free[fresh] = True
                    for shortlist in batches:
                        size = len(shortlist)
                        if size < 2:
                            continue
                        idx_t, rank_t, port_t = _UNLOCKED_TEMPLATES[size]
                        sl = np.r_[shortlist, -1]
                        m_blk = len(idx_t)
                        band_vals.append(band)
                        band_counts.append(m_blk)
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
                for shortlist in batches if capacity > 0 else ():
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
                band_vals.append(band)
                band_counts.append(m_blk)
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
        return (np.repeat(np.asarray(band_vals, dtype=int), band_counts),
                np.concatenate(user_blocks, axis=0),
                np.concatenate(rank_blocks, axis=0),
                np.concatenate(port_blocks, axis=0),
                np.asarray(fallback, dtype=int),
                free)

    def allocate(self, receiver, history, eligible, retry, retry_rank, retry_port, offset_db, probe,
                 *, scheduled_retries=(), available_bits=None):
        offset_db = _validate_olla_offsets(offset_db, self.users, min_cols=6)
        probe = _validate_floor_probe(probe, self.users)
        if offset_db.shape == (self.users, 6):
            # Older callers have no past ACK/NACK history for the new shared rank-3 context.
            offset_db = np.pad(offset_db, ((0, 0), (0, 1)))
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
        n_solo = len(solo.bands)
        fallback += n_solo

        opt_bands = np.concatenate((solo.bands, shared.bands))
        bands = np.full(self.users, -1, dtype=int)
        ranks = np.zeros(self.users, dtype=int)
        ports = np.zeros(self.users, dtype=int)
        mcs = fixed_mcs.copy()
        pred = np.zeros((self.users, 2, 4), dtype=np.float32)
        floor = np.zeros(self.users, dtype=bool)
        rescue = np.zeros(self.users, dtype=bool)
        admissible = np.zeros(self.users, dtype=bool)

        if not len(opt_bands):
            return PairGrant(bands, ranks, ports, pred, mcs, floor, rescue, free, admissible)

        opt_users = np.concatenate((solo.users, shared.users))
        opt_ranks = np.concatenate((solo.ranks, shared.ranks))
        opt_ports = np.concatenate((solo.ports, shared.ports))
        opt_mcs = np.concatenate((solo.mcs, shared.mcs))
        opt_probe = np.concatenate((solo.probe, shared.probe))
        opt_weights = np.concatenate((solo.weights, shared.weights))
        solo_pred = solo.prediction
        shared_pred = shared.prediction

        present = opt_ranks > 0
        keys = self.sector[opt_users[:, 0]] * self.nbands + opt_bands
        locked = present & has_retry[opt_users]
        new = present & ~locked
        feasible = ((opt_mcs >= 0) | ~new).all(1)
        if n_solo:
            solos_allowed = ~locked_bands[self.sector[solo.users[:, 0]], solo.bands]
            feasible[:n_solo] &= solos_allowed
        admissible[opt_users[feasible[:, None] & new]] = True

        def commit(i):
            active = present[i]
            ids = opt_users[i, active]
            bands[ids], ranks[ids], ports[ids] = opt_bands[i], opt_ranks[i, active], opt_ports[i, active]
            mcs[ids], floor[ids] = opt_mcs[i, active], opt_probe[i, active]
            p_row = solo_pred[i] if i < n_solo else shared_pred[i - n_solo]
            pred[ids] = p_row[active]

        for i in fallback:
            commit(i)
        score = opt_weights.sum(1)
        baseline = np.zeros(locked_bands.size)
        baseline[keys[fallback]] = score[fallback]
        score -= baseline[keys]
        viable = feasible & new.any(1) & (score > 0.)
        if viable.any():
            v_idx = np.flatnonzero(viable)
            v_probe = opt_probe[v_idx]
            if v_probe.any():
                v_users = opt_users[v_idx]
                v_bands = opt_bands[v_idx]
                if self.users + 1 <= 4096 and self.nbands <= 32768:
                    u_off = (v_users + 1).astype(np.int64)
                    probe_keys = (((((v_bands.astype(np.int64) << 12) | u_off[:, 0]) << 12
                                    | u_off[:, 1]) << 12 | u_off[:, 2]) << 12 | u_off[:, 3])
                    _, inverse = np.unique(probe_keys, return_inverse=True)
                else:
                    _, inverse = np.unique(np.column_stack((v_bands, v_users)), axis=0, return_inverse=True)
                count = v_probe.sum(1)
                cost = count * 8 + (opt_ranks[v_idx] * v_probe).sum(1)
                best = np.full(len(v_idx), np.inf)
                np.minimum.at(best, inverse, cost)
                drop = cost != best[inverse]
                if drop.any():
                    viable[v_idx[drop]] = False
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
            c_users = opt_users[idx]
            c_ranks = opt_ranks[idx]
            c_mcs = opt_mcs[idx]
            c_probe = opt_probe[idx]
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
