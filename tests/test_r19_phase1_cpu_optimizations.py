"""Bit-exact (0-ULP) verification for Phase 1A CPU / scheduler / prediction optimizations."""
import copy
import unittest
from dataclasses import fields
from itertools import combinations
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sls.r19_causal_covariance import CausalMuCovariance, _matrix_indices, _port_indices
from sls.r19_fd_occ_scheduler import FDOCCScheduler, _MAX_USERS, _SHARED_RANKS, _allocate_ports, _rank_batches
from sls.r19_link import BandLink, _fitted_bler
from sls.r19_mu_prediction import MatchedPrediction, _select_group_directions, select_directions
from sls.r19_mu_radio import sounding_beam_energy
from sls.r19_pair_scheduler import PairGrant, PairScheduler


# ---------------------------------------------------------------------------
# Verbatim pre-optimization reference implementations for strict 0-ULP checks
# ---------------------------------------------------------------------------

def _ref_cov_lookup(frozen, cells, bands, directions):
    cells, bands, dirs = (torch.as_tensor(x, dtype=torch.long) for x in (cells, bands, directions))
    if frozen.excess is None:
        return frozen.thermal.expand(len(cells), 2, 16, 16)
    src_dev = frozen.excess.device
    cells, bands, dirs = (x.to(src_dev) for x in (cells, bands, dirs))
    group = cells * frozen.bands + bands
    ports = _port_indices(dirs)
    idx = _matrix_indices(group, ports)
    matrix = frozen.excess[idx].permute(0, 3, 1, 2)
    mass = frozen.exposure[idx]
    matrix = matrix / (1 + mass[:, None])
    diagonal = matrix.diagonal(dim1=-2, dim2=-1)
    diagonal_mass = mass.diagonal(dim1=-2, dim2=-1)[:, None]
    power = (diagonal.real + frozen.prior_power[group, :, None] / (1 + diagonal_mass)).clamp_min(0)
    diagonal.copy_(power)
    host = matrix.to(device="cpu", dtype=torch.complex128)
    values, vectors = torch.linalg.eigh((host + host.mH) * .5)
    psd = ((vectors * values.clamp_min(0).unsqueeze(-2)) @ vectors.mH).to(frozen.device)
    scale = (power.to(frozen.device) / psd.diagonal(dim1=-2, dim2=-1).real.clamp_min(1e-20)).sqrt()
    return frozen.thermal + psd * (scale.unsqueeze(-1) * scale.unsqueeze(-2))


def _ref_link_effective(link, x, bands, ranks, beta):
    used_layer = (np.arange(4) < ranks[:, None])[:, None, :, None]
    present = used_layer & (link.weights[bands, :, None, None] > 0.)
    whole_slot = x.ndim == 4
    if not whole_slot:
        x = x[..., None]
    minimum = np.where(present, x, np.inf).min(axis=(1, 2, 3))
    shift = np.maximum(minimum - 500., 0.)
    centered = np.maximum(x - shift[:, None, None, None], 0.)
    terms = np.exp(-centered[..., None] / beta[:, None, None, None, :])
    per_frequency = (terms * used_layer[..., None]).sum(axis=2)
    if whole_slot:
        per_frequency = (per_frequency * link.data_weights[None, None, :, None]).sum(axis=2)
    else:
        per_frequency = per_frequency[:, :, 0]
    weighted = per_frequency * link.weights[bands, :, None]
    mean = weighted.sum(axis=1) / ranks[:, None]
    with np.errstate(divide="ignore"):
        return np.clip(shift[:, None] - beta * np.log(mean), .001, 1.e6)


def _ref_link_prob(link, effective, bands, ranks, col):
    cells = np.searchsorted(link.snr_boundaries, effective.astype(np.float32), side="right")
    if link.min_mcs == 3:
        probability = link.tbler[bands[:, None], ranks[:, None] - 1, col, cells]
    else:
        mcs = np.broadcast_to(col, effective.shape)
        probability = np.empty(effective.shape, dtype=float)
        low = mcs < 3
        ue, j = np.nonzero(~low)
        probability[ue, j] = link.tbler[bands[ue], ranks[ue] - 1, mcs[ue, j] - 3, cells[ue, j]]
        ue, j = np.nonzero(low)
        probability[ue, j] = link._low_probability_interior(effective[ue, j], bands[ue], ranks[ue] - 1, mcs[ue, j])
    if link.grant_thresholds:
        rows = np.flatnonzero(link.measured_band[bands])
        if rows.size:
            candidates = np.broadcast_to(col, effective.shape)[rows] + link.min_mcs
            i, j = np.nonzero(link._grant_slope[ranks[rows, None] - 1, candidates])
            if i.size:
                mcs_h = candidates[i, j]
                ue = rows[i]
                probability = probability.astype(float, copy=False)
                probability[ue, j] = _fitted_bler(
                    effective[ue, j], link._grant_midpoint[ranks[ue]-1, mcs_h], link._grant_slope[ranks[ue]-1, mcs_h])
    return probability


def _ref_link_select_with_prob(link, pred, bands, ranks, offset_db=None, *, floor_probe=None):
    x, bands, ranks, active = link._inputs(pred, bands, ranks)
    selected = np.full(bands.size, -1, dtype=np.int32)
    used_floor = np.zeros(bands.size, dtype=bool)
    prob = np.full(bands.size, -1., dtype=np.float64)
    if offset_db is not None:
        offset = np.asarray(offset_db, dtype=float)
    if floor_probe is not None:
        floor_probe = np.asarray(floor_probe)
    if active.any():
        b, r = bands[active], ranks[active]
        eff = _ref_link_effective(link, x[active], b, r, link.beta[None])
        col = link.columns[None]
        original = _ref_link_prob(link, eff, b, r, col)
        adjusted = original if offset_db is None else _ref_link_prob(
            link, eff * 10 ** (offset[active, None] / 10), b, r, col)
        best = np.where((adjusted <= link.target) & np.isfinite(original), link.mcs, -1).max(axis=1)
        recover = np.zeros(len(b), dtype=bool)
        if offset_db is not None:
            recover = (best < 0) & (original[:, 0] <= link.target)
            if floor_probe is not None:
                recover &= floor_probe[active]
            best = np.where(recover, link.mcs[0], best)
            used_floor[active] = recover
        selected[active] = best
        sent = best >= 0
        if sent.any():
            act_idx = np.flatnonzero(active)
            s_idx = np.flatnonzero(sent)
            scol = best[s_idx] - link.min_mcs
            eff_sel = _ref_link_effective(link, x[active][s_idx], b[s_idx], r[s_idx], link.beta[scol, None])
            if offset_db is None:
                adj_sel = eff_sel
            else:
                scale = np.power(10., np.where(recover, 0., offset[active])[s_idx] / 10.)
                adj_sel = eff_sel * scale[:, None]
            prob[act_idx[s_idx]] = _ref_link_prob(link, adj_sel, b[s_idx], r[s_idx], scol[:, None])[:, 0]
    return selected, used_floor, prob


@torch.inference_mode()
def _ref_evaluate_groups(pred, users, ranks, bands):
    users, ranks, bands = (np.asarray(a, dtype=int) for a in (users, ranks, bands))
    safe = users.clip(min=0)
    result = np.zeros((*users.shape, 2, 4), dtype=np.float32)
    if not len(bands):
        return result
    unique, inverse = np.unique(np.column_stack((users, bands)), axis=0, return_inverse=True)
    group_users, group_bands = unique[:, :4], unique[:, 4]
    directions = _select_group_directions(pred.power[group_users.clip(min=0), group_bands[:, None]], group_users >= 0)
    use_rank = pred.rank_response is not None
    bank_dev = (pred.rank_response if use_rank else pred.response).device
    tensor = lambda a: torch.as_tensor(a, device=bank_dev)
    for start in range(0, len(bands), 512):
        end = min(start + 512, len(bands))
        section = slice(start, end)
        ids, inv = np.unique(inverse[section], return_inverse=True)
        covariance = _ref_cov_lookup(pred.covariance, pred.serving[group_users[ids, 0]], group_bands[ids],
                                     directions[ids])
        chol = torch.linalg.cholesky(covariance.to(device=bank_dev, dtype=torch.complex128))[inv]
        u_sec, r_sec, b_sec, d_sec = safe[section], ranks[section], bands[section], directions[inverse[section]]
        rows, owners, layer = np.nonzero(np.arange(4) < r_sec[..., None])
        start_stream = r_sec.cumsum(1) - r_sec
        stream = start_stream[rows, owners] + layer
        stream_users = np.broadcast_to(u_sec[:, :1], u_sec.shape).copy()
        stream_users[rows, stream] = u_sec[rows, owners]
        stream_layers = np.zeros_like(u_sec)
        stream_layers[rows, stream] = layer
        stream_rank_idx = np.zeros_like(u_sec)
        stream_rank_idx[rows, stream] = r_sec[rows, owners] - 1
        scales = np.zeros_like(r_sec, dtype=float)
        scales[rows, stream] = r_sec[rows, owners].astype(float) ** -.5

        def white(bank):
            if use_rank:
                cfr = bank[tensor(stream_users[:, :, None]), tensor(b_sec[:, None, None]),
                           tensor(stream_rank_idx[:, :, None]), tensor(d_sec[:, None])]
            else:
                cfr = bank[tensor(stream_users[:, :, None]), tensor(b_sec[:, None, None]),
                           tensor(d_sec[:, None])]
            cfr = torch.take_along_dim(cfr, tensor(stream_layers[:, :, None, None, None, None]), dim=-1).squeeze(-1)
            columns = cfr.permute(0, 3, 4, 2, 1).flatten(2, 3).to(torch.complex128)
            return torch.linalg.solve_triangular(chol, columns * tensor(scales[:, None, None]), upper=False)

        current = white(pred.rank_response if use_rank else pred.response)
        count = tensor(r_sec.sum(1)[:, None, None])
        if not pred.use_aging:
            values = pred._sinr_from_gram(current.mH @ current, count)
        else:
            previous = white(pred.alternate_rank_response if use_rank else pred.alternate_response)
            weights = np.where(r_sec > 0, pred.coherence[u_sec, b_sec[:, None]], 1.)
            stream_owner = np.zeros_like(u_sec)
            stream_owner[rows, stream] = owners
            rate = current.real.new_zeros((len(b_sec), 2, 4))
            states = 1 << int((r_sec > 0).sum(1).max())
            for state in range(states):
                older = (state & (1 << np.arange(4))) != 0
                weight = np.where(older, 1. - weights, weights).prod(1)
                if not np.any(weight):
                    continue
                white_channels = torch.where(tensor(older[stream_owner])[:, None, None], previous, current)
                sinr = pred._sinr_from_gram(white_channels.mH @ white_channels, count)
                rate += tensor(weight[:, None, None]) * torch.log1p(sinr)
            values = torch.expm1(rate)
        vals = values.float().cpu().numpy()
        result[rows + start, owners, :, layer] = vals[rows, :, stream]
    return result


def _ref_fdocc_shared_candidates(sched, ready, solo_value, retry, ranks, ports):
    groups, fallback = [], []
    free = np.zeros(sched.users, dtype=bool)
    for members in sched.members:
        members = members[members >= 0]
        for band in range(sched.nbands):
            committed = np.sort(members[retry[members, band]])
            locked = {u: ports[u] for u in committed}
            if len(committed):
                fallback.append(len(groups))
                groups.append((band, tuple(committed), tuple(ranks[committed]), tuple(ports[committed])))
            capacity = 4 - ranks[committed].sum()
            if not capacity:
                continue
            fresh = members[ready[members, band]]
            order = np.lexsort((fresh, -solo_value[fresh, band]))
            free[fresh] = True
            for shortlist in _rank_batches(fresh[order]):
                low = 1 if len(committed) else 2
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


def _ref_fdocc_allocate(sched, receiver, history, eligible, retry, retry_rank, retry_port, offset_db, probe,
                        *, scheduled_retries=(), available_bits=None):
    retry = np.asarray(retry, dtype=bool)
    has_retry = retry.any(1)
    ready = (np.asarray(receiver.available) & np.asarray(eligible)[:, None] & ~has_retry[:, None])
    fixed_mcs = np.full(sched.users, -1, dtype=int)
    retry_bits = np.zeros(sched.users, dtype=int) if available_bits is not None else None
    sched.past_grid.fill(0.)
    sched.past_effective.fill(0.)
    sched.past_adjusted.fill(0.)
    sched.past_bler.fill(1.)
    for ue, tb in scheduled_retries:
        fixed_mcs[ue] = tb.mcs
        if retry_bits is not None:
            retry_bits[ue] = tb.token.bits
        forecast = getattr(tb, "scheduling_forecast", None)
        if forecast is not None:
            sched.past_grid[ue] = forecast.sinr
            sched.past_effective[ue] = forecast.effective
            sched.past_adjusted[ue] = forecast.adjusted
            sched.past_bler[ue] = forecast.marginal_bler

    def score_groups(groups):
        bands = np.asarray([g[0] for g in groups], dtype=int)
        users = np.full((len(groups), _MAX_USERS), -1, dtype=int)
        ranks = np.zeros_like(users)
        ports = np.zeros_like(users)
        for i, (_, u, r, p) in enumerate(groups):
            users[i, :len(u)], ranks[i, :len(u)], ports[i, :len(u)] = u, r, p
        mcs = np.full_like(users, -1)
        floor = np.zeros_like(users, dtype=bool)
        weight = np.zeros_like(users, dtype=float)
        sinr = _ref_evaluate_groups(receiver.mu_prediction, users, ranks, bands)
        rows, positions = np.nonzero(ranks)
        owners = users[rows, positions]
        layer_count = ranks[rows, positions]
        offsets = np.asarray(offset_db)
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
            choice, is_floor, p_all = _ref_link_select_with_prob(sched.link, x, b, r, offset[new],
                                                                 floor_probe=probe_mask)
            mcs[i, j], floor[i, j] = choice, is_floor
            sent = choice >= 0
            s, t, u_s = i[sent], j[sent], u[sent]
            b_s, r_s, col = b[sent], r[sent], choice[sent] - sched.link.min_mcs
            bits = sched.link.tbs[b_s, r_s - 1, col]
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
                col = fixed_mcs[su] - sched.link.min_mcs
                marginal = sched._combined_forecast(su, sinr[si, sj], b, r, col,
                                                    np.power(10., offset[locked][scored] / 10.))[-1]
                bits = sched.link.tbs[b, r - 1, col] if retry_bits is None else retry_bits[su]
                weight[si, sj] = bits * (1. - marginal / sched.past_bler[su]) / history[su]
        return SimpleNamespace(bands=bands, users=users, ranks=ranks, ports=ports,
                               prediction=sinr, mcs=mcs, probe=floor, weights=weight)

    locked_bands = np.zeros((len(sched.members), sched.nbands), dtype=bool)
    r, b = np.nonzero(retry)
    locked_bands[sched.sector[r], b] = True
    u, b = np.nonzero(ready)
    solo_groups = [(band, (ue,), (rank,), (0,)) for ue, band in zip(u, b) for rank in (1, 2, 3, 4)]
    solo = score_groups(solo_groups)
    solo_value = np.zeros_like(ready, dtype=float)
    solo_value[u, b] = solo.weights[:, 0].reshape(-1, 4).max(1)
    shared_groups, fallback, free = _ref_fdocc_shared_candidates(sched, ready, solo_value, retry, retry_rank,
                                                                 retry_port)
    shared = score_groups(shared_groups)
    fallback += len(solo.bands)
    names = ("bands", "users", "ranks", "ports", "prediction", "mcs", "probe", "weights")
    options = SimpleNamespace(**{k: np.concatenate((getattr(solo, k), getattr(shared, k))) for k in names})

    bands = np.full(sched.users, -1, dtype=int)
    ranks = np.zeros(sched.users, dtype=int)
    ports = np.zeros(sched.users, dtype=int)
    mcs = fixed_mcs.copy()
    pred = np.zeros((sched.users, 2, 4), dtype=np.float32)
    floor = np.zeros(sched.users, dtype=bool)
    rescue = np.zeros(sched.users, dtype=bool)
    admissible = np.zeros(sched.users, dtype=bool)

    present = options.ranks > 0
    keys = sched.sector[options.users[:, 0]] * sched.nbands + options.bands
    locked = present & has_retry[options.users]
    new = present & ~locked
    feasible = ((options.mcs >= 0) | ~new).all(1)
    solos_allowed = ~locked_bands[sched.sector[solo.users[:, 0]], solo.bands]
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


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

class Phase1CausalCovarianceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def _run_device_check(self, device):
        rng_np = np.random.default_rng(101)
        gen = torch.Generator().manual_seed(102)
        history = CausalMuCovariance(3, 5, device)
        cold = history.snapshot(4)
        dirs_cold = np.array([np.arange(8), np.arange(8, 16)])
        torch.testing.assert_close(cold.lookup([0, 2], [1, 4], dirs_cold),
                                   _ref_cov_lookup(cold, [0, 2], [1, 4], dirs_cold), atol=0., rtol=0.)
        # Empty query on cold snapshot
        self.assertEqual(tuple(cold.lookup([], [], np.empty((0, 8), dtype=int)).shape), (0, 2, 16, 16))

        obs_d0 = None
        for step in range(4):
            c = np.array([0, 1, 2])
            b = np.array([step % 5, (step + 1) % 5, (step + 2) % 5])
            d = np.array([rng_np.choice(128, size=8, replace=False) for _ in range(3)])
            if step == 0:
                obs_d0 = d[0].copy()
            h = torch.randn((3, 2, 16, 4), dtype=torch.complex64, generator=gen)
            cov = (h @ h.mH + torch.eye(16, dtype=torch.complex64)).to(device)
            history.observe(5 + 5 * step, c, b, d, cov)

        frozen = history.snapshot(30)
        self.assertEqual(tuple(frozen.lookup([], [], np.empty((0, 8), dtype=int)).shape), (0, 2, 16, 16))

        # Batch with duplicates, permuted observed directions, and distinct entries
        base_d = obs_d0
        perm_d = base_d[::-1].copy()
        other_d = rng_np.choice(128, size=8, replace=False)
        q_cells = np.array([0, 0, 1, 0, 0, 2, 1, 0])
        q_bands = np.array([0, 0, 1, 0, 0, 2, 1, 0])
        q_dirs = np.stack([base_d, base_d, other_d, perm_d, base_d, other_d, other_d, perm_d])

        ref = _ref_cov_lookup(frozen, q_cells, q_bands, q_dirs)
        first = frozen.lookup(q_cells, q_bands, q_dirs)
        torch.testing.assert_close(first, ref, atol=1e-12, rtol=1e-12)
        # Ordered directions MUST NOT alias
        self.assertFalse(torch.equal(first[0], first[3]))

        # Second call hits cache 100%, including inside torch.inference_mode()
        with torch.inference_mode():
            second = frozen._lookup_unchecked(q_cells, q_bands, q_dirs)
            self.assertTrue(torch.equal(second, first))
            # Mix of cache hits + brand-new miss inside inference_mode
            extra_d = rng_np.choice(128, size=8, replace=False)
            q2_c = np.array([0, 2, 1])
            q2_b = np.array([0, 4, 1])
            q2_d = np.stack([base_d, extra_d, other_d])
            mixed_inf = frozen.lookup(q2_c, q2_b, q2_d)
            torch.testing.assert_close(mixed_inf, _ref_cov_lookup(frozen, q2_c, q2_b, q2_d), atol=1e-12, rtol=1e-12)

        # And another miss OUTSIDE inference_mode on the SAME snapshot
        extra_d2 = rng_np.choice(128, size=8, replace=False)
        q3_c, q3_b, q3_d = np.array([2, 0]), np.array([3, 0]), np.stack([extra_d2, perm_d])
        mixed_norm = frozen.lookup(q3_c, q3_b, q3_d)
        torch.testing.assert_close(mixed_norm, _ref_cov_lookup(frozen, q3_c, q3_b, q3_d), atol=1e-12, rtol=1e-12)

        # Validation still raises on public lookup
        for bad in (([0], [5], base_d[None]), ([-1], [0], base_d[None]),
                    ([0], [0], np.zeros((1, 8), dtype=int))):
            with self.assertRaises(ValueError):
                frozen.lookup(*bad)

        # Next snapshot starts with an empty cache
        fresh = history.snapshot(35)
        self.assertEqual(len(fresh._cache), 0)

    def test_covariance_cache_0ulp_cpu(self):
        self._run_device_check("cpu")

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() > 0, "CUDA required")
    def test_covariance_cache_0ulp_cuda(self):
        self._run_device_check("cuda:0")

    def test_covariance_tuple_key_fallback_over_128_cell_bands(self):
        history = CausalMuCovariance(30, 5, "cpu")  # 150 > 128 -> tuple key path
        d = np.arange(8)
        h = torch.randn((1, 2, 16, 3), dtype=torch.complex64, generator=torch.Generator().manual_seed(9))
        history.observe(4, [29], [4], d[None], h @ h.mH + torch.eye(16, dtype=torch.complex64))
        frozen = history.snapshot(5)
        self.assertFalse(frozen._pack_single_int)
        c, b, dirs = np.array([29, 0, 29]), np.array([4, 0, 4]), np.stack([d, d + 1, d])
        ref = _ref_cov_lookup(frozen, c, b, dirs)
        self.assertTrue(torch.equal(frozen.lookup(c, b, dirs), ref))
        self.assertTrue(torch.equal(frozen.lookup(c, b, dirs), ref))


class Phase1BandLinkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.links = {
            (0, 1): BandLink(min_mcs=0, dmrs_symbols=1),
            (0, 2): BandLink(min_mcs=0, dmrs_symbols=2),
            (3, 1): BandLink(min_mcs=3, dmrs_symbols=1),
            (0, 1, "1prb"): BandLink((1,), min_mcs=0, dmrs_symbols=1),
        }

    def test_rank_sliced_effective_0ulp_3d_and_4d(self):
        rng = np.random.default_rng(201)
        for key, link in self.links.items():
            n = 400
            bands = rng.integers(0, len(link.widths), size=n)
            ranks = rng.integers(1, 5, size=n)
            for ndim in (3, 4):
                shape = (n, 2, 4) if ndim == 3 else (n, 2, 4, 3)
                x = np.exp(rng.normal(2.0, 2.5, size=shape))
                x[0] = 0.
                x[1] = 1e7
                x[2, 0] = 0.
                x[3] = 500.
                x[4] = 1e-12
                x_clean, b, r, _ = link._inputs(x, bands, ranks)
                # Full 29-col beta
                got = link._effective(x_clean, b, r, link.beta[None])
                ref = _ref_link_effective(link, x_clean, b, r, link.beta[None])
                np.testing.assert_array_equal(got, ref)
                # Per-row single-col beta
                cols = rng.integers(0, len(link.mcs), size=n)
                got1 = link._effective(x_clean, b, r, link.beta[cols, None])
                ref1 = _ref_link_effective(link, x_clean, b, r, link.beta[cols, None])
                np.testing.assert_array_equal(got1, ref1)
                # Single-rank batch fast path
                for rank_val in (1, 2, 3, 4):
                    rr = np.full(40, rank_val, dtype=int)
                    bb = bands[:40]
                    xx, _, _, _ = link._inputs(x[:40], bb, rr)
                    np.testing.assert_array_equal(
                        link._effective(xx, bb, rr, link.beta[None]),
                        _ref_link_effective(link, xx, bb, rr, link.beta[None]),
                    )
            # Empty array
            self.assertEqual(link._effective(np.empty((0, 2, 4)), np.empty(0, int),
                                             np.empty(0, int), link.beta[None]).shape, (0, len(link.mcs)))

    def test_slice_prob_and_low_endpoints_0ulp(self):
        rng = np.random.default_rng(202)
        for key, link in self.links.items():
            n = 300
            bands = rng.integers(0, len(link.widths), size=n)
            ranks = rng.integers(1, 5, size=n)
            eff = np.exp(rng.normal(0.5, 2.5, size=(n, len(link.mcs)))).clip(.001, 1e6)
            if link.min_mcs == 0:
                # Straddle low_db[0] and low_db[-1] exact boundaries
                lo = link._low_lin_min
                hi = link._low_lin_max
                edge_vals = [0.0, np.nextafter(lo, 0.), lo, np.nextafter(lo, np.inf),
                             np.nextafter(hi, 0.), hi, np.nextafter(hi, np.inf), 1e6]
                for idx_e, v in enumerate(edge_vals):
                    eff[idx_e, :3] = v
            np.testing.assert_array_equal(
                link._prob(eff, bands, ranks, link.columns[None]),
                _ref_link_prob(link, eff, bands, ranks, link.columns[None]),
            )
            # Single-column all-low, all-native, and mixed
            for col_mode in ("low", "native", "mixed"):
                if col_mode == "low" and link.min_mcs != 0:
                    continue
                if col_mode == "low":
                    c = rng.integers(0, 3, size=(n, 1))
                elif col_mode == "native":
                    c = rng.integers(3 - link.min_mcs, len(link.mcs), size=(n, 1))
                else:
                    c = rng.integers(0, len(link.mcs), size=(n, 1))
                e1 = eff[np.arange(n), c[:, 0]][:, None]
                np.testing.assert_array_equal(
                    link._prob(e1, bands, ranks, c),
                    _ref_link_prob(link, e1, bands, ranks, c),
                )
            # Multi-column subset
            sub_cols = rng.integers(0, len(link.mcs), size=(n, 5))
            e_sub = eff[np.arange(n)[:, None], sub_cols]
            np.testing.assert_array_equal(
                link._prob(e_sub, bands, ranks, sub_cols),
                _ref_link_prob(link, e_sub, bands, ranks, sub_cols),
            )

    def test_bracketed_select_and_select_with_prob_0ulp_and_edge_cases(self):
        rng = np.random.default_rng(203)
        for key, link in self.links.items():
            n = 1200
            bands = rng.integers(-1, len(link.widths), size=n)
            ranks = np.where(bands >= 0, rng.integers(1, 5, size=n), 0)
            x = np.exp(rng.normal(1.2, 2.2, size=(n, 2, 4)))
            x[bands < 0] = np.nan
            x[0] = 0.
            x[1] = 1e7
            x[2, 0] = 0.
            x[2, 1] = 1e4
            # Put flat channels within +/-2 ULPs of every MCS threshold
            cursor = 10
            for b_i in range(len(link.widths)):
                for r_i in range(1, 5):
                    for col_i in range(len(link.mcs)):
                        thr = link._thresholds[b_i, r_i - 1, col_i]
                        if not np.isfinite(thr) or cursor + 3 >= n:
                            continue
                        for d_val in (np.nextafter(thr, 0.), thr, np.nextafter(thr, np.inf)):
                            bands[cursor], ranks[cursor] = b_i, r_i
                            x[cursor] = d_val
                            cursor += 1
            offsets = rng.uniform(-25., 25., size=n)
            offsets[3], offsets[4] = -4000., 4000.
            probe = rng.random(n) < .4
            with np.errstate(over="ignore"):
                for off in (None, offsets, np.zeros(n)):
                    for fp in (None, np.zeros(n, dtype=bool), np.ones(n, dtype=bool), probe):
                        ref_mcs, ref_fl, ref_p = _ref_link_select_with_prob(link, x, bands, ranks, off, floor_probe=fp)
                        got_mcs, got_fl = link.select(x, bands, ranks, off, floor_probe=fp, return_floor=True)
                        got_mcs2, got_fl2, got_p = link.select_with_prob(x, bands, ranks, off, floor_probe=fp)
                        np.testing.assert_array_equal(got_mcs, ref_mcs)
                        np.testing.assert_array_equal(got_fl, ref_fl)
                        np.testing.assert_array_equal(got_mcs2, ref_mcs)
                        np.testing.assert_array_equal(got_fl2, ref_fl)
                        np.testing.assert_array_equal(got_p, ref_p)

        # Non-monotone mutated tbler fallback (upper_intervals=False)
        mut = copy.copy(self.links[(0, 1)])
        mut.tbler = mut.tbler.copy()
        mut.tbler[..., 120] = 0.
        mut.tbler[..., 121] = 1.
        bands = rng.integers(0, 5, size=200)
        ranks = rng.integers(1, 5, size=200)
        x = np.exp(rng.normal(1.0, 2.0, size=(200, 2, 4)))
        off = rng.uniform(-10., 10., size=200)
        fp = rng.random(200) < .5
        ref_mcs, ref_fl, ref_p = _ref_link_select_with_prob(mut, x, bands, ranks, off, floor_probe=fp)
        got_mcs, got_fl, got_p = mut.select_with_prob(x, bands, ranks, off, floor_probe=fp)
        np.testing.assert_array_equal(got_mcs, ref_mcs)
        np.testing.assert_array_equal(got_fl, ref_fl)
        np.testing.assert_array_equal(got_p, ref_p)

        # Empty input
        em, ef, ep = self.links[(0, 1)].select_with_prob(
            np.empty((0, 2, 4)), np.empty(0, int), np.empty(0, int), np.empty(0))
        self.assertEqual((em.size, ef.size, ep.size), (0, 0, 0))


class Phase1MatchedPredictionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def _build_predictor(self, device, *, dmrs_csi="rce", use_aging=True, use_rank_beams=True, seed=301):
        n_cells, n_per_cell, n_bands = 3, 6, 5
        n_ue = n_cells * n_per_cell
        serving = np.repeat(np.arange(n_cells), n_per_cell)
        speed = np.linspace(3., 30., n_ue) if use_aging else np.zeros(n_ue)
        pred = MatchedPrediction(serving, (65, 65, 65, 65, 13), device,
                                 dmrs_csi=dmrs_csi, speed_kmh=speed, dmrs_symbols=2)
        gen = torch.Generator().manual_seed(seed)
        cov_hist = CausalMuCovariance(n_cells, n_bands, device)
        rng_np = np.random.default_rng(seed + 1)
        for step in range(3):
            c = np.arange(n_cells)
            b = (np.arange(n_cells) + step) % n_bands
            d = np.array([rng_np.choice(128, size=8, replace=False) for _ in range(n_cells)])
            h_cov = torch.randn((n_cells, 2, 16, 4), dtype=torch.complex64, generator=gen)
            cov_hist.observe(4 + 5 * step, c, b, d, (h_cov @ h_cov.mH + torch.eye(16)).to(device))
        frozen = cov_hist.snapshot(25)

        ids_all = np.repeat(np.arange(n_ue), n_bands)
        bands_all = np.tile(np.arange(n_bands), n_ue)
        for pub_slot in (15, 25):
            h = torch.randn((len(ids_all), 2, 256, 4), dtype=torch.complex64, generator=gen).to(device)
            beams = torch.linalg.qr(torch.randn((len(ids_all), 4, 4), dtype=torch.complex64, generator=gen))[0].to(device)
            rb = (torch.linalg.qr(torch.randn((len(ids_all), 4, 4, 4), dtype=torch.complex64, generator=gen))[0].to(device)
                  if use_rank_beams else None)
            energy = sounding_beam_energy(h.cpu()).numpy()
            snr = rng_np.uniform(1., 30., size=len(ids_all)).astype(np.float32)
            pred.publish(ids_all, bands_all, h, beams, energy, snr, pub_slot, covariance=frozen, rank_beams=rb)
            if not use_aging:
                break
        if use_aging:
            # Create diverse coherences: 0.0, 1.0, and intermediate k/16 values
            pred.advance(45)
            pred.coherence[0, :] = 1.0
            pred.coherence[1, :] = 0.0
            pred.coherence[2, 0] = 1.0
            pred.coherence[3, 0] = 0.0
        return pred

    def _sample_groups(self, n_cells=3, n_per_cell=6, n_bands=5):
        users_list, ranks_list, bands_list = [], [], []
        for c in range(n_cells):
            base = c * n_per_cell
            for b in range(n_bands):
                # Solos (all 4 ranks)
                for u in range(base, base + 4):
                    for r in (1, 2, 3, 4):
                        users_list.append([u, -1, -1, -1])
                        ranks_list.append([r, 0, 0, 0])
                        bands_list.append(b)
                # Pairs (all 4 rank modes)
                for u0, u1 in combinations(range(base, base + 4), 2):
                    for r0, r1 in _SHARED_RANKS[2]:
                        users_list.append([u0, u1, -1, -1])
                        ranks_list.append([r0, r1, 0, 0])
                        bands_list.append(b)
                # Triples (all 4 rank modes)
                for u0, u1, u2 in combinations(range(base, base + 4), 3):
                    for r0, r1, r2 in _SHARED_RANKS[3]:
                        users_list.append([u0, u1, u2, -1])
                        ranks_list.append([r0, r1, r2, 0])
                        bands_list.append(b)
                # Quad
                users_list.append([base, base + 1, base + 2, base + 3])
                ranks_list.append([1, 1, 1, 1])
                bands_list.append(b)
        return np.asarray(users_list, int), np.asarray(ranks_list, int), np.asarray(bands_list, int)

    def test_top4_and_solo_dirs_0ulp_including_tiny_tie_edge_case(self):
        # Include sub-1e-16 powers where adding +3.0 in float64 collapses distinct float32 values
        p = np.zeros((6, 128), dtype=np.float32)
        p[0, [50, 10, 2, 100]] = [1e-18, 0.0, 0.5, 0.5]
        p[1, [120, 5, 6, 7]] = [1e-20, 1e-20, 0.25, 0.75]
        p[2:] = np.random.default_rng(77).random((4, 128)).astype(np.float32)
        pred = MatchedPrediction(np.zeros(6, int), (65,), "cpu")
        h = torch.zeros((6, 2, 256, 4), dtype=torch.complex64)
        beams = torch.eye(4, dtype=torch.complex64).expand(6, 4, 4).clone()
        cov = CausalMuCovariance(1, 1, "cpu").snapshot(5)
        pred.publish(np.arange(6), np.zeros(6, int), h, beams, p, np.ones(6), 4, covariance=cov)
        np.testing.assert_array_equal(pred.solo_dirs[:, 0], select_directions(p))
        grp_u = np.array([
            [0, -1, -1, -1],
            [1, -1, -1, -1],
            [0, 1, -1, -1],
            [0, 2, 3, -1],
            [0, 1, 4, 5],
        ])
        grp_b = np.zeros(len(grp_u), dtype=int)
        got = pred._select_group_directions_cached(grp_u, grp_b)
        ref = _select_group_directions(pred.power[grp_u.clip(min=0), grp_b[:, None]], grp_u >= 0)
        np.testing.assert_array_equal(got, ref)

    def _check_evaluate_groups_and_states(self, device):
        users, ranks, bands = self._sample_groups()
        for dmrs_csi in ("ice", "rce"):
            for use_aging in (False, True):
                for use_rank_beams in (False, True):
                    pred = self._build_predictor(device, dmrs_csi=dmrs_csi, use_aging=use_aging,
                                                 use_rank_beams=use_rank_beams)
                    ref = _ref_evaluate_groups(pred, users, ranks, bands)
                    got = pred.evaluate_groups(users, ranks, bands)
                    np.testing.assert_allclose(got, ref, atol=1e-6, rtol=1e-6)

                    if use_aging:
                        # Verify evaluate_group_states + mix_group_rates == evaluate_groups within <=1e-6
                        # across multiple coherence snapshots!
                        states = pred.evaluate_group_states(users, ranks, bands)
                        for slot in (45, 70, 200):
                            pred.advance(slot)
                            expected = _ref_evaluate_groups(pred, users, ranks, bands)
                            rates = np.zeros((len(bands), 2, 4), dtype=np.float64)
                            w_all = np.where(ranks > 0, pred.coherence[users.clip(min=0), bands[:, None]], 1.)
                            for i in range(len(bands)):
                                st = states[i]
                                ns = st.shape[0]
                                r_i = np.zeros((2, 4), dtype=np.float64)
                                for s in range(ns):
                                    older = (s & (1 << np.arange(4))) != 0
                                    ws = np.where(older, 1. - w_all[i], w_all[i]).prod()
                                    if ws != 0.0:
                                        r_i += ws * st[s]
                                rates[i] = r_i
                            vals = pred.mix_group_rates(rates)
                            rebuilt = np.zeros((*users.shape, 2, 4), dtype=np.float32)
                            rows, owners, layer = np.nonzero(np.arange(4) < ranks[..., None])
                            stream = (ranks.cumsum(1) - ranks)[rows, owners] + layer
                            rebuilt[rows, owners, :, layer] = vals[rows, :, stream]
                            np.testing.assert_allclose(rebuilt, expected, atol=1e-6, rtol=1e-6)

    def test_evaluate_groups_and_states_0ulp_cpu(self):
        self._check_evaluate_groups_and_states("cpu")

    def test_empty_queries_with_none_covariance(self):
        # PairScheduler._refresh() queries evaluate([], [], [], return_states=True) on early
        # slots before any SRS report has published a FrozenMuCovariance snapshot.
        for use_aging in (False, True):
            speed = np.full(3, 30.) if use_aging else np.zeros(3)
            pred = MatchedPrediction([0, 0, 0], (65, 13), "cpu", speed_kmh=speed)
            self.assertIsNone(pred.covariance)
            empty1 = np.empty(0, dtype=int)
            empty4 = np.empty((0, 4), dtype=int)
            out_s = pred.evaluate(empty1, empty1, empty1, return_states=True)
            out_m = pred.evaluate(empty1, empty1, empty1, return_states=False)
            self.assertEqual(out_s.shape, (0, 4, 4, 2, 2, 4) if use_aging else (0, 4, 2, 2, 4))
            self.assertEqual(out_m.shape, (0, 4, 2, 2, 4))
            self.assertEqual(pred.evaluate_groups(empty4, empty4, empty1).shape, (0, 4, 2, 4))
            self.assertEqual(pred.evaluate_group_states(empty4, empty4, empty1), [])

            link = BandLink((65, 13))
            sched = PairScheduler(link, np.arange(3)[None])
            rx = SimpleNamespace(available=np.zeros((3, 2), dtype=bool), mu_prediction=pred)
            sched._refresh(rx)
            self.assertEqual(len(sched.owner), 0)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() > 0, "CUDA required")
    def test_evaluate_groups_and_states_0ulp_cuda(self):
        self._check_evaluate_groups_and_states("cuda:0")


class Phase1FDOCCSchedulerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.link = BandLink(min_mcs=0, dmrs_symbols=2)

    def _run_fdocc_parity(self, device):
        n_cells, n_per_cell, n_bands = 4, 6, 5
        n_ue = n_cells * n_per_cell
        members = np.arange(n_ue, dtype=int).reshape(n_cells, n_per_cell)
        serving = np.repeat(np.arange(n_cells), n_per_cell)
        rng = np.random.default_rng(404)
        gen = torch.Generator().manual_seed(405)

        pred = MatchedPrediction(serving, self.link.widths, device,
                                 dmrs_csi="rce", speed_kmh=rng.uniform(3., 30., n_ue), dmrs_symbols=2)
        cov_hist = CausalMuCovariance(n_cells, n_bands, device)
        for step in range(3):
            c = np.arange(n_cells)
            b = (np.arange(n_cells) + step) % n_bands
            d = np.array([rng.choice(128, size=8, replace=False) for _ in range(n_cells)])
            h_cov = torch.randn((n_cells, 2, 16, 4), dtype=torch.complex64, generator=gen)
            cov_hist.observe(4 + 5 * step, c, b, d, (h_cov @ h_cov.mH + torch.eye(16)).to(device))

        def publish_all(slot):
            frozen = cov_hist.snapshot(slot)
            ids_all = np.repeat(np.arange(n_ue), n_bands)
            bands_all = np.tile(np.arange(n_bands), n_ue)
            h = torch.randn((len(ids_all), 2, 256, 4), dtype=torch.complex64, generator=gen).to(device)
            beams = torch.linalg.qr(torch.randn((len(ids_all), 4, 4), dtype=torch.complex64, generator=gen))[0].to(device)
            rb = torch.linalg.qr(torch.randn((len(ids_all), 4, 4, 4), dtype=torch.complex64, generator=gen))[0].to(device)
            energy = sounding_beam_energy(h.cpu()).numpy()
            snr = rng.uniform(0.5, 40., size=len(ids_all)).astype(np.float32)
            pred.publish(ids_all, bands_all, h, beams, energy, snr, slot, covariance=frozen, rank_beams=rb)

        publish_all(20)
        publish_all(30)
        rx = SimpleNamespace(available=pred.last_report >= 0, mu_prediction=pred)
        sched = FDOCCScheduler(self.link, members)
        ref_sched = FDOCCScheduler(self.link, members)

        # Verify exact candidate ordering in _shared_candidates (unlocked + retry-locked)
        retry = np.zeros((n_ue, n_bands), dtype=bool)
        retry[0, 0] = True
        retry[1, 0] = True
        retry[6, 2] = True
        retry_rank = np.zeros(n_ue, dtype=int)
        retry_rank[[0, 1, 6]] = [1, 1, 2]
        retry_port = np.zeros(n_ue, dtype=int)
        retry_port[[0, 1, 6]] = [0, 2, 0]
        ready = rx.available & ~retry.any(1)[:, None]
        solo_val = rng.uniform(0., 100., size=(n_ue, n_bands))
        solo_val[2, 1] = solo_val[3, 1]  # tie-breaking check
        sb, su, sr, sp, sfb, sfree = sched._shared_candidates(ready, solo_val, retry, retry_rank, retry_port)
        ref_groups, ref_fb, ref_free = _ref_fdocc_shared_candidates(ref_sched, ready, solo_val, retry,
                                                                    retry_rank, retry_port)
        self.assertEqual(len(sb), len(ref_groups))
        np.testing.assert_array_equal(sfb, ref_fb)
        np.testing.assert_array_equal(sfree, ref_free)
        for i, (gb, gu, gr, gp) in enumerate(ref_groups):
            self.assertEqual(int(sb[i]), gb)
            self.assertEqual(tuple(su[i, :len(gu)].tolist()), gu)
            self.assertTrue(np.all(su[i, len(gu):] == -1))
            self.assertEqual(tuple(sr[i, :len(gr)].tolist()), gr)
            self.assertEqual(tuple(sp[i, :len(gp)].tolist()), gp)

        # Multi-slot parity: same epoch (unchanged coherence -> cache hit -> aged coherence -> OLLA/probe/HARQ/FTP)
        # followed by publish() epoch bump!
        offsets = rng.uniform(-8., 8., size=(n_ue, 7))
        for step_idx, slot in enumerate((35, 35, 50, 75, 110)):
            if step_idx == 4:
                publish_all(105)
            pred.advance(slot)
            history = rng.uniform(1., 500., size=n_ue)
            eligible = rng.random(n_ue) < .85
            if step_idx == 1:
                # Fix 4 eligible UEs/cell so every shortlist is deterministic across history/aging/FTP changes.
                eligible_4 = np.zeros(n_ue, dtype=bool)
                for c_i in range(n_cells):
                    eligible_4[c_i * n_per_cell:c_i * n_per_cell + 4] = True
                retry_s = np.zeros((n_ue, n_bands), dtype=bool)
                r_rank = np.zeros(n_ue, dtype=int)
                r_port = np.zeros(n_ue, dtype=int)
                scheduled = []
                probe = np.zeros(n_ue, dtype=bool)
                # Warm cache once on this epoch
                _ = sched.allocate(rx, history, eligible_4, retry_s, r_rank, r_port, offsets, probe,
                                   scheduled_retries=scheduled, available_bits=None)
                ab = rng.integers(500, 50000, n_ue)
                # Changing history, available_bits, AND advancing coherence within the same epoch
                # must incur ZERO evaluate_groups / evaluate_group_states calls!
                with patch.object(pred, "evaluate_groups", side_effect=AssertionError("unexpected evaluate_groups")), \
                     patch.object(pred, "evaluate_group_states",
                                  side_effect=AssertionError("unexpected evaluate_group_states")):
                    got = sched.allocate(rx, history * 1.3, eligible_4, retry_s, r_rank, r_port, offsets, probe,
                                         scheduled_retries=scheduled, available_bits=ab)
                    pred.advance(slot + 15)
                    got_aged = sched.allocate(rx, history, eligible_4, retry_s, r_rank, r_port, offsets, probe,
                                              scheduled_retries=scheduled, available_bits=ab)
                ref_aged = _ref_fdocc_allocate(ref_sched, rx, history, eligible_4, retry_s, r_rank, r_port,
                                               offsets, probe, scheduled_retries=scheduled, available_bits=ab)
                for f in fields(PairGrant):
                    if f.name == "pred":
                        np.testing.assert_allclose(getattr(got_aged, f.name), getattr(ref_aged, f.name),
                                                   atol=1e-6, rtol=1e-6)
                    else:
                        np.testing.assert_array_equal(getattr(got_aged, f.name), getattr(ref_aged, f.name))
                # Restore slot coherence for step 1 comparison
                pred.advance(slot)
                ref = _ref_fdocc_allocate(ref_sched, rx, history * 1.3, eligible_4, retry_s, r_rank, r_port,
                                          offsets, probe, scheduled_retries=scheduled, available_bits=ab)
            else:
                offsets = offsets + rng.uniform(-1.5, 1.5, size=(n_ue, 7))
                if step_idx == 2:
                    offsets[0] = -25.  # trigger floor probe & rescue
                probe = rng.random(n_ue) < .5
                retry_s = retry.copy() if step_idx in (2, 3) else np.zeros((n_ue, n_bands), dtype=bool)
                r_rank = retry_rank.copy() if step_idx in (2, 3) else np.zeros(n_ue, dtype=int)
                r_port = retry_port.copy() if step_idx in (2, 3) else np.zeros(n_ue, dtype=int)
                scheduled = []
                if step_idx in (2, 3):
                    old_sinr = np.zeros((3, 2, 4))
                    old_sinr[:, :, 0] = 8.
                    old_sinr[2, :, 1] = 8.
                    saved = sched.nack_forecasts(np.array([0, 1, 6]), old_sinr, np.array([0, 0, 2]),
                                                 np.array([1, 1, 2]), np.array([12, 10, 14]), np.zeros(3))
                    scheduled = [
                        (0, SimpleNamespace(mcs=12, scheduling_forecast=saved.get(0),
                                            token=SimpleNamespace(bits=2000))),
                        (1, SimpleNamespace(mcs=10, scheduling_forecast=saved.get(1),
                                            token=SimpleNamespace(bits=1800))),
                        (6, SimpleNamespace(mcs=14, scheduling_forecast=saved.get(6),
                                            token=SimpleNamespace(bits=4000))),
                    ]
                ab = rng.integers(500, 50000, n_ue) if step_idx % 2 == 1 else None
                got = sched.allocate(rx, history, eligible, retry_s, r_rank, r_port, offsets, probe,
                                     scheduled_retries=scheduled, available_bits=ab)
                ref = _ref_fdocc_allocate(ref_sched, rx, history, eligible, retry_s, r_rank, r_port,
                                          offsets, probe, scheduled_retries=scheduled, available_bits=ab)

            for f in fields(PairGrant):
                if f.name == "pred":
                    np.testing.assert_allclose(
                        getattr(got, f.name), getattr(ref, f.name), atol=1e-6, rtol=1e-6,
                        err_msg=f"Mismatch in field {f.name} at step {step_idx} (slot={slot}, device={device})",
                    )
                else:
                    np.testing.assert_array_equal(
                        getattr(got, f.name), getattr(ref, f.name),
                        err_msg=f"Mismatch in field {f.name} at step {step_idx} (slot={slot}, device={device})",
                    )

        # Swapping to a brand-new predictor instance with the SAME epoch must invalidate cache
        pred2 = MatchedPrediction(serving, self.link.widths, device,
                                  dmrs_csi="rce", speed_kmh=np.zeros(n_ue), dmrs_symbols=2)
        frozen2 = cov_hist.snapshot(120)
        ids_all = np.repeat(np.arange(n_ue), n_bands)
        bands_all = np.tile(np.arange(n_bands), n_ue)
        h2 = torch.randn((len(ids_all), 2, 256, 4), dtype=torch.complex64, generator=gen).to(device) * 0.2
        beams2 = torch.linalg.qr(torch.randn((len(ids_all), 4, 4), dtype=torch.complex64, generator=gen))[0].to(device)
        pred2.publish(ids_all, bands_all, h2, beams2, sounding_beam_energy(h2.cpu()).numpy(),
                      np.full(len(ids_all), 5., dtype=np.float32), 120, covariance=frozen2)
        pred2.epoch = pred.epoch  # force identical integer epoch on different predictor instance
        rx2 = SimpleNamespace(available=pred2.last_report >= 0, mu_prediction=pred2)
        zero_r = np.zeros((n_ue, n_bands), dtype=bool)
        zero_v = np.zeros(n_ue, dtype=int)
        got2 = sched.allocate(rx2, np.ones(n_ue), np.ones(n_ue, dtype=bool), zero_r, zero_v, zero_v,
                              np.zeros((n_ue, 7)), None)
        ref2 = _ref_fdocc_allocate(ref_sched, rx2, np.ones(n_ue), np.ones(n_ue, dtype=bool), zero_r, zero_v, zero_v,
                                   np.zeros((n_ue, 7)), None)
        for f in fields(PairGrant):
            if f.name == "pred":
                np.testing.assert_allclose(getattr(got2, f.name), getattr(ref2, f.name), atol=1e-6, rtol=1e-6)
            else:
                np.testing.assert_array_equal(getattr(got2, f.name), getattr(ref2, f.name))

    def test_fdocc_scheduler_0ulp_cpu(self):
        self._run_fdocc_parity("cpu")

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() > 0, "CUDA required")
    def test_fdocc_scheduler_0ulp_cuda(self):
        self._run_fdocc_parity("cuda:0")


class Phase1PairSchedulerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_raw0_static_encodable_and_bit_nextafter_0ulp(self):
        for widths, min_mcs in (((65, 65, 65, 65, 13), 0), ((65, 13), 3), ((1,), 0)):
            link = BandLink(widths, min_mcs=min_mcs)
            rng = np.random.default_rng(505)
            members = np.arange(6, dtype=int).reshape(2, 3)
            sched = PairScheduler(link, members)
            n_bands = len(widths)

            class _Pred:
                epoch = 1
                use_aging = True
                age_epoch = 0
                coherence = np.ones((6, n_bands), dtype=np.float32)

                def evaluate(self, u, v, b, return_states=False):
                    r = np.random.default_rng(506)
                    out = np.zeros((len(u), 4, 4, 2, 2, 4), dtype=np.float32)
                    out[:] = r.lognormal(1.2, 1.5, size=out.shape).astype(np.float32)
                    return np.log1p(out) if return_states else out[:, 0]

                def mix(self, states, u, v, b):
                    tail = (slice(None),) + (None,) * 4
                    a = (1. - self.coherence[u, b])[tail]
                    b_w = np.where(v >= 0, 1. - self.coherence[v.clip(min=0), b], 0.)[tail]
                    return np.expm1((1. - b_w) * ((1. - a) * states[:, 0] + a * states[:, 1])
                                    + b_w * ((1. - a) * states[:, 2] + a * states[:, 3]))

            pred = _Pred()
            rx = SimpleNamespace(available=np.ones((6, n_bands), dtype=bool), mu_prediction=pred)
            sched._refresh(rx)

            # Compare breaks against exact np.nextafter reference
            raw_full = sched.raw
            np.testing.assert_array_equal(sched.raw0, raw_full[:, 0])
            threshold = sched.edges[sched.band, sched.layers - 1]
            valid_col = np.isfinite(threshold) & np.isfinite(raw_full)
            ratio = np.divide(threshold, sched.eff, out=np.full_like(threshold, np.inf), where=valid_col)
            lower = np.where(valid_col, np.nextafter(ratio, 0.), 0.)
            ratio = np.where(valid_col & (sched.eff * lower >= threshold), lower, ratio)
            ratio = np.where(valid_col & (sched.eff * ratio < threshold), np.nextafter(ratio, np.inf), ratio)
            ref_breaks = np.minimum.accumulate(ratio[:, ::-1], axis=1)[:, ::-1]
            np.testing.assert_array_equal(sched.breaks, ref_breaks)

            # Test age update + _select parity against BandLink.select_with_prob
            pred.coherence[0, 0] = 0.5
            pred.age_epoch = 1
            sched._refresh(rx)
            for offsets in (rng.uniform(-15., 15., size=6), rng.uniform(-15., 15., size=(6, 7))):
                for probe in (None, rng.random(6) < .5):
                    col, fl, exp_bits = sched._select(offsets, probe)
                    c, b, g, mode, side = np.nonzero(sched.row >= 0)
                    x = sched.grid[c, b, g, mode, side]
                    off_row = offsets[sched.owner, sched.context] if offsets.ndim == 2 else offsets[sched.owner]
                    pr_row = None if probe is None else probe[sched.owner]
                    ref_mcs, ref_fl, ref_p = link.select_with_prob(x, b, sched.layers, off_row, floor_probe=pr_row)
                    got_mcs = np.where(col >= 0, col + link.min_mcs, -1)
                    np.testing.assert_array_equal(got_mcs, ref_mcs)
                    np.testing.assert_array_equal(fl, ref_fl)
                    j = col.clip(min=0)
                    ref_exp = link.tbs[b, sched.layers - 1, j] * np.where(ref_mcs >= 0, 1. - ref_p, 0.)
                    np.testing.assert_array_equal(exp_bits, ref_exp)

        # Edge values for bit-level nextafter (0.0, min_subnormal, max_subnormal, min_normal, powers of 2, +inf)
        edge_ratios = np.array([
            0.0,
            np.int64(1).view(np.float64),
            np.int64(0x000fffffffffffff).view(np.float64),
            np.int64(0x0010000000000000).view(np.float64),
            0.5, 1.0, 2.0, 1024.0,
            np.finfo(np.float64).max,
        ], dtype=np.float64)
        bits = edge_ratios.view(np.int64)
        pos_finite = (bits > 0) & (bits < 0x7ff0000000000000)
        got_down = np.where(pos_finite, bits - 1, 0).view(np.float64)
        ref_down = np.nextafter(edge_ratios, 0.0)
        np.testing.assert_array_equal(got_down, ref_down)
        with np.errstate(over="ignore"):
            got_up = (bits + 1).view(np.float64)
            ref_up = np.nextafter(edge_ratios, np.inf)
        np.testing.assert_array_equal(got_up, ref_up)


if __name__ == "__main__":
    unittest.main()
