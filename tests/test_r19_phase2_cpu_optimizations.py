"""Numerical equivalence, VRAM, incremental-refresh, and micro-benchmark tests for Phase 2 CPU optimizations."""
import unittest
from dataclasses import fields
from itertools import combinations
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sls.r19_causal_covariance import CausalMuCovariance, _matrix_indices, _port_indices
from sls.r19_fd_occ_scheduler import FDOCCScheduler, _SHARED_RANKS
from sls.r19_link import BandLink
from sls.r19_mu_prediction import MatchedPrediction, _select_group_directions, select_directions
from sls.r19_mu_radio import sounding_beam_energy
from sls.r19_pair_scheduler import PairGrant, PairScheduler


# ---------------------------------------------------------------------------
# Exact FP64 reference implementations (no Phase 2 shortcuts)
# ---------------------------------------------------------------------------

def _ref_cov_lookup_fp64(frozen, cells, bands, directions):
    cells = torch.as_tensor(cells, dtype=torch.long)
    bands = torch.as_tensor(bands, dtype=torch.long)
    dirs = torch.as_tensor(directions, dtype=torch.long)
    if frozen.excess is None:
        return torch.eye(16, dtype=torch.complex128).expand(len(cells), 2, 16, 16)
    group = cells * frozen.bands + bands
    ports = _port_indices(dirs)
    idx = _matrix_indices(group, ports)
    matrix = frozen.excess[idx].permute(0, 3, 1, 2)
    mass = frozen.exposure[idx]
    matrix = matrix / (1.0 + mass[:, None])
    diagonal = matrix.diagonal(dim1=-2, dim2=-1)
    diagonal_mass = mass.diagonal(dim1=-2, dim2=-1)[:, None]
    power = (diagonal.real + frozen.prior_power[group, :, None] / (1.0 + diagonal_mass)).clamp_min(0.0)
    diagonal.copy_(power)
    host = matrix.to(device="cpu", dtype=torch.complex128)
    values, vectors = torch.linalg.eigh((host + host.mH) * 0.5)
    psd = (vectors * values.clamp_min(0.0).unsqueeze(-2)) @ vectors.mH
    scale = (power.to(torch.float64) / psd.diagonal(dim1=-2, dim2=-1).real.clamp_min(1e-20)).sqrt()
    return torch.eye(16, dtype=torch.complex128) + psd * (scale.unsqueeze(-1) * scale.unsqueeze(-2))


def _ref_sinr_from_gram_fp64(gram, count, dmrs_variance):
    dim = gram.shape[-1]
    eye = torch.eye(dim, dtype=torch.complex128)
    inverse = torch.linalg.inv(gram + eye)
    mse = inverse.diagonal(dim1=-2, dim2=-1).real
    transfer = gram @ inverse
    desired = transfer.diagonal(dim1=-2, dim2=-1).real.clamp_min(0.0)
    if dmrs_variance:
        power = (inverse.mH @ transfer).diagonal(dim1=-2, dim2=-1).real.clamp_min(0.0)
        variance = desired * mse + dmrs_variance * count * power
        return desired.square() / torch.where(variance > 0.0, variance, 1.0)
    return desired / mse


@torch.inference_mode()
def _ref_evaluate_group_states_fp64(pred, users, ranks, bands):
    users, ranks, bands = (np.asarray(a, dtype=int) for a in (users, ranks, bands))
    safe = users.clip(min=0)
    if not len(bands):
        return []
    unique, inverse = np.unique(np.column_stack((users, bands)), axis=0, return_inverse=True)
    group_users, group_bands = unique[:, :4], unique[:, 4]
    directions = _select_group_directions(pred.power[group_users.clip(min=0), group_bands[:, None]], group_users >= 0)
    use_rank = pred.rank_response is not None
    cov_u = _ref_cov_lookup_fp64(pred.covariance, pred.serving[group_users[:, 0]], group_bands, directions)
    chol_all = torch.linalg.cholesky(cov_u)[inverse]
    dirs_all = directions[inverse]
    rows, owners, layer = np.nonzero(np.arange(4) < ranks[..., None])
    stream = (ranks.cumsum(1) - ranks)[rows, owners] + layer
    stream_users = np.broadcast_to(safe[:, :1], safe.shape).copy()
    stream_users[rows, stream] = safe[rows, owners]
    stream_layers = np.zeros_like(safe)
    stream_layers[rows, stream] = layer
    stream_rank_idx = np.zeros_like(safe)
    stream_rank_idx[rows, stream] = ranks[rows, owners] - 1
    scales = np.zeros_like(ranks, dtype=np.float64)
    scales[rows, stream] = ranks[rows, owners].astype(np.float64) ** -0.5

    def whiten(bank):
        u_t = torch.as_tensor(stream_users[:, :, None], dtype=torch.long)
        b_t = torch.as_tensor(bands[:, None, None], dtype=torch.long)
        d_t = torch.as_tensor(dirs_all[:, None], dtype=torch.long)
        if use_rank:
            r_t = torch.as_tensor(stream_rank_idx[:, :, None], dtype=torch.long)
            cfr = bank[u_t, b_t, r_t, d_t]
        else:
            cfr = bank[u_t, b_t, d_t]
        cfr = torch.take_along_dim(cfr, torch.as_tensor(stream_layers[:, :, None, None, None, None]), dim=-1).squeeze(-1)
        cols = cfr.permute(0, 3, 4, 2, 1).flatten(2, 3).to(torch.complex128) * torch.as_tensor(scales[:, None, None])
        return torch.linalg.solve_triangular(chol_all, cols, upper=False)

    current = whiten(pred.rank_response if use_rank else pred.response)
    count = torch.as_tensor(ranks.sum(1)[:, None, None], dtype=torch.float64)
    if not pred.use_aging:
        log_s = torch.log1p(_ref_sinr_from_gram_fp64(current.mH @ current, count, pred.dmrs_variance)).numpy()
        return [log_s[i:i + 1].copy() for i in range(len(bands))]
    previous = whiten(pred.alternate_rank_response if use_rank else pred.alternate_response)
    stream_owner = np.zeros_like(safe)
    stream_owner[rows, stream] = owners
    n_states = 1 << (ranks > 0).sum(1)
    max_s = int(n_states.max())
    buf = np.zeros((len(bands), max_s, 2, 4), dtype=np.float64)
    for st in range(max_s):
        older = (st & (1 << np.arange(4))) != 0
        w_ch = torch.where(torch.as_tensor(older[stream_owner])[:, None, None], previous, current)
        sinr = _ref_sinr_from_gram_fp64(w_ch.mH @ w_ch, count, pred.dmrs_variance)
        buf[:, st] = torch.log1p(sinr).numpy()
    return [buf[i, :int(n_states[i])].copy() for i in range(len(bands))]


@torch.inference_mode()
def _ref_evaluate_pair_fp64(pred, users, partners, bands, *, return_states=False):
    users, partners, bands = (np.asarray(a, dtype=int) for a in (users, partners, bands))
    paired = partners >= 0
    states = 4 if pred.use_aging else 1
    result = np.zeros((len(users), states, 4, 2, 2, 4), dtype=np.float32)
    use_rank = pred.rank_response is not None
    for use_pair in (False, True):
        idx = np.flatnonzero(paired == use_pair)
        if not idx.size:
            continue
        u, v, bb = users[idx], partners[idx], bands[idx]
        dirs = select_directions(pred.power[u, bb], pred.power[v, bb] if use_pair else None)
        cov = _ref_cov_lookup_fp64(pred.covariance, pred.serving[u], bb, dirs)
        chol = torch.linalg.cholesky(cov)
        u_t = torch.as_tensor(u, dtype=torch.long)[:, None]
        b_t = torch.as_tensor(bb, dtype=torch.long)[:, None]
        d_t = torch.as_tensor(dirs, dtype=torch.long)
        scale = pred.scales[int(use_pair)]
        count = scale.count_nonzero(-1)[None, :, None, None]
        for st in range(states if use_pair else min(states, 2)):
            e0 = bool(st & 1)
            e1 = bool(st & 2)
            if use_rank:
                b0 = pred.alternate_rank_response if e0 else pred.rank_response
                if use_pair:
                    b1 = pred.alternate_rank_response if e1 else pred.rank_response
                    v_t = torch.as_tensor(v, dtype=torch.long)[:, None]
                    r01 = torch.tensor([0, 1])[None, :, None]
                    f0 = b0[u_t[:, :, None], b_t[:, :, None], r01, d_t[:, None]].permute(
                        0, 1, 3, 4, 2, 5).flatten(3, 4)[..., :2]
                    f1 = b1[v_t[:, :, None], b_t[:, :, None], r01, d_t[:, None]].permute(
                        0, 1, 3, 4, 2, 5).flatten(3, 4)[..., :2]
                    cols = torch.cat((f0[:, [0, 0, 1, 1]], f1[:, [0, 1, 0, 1]]), dim=-1)
                else:
                    r03 = torch.arange(4)[None, :, None]
                    cols = b0[u_t[:, :, None], b_t[:, :, None], r03, d_t[:, None]].permute(
                        0, 1, 3, 4, 2, 5).flatten(3, 4)
                white = torch.linalg.solve_triangular(chol[:, None], cols.to(torch.complex128), upper=False)
                white = white * scale[None, :, None, None, :]
                r = white.mH @ white
            else:
                b0 = pred.alternate_response if e0 else pred.response
                cols = b0[u_t, b_t, d_t].permute(0, 2, 3, 1, 4).flatten(2, 3)
                if use_pair:
                    b1 = pred.alternate_response if e1 else pred.response
                    v_t = torch.as_tensor(v, dtype=torch.long)[:, None]
                    other = b1[v_t, b_t, d_t].permute(0, 2, 3, 1, 4).flatten(2, 3)
                    cols = torch.cat((cols[..., :2], other[..., :2]), dim=-1)
                white = torch.linalg.solve_triangular(chol, cols.to(torch.complex128), upper=False)
                gram = white.mH @ white
                norm = (scale[:, :, None] * scale[:, None, :])[None, :, None]
                r = gram[:, None] * norm
            vals = _ref_sinr_from_gram_fp64(r, count, pred.dmrs_variance).float().numpy()
            if use_pair:
                result[idx, st, :, 0, :, :2] = vals[..., :2]
                result[idx, st, :, 1, :, :2] = vals[..., 2:]
            else:
                result[idx, st, :, 0] = vals
    if not pred.use_aging:
        return result[:, 0]
    log_rates = np.log1p(result)
    return log_rates if return_states else pred.mix(log_rates, users, partners, bands)


def _ref_link_effective_numpy(link, x, bands, ranks, beta):
    used = (np.arange(4) < ranks[:, None])[:, None, :]
    present = used & (link.weights[bands, :, None] > 0.0)
    minimum = np.where(present, x, np.inf).min(axis=(1, 2))
    shift = np.maximum(minimum - 500.0, 0.0)
    centered = np.maximum(x - shift[:, None, None], 0.0)
    terms = np.exp(-centered[..., None] / beta[:, None, None, :])
    per_f = (terms * used[..., None]).sum(axis=2)
    mean = (per_f * link.weights[bands, :, None]).sum(axis=1) / ranks[:, None]
    with np.errstate(divide="ignore"):
        return np.clip(shift[:, None] - beta * np.log(mean), 0.001, 1.0e6)


# ---------------------------------------------------------------------------
# Phase 2 Unit Tests
# ---------------------------------------------------------------------------

class Phase2CovarianceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_canonical_sorted_cache_cholesky_whiten_and_diagonal_fastpath(self):
        rng = np.random.default_rng(701)
        gen = torch.Generator().manual_seed(702)
        hist = CausalMuCovariance(4, 5, "cpu")
        # Observe cells 0..2, leaving cell 3 completely unobserved (diagonal-only!)
        for step in range(4):
            c = np.array([0, 1, 2])
            b = np.array([step % 5, (step + 1) % 5, (step + 2) % 5])
            d = np.array([rng.choice(32, size=8, replace=False) for _ in range(3)])
            h = torch.randn((3, 2, 16, 4), dtype=torch.complex64, generator=gen)
            hist.observe(4 + 5 * step, c, b, d, h @ h.mH + torch.eye(16, dtype=torch.complex64))
        frozen = hist.snapshot(30)

        # 10 random permutations of the SAME 8 directions must share 1 canonical cache slot
        base_d = rng.choice(32, size=8, replace=False)
        perms = np.stack([rng.permutation(base_d) for _ in range(10)])
        c_q = np.zeros(10, dtype=int)
        b_q = np.zeros(10, dtype=int)
        got = frozen.lookup(c_q, b_q, perms)
        ref = _ref_cov_lookup_fp64(frozen, c_q, b_q, perms)
        self.assertEqual(frozen._cache_size, 1)
        torch.testing.assert_close(got, ref, atol=1e-12, rtol=1e-12)

        # Mix of observed off-diag blocks, observed-cell unobserved-beam diagonal blocks,
        # and completely unobserved cell-band blocks (tests diagonal fast path + parallel eigh >= 64!)
        n_mix = 80
        mc = rng.integers(0, 4, size=n_mix)
        mb = rng.integers(0, 5, size=n_mix)
        md = np.stack([rng.choice(128, size=8, replace=False) for _ in range(n_mix)])
        # Force several diagonal-only blocks in observed cell (beams 90..127 never observed)
        mc[:12] = 0
        mb[:12] = 0
        md[:12] = np.stack([rng.choice(np.arange(90, 128), size=8, replace=False) for _ in range(12)])
        got_m = frozen.lookup(mc, mb, md)
        ref_m = _ref_cov_lookup_fp64(frozen, mc, mb, md)
        torch.testing.assert_close(got_m, ref_m, atol=1e-12, rtol=1e-12)

        # Verify cached Cholesky L and whitening matrix L^{-1} against M_canon
        s_md = np.sort(md, axis=-1)
        m_canon = frozen.lookup(mc, mb, s_md)
        chol = frozen._lookup_cholesky_cpu(mc, mb, s_md)
        whiten = frozen._lookup_whiten_cpu(mc, mb, s_md)
        torch.testing.assert_close(chol @ chol.mH, m_canon, atol=1e-11, rtol=1e-11)
        eye16 = torch.eye(16, dtype=torch.complex128).expand_as(m_canon)
        torch.testing.assert_close(whiten @ m_canon @ whiten.mH, eye16, atol=1e-11, rtol=1e-11)
        # Repeat query hits cached whiten with 0 recomputation
        with patch("sls.r19_causal_covariance._whiten_cpu_parallel",
                   side_effect=AssertionError("unexpected whiten recompute")):
            whiten2 = frozen._lookup_whiten_cpu(mc, mb, s_md)
        self.assertTrue(torch.equal(whiten2, whiten))

    def test_cb_version_and_snapshot_pool_immutability(self):
        gen = torch.Generator().manual_seed(703)
        hist = CausalMuCovariance(3, 4, "cpu")
        cold0 = hist.snapshot(4)
        self.assertTrue(np.all(cold0.cb_version == 0))
        d = np.arange(8)[None]
        h = torch.randn((1, 2, 16, 4), dtype=torch.complex64, generator=gen)
        hist.observe(4, [1], [2], d, h @ h.mH + torch.eye(16, dtype=torch.complex64))
        s1 = hist.snapshot(9)
        self.assertGreater(s1.cb_version[1, 2], 0)
        mask_other = np.ones((3, 4), dtype=bool)
        mask_other[1, 2] = False
        self.assertTrue(np.all(s1.cb_version[mask_other] == 0))

        # Same-slot repeat snapshot preserves cb_version identically
        s1_same = hist.snapshot(9)
        np.testing.assert_array_equal(s1_same.cb_version, s1.cb_version)

        # Later slot decays prior only for observed (1, 2); unobserved stay 0
        s2 = hist.snapshot(14)
        self.assertNotEqual(s2.cb_version[1, 2], s1.cb_version[1, 2])
        self.assertTrue(np.all(s2.cb_version[mask_other] == 0))

        # Snapshot immutability across pool reuse and external excess reference
        ref_s1 = s1.lookup([1], [2], d).clone()
        ext_excess = s2.excess
        ext_clone = ext_excess.clone()
        del s1_same, s2
        hist.observe(14, [1], [2], d, 5.0 * torch.eye(16, dtype=torch.complex64)[None, None].expand(1, 2, 16, 16))
        s3 = hist.snapshot(19)
        s4 = hist.snapshot(24)
        torch.testing.assert_close(s1.lookup([1], [2], d), ref_s1, atol=0.0, rtol=0.0)
        self.assertTrue(torch.equal(ext_excess, ext_clone))
        self.assertNotEqual(s3.cb_version[1, 2], s4.cb_version[1, 2])

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() > 0, "CUDA required")
    def test_zero_cuda_vram_allocation(self):
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()

        n_cells, n_per_cell, n_bands = 21, 10, 5
        n_ue = n_cells * n_per_cell
        serving = np.repeat(np.arange(n_cells), n_per_cell)
        rng = np.random.default_rng(704)
        gen = torch.Generator().manual_seed(705)

        cov_hist = CausalMuCovariance(n_cells, n_bands, "cuda:0")
        pred = MatchedPrediction(serving, (65, 65, 65, 65, 13), "cuda:0",
                                 dmrs_csi="rce", speed_kmh=np.full(n_ue, 30.0), dmrs_symbols=2)

        # Feed GPU observation and immediately release input tensor
        h_c = torch.randn((n_cells, 2, 16, 4), dtype=torch.complex64, generator=gen)
        obs_gpu = (h_c @ h_c.mH + torch.eye(16, dtype=torch.complex64)).to("cuda:0")
        dirs = np.stack([rng.choice(128, size=8, replace=False) for _ in range(n_cells)])
        cov_hist.observe(4, np.arange(n_cells), np.zeros(n_cells, dtype=int), dirs, obs_gpu)
        del obs_gpu

        frozen = cov_hist.snapshot(10)
        ids = np.arange(n_ue)
        bands = np.zeros(n_ue, dtype=int)
        h_gpu = torch.randn((n_ue, 2, 256, 4), dtype=torch.complex64, generator=gen).to("cuda:0")
        b_gpu = torch.eye(4, dtype=torch.complex64, device="cuda:0").expand(n_ue, 4, 4).clone()
        rb_gpu = torch.eye(4, dtype=torch.complex64, device="cuda:0").expand(n_ue, 4, 4, 4).clone()
        energy = sounding_beam_energy(h_gpu.cpu()).numpy()
        pred.publish(ids, bands, h_gpu, b_gpu, energy, np.full(n_ue, 10.0), 10,
                     covariance=frozen, rank_beams=rb_gpu)
        del h_gpu, b_gpu, rb_gpu

        pred.advance(25)
        u_q = np.array([[0, 1, 2, 3], [0, -1, -1, -1]])
        r_q = np.array([[1, 1, 1, 1], [4, 0, 0, 0]])
        b_q = np.array([0, 0])
        _ = pred.evaluate_group_states(u_q, r_q, b_q)
        _ = pred.evaluate_groups(u_q, r_q, b_q)
        _ = pred.evaluate([0, 0], [-1, 1], [0, 0], return_states=True)

        torch.cuda.synchronize()
        after = torch.cuda.memory_allocated()
        self.assertEqual(after - before, 0)


class Phase2MatchedPredictionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_sinr_from_gram_L_closed_form_and_unrolled_cholesky_exactness(self):
        gen = torch.Generator().manual_seed(801)
        for dmrs_csi in ("ice", "rce"):
            for dmrs_sym in (1, 2):
                pred = MatchedPrediction([0], (65,), "cpu", dmrs_csi=dmrs_csi, dmrs_symbols=dmrs_sym)
                for l_cnt in (1, 2, 3, 4):
                    w = torch.randn((64, 2, 16, l_cnt), dtype=torch.complex128, generator=gen)
                    g = w.mH @ w
                    # Normal, zero, tiny 1e-20, and strong 1e4 collinear Gram -> <1e-11 exactness
                    g[0].zero_()
                    g[1] = g[1] * 1e-20
                    v1 = torch.randn((2, l_cnt, 1), dtype=torch.complex128, generator=gen)
                    g[2] = 1e4 * (v1 @ v1.mH)
                    got = pred._sinr_from_gram_L(g, l_cnt)
                    ref = _ref_sinr_from_gram_fp64(g, float(l_cnt), pred.dmrs_variance)
                    torch.testing.assert_close(got, ref, atol=1e-11, rtol=1e-11)

                    # Extreme cond=1e9 rank-1 Gram (FP64 conditioning floor eps*cond ~ 2e-7)
                    g_hi = 1e9 * (v1 @ v1.mH)
                    got_hi = pred._sinr_from_gram_L(g_hi, l_cnt)
                    ref_hi = _ref_sinr_from_gram_fp64(g_hi, float(l_cnt), pred.dmrs_variance)
                    torch.testing.assert_close(got_hi, ref_hi, atol=2e-6, rtol=2e-6)

    def test_evaluate_group_states_and_evaluate_fp64_equivalence(self):
        n_cells, n_per_cell, n_bands = 3, 5, 3
        n_ue = n_cells * n_per_cell
        serving = np.repeat(np.arange(n_cells), n_per_cell)
        rng = np.random.default_rng(802)
        gen = torch.Generator().manual_seed(803)

        cov_hist = CausalMuCovariance(n_cells, n_bands, "cpu")
        for step in range(3):
            c = np.arange(n_cells)
            b = (np.arange(n_cells) + step) % n_bands
            d = np.stack([rng.choice(128, size=8, replace=False) for _ in range(n_cells)])
            hc = torch.randn((n_cells, 2, 16, 4), dtype=torch.complex64, generator=gen)
            cov_hist.observe(4 + 5 * step, c, b, d, hc @ hc.mH + torch.eye(16, dtype=torch.complex64))
        frozen = cov_hist.snapshot(25)

        ids_all = np.repeat(np.arange(n_ue), n_bands)
        bands_all = np.tile(np.arange(n_bands), n_ue)
        h1 = torch.randn((len(ids_all), 2, 256, 4), dtype=torch.complex64, generator=gen)
        h2 = torch.randn((len(ids_all), 2, 256, 4), dtype=torch.complex64, generator=gen)
        b1 = torch.linalg.qr(torch.randn((len(ids_all), 4, 4), dtype=torch.complex64, generator=gen))[0]
        b2 = torch.linalg.qr(torch.randn((len(ids_all), 4, 4), dtype=torch.complex64, generator=gen))[0]
        rb1 = torch.linalg.qr(torch.randn((len(ids_all), 4, 4, 4), dtype=torch.complex64, generator=gen))[0]
        rb2 = torch.linalg.qr(torch.randn((len(ids_all), 4, 4, 4), dtype=torch.complex64, generator=gen))[0]
        e1 = sounding_beam_energy(h1).numpy()
        e2 = sounding_beam_energy(h2).numpy()
        snr = rng.uniform(0.5, 35.0, size=len(ids_all)).astype(np.float32)

        # Build comprehensive group queries (solos r=1..4, pairs, triples, quads)
        u_l, r_l, b_l = [], [], []
        for c in range(n_cells):
            base = c * n_per_cell
            for b in range(n_bands):
                for u in range(base, base + 4):
                    for r in (1, 2, 3, 4):
                        u_l.append([u, -1, -1, -1]); r_l.append([r, 0, 0, 0]); b_l.append(b)
                for u0, u1 in combinations(range(base, base + 4), 2):
                    for r0, r1 in _SHARED_RANKS[2]:
                        u_l.append([u0, u1, -1, -1]); r_l.append([r0, r1, 0, 0]); b_l.append(b)
                for u0, u1, u2 in combinations(range(base, base + 4), 3):
                    for r0, r1, r2 in _SHARED_RANKS[3]:
                        u_l.append([u0, u1, u2, -1]); r_l.append([r0, r1, r2, 0]); b_l.append(b)
                u_l.append([base, base + 1, base + 2, base + 3]); r_l.append([1, 1, 1, 1]); b_l.append(b)
        u_arr, r_arr, b_arr = np.asarray(u_l, int), np.asarray(r_l, int), np.asarray(b_l, int)

        # Pair/solo evaluate queries
        pu, pv, pb = [], [], []
        for c in range(n_cells):
            base = c * n_per_cell
            for b in range(n_bands):
                for u in range(base, base + 4):
                    pu.append(u); pv.append(-1); pb.append(b)
                for u0, u1 in combinations(range(base, base + 4), 2):
                    pu.append(u0); pv.append(u1); pb.append(b)
        pu, pv, pb = np.asarray(pu, int), np.asarray(pv, int), np.asarray(pb, int)

        for dmrs_csi in ("ice", "rce"):
            for use_aging in (False, True):
                for use_rank in (False, True):
                    speed = np.linspace(3.0, 30.0, n_ue) if use_aging else np.zeros(n_ue)
                    pred = MatchedPrediction(serving, (65, 65, 13), "cpu",
                                             dmrs_csi=dmrs_csi, speed_kmh=speed, dmrs_symbols=2)
                    pred.publish(ids_all, bands_all, h1, b1, e1, snr, 15, covariance=frozen,
                                 rank_beams=rb1 if use_rank else None)
                    if use_aging:
                        pred.publish(ids_all, bands_all, h2, b2, e2, snr, 25, covariance=frozen,
                                     rank_beams=rb2 if use_rank else None)
                        pred.advance(45)

                    # FP64 state equivalence (< 1e-11!)
                    got_st = pred.evaluate_group_states(u_arr, r_arr, b_arr)
                    ref_st = _ref_evaluate_group_states_fp64(pred, u_arr, r_arr, b_arr)
                    self.assertEqual(len(got_st), len(ref_st))
                    for g_i, r_i in zip(got_st, ref_st):
                        np.testing.assert_allclose(g_i, r_i, atol=1e-11, rtol=1e-11)

                    # evaluate() SVD & codebook equivalence (< 1e-6 float32!)
                    got_ev = pred.evaluate(pu, pv, pb, return_states=use_aging)
                    ref_ev = _ref_evaluate_pair_fp64(pred, pu, pv, pb, return_states=use_aging)
                    np.testing.assert_allclose(got_ev, ref_ev, atol=1e-6, rtol=1e-6)
                    if use_aging:
                        got_mix = pred.evaluate(pu, pv, pb, return_states=False)
                        ref_mix = _ref_evaluate_pair_fp64(pred, pu, pv, pb, return_states=False)
                        np.testing.assert_allclose(got_mix, ref_mix, atol=1e-6, rtol=1e-6)


class Phase2SchedulerAndLinkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.link2 = BandLink(min_mcs=0, dmrs_symbols=2)
        cls.link1 = BandLink(min_mcs=0, dmrs_symbols=1)

    def test_fdocc_incremental_invalidation_exactness(self):
        n_cells, n_per_cell, n_bands = 3, 5, 3
        n_ue = n_cells * n_per_cell
        members = np.arange(n_ue, dtype=int).reshape(n_cells, n_per_cell)
        serving = np.repeat(np.arange(n_cells), n_per_cell)
        rng = np.random.default_rng(901)
        gen = torch.Generator().manual_seed(902)

        cov_hist = CausalMuCovariance(n_cells, n_bands, "cpu")
        pred = MatchedPrediction(serving, (65, 65, 13), "cpu",
                                 dmrs_csi="rce", speed_kmh=rng.uniform(3.0, 30.0, n_ue), dmrs_symbols=2)
        link = BandLink((65, 65, 13), min_mcs=0, dmrs_symbols=2)

        ids_all = np.repeat(np.arange(n_ue), n_bands)
        bands_all = np.tile(np.arange(n_bands), n_ue)
        for slot in (10, 20):
            h = torch.randn((len(ids_all), 2, 256, 4), dtype=torch.complex64, generator=gen)
            b = torch.linalg.qr(torch.randn((len(ids_all), 4, 4), dtype=torch.complex64, generator=gen))[0]
            rb = torch.linalg.qr(torch.randn((len(ids_all), 4, 4, 4), dtype=torch.complex64, generator=gen))[0]
            pred.publish(ids_all, bands_all, h, b, sounding_beam_energy(h).numpy(),
                         rng.uniform(1.0, 30.0, len(ids_all)), slot, covariance=cov_hist.snapshot(slot),
                         rank_beams=rb)

        rx = SimpleNamespace(available=pred.last_report >= 0, mu_prediction=pred)
        sched = FDOCCScheduler(link, members)
        pred.advance(25)
        hist_pf = rng.uniform(10.0, 200.0, n_ue)
        elig = np.ones(n_ue, dtype=bool)
        retry = np.zeros((n_ue, n_bands), dtype=bool)
        zr = np.zeros(n_ue, dtype=int)
        offs = rng.uniform(-5.0, 5.0, (n_ue, 6))
        probe = np.zeros(n_ue, dtype=bool)

        # Warm cache across all 3 cells x 3 bands
        _ = sched.allocate(rx, hist_pf, elig, retry, zr, zr, offs, probe)

        # Re-publish ONLY UE 0 on band 0 (cold cov stays cb_version=0 everywhere!)
        h_u0 = torch.randn((1, 2, 256, 4), dtype=torch.complex64, generator=gen)
        b_u0 = torch.linalg.qr(torch.randn((1, 4, 4), dtype=torch.complex64, generator=gen))[0]
        rb_u0 = torch.linalg.qr(torch.randn((1, 4, 4, 4), dtype=torch.complex64, generator=gen))[0]
        pred.publish([0], [0], h_u0, b_u0, sounding_beam_energy(h_u0).numpy(), [12.0], 25,
                     covariance=cov_hist.snapshot(25), rank_beams=rb_u0)
        self.assertEqual(pred.user_epoch[0, 0], 3)
        self.assertEqual(pred.user_epoch[5, 0], 2)

        queried_bands = []
        orig_eval_states = pred.evaluate_group_states

        def spy_eval_states(u, r, b):
            queried_bands.extend((int(u[i, 0]), int(b[i])) for i in range(len(b)))
            return orig_eval_states(u, r, b)

        with patch.object(pred, "evaluate_group_states", side_effect=spy_eval_states):
            got = sched.allocate(rx, hist_pf, elig, retry, zr, zr, offs, probe)
        # Only cell 0 band 0 (users 0..4) should have been re-evaluated!
        self.assertGreater(len(queried_bands), 0)
        for u0_q, b_q in queried_bands:
            self.assertEqual(serving[u0_q], 0)
            self.assertEqual(b_q, 0)

        # Exact parity with a brand-new cold FDOCCScheduler
        fresh = FDOCCScheduler(link, members)
        ref = fresh.allocate(rx, hist_pf, elig, retry, zr, zr, offs, probe)
        for f in fields(PairGrant):
            np.testing.assert_array_equal(getattr(got, f.name), getattr(ref, f.name))

        # Now observe PUSCH covariance ONLY on cell 2 band 1 and verify incremental invalidation
        hc = torch.randn((1, 2, 16, 4), dtype=torch.complex64, generator=gen)
        cov_hist.observe(25, [2], [1], np.arange(8)[None], hc @ hc.mH + torch.eye(16, dtype=torch.complex64))
        pred.publish([10], [1], h_u0, b_u0, sounding_beam_energy(h_u0).numpy(), [15.0], 30,
                     covariance=cov_hist.snapshot(30), rank_beams=rb_u0)
        queried_cells = set()

        def spy_eval_cells(u, r, b):
            for i in range(len(b)):
                queried_cells.add((int(serving[u[i, 0]]), int(b[i])))
            return orig_eval_states(u, r, b)

        with patch.object(pred, "evaluate_group_states", side_effect=spy_eval_cells):
            got2 = sched.allocate(rx, hist_pf, elig, retry, zr, zr, offs, probe)
        self.assertEqual(queried_cells, {(2, 1)})
        fresh2 = FDOCCScheduler(link, members)
        ref2 = fresh2.allocate(rx, hist_pf, elig, retry, zr, zr, offs, probe)
        for f in fields(PairGrant):
            np.testing.assert_array_equal(getattr(got2, f.name), getattr(ref2, f.name))

    def test_pair_scheduler_incremental_refresh_and_lazy_ftp3_ages(self):
        n_cells, n_per_cell, n_bands = 3, 5, 3
        n_ue = n_cells * n_per_cell
        members = np.arange(n_ue, dtype=int).reshape(n_cells, n_per_cell)
        serving = np.repeat(np.arange(n_cells), n_per_cell)
        rng = np.random.default_rng(903)
        gen = torch.Generator().manual_seed(904)

        cov_hist = CausalMuCovariance(n_cells, n_bands, "cpu")
        pred = MatchedPrediction(serving, (65, 65, 13), "cpu",
                                 dmrs_csi="rce", speed_kmh=rng.uniform(3.0, 30.0, n_ue), dmrs_symbols=1)
        link = BandLink((65, 65, 13), min_mcs=0, dmrs_symbols=1)

        ids_all = np.repeat(np.arange(n_ue), n_bands)
        bands_all = np.tile(np.arange(n_bands), n_ue)
        for slot in (10, 20):
            h = torch.randn((len(ids_all), 2, 256, 4), dtype=torch.complex64, generator=gen)
            b = torch.linalg.qr(torch.randn((len(ids_all), 4, 4), dtype=torch.complex64, generator=gen))[0]
            pred.publish(ids_all, bands_all, h, b, sounding_beam_energy(h).numpy(),
                         rng.uniform(1.0, 30.0, len(ids_all)), slot, covariance=cov_hist.snapshot(slot))

        rx = SimpleNamespace(available=pred.last_report >= 0, mu_prediction=pred)
        sched = PairScheduler(link, members)
        pred.advance(25)
        sched._refresh(rx)

        # Re-publish ONLY UE 0 on band 0 -> should evaluate ONLY 5 groups (solo 0 + 4 pairs with 0), not 135!
        h_u0 = torch.randn((1, 2, 256, 4), dtype=torch.complex64, generator=gen)
        b_u0 = torch.linalg.qr(torch.randn((1, 4, 4), dtype=torch.complex64, generator=gen))[0]
        pred.publish([0], [0], h_u0, b_u0, sounding_beam_energy(h_u0).numpy(), [15.0], 25,
                     covariance=cov_hist.snapshot(25))
        eval_counts = []
        orig_eval = pred.evaluate

        def spy_eval(u, v, b, **kw):
            eval_counts.append(len(u))
            return orig_eval(u, v, b, **kw)

        with patch.object(pred, "evaluate", side_effect=spy_eval):
            sched._refresh(rx)
        self.assertEqual(eval_counts, [5])

        fresh = PairScheduler(link, members)
        fresh._refresh(rx)
        for name in ("grid", "eff", "raw0", "breaks"):
            np.testing.assert_array_equal(getattr(sched, name), getattr(fresh, name))

        # Test lazy FTP3 _update_ages: only 20% eligible across 3 aging steps, then flip ALL eligible!
        hist_pf = rng.uniform(10.0, 200.0, n_ue)
        retry = np.zeros((n_ue, n_bands), dtype=bool)
        zr = np.zeros(n_ue, dtype=int)
        offs = rng.uniform(-6.0, 6.0, (n_ue, 6))
        probe = rng.random(n_ue) < 0.3

        sparse_elig = np.zeros(n_ue, dtype=bool)
        sparse_elig[[0, 5, 10]] = True
        for slot in (40, 55, 70):
            pred.advance(slot)
            got_sp = sched.allocate(rx, hist_pf, sparse_elig, retry, zr, zr, offs, probe)
            ref_sp = PairScheduler(link, members).allocate(rx, hist_pf, sparse_elig, retry, zr, zr, offs, probe)
            for f in fields(PairGrant):
                np.testing.assert_array_equal(getattr(got_sp, f.name), getattr(ref_sp, f.name))

        # Flip ALL UEs eligible at the SAME slot (age_epoch didn't change, deferred ages must catch up!)
        all_elig = np.ones(n_ue, dtype=bool)
        got_all = sched.allocate(rx, hist_pf, all_elig, retry, zr, zr, offs, probe)
        ref_all = PairScheduler(link, members).allocate(rx, hist_pf, all_elig, retry, zr, zr, offs, probe)
        for f in fields(PairGrant):
            np.testing.assert_array_equal(getattr(got_all, f.name), getattr(ref_all, f.name))

    def test_bandlink_torch_effective_large_batch_equivalence(self):
        rng = np.random.default_rng(905)
        n = 4096
        bands = rng.integers(0, len(self.link2.widths), size=n)
        ranks = rng.choice([1, 2, 3, 4], size=n, p=[0.4, 0.4, 0.1, 0.1])
        x = np.exp(rng.normal(1.2, 2.2, size=(n, 2, 4)))
        x[0] = 0.0
        x[1] = 1e7
        x[2] = 500.0
        x_clean, b, r, _ = self.link2._inputs(x, bands, ranks)
        got = self.link2._effective(x_clean, b, r, self.link2.beta[None])
        ref = _ref_link_effective_numpy(self.link2, x_clean, b, r, self.link2.beta[None])
        np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
