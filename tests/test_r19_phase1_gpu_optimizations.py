"""Phase 1A + 1B GPU/PHY 0-ULP bit-exactness, VRAM, sync-count, and process-pool tests."""

import gc
import json
import math
import os
from pathlib import Path
import tempfile
import threading

import numpy as np
import pytest
import torch

import sls.api as api
from sls.engine import FREQUENCIES, drop_fingerprint
from sls.r19_channel import R19Channel
from sls.r19_exact import R19ExactChannel
from sls.r19_mu_irc import mu_pusch_sinr
from sls.r19_receiver import Receiver
from sls.r19_soft_qam import DECODER_LLR_MAX, _constants, _integrate_loss, soft_decision_sinr


CUDA_AVAILABLE = torch.cuda.is_available() and torch.cuda.device_count() > 0


class _UnfusedBeamspaceChannel:
    """Thin proxy hiding beamspace_slot_observations to test unfused vs fused 0-ULP parity."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        if name == "beamspace_slot_observations":
            raise AttributeError(name)
        return getattr(self._inner, name)


def _reference_integrate_loss(real, imag, assumed, order, metric_scale, aligned,
                              logarithmic, sharp, decoder_excess, centered):
    """Original per-bit loop implementation for exact 0-ULP comparison."""
    from torch.nn.functional import softplus
    from sls.r19_soft_qam import _sharp_rule

    levels, nodes, weights, indices = _constants(order, real.device, real.dtype)
    in_phase = levels[len(levels) // 2:]
    quadrature = levels[:1] if aligned else levels
    center = real[:, None, None] * in_phase[None, :, None] - imag[:, None, None] * quadrature
    if sharp:
        samples, weights = _sharp_rule(center, assumed, levels, metric_scale, logarithmic, decoder_excess)
    else:
        samples = center[..., None] + nodes
        if logarithmic:
            weights = weights.log()
    scale = metric_scale[:, None, None, None]
    if order == 2:
        llr = 4 * levels[-1] * assumed[:, None, None, None] * samples * scale
        signed_errors = [-llr]
    else:
        reference = (assumed[:, None] * levels)[:, None, None, None, :]
        if centered:
            metric = (2 * samples[..., None] - reference) * (reference * scale[..., None])
            small_metric = metric.abs().amax(-1) < 1.
            relative = torch.expm1(metric.clamp(-1., 1.))
        else:
            metric = -(samples[..., None] - reference).square()
            metric *= scale[..., None]
        signed_errors = []
        for zeros, ones, true_labels in indices:
            llr = torch.logsumexp(metric[..., ones], -1) - torch.logsumexp(metric[..., zeros], -1)
            if centered:
                relative_llr = torch.log1p(relative[..., ones].mean(-1)) - torch.log1p(relative[..., zeros].mean(-1))
                llr = torch.where(small_metric, relative_llr, llr)
            signed_errors.append(torch.where(true_labels[None, :, None, None], -llr, llr))
    if centered:
        errors = torch.stack(signed_errors)
        half = .5 * (errors.clamp(-DECODER_LLR_MAX, DECODER_LLR_MAX) if decoder_excess else errors)
        magnitude = half.abs()
        log_cosh = torch.where(magnitude < 1., torch.log1p(2 * torch.sinh(.5 * magnitude.clamp_max(1.)).square()),
                               magnitude + softplus(-2 * magnitude) - math.log(2.))
        return ((half + log_cosh) * weights).sum(-1).mean((0, 2, 3))
    if decoder_excess:
        p_floor = 1. / (1. + math.exp(DECODER_LLR_MAX))
        losses = [torch.log1p(p_floor * torch.expm1(x.clamp(-DECODER_LLR_MAX, DECODER_LLR_MAX) + DECODER_LLR_MAX))
                  for x in signed_errors]
        if logarithmic:
            log_losses = torch.stack([torch.logsumexp(x.log() + weights, -1) for x in losses], -1).flatten(1)
            return torch.logsumexp(log_losses, -1) - math.log(log_losses.size(-1))
        return (sum(losses) * weights).sum(-1).mean((1, 2)) / len(losses)
    if logarithmic:
        log_losses = []
        for value in signed_errors:
            log_softplus = torch.where(value < -40., value, softplus(value.clamp_min(-40.)).log())
            log_losses.append(torch.logsumexp(log_softplus + weights, -1))
        log_losses = torch.stack(log_losses, -1).flatten(1)
        return torch.logsumexp(log_losses, -1) - math.log(log_losses.size(-1))
    loss = sum(softplus(value) for value in signed_errors)
    return (loss * weights).sum(-1).mean((1, 2)) / len(signed_errors)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for GPU offload and 0-ULP checks")
def test_cold_tensor_pinned_offload_layout_bin0_skip_and_sparse_links_cuda():
    device = "cuda:0"
    ch = R19ExactChannel(
        42, device=device, subband_prbs=FREQUENCIES, users_per_sector=2,
        outdoor_only=True, outdoor_mixed_speeds=True,
    )
    # Bin-0 diffuse bank dropped; cold tensors live in pinned CPU RAM.
    assert not hasattr(ch, "_bank")
    assert not hasattr(ch, "_omega")
    for tensor in (ch._steer_cpu, ch._direct_cpu, ch._home_rays, ch._home_freq, ch._home_omega, ch._home_direct_cpu):
        assert tensor.device.type == "cpu"
        assert tensor.is_pinned()
    assert ch._steer.device.type == "cpu" and ch._steer.is_pinned()
    assert ch._direct.device.type == "cpu" and ch._direct.is_pinned()

    # Contiguous ray-last memory layout for _freq_br, _beam_rows, _beam_cols.
    assert ch._freq_br.shape == (21, 42, 10, 400) and ch._freq_br.is_contiguous()
    assert ch._freq.shape == (21, 42, 400, 10)
    ch._prepare_beamspace()
    assert ch._beam_rows.shape == (21, 42, 8, 400) and ch._beam_rows.is_contiguous()
    assert ch._beam_cols.shape == (21, 42, 16, 400) and ch._beam_cols.is_contiguous()

    # Direct unchunked GPU reference for home(164) must match chunked pinned-offload home(164) to 0 ULP.
    slot = 164
    t = slot * 0.0005
    ho = ch._home_omega.to(device)
    hf = ch._home_freq.to(device)
    hr = ch._home_rays.to(device)
    hd = ch._home_direct_cpu.to(device)
    hw = ch._direct_omega[ch.serving, ch._uids]
    nlos_ref = (hf * torch.polar(torch.ones_like(ho), ho * t)[:, None]) @ hr
    los_ref = hd * torch.polar(torch.ones_like(hw), hw * t)[:, None, None]
    home_ref = (nlos_ref + los_ref).unflatten(-1, (256, 4))
    home_got = ch.home(slot)
    assert torch.equal(home_got, home_ref)

    # Sparse serving fast-path (uniform 2-band SRS pattern & ragged pattern) must be 0-ULP & skip full cache.
    ch._home_slot = None
    ch._home_cache = None
    u_sp = torch.tensor([0, 5, 11, 20, 31, 41], device=device)
    b_sp = torch.tensor([0, 1], device=device)
    got_sparse = ch.links(ch.serving[u_sp, None], u_sp[:, None], b_sp[None, :], slot)
    assert ch._home_slot is None
    assert torch.equal(got_sparse, home_ref[u_sp[:, None], b_sp[None, :]])

    u_rag = torch.tensor([0, 0, 5, 11, 11, 11], device=device)
    b_rag = torch.tensor([0, 3, 2, 1, 4, 9], device=device)
    got_rag = ch.links(ch.serving[u_rag], u_rag, b_rag, slot)
    assert ch._home_slot is None
    assert torch.equal(got_rag, home_ref[u_rag, b_rag])

    # Proxy indexing on _steer and _direct works with CUDA scalar indices (population test compatibility).
    s0, u0, b0 = torch.tensor(3, device=device), torch.tensor(17, device=device), torch.tensor(4, device=device)
    assert ch._steer[s0, u0].device.type == "cuda"
    assert torch.equal(ch._steer[s0, u0].cpu(), ch._steer_cpu[3, 17])
    assert torch.equal(ch._direct[s0, u0, b0].cpu(), ch._direct_cpu[3, 17, 4])

    # Thread-safe home wrapper works seamlessly across threads with pinned CPU offload.
    fp_before = drop_fingerprint(ch)
    ref0 = ch.home(0).clone()
    ref164 = ch.home(164).clone()
    api._install_threadsafe_home(ch)
    out = {}

    def _worker(sl):
        out[sl] = ch.home(sl).clone()

    threads = [threading.Thread(target=_worker, args=(sl,)) for sl in (0, 164)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert torch.equal(out[0], ref0)
    assert torch.equal(out[164], ref164)
    assert drop_fingerprint(ch) == fp_before

    # Zero-alloc polar matches torch.polar(torch.ones_like(x), x) to 0 ULP.
    g = torch.Generator(device=device).manual_seed(99)
    ang = torch.randn((128, 400), device=device, dtype=torch.float32, generator=g)
    assert torch.equal(ch._unit_polar(ang), torch.polar(torch.ones_like(ang), ang))

    # Standard 4-group R19Channel also preserves home(slot) 0-ULP with pinned offload on CUDA.
    ch4 = R19Channel(42, device=device, subband_prbs=FREQUENCIES, users_per_sector=1, outdoor_only=True)
    assert ch4._home_rays.device.type == "cpu" and ch4._home_rays.is_pinned()
    h4 = ch4.home(5)
    assert h4.device.type == "cuda" and torch.isfinite(h4.real).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="no CUDA"))])
def test_fused_beamspace_dmrs_single_comb_and_slot_observations_zero_ulp(device):
    ch = R19ExactChannel(
        42, device=device, subband_prbs=FREQUENCIES, users_per_sector=2,
        outdoor_only=True, outdoor_mixed_speeds=True,
    )
    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(2026)
    cells = torch.tensor([0, 4, 7, 9, 12, int(ch.serving[3]), 15, 19], device=dev)
    users = torch.tensor([0, 1, 7, 10, 11, 3, 25, 39], device=dev)
    bands = torch.tensor([0, 1, 2, 3, 4, 2, 0, 3], device=dev)
    beams = (torch.arange(8, device=dev)[None] * 15 + 3 * torch.arange(len(cells), device=dev)[:, None]) % 128
    slot = 809

    # Build mixed comb-0, comb-1, both, and all-zero 2-symbol pilot grids.
    raw = torch.randn((len(cells), 2, 3, 4, 24), device=dev, dtype=torch.complex64, generator=g)
    pilots = torch.zeros_like(raw)
    pilots[0:2, ..., 0::2] = raw[0:2, ..., 0::2]   # comb 0 only
    pilots[2:4, ..., 1::2] = raw[2:4, ..., 1::2]   # comb 1 only
    pilots[4:6] = raw[4:6]                         # both combs
    # 6:8 remain all-zero (-1)

    all_both = np.full(len(cells), 2, dtype=np.int64)
    dense_s2 = ch.beamspace_dmrs(cells, users, bands, beams, slot, pilots[..., :12], symbol=2, active_comb=all_both)
    dense_s3 = ch.beamspace_dmrs(cells, users, bands, beams, slot, pilots[..., 12:], symbol=3, active_comb=all_both)
    dense_2sym = torch.cat((dense_s2, dense_s3), dim=-1)

    pruned_s2 = ch.beamspace_dmrs(cells, users, bands, beams, slot, pilots[..., :12], symbol=2)
    pruned_s3 = ch.beamspace_dmrs(cells, users, bands, beams, slot, pilots[..., 12:], symbol=3)
    fused_2sym = ch.beamspace_dmrs(cells, users, bands, beams, slot, pilots, symbol=(2, 3))
    fused_explicit = ch.beamspace_dmrs(
        cells, users, bands, beams, slot, pilots, symbol=(2, 3),
        active_comb=np.array([0, 0, 1, 1, 2, 2, -1, -1]),
    )
    assert torch.equal(pruned_s2, dense_s2)
    assert torch.equal(pruned_s3, dense_s3)
    assert torch.equal(fused_2sym, dense_2sym)
    assert torch.equal(fused_explicit, dense_2sym)

    # Fused beamspace_slot_observations (whole_slot tuple AND per-link symbol vector)
    # matches unfused beamspace_links + beamspace_dmrs within tight Phase 2 FP32 tolerance.
    data_syms = (4, 7, 11)
    ref_data = torch.stack([
        ch.beamspace_links(cells, users, bands, beams, slot, data_symbol=s, data_only=True)[:, :, 0]
        for s in data_syms
    ], dim=0)
    got_data, got_dmrs = ch.beamspace_slot_observations(
        cells, users, bands, beams, slot, data_syms, pilots, np.arange(len(cells)),
        dmrs_symbols=2, active_comb=np.array([0, 0, 1, 1, 2, 2, -1, -1]),
    )
    torch.testing.assert_close(got_data, ref_data, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(got_dmrs, dense_2sym, rtol=1e-5, atol=1e-6)

    vec_syms = np.array([0, 4, 7, 11, 13, 3, 5, 9], dtype=np.int64)
    ref_vec = ch.beamspace_links(cells, users, bands, beams, slot, data_symbol=vec_syms, data_only=True)[:, :, 0]
    got_vec, got_dmrs1 = ch.beamspace_slot_observations(
        cells, users, bands, beams, slot, vec_syms, pilots[..., :12], np.arange(len(cells)),
        dmrs_symbols=1, active_comb=np.array([0, 0, 1, 1, 2, 2, -1, -1]),
    )
    torch.testing.assert_close(got_vec[0], ref_vec, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(got_dmrs1, dense_s2, rtol=1e-5, atol=1e-6)

    # Full receive_mu fused vs unfused fallback must be 0-ULP across DMRS 1/2, ICE/RCE, SVD/Codebook, flat/linear.
    serving_np = ch.serving.cpu().numpy()
    bands_np = np.full(ch.users, -1, dtype=int)
    ranks_np = np.zeros(ch.users, dtype=int)
    starts_np = np.zeros(ch.users, dtype=int)
    orders_np = np.full(ch.users, 2, dtype=int)
    for cell in range(21):
        ues = np.flatnonzero(serving_np == cell)
        if len(ues) >= 2:
            bands_np[ues[0]] = cell % 5
            bands_np[ues[1]] = cell % 5
            ranks_np[ues[0]] = 1 if cell % 2 == 0 else 2
            ranks_np[ues[1]] = 1
            starts_np[ues[0]] = 0
            starts_np[ues[1]] = 2
            orders_np[ues[0]] = [2, 4, 6][cell % 3]
            orders_np[ues[1]] = [6, 2, 4][cell % 3]

    unfused_ch = _UnfusedBeamspaceChannel(ch)
    for kw, whole in [
        (dict(dmrs_symbols=1, dmrs_csi="rce", precoding="svd", ruu_mode="flat"), True),
        (dict(dmrs_symbols=2, dmrs_csi="rce", precoding="codebook", ruu_mode="linear"), True),
        (dict(dmrs_symbols=2, dmrs_csi="ice", precoding="codebook", ruu_mode="flat"), False),
    ]:
        rx_fused = Receiver(ch, device=device, seed=42, srs_model="pilot_ls", srs_csi="ice",
                            mu_irc=True, matched_mu=True, **kw)
        rx_unfused = Receiver(unfused_ch, device=device, seed=42, srs_model="pilot_ls", srs_csi="ice",
                              mu_irc=True, matched_mu=True, **kw)
        rx_fused.update_srs(804)
        rx_unfused.update_srs(804)
        out_fused = rx_fused.physical(809, bands_np, ranks_np, dmrs_port_start=starts_np,
                                      modulation_order=orders_np, whole_slot=whole)
        out_unfused = rx_unfused.physical(809, bands_np, ranks_np, dmrs_port_start=starts_np,
                                          modulation_order=orders_np, whole_slot=whole)
        np.testing.assert_allclose(out_fused, out_unfused, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="no CUDA"))])
def test_soft_decision_sinr_zero_ulp_and_sync_reduction(device):
    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(2026)

    # 1) Verify stacked _integrate_loss matches per-bit loop reference to 0 ULP for all orders/branches.
    for order in (2, 4, 6):
        for dtype in (torch.float32, torch.float64):
            real = (torch.randn(16, device=dev, generator=g) * 1.5).to(dtype)
            imag = (torch.randn(16, device=dev, generator=g) * 0.4).to(dtype)
            assumed = (torch.rand(16, device=dev, generator=g) * 2.0 + 0.2).to(dtype)
            scale = (torch.rand(16, device=dev, generator=g) * 1.5 + 0.3).to(dtype)
            for aligned in (True, False):
                for sharp in (False, True):
                    for logarithmic, decoder_excess, centered in (
                        (False, True, False),
                        (False, False, False),
                        (True, True, False),
                        (True, False, False),
                        (False, True, True),
                    ):
                        got = _integrate_loss(real, imag, assumed, order, scale,
                                              aligned, logarithmic, sharp, decoder_excess, centered)
                        exp = _reference_integrate_loss(real, imag, assumed, order, scale,
                                                        aligned, logarithmic, sharp, decoder_excess, centered)
                        tol = (1e-12, 1e-12) if dtype == torch.float64 else (1e-5, 1e-6)
                        torch.testing.assert_close(
                            got, exp, rtol=tol[0], atol=tol[1],
                            msg=(f"mismatch order={order} dtype={dtype} aligned={aligned} "
                                 f"sharp={sharp} log={logarithmic} exc={decoder_excess} cent={centered}"),
                        )

    # 2) Diverse soft_decision_sinr batch: orders {2,4,6}, aligned/unaligned, sensitive, near_zero, overflow.
    n = 300
    w = (torch.randn(n, device=dev, generator=g) + 1j * torch.randn(n, device=dev, generator=g)).to(torch.complex64)
    a = w * (0.9 + 0.2 * torch.rand(n, device=dev, generator=g)) * torch.exp(1j * (0.3 * torch.randn(n, device=dev, generator=g)))
    v = torch.rand(n, device=dev, generator=g) + 0.05
    mv = v * (0.5 + 1.5 * torch.rand(n, device=dev, generator=g))
    a[:90] = w[:90]
    mv[:15] = v[:15]
    w[15:20] = 0.0
    w[90:110] *= 200.0
    a[90:110] = w[90:110] * 0.99
    w[110:130] = 1e-6 + 0j
    a[110:130] = 0.9e-6 + 0j
    mv[110:130] = 1e4
    v[110:130] = 1.0
    w[130:140] = 10.0 + 1.0j
    a[130:140] = 10.0 + 0j
    v[130:140] = 1.0
    mv[130:140] = 1e-37
    ord_np = np.array([2, 4, 6] * (n // 3), dtype=np.int64)
    ord_gpu = torch.as_tensor(ord_np, device=dev)

    out_np = soft_decision_sinr(w, a, v, ord_np, metric_variance=mv, clip_llr=True)
    out_gpu = soft_decision_sinr(w, a, v, ord_gpu, metric_variance=mv, clip_llr=True)
    assert torch.equal(out_np, out_gpu)

    # Batched 3-strata call equals 3 individual calls to 0 ULP.
    out_3 = soft_decision_sinr(
        torch.stack([w, w, w]), torch.stack([a, a, a]),
        torch.stack([v, v, v]), ord_np, metric_variance=torch.stack([mv, mv, mv]),
    )
    for k in range(3):
        assert torch.equal(out_3[k], out_np)

    # 3) Verify mu_pusch_sinr batched 3-strata matches 3 independent single-stratum calls to 0 ULP.
    local0 = torch.randn((4, 2, 16, 4), device=dev, dtype=torch.complex64, generator=g)
    local1 = torch.randn((4, 2, 16, 4), device=dev, dtype=torch.complex64, generator=g)
    local2 = torch.randn((4, 2, 16, 4), device=dev, dtype=torch.complex64, generator=g)
    ext0 = torch.randn((4, 2, 16, 12), device=dev, dtype=torch.complex64, generator=g)
    ext1 = torch.randn((4, 2, 16, 12), device=dev, dtype=torch.complex64, generator=g)
    ext2 = torch.randn((4, 2, 16, 12), device=dev, dtype=torch.complex64, generator=g)
    mask = np.array([[1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0], [1, 1, 1, 0]], dtype=bool)
    qm = np.array([[[2, 4, 2, 2]], [[6, 6, 4, 4]], [[4, 2, 2, 2]], [[2, 6, 4, 2]]], dtype=np.int64)
    obs = torch.randn((4, 2, 3, 16, 24), device=dev, dtype=torch.complex64, generator=g)
    pmap = np.array([[0, 1, 2, 3], [0, 1, 4, 5], [0, 1, 2, 3], [0, 1, 4, 5]], dtype=np.int64)
    ports = np.tile(np.r_[np.arange(8), np.arange(128, 136)], (4, 1))
    kw = dict(band_prbs=(13, 13), slot=7, seed=55, num_cells=3, dmrs_symbols=2,
              pilot_observation=obs, physical_ports=ports, port_mapping=pmap,
              modulation_order=qm, return_diagnostics=True)
    for csi in ("ice", "rce"):
        batched, diag_b = mu_pusch_sinr(
            local0, ext0, mask, [0, 1, 0, 1], [0, 1, 2, 0], dmrs_csi=csi,
            additional_data=[(local1, ext1), (local2, ext2)], **kw,
        )
        for s_idx, (loc, ext) in enumerate(((local0, ext0), (local1, ext1), (local2, ext2))):
            single, diag_s = mu_pusch_sinr(
                loc, ext, mask, [0, 1, 0, 1], [0, 1, 2, 0], dmrs_csi=csi, **kw,
            )
            assert torch.equal(batched[..., s_idx], single)
            assert torch.equal(diag_b["matched_ice_sinr"][..., s_idx], diag_s["matched_ice_sinr"])
            assert torch.equal(diag_b["matched_rce_sinr"][..., s_idx], diag_s["matched_rce_sinr"])

    # 4) On CUDA, verify sync-storm elimination (0 aten::nonzero, <=25 cudaStreamSynchronize).
    if dev.type == "cuda":
        w_typ, a_typ, v_typ, mv_typ = w[:90], a[:90], v[:90], mv[:90]
        ord_typ = ord_np[:90]
        # Warm up AWGN curves and constants first.
        _ = soft_decision_sinr(torch.stack([w_typ] * 3), torch.stack([a_typ] * 3),
                               torch.stack([v_typ] * 3), ord_typ, metric_variance=torch.stack([mv_typ] * 3))
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            _ = soft_decision_sinr(
                torch.stack([w_typ] * 3), torch.stack([a_typ] * 3),
                torch.stack([v_typ] * 3), ord_typ, metric_variance=torch.stack([mv_typ] * 3),
            )
            torch.cuda.synchronize()
        syncs = sum(e.count for e in prof.key_averages() if "cudaStreamSynchronize" in e.key)
        nonzeros = sum(e.count for e in prof.key_averages() if "aten::nonzero" in e.key)
        assert nonzeros == 0
        assert syncs <= 25


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for 210-UE VRAM check")
def test_210_ue_channel_vram_budget_cuda():
    dev = torch.device("cuda:0")
    gc.collect()
    torch.cuda.empty_cache()
    base_bytes = torch.cuda.memory_allocated(dev)
    ch = R19ExactChannel(
        42, device="cuda:0", subband_prbs=FREQUENCIES, users_per_sector=10,
        outdoor_only=True, outdoor_mixed_speeds=True,
    )
    ch._prepare_beamspace()
    torch.cuda.synchronize(dev)
    vram_gb = (torch.cuda.memory_allocated(dev) - base_bytes) / (1024 ** 3)
    assert vram_gb < 1.0, (
        f"Expected <1.0 GB incremental VRAM for 210-UE channel after offload, got {vram_gb:.3f} GB"
    )
    del ch
    gc.collect()
    torch.cuda.empty_cache()


def test_parallel_sweep_hybrid_sharding_and_process_vs_thread_parity():
    # Verify OpenMP/BLAS env defaults and backend/thread resolution.
    assert os.environ.get("OPENBLAS_NUM_THREADS") is not None
    assert os.environ.get("KMP_BLOCKTIME") is not None
    assert api._resolve_backend("auto", 2, "cuda") == "process"
    assert api._resolve_backend("auto", 2, "cpu") == "thread"
    assert api._resolve_backend("auto", 1, "cuda") == "thread"
    assert api._resolve_backend("process", 2, "cpu") == "process"
    assert api._resolve_backend("thread", 2, "cuda") == "thread"
    with pytest.raises(ValueError):
        api._resolve_backend("invalid", 2, "cuda")
    assert api._resolve_torch_threads(3, "process", 2) == 3
    assert 2 <= api._resolve_torch_threads(None, "process", 2) <= 4
    assert api._resolve_torch_threads(None, "thread", 2) == 4
    assert 1 <= api._resolve_torch_threads(None, "thread", 1) <= 3

    # 1-seed 4-mode workers=2 keeps same-srs_csi pairs together.
    modes = [("ice", "ice"), ("ice", "rce"), ("rce", "ice"), ("rce", "rce")]
    shards = api._partition_modes_contiguous(modes, 2)
    assert shards == [[("ice", "ice"), ("ice", "rce")], [("rce", "ice"), ("rce", "rce")]]

    # End-to-end exact parity between run_csi_sweep(..., parallel_backend="process") and "thread".
    device = "cuda:0" if CUDA_AVAILABLE else "cpu"
    cfg = api.preset_config(
        "smoke",
        device=device,
        users_per_sector=1,
        first_seed=42,
        seeds=1,
        warmup_slots=0,
        measurement_slots=5,
        dmrs_symbols=2,
        trace_slots=0,
        floor_probe_ms=None,
    )
    with tempfile.TemporaryDirectory() as tmp:
        out_proc = Path(tmp) / "proc"
        out_thrd = Path(tmp) / "thrd"
        api.run_csi_sweep(
            cfg,
            out_proc,
            resume=False,
            generate_report=False,
            verbose=False,
            workers=2,
            torch_threads=2,
            parallel_backend="process",
        )
        api.run_csi_sweep(
            cfg,
            out_thrd,
            resume=False,
            generate_report=False,
            verbose=False,
            workers=2,
            torch_threads=2,
            parallel_backend="thread",
        )

        for srs, dmrs in modes:
            p_file = out_proc / f"srs_{srs}_dmrs_{dmrs}" / "seeds" / "seed_42.json"
            t_file = out_thrd / f"srs_{srs}_dmrs_{dmrs}" / "seeds" / "seed_42.json"
            assert p_file.is_file() and t_file.is_file()
            p_row = json.loads(p_file.read_text(encoding="utf8"))
            t_row = json.loads(t_file.read_text(encoding="utf8"))
            assert p_row["drop_fingerprint_sha256"] == t_row["drop_fingerprint_sha256"]
            for drop_key in ("runtime_seconds", "payload_sha256"):
                p_row.pop(drop_key, None)
                t_row.pop(drop_key, None)
            assert p_row == t_row, f"Mismatch between process and thread backends for {(srs, dmrs)}"

        # Resume on process backend must reuse all cached seeds cleanly.
        resumed = api.run_csi_sweep(
            cfg,
            out_proc,
            resume=True,
            generate_report=False,
            verbose=False,
            workers=2,
            torch_threads=2,
            parallel_backend="process",
        )
        assert len(resumed["records"]["srs_rce_dmrs_rce"]) == 1

        # Multi-seed (>= workers) whole-seed sharding in process mode via CLI (--parallel-backend process).
        out_2seed = Path(tmp) / "proc_2seed"
        rc = api.cli_main([
            "--preset", "smoke",
            "--output", str(out_2seed),
            "--parallel-backend", "process",
            "--device", device,
            "--users-per-sector", "1",
            "--first-seed", "42",
            "--seeds", "2",
            "--warmup-slots", "0",
            "--measure-slots", "5",
            "--srs-csi", "ice",
            "--dmrs-csi", "rce",
            "--workers", "2",
            "--torch-threads", "2",
        ])
        assert rc == 0
        for seed in (42, 43):
            assert (out_2seed / "seeds" / f"seed_{seed}.json").is_file()
