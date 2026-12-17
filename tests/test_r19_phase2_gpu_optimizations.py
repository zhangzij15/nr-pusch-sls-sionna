"""Phase 2 numerically equivalent (<1e-5..1e-6) GPU/PHY optimization verification tests."""

import math
from unittest.mock import patch

import numpy as np
import pytest
import torch

from sls.engine import BANDS, FREQUENCIES
from sls.r19_exact import R19ExactChannel
from sls.r19_mu_irc import covariance_from_snapshots
from sls.r19_mu_radio import _active_ue_transmission
from sls.r19_receiver import Receiver, srs_report_cache
from sls.r19_soft_qam import DECODER_LLR_MAX, _constants, _integrate_loss, _sharp_rule, soft_decision_sinr
from sls.r19_srs import estimate_sounding
from sls.r19_srs_pilots import full_hop_filters


CUDA_AVAILABLE = torch.cuda.is_available() and torch.cuda.device_count() > 0


def _dense_dmrs_reference(ch, cells, users, bands, beams, slot, pilots, sym_tuple):
    """Unfactored element-polar reference for beamspace_dmrs accuracy checks."""
    prbs = pilots.size(2)
    n_sym = len(sym_tuple)
    tones = 12 * prbs
    offset_hz = (torch.arange(tones, device=ch.device, dtype=ch._delays.dtype) - (tones - 1) / 2) * 30000.
    times = tuple((slot + (s + 0.5) / 14) * 0.0005 for s in sym_tuple)
    f = 2 * bands[:, None] + ch._beam_frequency
    doppler = ch._doppler[cells, users]
    delays = ch._delays[cells, users]
    center = ch._freq_br[cells[:, None], users[:, None], f]
    fields = ch._fields[cells, users].unflatten(-1, (2, 4)).transpose(1, 2)
    steering, direct = ch._selected_beams(cells, users, beams)
    direct_omega = ch._direct_omega[cells, users]
    los_delays = ch._los_delays[cells, users]
    los_freq = ch._los_frequency[cells[:, None], users[:, None], f]
    delay_angle = 2 * torch.pi * delays[:, :, None] * offset_hz
    los_delay_angle = 2 * torch.pi * los_delays[:, None] * offset_hz
    out = pilots.new_zeros((len(cells), 2, prbs, 16, 12 * n_sym))
    for s_idx, t_s in enumerate(times):
        p_sym = pilots if n_sym == 1 else pilots[..., 12 * s_idx:12 * (s_idx + 1)]
        tx = p_sym.transpose(-3, -2).flatten(-2)
        phase = doppler[:, :, None] * t_s - delay_angle
        evolution = center[..., None] * ch._unit_polar(phase)[:, None]
        emission = fields[:, :, None] @ tx[:, None]
        received = (steering[:, None, None] @ (emission * evolution[:, None])).transpose(1, 2).flatten(2, 3)
        los_phase = direct_omega[:, None] * t_s - los_delay_angle
        los_rotation = los_freq[..., None] * ch._unit_polar(los_phase)[:, None]
        received += (direct[:, None] @ tx) * los_rotation[:, :, None]
        out[..., 12 * s_idx:12 * (s_idx + 1)] = received.unflatten(-1, (prbs, 12)).transpose(-3, -2)
    return out


def _uncompacted_integrate_loss_ref(real, imag, assumed, order, metric_scale, aligned,
                                    logarithmic, sharp, decoder_excess, centered):
    """Original uncompacted logsumexp quadrature reference."""
    from torch.nn.functional import softplus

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
        half = 0.5 * (errors.clamp(-DECODER_LLR_MAX, DECODER_LLR_MAX) if decoder_excess else errors)
        magnitude = half.abs()
        log_cosh = torch.where(magnitude < 1., torch.log1p(2 * torch.sinh(0.5 * magnitude.clamp_max(1.)).square()),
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


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="no CUDA"))])
def test_factored_beamspace_dmrs_and_type1_slot_observations_equivalence(device):
    dev = torch.device(device)
    ch = R19ExactChannel(
        42, device=device, subband_prbs=FREQUENCIES, users_per_sector=2,
        outdoor_only=True, outdoor_mixed_speeds=True,
    )
    ch._prepare_beamspace()

    # Test ALL ranks 1..4, single-comb (0, 1), dual-comb (2), 1-sym and 2-sym DMRS, SVD & codebook.
    serving_np = ch.serving.cpu().numpy()
    active = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int64)
    bands_u = np.full(ch.users, -1, dtype=np.int64)
    ranks_u = np.zeros(ch.users, dtype=np.int64)
    starts_u = np.zeros(ch.users, dtype=np.int64)
    bands_u[active] = [0, 1, 2, 3, 4, 0, 2, 3]
    ranks_u[active] = [1, 1, 1, 1, 2, 2, 3, 4]
    starts_u[active] = [0, 1, 2, 3, 0, 2, 0, 0]

    for dmrs_symbols, precoding, ruu_mode in (
        (1, "svd", "flat"),
        (2, "codebook", "flat"),
        (2, "codebook", "linear"),
    ):
        rx = Receiver(
            ch, device=device, seed=42, band_prbs=BANDS, srs_model="pilot_ls", srs_csi="ice",
            dmrs_csi="rce", mu_irc=True, matched_mu=True, dmrs_symbols=dmrs_symbols,
            precoding=precoding, ruu_mode=ruu_mode,
        )
        rx.update_srs(804)
        slot = 809
        ue_pilots, _, _, ue_comb, factors = _active_ue_transmission(
            rx, slot, bands_u, ranks_u, starts_u, active, return_factors=True,
        )
        # Build cochannel links covering both serving and foreign sectors.
        cells = torch.tensor([int(serving_np[u]) for u in active] + [(int(serving_np[u]) + 7) % 21 for u in active],
                             device=dev, dtype=torch.long)
        tx_pos = torch.tensor(list(range(len(active))) * 2, device=dev, dtype=torch.long)
        users = torch.tensor(active[tx_pos.cpu().numpy()], device=dev, dtype=torch.long)
        bands_l = torch.tensor(bands_u[active][tx_pos.cpu().numpy()], device=dev, dtype=torch.long)
        beams = (torch.arange(8, device=dev)[None] * 15 + 3 * torch.arange(len(cells), device=dev)[:, None]) % 128
        link_comb = ue_comb[tx_pos.cpu().numpy()]

        sym_tuple = (2,) if dmrs_symbols == 1 else (2, 3)
        data_syms = (3, 7, 11) if dmrs_symbols == 1 else (4, 7, 11)
        pilots_links = ue_pilots[tx_pos]

        ref_dmrs = _dense_dmrs_reference(ch, cells, users, bands_l, beams, slot, pilots_links, sym_tuple)
        ref_data = torch.stack([
            ch.beamspace_links(cells, users, bands_l, beams, slot, data_symbol=s, data_only=True)[:, :, 0]
            for s in data_syms
        ], dim=0)

        # 1) Direct beamspace_dmrs with factored RE phases.
        got_dmrs_direct = ch.beamspace_dmrs(cells, users, bands_l, beams, slot, pilots_links,
                                            symbol=sym_tuple if dmrs_symbols == 2 else 2, active_comb=link_comb)
        rel_direct = (got_dmrs_direct - ref_dmrs).abs().max().item() / ref_dmrs.abs().max().item()
        assert rel_direct < 1e-5, f"beamspace_dmrs rel_err={rel_direct:.2e}"

        # 2) Fused beamspace_slot_observations WITHOUT dmrs_factors (general W @ V path).
        got_h_gen, got_dm_gen = ch.beamspace_slot_observations(
            cells, users, bands_l, beams, slot, data_syms, ue_pilots, tx_pos,
            dmrs_symbols=dmrs_symbols, active_comb=link_comb, dmrs_factors=None,
        )
        assert (got_h_gen - ref_data).abs().max().item() / ref_data.abs().max().item() < 1e-5
        assert (got_dm_gen - ref_dmrs).abs().max().item() / ref_dmrs.abs().max().item() < 1e-5

        # 3) Fused beamspace_slot_observations WITH Type-1 dmrs_factors (A24 @ D path).
        got_h_t1, got_dm_t1 = ch.beamspace_slot_observations(
            cells, users, bands_l, beams, slot, data_syms, ue_pilots, tx_pos,
            dmrs_symbols=dmrs_symbols, active_comb=link_comb, dmrs_factors=factors,
        )
        assert (got_h_t1 - ref_data).abs().max().item() / ref_data.abs().max().item() < 1e-5
        assert (got_dm_t1 - ref_dmrs).abs().max().item() / ref_dmrs.abs().max().item() < 1e-5


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="no CUDA"))])
def test_soft_qam_compact_sharp_quadrature_and_lazy_fp64_equivalence(device):
    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(777)

    # 1) Wide SINR sweep (including sharp high-SNR 64-QAM, moderate SNR, and tiny tail loss).
    n = 128
    snr_db = torch.linspace(0.0, 34.0, n, device=dev)
    real = torch.pow(10.0, snr_db / 20.0)
    imag = real * (0.08 * torch.randn(n, device=dev, generator=g))
    assumed = real * (0.92 + 0.16 * torch.rand(n, device=dev, generator=g))
    scale = 0.6 + 0.8 * torch.rand(n, device=dev, generator=g)

    for order in (2, 4, 6):
        for dtype in (torch.float32, torch.float64):
            r_t, i_t, a_t, s_t = (x.to(dtype) for x in (real, imag, assumed, scale))
            for aligned in (True, False):
                for sharp in (False, True):
                    for decoder_excess in (True, False):
                        got = _integrate_loss(r_t, i_t, a_t, order, s_t, aligned, False, sharp, decoder_excess, False)
                        ref = _uncompacted_integrate_loss_ref(
                            r_t, i_t, a_t, order, s_t, aligned, False, sharp, decoder_excess, False,
                        )
                        if dtype == torch.float64:
                            torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-12)
                        else:
                            # Elements with loss < 1e-25 trigger FP64 sensitive fallback in soft_decision_sinr.
                            in_range = ref >= 1e-24
                            if in_range.any():
                                torch.testing.assert_close(got[in_range], ref[in_range], rtol=1e-5, atol=1e-6)
                            if (~in_range).any():
                                assert (got[~in_range] < 1e-23).all()

    # 2) Full soft_decision_sinr across normal, sensitive (high SNR & near-zero-info), near_zero, and overflow.
    m = 240
    w = (torch.randn(m, device=dev, generator=g) * 8.0 + 4.0) + 1j * (torch.randn(m, device=dev, generator=g) * 0.8)
    w = w.to(torch.complex64)
    a = w * (0.93 + 0.14 * torch.rand(m, device=dev, generator=g)) * torch.exp(1j * (0.15 * torch.randn(m, device=dev, generator=g)))
    v = torch.rand(m, device=dev, generator=g) + 0.1
    mv = v * (0.6 + 0.8 * torch.rand(m, device=dev, generator=g))
    # Force sensitive high-SNR, near-zero, and overflow entries.
    w[0:10] = 200.0 + 2.0j
    a[0:10] = 198.0 + 0.0j
    w[10:20] = 1e-6 + 0j
    a[10:20] = 0.9e-6 + 0j
    v[10:20] = 1.0
    mv[10:20] = 1e4
    w[20:25] = 10.0 + 1.0j
    a[20:25] = 10.0 + 0j
    v[20:25] = 1.0
    mv[20:25] = 1e-37
    ord_np = np.array([2, 4, 6] * (m // 3), dtype=np.int64)

    got_f32 = soft_decision_sinr(w, a, v, ord_np, metric_variance=mv, clip_llr=True)
    ref_f64 = soft_decision_sinr(w.to(torch.complex128), a.to(torch.complex128), v.double(), ord_np,
                                 metric_variance=mv.double(), clip_llr=True).float()
    assert torch.isfinite(got_f32).all()
    torch.testing.assert_close(got_f32, ref_f64, rtol=1e-4, atol=1e-4)

    # 3) Strict 0-ULP determinism: batched 3-strata == individual calls, and zero aten::nonzero on CUDA.
    got_3 = soft_decision_sinr(
        torch.stack([w] * 3), torch.stack([a] * 3), torch.stack([v] * 3),
        ord_np, metric_variance=torch.stack([mv] * 3), clip_llr=True,
    )
    for k in range(3):
        assert torch.equal(got_3[k], got_f32)

    if dev.type == "cuda":
        w_clean = (torch.randn(180, device=dev, generator=g).abs() * 10.0 + 4.0) + 0.5j * torch.randn(180, device=dev, generator=g)
        w_clean = w_clean.to(torch.complex64)
        a_clean = w_clean.real * 0.97 + 0j
        v_clean = torch.ones(180, device=dev)
        mv_clean = torch.full((180,), 0.9, device=dev)
        ord_clean = np.array([2, 4, 6] * 60, dtype=np.int64)
        _ = soft_decision_sinr(w_clean, a_clean, v_clean, ord_clean, metric_variance=mv_clean)
        torch.cuda.synchronize(dev)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
            _ = soft_decision_sinr(w_clean, a_clean, v_clean, ord_clean, metric_variance=mv_clean)
            torch.cuda.synchronize(dev)
        nonzeros = sum(e.count for e in prof.key_averages() if "aten::nonzero" in e.key)
        syncs = sum(e.count for e in prof.key_averages() if "cudaStreamSynchronize" in e.key)
        assert nonzeros == 0
        assert syncs <= 20


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for zero-PCIe SRS projection check")
def test_srs_projected_links_zero_pcie_and_batched_sounding_cuda():
    dev = torch.device("cuda:0")
    ch_cuda = R19ExactChannel(42, device="cuda:0", subband_prbs=FREQUENCIES, users_per_sector=2,
                              outdoor_only=True, outdoor_mixed_speeds=True)
    ch_cuda._prepare_beamspace()

    # Reference element-domain contraction directly from _steer_cpu/_direct_cpu on CPU-transferred copies.
    pilots, proj, _, _ = full_hop_filters(BANDS, 0, 0, 21, dev)
    g = torch.Generator(device=dev).manual_seed(91)
    c = torch.randint(0, 21, (36,), device=dev, generator=g)
    u = torch.randint(0, ch_cuda.users, (36,), device=dev, generator=g)
    tone_hz = (torch.arange(384, device=dev, dtype=torch.float32) * 2 + 0.5 - 6 * 273) * 30000.
    tx_p = pilots[c]
    pr_p = proj[c]
    slot_t = 3 + 13.5 / 14

    got = ch_cuda.srs_projected_links(c, u, tone_hz, tx_p, pr_p, slot_t)
    # Build direct element-domain reference from _steer_cpu / _direct_cpu.
    t = slot_t * 0.0005
    phase = ch_cuda._doppler[c, u, :, None] * t - (2 * torch.pi * ch_cuda._delays[c, u, :, None]) * tone_hz
    ev = ch_cuda._unit_polar(phase)
    fields = ch_cuda._fields[c, u].unflatten(-1, (2, 4)).permute(0, 2, 1, 3)
    emitted = fields @ tx_p[:, None].transpose(-2, -1)
    compressed = (emitted * ev[:, None]) @ pr_p[:, None]
    steering = ch_cuda._steer_cpu[c.cpu(), u.cpu()].to(dev).transpose(-1, -2)
    direct0 = ch_cuda._direct_cpu[c.cpu(), u.cpu(), 0].to(dev).unflatten(-1, (256, 4))
    received = (steering[:, None] @ compressed).flatten(1, 2)
    los_phase = ch_cuda._direct_omega[c, u, None] * t - (2 * torch.pi * ch_cuda._los_delays[c, u, None]) * (tone_hz - ch_cuda.center_hz[0])
    los = ch_cuda._unit_polar(los_phase)
    los_symbols = (tx_p * los[..., None]).transpose(-1, -2) @ pr_p
    ref = received + direct0 @ los_symbols
    rel_err = (got - ref).norm().item() / ref.norm().item()
    assert rel_err < 1e-5, f"srs_projected_links rel_err={rel_err:.2e}"

    # Verify batched estimate_sounding in PilotSounding.observe matches per-(band, comb) unbatched calls.
    rx_batched = Receiver(ch_cuda, device="cuda:0", seed=42, band_prbs=BANDS, p0_dbm=-96., alpha=0.8,
                          srs_model="pilot_ls", srs_csi="rce", dmrs_csi="rce", mu_irc=True, matched_mu=True)
    rx_unbatched = Receiver(ch_cuda, device="cuda:0", seed=42, band_prbs=BANDS, p0_dbm=-96., alpha=0.8,
                            srs_model="pilot_ls", srs_csi="rce", dmrs_csi="rce", mu_irc=True, matched_mu=True)
    rx_batched.update_srs(19)
    # Wrapping estimate_sounding disables batching via identity check while executing the exact same math.
    with patch("sls.r19_srs.estimate_sounding", side_effect=lambda obs, var: estimate_sounding(obs, var)):
        rx_unbatched.update_srs(19)
    torch.testing.assert_close(rx_batched.beam, rx_unbatched.beam, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(rx_batched.spatial_srs, rx_unbatched.spatial_srs, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(rx_batched.pred, rx_unbatched.pred, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(rx_batched.sounding.energy, rx_unbatched.sounding.energy, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="no CUDA"))])
def test_srs_report_cache_zero_ulp_exact_across_modes_and_partial_resume(device):
    ch = R19ExactChannel(42, device=device, subband_prbs=FREQUENCIES, users_per_sector=2,
                         outdoor_only=True, outdoor_mixed_speeds=True)
    for precoding, dmrs_symbols in (("svd", 1), ("codebook", 2)):
        common = dict(
            device=device, seed=101, band_prbs=BANDS, p0_dbm=-96., alpha=0.8,
            srs_model="pilot_ls", srs_csi="rce", mu_irc=True, matched_mu=True,
            precoding=precoding, dmrs_symbols=dmrs_symbols,
        )
        # Uncached baseline (rce/rce)
        rx_ref = Receiver(ch, dmrs_csi="rce", **common)
        rx_ref.update_srs(19)
        rx_ref.clear_interference_stats()
        rx_ref.update_srs(189)
        rx_ref.update_srs(349)

        # Populate cache via rce/ice up to slot 189 only (partial cache), then replay + extend via rce/rce!
        cache = {}
        with srs_report_cache(cache):
            rx_first = Receiver(ch, dmrs_csi="ice", **common)
            rx_first.update_srs(19)
            rx_first.clear_interference_stats()
            rx_first.update_srs(189)
            assert len(cache) > 0

            rx_second = Receiver(ch, dmrs_csi="rce", **common)
            rx_second.update_srs(19)
            rx_second.clear_interference_stats()
            rx_second.update_srs(189)
            # Slot 349 is a cache MISS after earlier cache hits: deferred RNG state must resume 0-ULP exact!
            rx_second.update_srs(349)

        assert torch.equal(rx_second.beam, rx_ref.beam)
        if precoding == "codebook":
            assert torch.equal(rx_second.rank_beam, rx_ref.rank_beam)
            assert np.array_equal(rx_second.tpmi, rx_ref.tpmi)
        assert np.array_equal(rx_second.pred, rx_ref.pred)
        assert np.array_equal(rx_second.rank, rx_ref.rank)
        assert np.array_equal(rx_second.rates, rx_ref.rates)
        assert np.array_equal(rx_second.spatial_srs, rx_ref.spatial_srs)
        assert np.array_equal(rx_second.sounding.energy, rx_ref.sounding.energy)
        assert np.array_equal(rx_second.sounding.count, rx_ref.sounding.count)
        assert rx_second.sounding.cross_links == rx_ref.sounding.cross_links
        assert rx_second.sounding.cap_count == rx_ref.sounding.cap_count
        assert rx_second.interference_stats()["srs_estimation"] == rx_ref.interference_stats()["srs_estimation"]

    # Non-capacity rank_policy must NEVER activate srs_cache.
    cache_nc = {}
    with srs_report_cache(cache_nc):
        rx_gp = Receiver(ch, device=device, seed=101, band_prbs=BANDS, srs_model="fixed_nmse",
                         srs_csi="rce", dmrs_csi="ice", mu_irc=False, rank_policy="goodput")
        assert rx_gp._srs_cache is None
        rx_gp.update_srs(19)
        assert len(cache_nc) == 0


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for 210-UE draw VRAM check")
def test_draw_channel_wider_tiling_vram_and_accuracy_cuda():
    import gc
    dev = torch.device("cuda:0")
    gc.collect()
    torch.cuda.empty_cache()
    base_bytes = torch.cuda.memory_allocated(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    ch = R19ExactChannel(
        42, device="cuda:0", subband_prbs=FREQUENCIES, users_per_sector=10,
        outdoor_only=True, outdoor_mixed_speeds=True,
    )
    torch.cuda.synchronize(dev)
    peak_draw_gb = (torch.cuda.max_memory_allocated(dev) - base_bytes) / (1024 ** 3)
    assert peak_draw_gb < 1.5, f"draw_channel peak VRAM {peak_draw_gb:.3f} GB exceeds 1.5 GB budget"
    ch._prepare_beamspace()
    torch.cuda.synchronize(dev)
    res_gb = (torch.cuda.memory_allocated(dev) - base_bytes) / (1024 ** 3)
    assert res_gb < 1.0, f"resident channel VRAM {res_gb:.3f} GB exceeds 1.0 GB budget"
    assert ch.serving.shape == (210,)
    assert torch.isfinite(ch.coupling_loss_db).all()
    assert torch.isfinite(ch.home(0).real).all()
    del ch
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="no CUDA"))])
def test_covariance_from_snapshots_dedup_and_rank_deficient_skip(device):
    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(314)
    for n_snap, strata in ((48, 2), (24, 2), (12, 2), (10, 1)):
        samps = torch.randn((16, 2, 16, n_snap), device=dev, dtype=torch.complex64, generator=g)
        cov, w, sc = covariance_from_snapshots(samps, strata=strata, return_sample=True)
        # Independent reference computing sample_cov directly from s @ s.mH / n and eigvalsh always.
        s = samps.to(torch.complex128)
        d = 16
        eye = torch.eye(d, device=dev, dtype=torch.complex128)
        sc_ref = 0.5 * ((s @ s.mH) / n_snap + ((s @ s.mH) / n_snap).mH)
        scale = sc_ref.diagonal(dim1=-2, dim2=-1).real.mean(-1)
        aniso = (sc_ref - scale[..., None, None] * eye).abs().square().sum((-1, -2))
        norms2 = s.abs().square().sum(-2)
        if strata == 1:
            var = ((1. - 1. / d) * norms2.square().mean(-1) - aniso) / (n_snap - 1)
        else:
            grp = s.unflatten(-1, (strata, n_snap // strata)).transpose(-3, -2)
            cc = (grp @ grp.mH) / grp.size(-1)
            cm = cc.diagonal(dim1=-2, dim2=-1).real.mean(-1)
            ca = (cc - cm[..., None, None] * eye).abs().square().sum((-2, -1))
            fourth = norms2.unflatten(-1, (strata, n_snap // strata)).square().mean(-1)
            var = (((1. - 1. / d) * fourth - ca).clamp_min(0).mean(-1) / (strata * (grp.size(-1) - 1)))
        eps_w = torch.finfo(torch.float64).eps
        eps_o = torch.finfo(torch.float32).eps
        w_ref = torch.where(aniso > 0, var / aniso.clamp_min(eps_w ** 2), 1.).clamp(0., 1.)
        jitter = eps_o * d * scale.clamp_min(1.)
        loading = torch.maximum(
            w_ref * scale.clamp_min(1.) + jitter,
            1. - (1. - w_ref) * torch.linalg.eigvalsh(sc_ref)[..., 0] + jitter,
        )
        cov_ref = ((1. - w_ref[..., None, None]) * sc_ref + loading[..., None, None] * eye).to(torch.complex64)
        torch.testing.assert_close(cov, cov_ref, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(w, w_ref.float(), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(sc, sc_ref.to(torch.complex64), rtol=1e-6, atol=1e-6)


def test_api_srs_report_cache_wiring_and_prewarm_pam_tree_signs():
    import tempfile
    from pathlib import Path

    import sls.api as api
    from sls.r19_receiver import _SRS_CACHE_TLS
    from sls.r19_soft_qam import _pam_tree_signs, _stacked_bit_indices

    # 1) _prewarm_device_caches prewarms both _pam_tree_signs and _stacked_bit_indices for orders 4 and 6.
    _pam_tree_signs.cache_clear()
    _stacked_bit_indices.cache_clear()
    cfg_pre = api.preset_config("smoke", device="cpu")
    api._prewarm_device_caches(object(), cfg_pre, 21)
    dev_cpu = torch.device("cpu")
    for dtype in (torch.float32, torch.float64):
        for order in (4, 6):
            before_p = _pam_tree_signs.cache_info().hits
            _pam_tree_signs(order, dev_cpu, dtype)
            assert _pam_tree_signs.cache_info().hits == before_p + 1
            before_s = _stacked_bit_indices.cache_info().hits
            _stacked_bit_indices(order, dev_cpu, dtype)
            assert _stacked_bit_indices.cache_info().hits == before_s + 1

    # 2) Verify srs_report_cache is active in thread sweep for capacity and inactive for non-capacity.
    seen_caches = []
    real_simulate = api.simulate

    def spy_simulate(*args, **kwargs):
        cache = getattr(_SRS_CACHE_TLS, "cache", None)
        before = len(cache) if cache is not None else -1
        res = real_simulate(*args, **kwargs)
        after = len(cache) if cache is not None else -1
        seen_caches.append((args[14], args[15], cache, before, after))
        return res

    cfg_cap = api.preset_config(
        "smoke",
        device="cpu",
        users_per_sector=1,
        warmup_slots=0,
        measurement_slots=10,
        trace_slots=0,
        floor_probe_ms=None,
    )
    with tempfile.TemporaryDirectory() as tmp:
        with patch("sls.api.simulate", side_effect=spy_simulate):
            api.run_csi_sweep(
                cfg_cap,
                Path(tmp) / "cap_thread",
                resume=False,
                generate_report=False,
                verbose=False,
                workers=1,
                parallel_backend="thread",
            )
        assert len(seen_caches) == 4
        by_mode = {(srs, dmrs): (cache, before, after) for srs, dmrs, cache, before, after in seen_caches}
        assert by_mode["ice", "ice"][0] is not None and by_mode["ice", "ice"][0] is by_mode["ice", "rce"][0]
        assert by_mode["rce", "ice"][0] is not None and by_mode["rce", "ice"][0] is by_mode["rce", "rce"][0]
        assert by_mode["ice", "ice"][0] is not by_mode["rce", "ice"][0]
        # First mode of each srs_csi populates the cache; second mode reuses it with zero new misses.
        assert by_mode["ice", "ice"][1] == 0 and by_mode["ice", "ice"][2] > 0
        assert by_mode["ice", "rce"][1] == by_mode["ice", "ice"][2] and by_mode["ice", "rce"][2] == by_mode["ice", "ice"][2]
        assert by_mode["rce", "ice"][1] == 0 and by_mode["rce", "ice"][2] > 0
        assert by_mode["rce", "rce"][1] == by_mode["rce", "ice"][2] and by_mode["rce", "rce"][2] == by_mode["rce", "ice"][2]
        # After sweep finishes, caches are cleared and thread-local state is restored.
        assert getattr(_SRS_CACHE_TLS, "cache", None) is None
        assert len(by_mode["ice", "ice"][0]) == 0 and len(by_mode["rce", "ice"][0]) == 0

        # Non-capacity rank_policy must leave _SRS_CACHE_TLS.cache as None.
        seen_caches.clear()
        cfg_gp = api.preset_config(
            "smoke",
            device="cpu",
            users_per_sector=1,
            warmup_slots=0,
            measurement_slots=5,
            trace_slots=0,
            floor_probe_ms=None,
            mu_irc=False,
            mu_prediction="single_user",
            srs_model="fixed_nmse",
            rank_policy="goodput",
            pf_admission=False,
            rank1_rescue=False,
        )
        with patch("sls.api.simulate", side_effect=spy_simulate):
            api.run_simulation(
                cfg_gp,
                Path(tmp) / "gp_single",
                resume=False,
                generate_report=False,
                verbose=False,
                workers=1,
                parallel_backend="thread",
            )
        assert len(seen_caches) == 1
        assert seen_caches[0][2] is None

        # 3) Process worker task shares cache across same-SRS modes and clears on SRS switch.
        seen_caches.clear()
        task = dict(
            seed=42,
            modes=[("ice", "ice"), ("ice", "rce"), ("rce", "ice"), ("rce", "rce")],
            paths=None,
            signatures={(s, d): [s, d] for s in ("ice", "rce") for d in ("ice", "rce")},
            cached_fingerprints={},
            config=cfg_cap,
            net_cfg=cfg_cap.network_config(),
            verbose=False,
        )
        with patch("sls.api.simulate", side_effect=spy_simulate):
            api._process_worker_task(task)
        assert len(seen_caches) == 4
        assert all(cache is not None for _, _, cache, _, _ in seen_caches)
        assert seen_caches[0][3] == 0 and seen_caches[0][4] > 0
        assert seen_caches[1][3] == seen_caches[0][4] and seen_caches[1][4] == seen_caches[0][4]
        assert seen_caches[2][3] == 0 and seen_caches[2][4] > 0  # cleared on srs switch!
        assert seen_caches[3][3] == seen_caches[2][4] and seen_caches[3][4] == seen_caches[2][4]
        assert getattr(_SRS_CACHE_TLS, "cache", None) is None
        assert len(seen_caches[0][2]) == 0
