"""Pilot-only engineering IRC, shared-PRB orthogonality and data SINR."""
import unittest

import numpy as np
import torch

from sls.r19_mu_irc import (_training_pilots, covariance_from_snapshots,
                            data_sinr, estimate_from_pilots, joint_weights, mu_pusch_sinr)


class MultiuserIrcTest(unittest.TestCase):
    def test_near_far_batch_preserves_the_weak_noise_subspace(self):
        h = torch.zeros((3, 16, 4), dtype=torch.complex64)
        h[..., 0] = torch.tensor([1., 10.**3.5, 1.e4])[:, None] / 4
        h[:, 0, 1] = 1
        cov = torch.eye(16, dtype=h.dtype)
        weights = joint_weights(h, cov)
        # Independent 4-stream reference, including two unused ports.
        precise = h.cdouble()
        reference = precise @ torch.linalg.inv(torch.eye(4) + precise.mH @ precise)
        sinr = data_sinr(weights, h, h[..., :0])
        expected = data_sinr(reference, precise, precise[..., :0])
        torch.testing.assert_close(sinr.double(), expected, rtol=2e-5, atol=0.)

    def test_estimated_ruu_supplies_llr_scale_for_both_csi_modes(self):
        from sls.r19_soft_qam import soft_decision_sinr
        # Unit physical noise, a unit scalar combiner and zero foreign
        # data streams. The pilot estimate gives 4x the true variance.
        h = torch.ones((1, 1), dtype=torch.complex128)
        covariance = 4*h
        for gain in (None, h * np.exp(.2j)):
            out = data_sinr(h, h, h[:, :0], gain, covariance_estimate=covariance)
            expected = soft_decision_sinr(h, h if gain is None else gain, h.real,
                                          metric_variance=covariance.real)
            torch.testing.assert_close(out, expected.reshape_as(out))
            self.assertLess(out.item(), .9)

    def test_common_noise_follows_physical_ports_and_observed_residual_trains_ruu(self):
        g = torch.Generator().manual_seed(99)
        shape = (1,2,16,4)
        h = torch.randn(shape, generator=g,dtype=torch.complex128)
        ext = torch.zeros_like(h)
        grids, _ = _training_pilots((9,), 1, 4, torch.device("cpu"))
        observation = h.unsqueeze(-3) @ grids[0, :, :, 0].to(h.dtype)
        ports = np.r_[np.arange(10,18),np.arange(138,146)][None]
        kw = dict(band_prbs=(9,),slot=4,seed=17,num_cells=1,dmrs_csi="rce")
        def run(h, observation, ports):
            cov = []
            ans = mu_pusch_sinr(h,ext,[[1,1,1,1]],[0],[0],**kw,
                                pilot_observation=observation, physical_ports=ports,
                                covariance_observer=cov.append)
            return ans, cov[0]
        baseline, flat = run(h, observation, ports)
        order = torch.tensor([12,1,7,6,5,4,3,2,8,9,10,11,0,13,14,15])
        permuted, reordered = run(h[:, :, order], observation[:, :, :, order], ports[:, order])
        torch.testing.assert_close(permuted,baseline)
        torch.testing.assert_close(reordered,flat[:,:,order][:,:,:,order])
        offset_hz = (torch.arange(12, dtype=torch.float64)-5.5)*30000.
        _, selective = run(h, observation * torch.exp(-2j*torch.pi*3e-6*offset_hz), ports)
        self.assertGreater((selective-flat).abs().max().item(), 1.)

    def test_geometric_delay_phase_is_exact_on_foreign_dmrs_re(self):
        from unittest.mock import patch
        import sls.r19_mu_irc as irc
        dtype = torch.complex128
        delay = 1.8e-6
        channel = torch.ones((1,2,1,4), dtype=dtype)
        outside = torch.zeros((1,2,1,8), dtype=dtype)
        outside[...,4] = 1
        home = channel.unsqueeze(-3).expand(1,2,3,1,4)
        other = outside.unsqueeze(-3).expand(1,2,3,1,8)
        tau = torch.zeros((1,8), dtype=torch.float64)
        tau[:,4] = delay
        obs = []
        original = irc.estimate_from_pilots
        def capture(y, *args, **kwargs):
            obs.append(y.clone())
            return original(y, *args, **kwargs)
        kw = dict(band_prbs=(9,),slot=4,seed=4,dmrs_csi="ice",num_cells=2, pilot_local=home)
        with patch.object(irc,"estimate_from_pilots",side_effect=capture):
            for ext in (other, 0*other):
                mu_pusch_sinr(channel,outside,[[1,1,1,1]],[0],[0],pilot_external=ext,
                              external_timing_s=tau,**kw)
        grid,_ = _training_pilots((9,),2,4,torch.device("cpu"))
        hz = (torch.arange(12,dtype=torch.float64)-5.5)*30000.
        direct = grid[0, :, :, 1, 0].to(dtype) * torch.exp(-2j*torch.pi*hz*delay)
        torch.testing.assert_close((obs[0]-obs[1])[0,:,:,0],direct)

    def test_two_local_ues_orthogonal_and_residual_uses_only_observations(self):
        grids, null = _training_pilots((7,), 2, 4, torch.device("cpu"))
        own = grids[0, 0, :, 1].to(torch.complex128)
        comp = null[0, 0, :, 1].to(torch.complex128)
        rng = torch.Generator().manual_seed(42)
        rand = lambda shape: torch.randn(shape, dtype=torch.complex128, generator=rng)
        home = rand((6, 4))
        # UE A (rank 1), UE B (rank 2), one padding port.
        home[..., 3] = 0
        mask = torch.tensor([True, True, True, False])
        nuisance = rand((3, 6, 12))
        first, cov1, _ = estimate_from_pilots(nuisance, own, comp, mask)
        second, cov2, _ = estimate_from_pilots(home @ own + nuisance, own, comp, mask)
        # The orthogonal residual basis is stored in complex64. The new
        # smoothing weights also use its measured noise power.
        torch.testing.assert_close(second - first, home, rtol=1e-7, atol=1e-8)
        torch.testing.assert_close(cov2, cov1, rtol=1e-6, atol=1e-6)
        # Independent direct per-PRB projector, prior to shrinkage.
        p = torch.eye(12) - own.mH @ own / 12.
        projected = nuisance @ p
        reference = (projected @ projected.mH).sum(0) / 24
        z = (nuisance @ comp).transpose(0, 1).reshape(6, 24)
        torch.testing.assert_close(z @ z.mH / 24, reference, rtol=2e-6, atol=2e-7)

    def test_covariance_regularization_learns_noise_or_spatial_interference(self):
        rng = torch.Generator().manual_seed(241)
        sample = torch.randn((128, 16, 24), dtype=torch.complex128, generator=rng)
        white, rho1 = covariance_from_snapshots(sample)
        colored = sample.clone()
        colored[:, 0] *= 9.
        est, rho2 = covariance_from_snapshots(colored)
        self.assertGreater(float(rho1.mean()), .85)
        self.assertLess(float(rho2.mean()), .25)
        self.assertGreater(float(est[:, 0, 0].real.mean()), 65.)
        self.assertTrue((torch.linalg.eigvalsh(white) > 0.).all())
        self.assertTrue((torch.linalg.eigvalsh(est) > 0.).all())

    def test_covariance_estimate_respects_the_known_thermal_floor(self):
        rng = torch.Generator().manual_seed(8)
        samples = torch.randn((16, 24), dtype=torch.complex64, generator=rng)
        samples[0] += 10 * torch.randn(24, dtype=samples.dtype, generator=rng)
        estimated, shrinkage, raw = covariance_from_snapshots(samples, strata=2, return_sample=True)
        self.assertLess(shrinkage.item(), .1)
        expected_raw = samples @ samples.mH / samples.size(-1)
        torch.testing.assert_close(raw, expected_raw)
        self.assertLess(torch.linalg.eigvalsh(raw.cdouble())[0].item(), .42)
        self.assertGreaterEqual(torch.linalg.eigvalsh(estimated.cdouble())[0].item(), 1. - 1e-6)
        self.assertGreater(estimated[0, 0].real.item(), 50.)

    def test_selective_true_pilot_channels_and_same_grant_counterfactual(self):
        dtype = torch.complex128
        kw = dict(band_prbs=(9,), slot=9, seed=1947, num_cells=1, return_diagnostics=True)
        rng = torch.Generator().manual_seed(74)
        h = torch.randn((1, 2, 16, 4), dtype=dtype, generator=rng)
        ext = torch.zeros_like(h)
        grid, null = _training_pilots((9,), 1, 9, torch.device("cpu"))
        own = grid[0, :, :, 0].to(dtype)
        # Adjacent 360 kHz PRBs have different phases. With no disturbance
        # their curvature is resolved and the central channel is retained.
        phase = torch.exp((-2j * torch.pi * 360e3 * .7e-6) * torch.arange(-1., 2., dtype=torch.float64))
        pilot_home = h.unsqueeze(-3) * phase[:, None, None]
        pilot_ext = ext.unsqueeze(-3).expand_as(pilot_home)
        mask = torch.ones((1,4), dtype=torch.bool)
        estimate, _, _ = estimate_from_pilots(pilot_home @ own, own, null[0, :, :, 0].to(dtype), mask)
        torch.testing.assert_close(estimate, h, rtol=1e-12, atol=1e-12)
        r, dr = mu_pusch_sinr(h, ext, mask, [0], [0], dmrs_csi="rce",
                              pilot_local=pilot_home, pilot_external=pilot_ext, **kw)
        i, di = mu_pusch_sinr(h, ext, mask, [0], [0], dmrs_csi="ice",
                              pilot_local=pilot_home, pilot_external=pilot_ext, **kw)
        torch.testing.assert_close(dr["matched_ice_sinr"], i)
        torch.testing.assert_close(di["matched_rce_sinr"], r)
        torch.testing.assert_close(dr["covariance_nmse"], di["covariance_nmse"])
        _, flat = mu_pusch_sinr(h, ext, mask, [0], [0], dmrs_csi="rce", **kw)
        self.assertLess(float(dr["ls_nmse"].mean()), .1)
        with self.assertRaises(ValueError):
            mu_pusch_sinr(h, ext, mask, [0], [0], dmrs_csi="ice", pilot_local=pilot_home, **kw)

    def test_combiner_and_joint_data_sinr_match_scalar_receiver_oracle(self):
        rng = np.random.default_rng(93)
        rand = lambda s: rng.normal(size=s) + 1j*rng.normal(size=s)
        home, foreign, hhat = rand((9, 4)), rand((9, 8)), rand((9, 4))
        training = rand((9, 20))
        c = training @ training.conj().T / 20 + np.eye(9)
        weights = joint_weights(torch.from_numpy(hhat), torch.from_numpy(c))
        estimate = data_sinr(weights, torch.from_numpy(home), torch.from_numpy(foreign))
        reference = []
        for i in range(4):
            interference_hat = np.delete(hhat, i, axis=1)
            w = np.linalg.solve(c + interference_hat @ interference_hat.conj().T, hhat[:, i])
            competitors = np.column_stack((np.delete(home, i, axis=1), foreign))
            reference.append(abs(w.conj() @ home[:, i])**2 /
                             (np.linalg.norm(w)**2 + np.linalg.norm(w.conj() @ competitors)**2))
        np.testing.assert_allclose(estimate.numpy(), reference, rtol=1e-10)

    def test_pilot_only_covariance_shared_between_modes_and_stable_noise(self):
        rng = torch.Generator().manual_seed(4)
        local = torch.randn((2, 2, 16, 4), dtype=torch.complex64, generator=rng)
        external = torch.randn((2, 2, 16, 12), dtype=torch.complex64, generator=rng)
        external[0, ..., :4] = 0
        external[1, ..., 8:] = 0
        mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
        local *= mask[:, None, None]
        kwargs = dict(band_prbs=(7, 9), slot=14, seed=31, num_cells=3, return_diagnostics=True)
        a, diag = mu_pusch_sinr(local, external, mask, [0, 1], [0, 2], dmrs_csi="rce", **kwargs)
        b, second = mu_pusch_sinr(local, external, mask, [0, 1], [0, 2], dmrs_csi="ice", **kwargs)
        self.assertEqual(diag["covariance_snapshots"], 24)
        for key in ("ls_nmse", "covariance_nmse", "shrinkage"):
            torch.testing.assert_close(diag[key], second[key])
        self.assertFalse(torch.equal(a, b))
        self.assertTrue(torch.equal(a[0, :, 3], torch.zeros(2)))
        replay, _ = mu_pusch_sinr(local.flip(0), external.flip(0), mask.flip(0), [1, 0], [2, 0],
                                  dmrs_csi="rce", **kwargs)
        torch.testing.assert_close(a, replay.flip(0))

    def test_external_port_mapping_supports_double_dmrs_wide_ports_and_guards(self):
        dtype = torch.complex128
        g = torch.Generator().manual_seed(314)
        local = torch.randn((2, 2, 8, 4), dtype=dtype, generator=g)
        external = torch.randn((2, 2, 8, 8), dtype=dtype, generator=g)
        external[0, ..., :4] = 0
        external[1, ..., 4:] = 0
        mask = torch.ones((2, 4), dtype=torch.bool)
        grids, _ = _training_pilots((9,), 2, 7, torch.device("cpu"), dmrs_symbols=2)
        ext_map_2d = np.array([[0, 1, 2, 3], [0, 1, 4, 5]], dtype=int)
        ext_map_3d = np.broadcast_to(ext_map_2d, (2, 2, 4)).copy()
        tx_cell0 = grids[0, :, :, 0, [0, 1, 2, 3]].to(dtype)
        tx_cell1 = grids[0, :, :, 1, [0, 1, 4, 5]].to(dtype)
        tx_all = torch.cat((tx_cell0, tx_cell1), dim=-2)
        own = torch.stack((tx_cell0, tx_cell1), dim=0)
        obs = external.unsqueeze(-3) @ tx_all.unsqueeze(0) + local.unsqueeze(-3) @ own
        kw = dict(band_prbs=(9,), slot=7, seed=19, dmrs_csi="rce", num_cells=2,
                  dmrs_symbols=2, port_mapping=ext_map_2d, return_diagnostics=True)
        out_2d, diag_2d = mu_pusch_sinr(local, external, mask, [0, 0], [0, 1],
                                        external_port_mapping=ext_map_2d, **kw)
        out_3d, diag_3d = mu_pusch_sinr(local, external, mask, [0, 0], [0, 1],
                                        external_port_mapping=ext_map_3d, **kw)
        out_ref, diag_ref = mu_pusch_sinr(local, external, mask, [0, 0], [0, 1],
                                          pilot_observation=obs, **kw)
        torch.testing.assert_close(out_2d, out_ref)
        torch.testing.assert_close(out_3d, out_ref)
        torch.testing.assert_close(diag_2d["covariance_nmse"], diag_ref["covariance_nmse"])
        torch.testing.assert_close(diag_3d["ls_nmse"], diag_ref["ls_nmse"])
        with self.assertRaises(ValueError):
            mu_pusch_sinr(local, external, mask, [0, 0], [0, 1],
                          pilot_observation=obs, external_port_mapping=ext_map_2d, **kw)

    def test_linear_ruu_mode_nulls_linear_slope_preserves_white_noise_and_cuts_dispersive_leakage(self):
        rng = torch.Generator().manual_seed(2026)
        df_subcarrier = (torch.arange(12, dtype=torch.float64) - 5.5) / 2.0
        offset_hz = (torch.arange(12, dtype=torch.float64) - 5.5) * 30000.0
        for dmrs_symbols in (1, 2):
            grids_f, null_f = _training_pilots((13,), 2, 5, torch.device("cpu"), dmrs_symbols, "flat")
            grids_l, null_l = _training_pilots((13,), 2, 5, torch.device("cpu"), dmrs_symbols, "linear")
            torch.testing.assert_close(grids_f, grids_l)
            q_flat = null_f[0, 0, :, 1].to(torch.complex128)
            q_lin = null_l[0, 0, :, 1].to(torch.complex128)
            self.assertEqual(q_lin.shape, (3, 12 * dmrs_symbols, 4 * dmrs_symbols))
            eye = torch.eye(4 * dmrs_symbols, dtype=torch.complex128).expand(3, -1, -1)
            torch.testing.assert_close(q_lin.mH @ q_lin, eye, rtol=1e-6, atol=1e-6)
            df_full = df_subcarrier.repeat(dmrs_symbols)
            for ports in (([0, 1, 2, 3],) if dmrs_symbols == 1 else ([0, 1, 2, 3], [0, 1, 4, 5])):
                own = grids_l[0, 0, :, 1, ports].to(torch.complex128)
                h0 = torch.randn((3, 8, 4), dtype=torch.complex128, generator=rng)
                h1 = torch.randn((3, 8, 4), dtype=torch.complex128, generator=rng)
                y_linear = h0 @ own + h1 @ (own * df_full)
                leak_lin = (y_linear @ q_lin).abs().square().sum() / y_linear.abs().square().sum()
                self.assertLess(leak_lin.item(), 1e-12)
            own03 = grids_l[0, 0, :, 1, :4].to(torch.complex128)
            h_base = torch.randn((3, 8, 4), dtype=torch.complex128, generator=rng)
            for tau_s, min_reduction_db in ((0.3e-6, 20.0), (1.5e-6, 9.0)):
                phase = torch.exp(-2j * torch.pi * tau_s * offset_hz).repeat(dmrs_symbols)
                y_disp = (h_base @ own03) * phase
                leak_disp_flat = (y_disp @ q_flat).abs().square().sum() / y_disp.abs().square().sum()
                leak_disp_lin = (y_disp @ q_lin).abs().square().sum() / y_disp.abs().square().sum()
                self.assertGreater(10.0 * np.log10((leak_disp_flat / leak_disp_lin).item()), min_reduction_db)
            local = torch.randn((1, 2, 8, 4), dtype=torch.complex64, generator=rng)
            ext = torch.zeros_like(local)
            _, diag = mu_pusch_sinr(local, ext, [[1, 1, 1, 1]], [0], [0], band_prbs=(13,), slot=5,
                                    seed=11, dmrs_csi="rce", num_cells=1, dmrs_symbols=dmrs_symbols,
                                    ruu_mode="linear", return_diagnostics=True)
            self.assertEqual(diag["covariance_snapshots"], 12 * dmrs_symbols)

    def test_covariance_from_snapshots_stays_hermitian_and_above_thermal_floor_at_extreme_inr(self):
        rng = torch.Generator().manual_seed(2027)
        for mult in (1e3, 1e7):
            for n in (24, 48):
                u = torch.randn((16, 1), dtype=torch.complex64, generator=rng)
                u = u / torch.linalg.vector_norm(u)
                base = mult * (u @ torch.ones((1, n), dtype=torch.complex64))
                for samples in (base, base + 1e-4 * mult * torch.randn((16, n), dtype=torch.complex64, generator=rng)):
                    cov, weight, raw = covariance_from_snapshots(samples, strata=2, return_sample=True)
                    self.assertEqual(cov.dtype, torch.complex64)
                    self.assertEqual(weight.dtype, torch.float32)
                    self.assertEqual(raw.dtype, torch.complex64)
                    self.assertEqual((cov - cov.mH).abs().max().item(), 0.0)
                    self.assertEqual(cov.diagonal().imag.abs().max().item(), 0.0)
                    self.assertGreaterEqual(torch.linalg.eigvalsh(cov.cdouble())[0].item(), 1.0)
        h = torch.randn((16, 1), dtype=torch.complex64, generator=rng)
        h = h - (u.mH @ h) * u
        cov_1e3, _ = covariance_from_snapshots(1e3 * (u @ torch.ones((1, 48), dtype=torch.complex64)), strata=2)
        w = joint_weights(h, cov_1e3)
        sinr = data_sinr(w, h, h[:, :0], h, covariance_estimate=cov_1e3)
        self.assertTrue(torch.isfinite(sinr).all())
        self.assertGreater(sinr.item(), 0.5 * h.abs().square().sum().item())

    def test_mu_pusch_sinr_casts_mismatched_pilot_observation_dtype(self):
        rng = torch.Generator().manual_seed(303)
        local32 = torch.randn((1, 2, 8, 4), dtype=torch.complex64, generator=rng)
        ext32 = torch.zeros_like(local32)
        obs64 = torch.randn((1, 2, 3, 8, 12), dtype=torch.complex128, generator=rng)
        kw = dict(band_prbs=(9,), slot=4, seed=11, dmrs_csi="rce", num_cells=1)
        out32 = mu_pusch_sinr(local32, ext32, [[1, 1, 1, 1]], [0], [0], pilot_observation=obs64, **kw)
        ref32 = mu_pusch_sinr(local32, ext32, [[1, 1, 1, 1]], [0], [0], pilot_observation=obs64.to(torch.complex64), **kw)
        self.assertEqual(out32.dtype, torch.float32)
        torch.testing.assert_close(out32, ref32)
        out64 = mu_pusch_sinr(local32.cdouble(), ext32.cdouble(), [[1, 1, 1, 1]], [0], [0],
                              pilot_observation=obs64.to(torch.complex64), **kw)
        self.assertEqual(out64.dtype, torch.float64)
        self.assertTrue(torch.isfinite(out64).all())

    def test_covariance_from_snapshots_validates_sample_count_and_strata(self):
        for shape, strata in (
            ((2, 4, 1), 1),
            ((2, 4, 2), 2),
            ((2, 4, 3), 2),
            ((2, 4, 0), 1),
            ((4,), 1),
            ((0, 4), 1),
        ):
            with self.subTest(shape=shape, strata=strata), self.assertRaises(ValueError):
                covariance_from_snapshots(torch.ones(shape, dtype=torch.complex64), strata=strata)
        for bad_strata in (0, -1, True, False, 1.5):
            with self.subTest(strata=bad_strata), self.assertRaises(ValueError):
                covariance_from_snapshots(torch.ones((4, 4), dtype=torch.complex64), strata=bad_strata)
        for n, strata in ((2, 1), (4, 2)):
            cov, wt = covariance_from_snapshots(torch.randn((2, 4, n), dtype=torch.complex64), strata=strata)
            self.assertTrue(torch.isfinite(cov.real).all() and torch.isfinite(cov.imag).all())
            self.assertTrue(torch.isfinite(wt).all())

    def test_mu_pusch_sinr_secondary_data_masks_inactive_ports(self):
        rng = torch.Generator().manual_seed(404)
        local = torch.randn((1, 2, 8, 4), dtype=torch.complex64, generator=rng)
        local2 = torch.randn((1, 2, 8, 4), dtype=torch.complex64, generator=rng)
        ext = torch.zeros_like(local)
        mask = torch.tensor([[True, True, False, False]])
        local = local * mask[:, None, None]
        ports2 = torch.ones((1, 1, 4), dtype=torch.bool)
        secondary = [(torch.tensor([0]), local2, ext, ports2)]
        kw = dict(band_prbs=(9,), slot=4, seed=11, dmrs_csi="rce", num_cells=1,
                  secondary_data=secondary, return_diagnostics=True)
        sinr, diag = mu_pusch_sinr(local, ext, mask, [0], [0], **kw)
        self.assertTrue(torch.equal(sinr[0, :, 2:], torch.zeros((2, 2))))
        self.assertTrue(torch.equal(diag["matched_ice_sinr"][0, :, 2:], torch.zeros((2, 2))))
        self.assertTrue(torch.equal(diag["matched_rce_sinr"][0, :, 2:], torch.zeros((2, 2))))

        sinr_multi, diag_multi = mu_pusch_sinr(local, ext, mask, [0], [0],
                                               additional_data=[(local, ext)], **kw)
        self.assertTrue(torch.equal(sinr_multi[0, :, 2:, :], torch.zeros((2, 2, 2))))
        self.assertTrue(torch.equal(diag_multi["matched_ice_sinr"][0, :, 2:, :], torch.zeros((2, 2, 2))))
        self.assertTrue(torch.equal(diag_multi["matched_rce_sinr"][0, :, 2:, :], torch.zeros((2, 2, 2))))

    def test_covariance_from_snapshots_rejects_nonfinite_and_handles_c64_1e20_overflow(self):
        devices = ["cpu", "cuda:0"] if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else ["cpu"]
        for dev in devices:
            for bad in (float("nan"), float("inf"), float("-inf")):
                s_bad = torch.ones((2, 4, 8), dtype=torch.complex64, device=dev)
                s_bad[0, 1, 2] = complex(bad, 0.0)
                with self.subTest(dev=dev, bad_real=bad), self.assertRaises(ValueError):
                    covariance_from_snapshots(s_bad, strata=2)
                s_bad_i = torch.ones((2, 4, 8), dtype=torch.complex64, device=dev)
                s_bad_i[0, 1, 2] = complex(0.0, bad)
                with self.subTest(dev=dev, bad_imag=bad), self.assertRaises(ValueError):
                    covariance_from_snapshots(s_bad_i, strata=2)

            rng = torch.Generator(device=dev).manual_seed(71)
            for strata in (1, 2):
                s_huge = torch.randn((2, 4, 8), dtype=torch.complex64, device=dev, generator=rng) * 1e20
                cov, wt, raw = covariance_from_snapshots(s_huge, strata=strata, return_sample=True)
                self.assertTrue(torch.isfinite(cov.real).all() and torch.isfinite(cov.imag).all())
                self.assertTrue(torch.isfinite(raw.real).all() and torch.isfinite(raw.imag).all())
                self.assertTrue(torch.isfinite(wt).all() and (wt >= 0).all() and (wt <= 1).all())
                self.assertTrue((torch.linalg.eigvalsh(cov)[..., 0] >= 1.0 - 1e-6).all())

                s_100 = torch.randn((2, 4, 8), dtype=torch.complex128, device=dev, generator=rng) * 1e100
                cov100, wt100 = covariance_from_snapshots(s_100, strata=strata)
                self.assertTrue(torch.isfinite(cov100.real).all() and torch.isfinite(cov100.imag).all())
                self.assertTrue(torch.isfinite(wt100).all())

    def test_mu_pusch_sinr_empty_secondary_tuple_and_bool_dmrs_symbols(self):
        rng = torch.Generator().manual_seed(505)
        local = torch.randn((1, 2, 8, 4), dtype=torch.complex64, generator=rng)
        ext = torch.zeros_like(local)
        mask = torch.tensor([[True, True, False, False]])
        base = mu_pusch_sinr(local, ext, mask, [0], [0], band_prbs=(9,), slot=4, seed=11,
                             dmrs_csi="rce", num_cells=1, secondary_data=None)
        empty_tup = mu_pusch_sinr(local, ext, mask, [0], [0], band_prbs=(9,), slot=4, seed=11,
                                  dmrs_csi="rce", num_cells=1, secondary_data=())
        torch.testing.assert_close(empty_tup, base)
        for bad_dmrs in (True, False, 0, 3, 1.0):
            with self.subTest(dmrs_symbols=bad_dmrs), self.assertRaises(ValueError):
                mu_pusch_sinr(local, ext, mask, [0], [0], band_prbs=(9,), slot=4, seed=11,
                              dmrs_csi="rce", num_cells=1, dmrs_symbols=bad_dmrs)


if __name__ == "__main__":
    unittest.main()
