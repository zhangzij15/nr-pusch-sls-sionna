"""Regression tests for PHY / channel / link / MU-IRC / soft-QAM bug fixes (phy-auditor-2)."""
import math
import unittest

import numpy as np
from scipy.integrate import quad
import torch
from sionna.sys import EESM

from sls.pusch_bler_table import PuschTable1, measured_grant_profiles
from sls.pusch_low_lookup import MeasuredGrantLookup
from sls.r19_exact import R19ExactChannel
from sls.r19_link import BandLink
from sls.r19_mu_irc import data_sinr, joint_weights
from sls.r19_receiver import _irc, _stream_weights
from sls.r19_soft_qam import _awgn_curve, _constants, _integrate_loss, soft_decision_sinr


CUDA_AVAILABLE = torch.cuda.is_available() and torch.cuda.device_count() > 0
DEVICES = ("cpu", "cuda:0") if CUDA_AVAILABLE else ("cpu",)


def _exact_unclipped_4qam_loss(real_val, amp_val, scale_val):
    """Independent Gauss-adaptive quadrature of unclipped aligned 16-QAM bit loss."""
    lv = _constants(4, torch.device("cpu"), torch.float64)[0].numpy()
    total = 0.0
    for idx_i, x_i in enumerate(lv[2:]):
        center = real_val * x_i

        def integrand(z):
            y = center + z
            m = -((y - amp_val * lv) ** 2) * scale_val

            def lse(idxs):
                mm = m[idxs]
                a = np.max(mm)
                return a + math.log(np.sum(np.exp(mm - a)))

            llr0 = lse([0, 3]) - lse([1, 2])
            se0 = -llr0 if idx_i == 1 else llr0
            llr1 = lse([0, 1]) - lse([2, 3])
            se1 = llr1

            def sp(x):
                return x + math.log1p(math.exp(-x)) if x > 0 else math.log1p(math.exp(x))

            return 0.5 * (sp(se0) + sp(se1)) * math.exp(-z * z) / math.sqrt(math.pi)

        bnds = sorted([amp_val * 0.5 * (lv[k] + lv[k + 1]) - center for k in range(3)])
        pts = sorted(set(
            [-25.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 25.0]
            + bnds
            + [b - 0.5 for b in bnds]
            + [b + 0.5 for b in bnds]
        ))
        val = 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            if b > a:
                v, _ = quad(integrand, a, b, epsabs=1e-15, epsrel=1e-11, limit=200)
                val += v
        total += val
    return total / 2.0


def _sinr_from_loss(loss_val, order, clip_llr=False):
    axis, db = _awgn_curve(order, torch.device("cpu"), clip_llr)
    target = -math.log(loss_val)
    if target < float(axis[0]):
        return 0.0
    idx = int(torch.searchsorted(axis, torch.tensor(target, dtype=torch.float64)).clamp(1, len(axis) - 1))
    lo = idx - 1
    frac = max(0.0, min(1.0, (target - float(axis[lo])) / max(float(axis[idx] - axis[lo]), 1e-15)))
    return 10.0 ** ((float(db[lo]) + frac * float(db[idx] - db[lo])) / 10.0)


class PhyAuditor2RegressionTest(unittest.TestCase):
    def test_stream_weights_and_irc_real_float32_high_and_extreme_snr(self):
        """Bug 1: _stream_weights must promote real float32 to float64 (not complex128) and stay real."""
        for dev_name in DEVICES:
            dev = torch.device(dev_name)
            with self.subTest(device=dev_name):
                # Moderate-high (triggers float32 -> float64 promotion) and extreme (triggers SVD fallback).
                h32 = torch.zeros((2, 4, 2), dtype=torch.float32, device=dev)
                h32[0, 0, 0] = 5000.0
                h32[0, 1, 1] = 1.0
                h32[1, 0, 0] = 1e8
                h32[1, 1, 1] = 1.0

                w32, mse32 = _stream_weights(h32, 2)
                self.assertFalse(w32.is_complex())
                self.assertEqual(w32.dtype, torch.float64)
                self.assertTrue(torch.isfinite(w32).all())
                self.assertTrue(torch.isfinite(mse32).all())

                sinr32 = _irc(h32, 2)
                self.assertEqual(sinr32.dtype, torch.float32)
                torch.testing.assert_close(sinr32[:, 1], torch.ones(2, device=dev), rtol=1e-4, atol=1e-4)

                # Real float64 extreme stream must also stay real float64 without complex128 mismatch.
                h64 = h32.double()
                w64, mse64 = _stream_weights(h64, 2)
                self.assertEqual(w64.dtype, torch.float64)
                self.assertTrue(torch.isfinite(w64).all())
                sinr64 = _irc(h64, 2)
                torch.testing.assert_close(sinr64[:, 1], torch.ones(2, dtype=torch.float64, device=dev), rtol=1e-12, atol=0.0)

    def test_joint_weights_ill_conditioned_collinear_high_inr_and_edge_cases(self):
        """Bug 2: joint_weights must remain finite and accurate under collinearity, high INR, and extreme scales."""
        for dev_name in DEVICES:
            dev = torch.device(dev_name)
            with self.subTest(device=dev_name):
                g = torch.Generator(device=dev).manual_seed(0)
                m = 16
                u = torch.randn((m, 1), dtype=torch.complex128, device=dev, generator=g)
                u = u / u.norm()
                v = torch.randn((m, 1), dtype=torch.complex128, device=dev, generator=g)
                v = v - u @ (u.mH @ v)
                v = v / v.norm()
                cov_i = torch.eye(m, dtype=torch.complex128, device=dev)

                # Collinear strong streams: previously >500% weight error or NaN.
                for mult in (1e8, 1e20, 1e160):
                    h_col = torch.cat((mult * u, mult * u), dim=-1)
                    w = joint_weights(h_col, cov_i)
                    w_true = (1.0 / (2.0 * mult + 1.0 / mult)) * torch.cat((u, u), dim=-1)
                    self.assertTrue(torch.isfinite(w).all())
                    rel = (w - w_true).abs().max().item() / w_true.abs().max().item()
                    self.assertLess(rel, 1e-12)

                # Near-collinear strong streams: true SINR is 2.0 on both layers (previously dropped to 1.0).
                for mult in (1e8, 1e10):
                    h_nc = torch.cat((mult * u, mult * u + v), dim=-1)
                    w = joint_weights(h_nc, cov_i)
                    sinr = data_sinr(w, h_nc, h_nc[..., :0])
                    torch.testing.assert_close(sinr, torch.full((2,), 2.0, dtype=torch.float64, device=dev), rtol=1e-4, atol=0.0)

                # High-INR covariance where float64 roundoff induces tiny negative eigenvalues: previously NaN.
                for mult in (1e10, 1e12, 1e20):
                    cov_hi = cov_i + (mult * u) @ (mult * u).mH
                    w = joint_weights(v, cov_hi)
                    self.assertTrue(torch.isfinite(w).all())

                # Ill-conditioned diagonal covariance preserves exact weak-axis gain.
                cov_d = cov_i.clone()
                cov_d[1, 1] = 1e20
                h_d = torch.zeros((m, 2), dtype=torch.complex128, device=dev)
                h_d[0, 0] = 2.0
                h_d[2, 1] = 3.0
                w_d = joint_weights(h_d, cov_d)
                self.assertAlmostEqual(w_d[0, 0].real.item(), 0.4, places=12)
                self.assertAlmostEqual(w_d[2, 1].real.item(), 0.3, places=12)

                # Extreme common scale, non-finite isolation, empty batch, zero H, real dtype, and k > m.
                w_huge = joint_weights(1e100 * u, 1e200 * cov_i)
                torch.testing.assert_close(w_huge, 0.5e-100 * u, rtol=1e-12, atol=0.0)

                h_batch = torch.randn((3, m, 2), dtype=torch.complex64, device=dev, generator=g)
                h_batch[0, 0, 0] = float("nan")
                w_batch = joint_weights(h_batch, torch.eye(m, dtype=torch.complex64, device=dev))
                self.assertTrue(torch.isnan(w_batch[0]).all())
                self.assertTrue(torch.isfinite(w_batch[1:]).all())

                w_empty = joint_weights(
                    torch.empty((0, 4, 2), dtype=torch.complex64, device=dev),
                    torch.empty((0, 4, 4), dtype=torch.complex64, device=dev),
                )
                self.assertEqual(tuple(w_empty.shape), (0, 4, 2))
                w_zero = joint_weights(torch.zeros((m, 2), dtype=torch.complex128, device=dev), cov_i)
                self.assertTrue(torch.equal(w_zero, torch.zeros_like(w_zero)))
                w_real = joint_weights(
                    torch.tensor([[1e8, 1e8], [0.0, 1.0]], dtype=torch.float64, device=dev),
                    torch.eye(2, dtype=torch.float64, device=dev),
                )
                self.assertEqual(w_real.dtype, torch.float64)
                self.assertTrue(torch.isfinite(w_real).all())

    def test_soft_decision_sinr_unclipped_overconfident_deep_tail_accuracy(self):
        """Bug 3: clip_llr=False with sharp overconfident LLRs must not prune [8,12] or skip FP64 tail log."""
        cases = [
            (25.5, 1e-30),
            (26.0, 1e-30),
            (16.0, 1e-12),
            (25.5, 1e-20),
        ]
        exact_sinr = {
            (amp_v, mv_v): _sinr_from_loss(_exact_unclipped_4qam_loss(amp_v, amp_v * 1.005, 1.0 / mv_v), 4, clip_llr=False)
            for amp_v, mv_v in cases
        }
        for dev_name in DEVICES:
            dev = torch.device(dev_name)
            with self.subTest(device=dev_name):
                for amp_v, mv_v in cases:
                    est_v = amp_v * 1.005
                    ref = exact_sinr[(amp_v, mv_v)]
                    for ctype, rtype in ((torch.complex64, torch.float32), (torch.complex128, torch.float64)):
                        got = soft_decision_sinr(
                            torch.tensor([amp_v], dtype=ctype, device=dev),
                            torch.tensor([est_v], dtype=ctype, device=dev),
                            torch.tensor([1.0], dtype=rtype, device=dev),
                            4,
                            metric_variance=torch.tensor([mv_v], dtype=rtype, device=dev),
                            clip_llr=False,
                        ).item()
                        if ref == 0.0:
                            self.assertEqual(got, 0.0)
                        else:
                            self.assertLess(abs(got - ref) / ref, 1e-2)

                # 64-QAM unclipped overconfident float32 must agree with float64.
                got6_32 = soft_decision_sinr(
                    torch.tensor([53.0], dtype=torch.complex64, device=dev),
                    torch.tensor([53.0 * 1.005], dtype=torch.complex64, device=dev),
                    torch.tensor([1.0], dtype=torch.float32, device=dev),
                    6,
                    metric_variance=torch.tensor([1e-20], dtype=torch.float32, device=dev),
                    clip_llr=False,
                ).item()
                got6_64 = soft_decision_sinr(
                    torch.tensor([53.0], dtype=torch.complex128, device=dev),
                    torch.tensor([53.0 * 1.005], dtype=torch.complex128, device=dev),
                    torch.tensor([1.0], dtype=torch.float64, device=dev),
                    6,
                    metric_variance=torch.tensor([1e-20], dtype=torch.float64, device=dev),
                    clip_llr=False,
                ).item()
                self.assertLess(abs(got6_32 - got6_64) / max(got6_64, 1e-12), 1e-3)

                # Direct float32 sharp non-log compaction with decoder_excess=False must retain [8, 12] tail.
                loss_f32 = _integrate_loss(
                    torch.tensor([25.5], dtype=torch.float32, device=dev),
                    torch.zeros(1, dtype=torch.float32, device=dev),
                    torch.tensor([25.5 * 1.005], dtype=torch.float32, device=dev),
                    4,
                    torch.tensor([1e20], dtype=torch.float32, device=dev),
                    True, False, True, False, False,
                ).item()
                self.assertGreater(loss_f32, 1e-10)

    def test_pusch_table1_get_bler_infinite_snr_returns_zero(self):
        """Bug 4: +inf snr_eff must clamp to high-SNR (BLER=0.0), not overflow int32 to -5 dB (BLER=1.0)."""
        eesm = EESM(sinr_eff_max_db=60.0, precision="double", device="cpu")
        phy = PuschTable1(eesm, "cpu")
        for mcs in (3, 28):
            for dtype in (torch.float32, torch.float64):
                snr = torch.tensor([float("inf"), 1e35, 1e6, 0.0], dtype=dtype)
                bler = phy.get_bler(mcs, 1, 1, 8448, snr)
                self.assertEqual(float(bler[0]), 0.0)
                self.assertEqual(float(bler[1]), 0.0)
                self.assertEqual(float(bler[2]), 0.0)
                self.assertEqual(float(bler[3]), 1.0)
            self.assertEqual(float(phy.get_bler(mcs, 1, 1, 8448, float("inf"))), 0.0)

    def test_exact_channel_validate_data_symbol_uint8_does_not_underflow(self):
        """Bug 5: uint8 data_symbol tensor must promote to int64 so symbol 0/1 - 2 does not wrap to 254/255."""
        for dev_name in DEVICES:
            dev = torch.device(dev_name)
            with self.subTest(device=dev_name):
                ch = R19ExactChannel(7, device=dev_name, users_per_sector=1, outdoor_only=True, num_rx_ant=32)
                sym_u8 = torch.tensor([0, 1, 3], dtype=torch.uint8, device=dev)
                sym_i64 = sym_u8.to(dtype=torch.long)

                validated = ch._validate_data_symbol(sym_u8, 3)
                self.assertEqual(validated.dtype, torch.long)
                self.assertTrue(torch.equal(validated, sym_i64))

                validated_cpu = ch._validate_data_symbol(torch.tensor([0, 1, 3], dtype=torch.uint8), 3)
                self.assertEqual(validated_cpu.dtype, torch.long)
                self.assertEqual(validated_cpu.device, ch.device)

                cells = ch.serving[:3]
                users = torch.arange(3, device=dev, dtype=torch.long)
                bands = torch.tensor([0, 1, 2], device=dev, dtype=torch.long)
                beams = torch.arange(8, device=dev, dtype=torch.long)[None].expand(3, -1)

                got_u8 = ch.beamspace_links(cells, users, bands, beams, slot=5, data_symbol=sym_u8, data_only=True)
                got_i64 = ch.beamspace_links(cells, users, bands, beams, slot=5, data_symbol=sym_i64, data_only=True)
                self.assertTrue(torch.equal(got_u8, got_i64))

    def test_band_link_narrow_unsigned_int_widths_and_inputs(self):
        """Bug 6: BandLink must promote uint8/int16 band_prbs (and bands/ranks/mcs) to int64 without overflow."""
        ref = BandLink((65, 13))
        sinr = np.full((2, 2, 4), 10.0, dtype=np.float64)
        for dtype in (np.uint8, np.int16):
            with self.subTest(dtype=dtype):
                link = BandLink(np.array([65, 13], dtype=dtype))
                self.assertEqual(link.widths.dtype, np.int64)
                np.testing.assert_array_equal(link.widths, ref.widths)

                bands = np.array([0, 1], dtype=dtype)
                ranks = np.array([1, 2], dtype=dtype)
                mcs_got, floor_got, prob_got = link.select_with_prob(sinr, bands, ranks)
                mcs_ref, floor_ref, prob_ref = ref.select_with_prob(
                    sinr, bands.astype(np.int64), ranks.astype(np.int64),
                )
                np.testing.assert_array_equal(mcs_got, mcs_ref)
                np.testing.assert_array_equal(floor_got, floor_ref)
                np.testing.assert_allclose(prob_got, prob_ref)

                p_got, bits_got = link.probability(sinr, bands, ranks, mcs_got.astype(dtype))
                p_ref, bits_ref = ref.probability(sinr, bands.astype(np.int64), ranks.astype(np.int64), mcs_ref)
                np.testing.assert_allclose(p_got, p_ref)
                np.testing.assert_array_equal(bits_got, bits_ref)

    def test_measured_grant_lookup_apply_handles_cpu_layers_on_cuda(self):
        """Bug 7: MeasuredGrantLookup.apply must compare on-device layers_t, not raw CPU layers."""
        dev = torch.device("cuda:0" if CUDA_AVAILABLE else "cpu")
        row = measured_grant_profiles(156, 1)[0]
        candidates = torch.arange(3, 29, dtype=torch.long, device=dev)
        cb_sizes = torch.full((14, len(candidates)), row["cb_bits"], dtype=torch.long, device=dev)
        num_cb = torch.full_like(cb_sizes, row.get("num_cb", 1))
        tbs = torch.full_like(cb_sizes, row["tbs_bits"])
        coded_bits = torch.full_like(cb_sizes, row["coded_bits"])
        lookup = MeasuredGrantLookup(3, candidates, cb_sizes, num_cb, tbs, coded_bits, re_per_prb=156, max_layers=4)

        base = torch.full((2,), 0.5, dtype=torch.float32, device=dev)
        mcs = torch.full((2,), row["mcs"], dtype=torch.long, device=dev)
        units = torch.tensor([13, 13], dtype=torch.long, device=dev)
        effective = torch.tensor([0.5, 2.0], dtype=torch.float32, device=dev)
        layers_dev = torch.tensor([1, 1], dtype=torch.long, device=dev)
        layers_cpu = torch.tensor([1, 1], dtype=torch.uint8, device="cpu")

        expected = lookup.apply(base, mcs, units, effective, layers_dev)
        got_cpu_tensor = lookup.apply(base, mcs, units, effective, layers_cpu)
        got_list = lookup.apply(base, mcs, units, effective, [1, 1])

        torch.testing.assert_close(got_cpu_tensor, expected)
        torch.testing.assert_close(got_list, expected)
        # Ensure the measured grant actually fired (override differs from dummy base 0.5).
        self.assertFalse(torch.allclose(expected, base))


if __name__ == "__main__":
    unittest.main()
