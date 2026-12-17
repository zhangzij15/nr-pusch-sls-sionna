"""Cross-check the system-level scalar metric against Sionna APP bit LLRs."""
import math
import unittest

import torch
from sionna.phy.mapping import Demapper, Mapper

from sls.r19_soft_qam import DECODER_LLR_MAX, LOSS_FLOOR, _bit_loss, soft_decision_sinr


class SoftQamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_sionna_app_loss_across_modulations(self):
        # Use interleaved NR constellation labels, a complex observation,
        # and Sionna's demapper. Neither alphabet nor LLRs come from the mapper
        # under test. Average over each symbol before estimating its MC error.
        for q in (2, 4, 6):
            rng = torch.Generator().manual_seed(1009+q)
            bits = torch.randint(2, (32768, q), generator=rng).float()
            symbols = Mapper("qam", q, device="cpu")(bits)
            demap = Demapper("app", "qam", q, device="cpu")
            noise = torch.randn(symbols.shape, dtype=symbols.dtype, generator=rng)
            sign = 2*bits-1
            for amplitude, phase, metric_variance in ((1., 0., 1.), (1.3, .36, 1.),
                                                      (1., 0., 1.65), (.82, -.25, .64)):
                with self.subTest(q=q, amplitude=amplitude, phase=phase, metric_variance=metric_variance):
                    true = torch.tensor(1.7+0j)
                    est = true*torch.polar(torch.tensor(amplitude), torch.tensor(phase))
                    eq = soft_decision_sinr(true, est, 1., q, metric_variance=metric_variance)
                    llr = demap((true*symbols+noise)/est, torch.tensor(metric_variance)/est.abs().square())
                    reference = demap(symbols + noise/eq.sqrt(), 1/eq)
                    loss = torch.nn.functional.softplus(-llr.clamp(-20., 20.)*sign).mean(-1)
                    awgn = torch.nn.functional.softplus(-reference.clamp(-20., 20.)*sign).mean(-1)
                    delta = loss-awgn
                    self.assertLess(abs(delta.mean().item()), 5*delta.std().item()/math.sqrt(len(bits))+.001)
                    rotated = (true*est.conj()/est.abs()).reshape(1).to(torch.complex128)
                    integrated = _bit_loss(rotated.real, rotated.imag, est.abs().reshape(1).double(), q,
                                           metric_scale=torch.tensor([1/metric_variance], dtype=torch.float64),
                                           decoder_excess=True)
                    self.assertLess(abs(integrated.item()+LOSS_FLOOR-loss.mean().item()),
                                    5*loss.std().item()/math.sqrt(len(bits))+.001)

    def test_roundoff_zero_transfer_and_phase_reversal(self):
        for dtype in (torch.complex64, torch.complex128):
            true = torch.tensor([2+3j, 0, 1, 1, -1], dtype=dtype)
            est = torch.tensor([2+3j, 1, 0, 1, 1], dtype=dtype)
            eps = torch.finfo(true.real.dtype).eps
            est[0] *= 1+5*eps
            noise = torch.tensor([.5, 1, 1, 0, 1], dtype=true.real.dtype)
            for q in (2, 4, 6):
                got = soft_decision_sinr(true, est, noise, q, metric_variance=noise*(1-5*eps))
                self.assertEqual(got[0], true[0].abs().square() / noise[0])
                self.assertTrue((got[1:] == 0).all())
            # Identical CSI but overconfident LLRs: QPSK information can
            # even become nonpositive at high enough precision mismatch.
            got = soft_decision_sinr(true[3], est[3], noise[1], 2, metric_variance=.05*noise[1])
            self.assertEqual(got, 0)

    def test_sharp_llrs_resolve_true_decision_crossings(self):
        # Independently integrate the full real PAM alphabet using a uniform
        # Gaussian noise grid. The last QPSK reference is deep in the tail;
        # integrate on either side of its threshold using scipy.quad.
        import numpy as np
        from scipy.integrate import quad
        from scipy.special import logsumexp
        for q, snr, phase, gain_db, noise_db in ((2, 20., 38., -4., -7.),
                                                (4, 28.5, 9., 1.5, -6.5), (6, 29.9, 7.3, .4, -.2)):
            size = 2**(q//2)
            levels = np.arange(1-size, size, 2) * np.sqrt(1.5/(size**2-1))
            labels = np.arange(size) ^ (np.arange(size) >> 1)
            wanted = 10**(snr/20)*np.exp(1j*np.deg2rad(phase))
            assumed = 10**((snr+gain_db)/20)
            metric_noise = 10**(noise_db/10)
            def reference(h, a, variance, clip):
                noise = np.linspace(-10., 10., 2001)
                total = np.zeros_like(noise)
                for i, amplitude in enumerate(levels):
                    y = h.real*amplitude - h.imag*levels[:,None] + noise
                    metric = -(y[..., None]-a*levels)**2/variance
                    for bit in range(q//2):
                        correct = (labels & (1 << bit)) == (labels[i] & (1 << bit))
                        llr = logsumexp(metric[..., ~correct], -1) - logsumexp(metric[..., correct], -1)
                        total += np.logaddexp(0., np.clip(llr, -20., 20.) if clip else llr).mean(0)
                return np.trapezoid(total*np.exp(-noise**2), noise)/(np.sqrt(np.pi)*size*(q//2))
            for clip in (False, True):
                actual = soft_decision_sinr(torch.tensor(wanted), torch.tensor(assumed+0j, dtype=torch.complex128),
                                            1., q, metric_variance=metric_noise, clip_llr=clip).item()
                self.assertAlmostEqual(reference(wanted, assumed, metric_noise, clip),
                                       reference(np.sqrt(actual), np.sqrt(actual), 1., clip), delta=.0001)

        t = 10**(29/20) * np.exp(1j*np.deg2rad(32.))
        a = 10**(31/20)
        def tail_loss(h, a, scale, clip):
            total = 0.
            for sign in (-1, 1):
                m = (h.real + sign*h.imag)/np.sqrt(2.)
                def f(z):
                    argument = -2*np.sqrt(2.)*a*scale*(z+m)
                    value = (np.logaddexp(0., np.clip(argument, -DECODER_LLR_MAX, DECODER_LLR_MAX)) - LOSS_FLOOR
                             if clip else np.logaddexp(0., argument))
                    return np.exp(-z*z)*value
                for left, right in ((-45., -m), (-m, 0.), (0., 45.)):
                    total += quad(f, left, right, epsabs=1e-45)[0]
            return total/(2*np.sqrt(np.pi))
        for clip in (False, True):
            mapped = soft_decision_sinr(torch.tensor(t), torch.tensor(a+0j, dtype=torch.complex128),
                                        1., 2, metric_variance=10**(-.8), clip_llr=clip).sqrt().item()
            self.assertAlmostEqual(tail_loss(mapped, mapped, 1., clip) / tail_loss(t, a, 10**.8, clip), 1., delta=.01)

    def test_weak_and_strong_tails(self):
        for q in (2, 4, 6):
            for dtype in (torch.complex64, torch.complex128):
                true = torch.tensor([1e-8+0j, 100+0j, 215+0j], dtype=dtype)
                variance = torch.ones_like(true.real)
                estimated = true*.99
                # At weak signal the BICM rate is linear in the effective
                # metric amplitude; check the variance-mismatched coefficient.
                metric = torch.tensor([2., 1., 1.], dtype=true.real.dtype)
                got = soft_decision_sinr(true, estimated, variance, q, metric_variance=metric)
                self.assertAlmostEqual((got[0]/1e-16).item(), 2*.495-.495**2, places=5)
                # Well separated symbols above float32 probability underflow
                # still improve with signal power at a small fixed gain bias.
                # The outermost decision boundary moves inward by 1% of
                # (size-2) half-spacings. The worst high-SNR squared margin of
                # 64-QAM is thus .94^2 (lower than .90).
                asymptote = (1 - .01*((1 << (q//2))-2))**2
                self.assertAlmostEqual((got[2]/true[2].abs().square()).item(), asymptote, delta=.003)
                self.assertGreater(got[2], 4*got[1])
                self.assertTrue((got <= true.abs().square()).all())

    def test_weak_information_under_variance_mismatch_is_not_clamped_to_grid(self):
        amplitudes = torch.tensor([9.9e-6, 1e-5, 2e-5], dtype=torch.float64)
        true = torch.full_like(amplitudes, 2e-5)
        metric_amplitude = amplitudes / 1e6
        # The first-order QAM information ratio for a weak decoder metric.
        expected = 2*true*metric_amplitude - metric_amplitude.square()
        for q in (2, 4, 6):
            for clip in (False, True):
                with self.subTest(q=q, clip=clip):
                    got = soft_decision_sinr(true+0j, amplitudes+0j, 1., q,
                                             metric_variance=1e6, clip_llr=clip)
                    torch.testing.assert_close(got, expected, atol=0., rtol=5e-5)

    def test_float32_extreme_variance_ratio_avoids_nan_and_matches_float64(self):
        for order in (2, 4, 6):
            for v, mv in ((1.0, 1e-37), (1.0, 1e-38), (1e20, 1e-25)):
                for wanted in (10.0 + 1.0j, 10.0 + 0.0j):
                    for clip in (True, False):
                        with self.subTest(order=order, v=v, mv=mv, wanted=wanted, clip=clip):
                            ref = soft_decision_sinr(
                                torch.tensor(wanted, dtype=torch.complex128),
                                torch.tensor(10.0 + 0.0j, dtype=torch.complex128),
                                torch.tensor(v, dtype=torch.float64), order,
                                metric_variance=torch.tensor(mv, dtype=torch.float64),
                                clip_llr=clip,
                            ).item()
                            got = soft_decision_sinr(
                                torch.tensor(wanted, dtype=torch.complex64),
                                torch.tensor(10.0 + 0.0j, dtype=torch.complex64),
                                torch.tensor(v, dtype=torch.float32), order,
                                metric_variance=torch.tensor(mv, dtype=torch.float32),
                                clip_llr=clip,
                            ).item()
                            self.assertTrue(math.isfinite(got))
                            self.assertTrue(math.isclose(got, ref, rel_tol=1e-4, abs_tol=1e-4))
        q4 = soft_decision_sinr(
            torch.tensor(10.0 + 1.0j, dtype=torch.complex64),
            torch.tensor(10.0 + 0.0j, dtype=torch.complex64),
            torch.tensor(1.0, dtype=torch.float32), 4,
            metric_variance=torch.tensor(1e-37, dtype=torch.float32),
        ).item()
        self.assertAlmostEqual(q4, 43.537, places=2)

    def test_real_inputs_and_nonfinite_guards(self):
        for real_dt, cplx_dt in ((torch.float32, torch.complex64), (torch.float64, torch.complex128)):
            wanted = torch.tensor([1.0, 2.5, -1.0, 1e-6], dtype=real_dt)
            assumed = torch.tensor([1.1, 2.0, 1.0, 1.2e-6], dtype=real_dt)
            var = torch.tensor([1.0, 0.5, 1.0, 1.0], dtype=real_dt)
            for order in (2, 4, 6):
                got = soft_decision_sinr(wanted, assumed, var, order)
                ref = soft_decision_sinr(wanted.to(cplx_dt), assumed.to(cplx_dt), var, order)
                torch.testing.assert_close(got, ref)
                self.assertEqual(got.dtype, real_dt)
                self.assertEqual(got[2].item(), 0.0)

        for wanted, assumed, var, mvar in (
            (torch.tensor([1.0 + 0j]), torch.tensor([1.1 + 0j]), torch.tensor([float("inf")]), None),
            (torch.tensor([1.0 + 0j]), torch.tensor([1.1 + 0j]), torch.tensor([1.0]), torch.tensor([float("inf")])),
            (torch.tensor([complex(float("inf"), 0.0)]), torch.tensor([1.0 + 0j]), torch.tensor([1.0]), None),
            (torch.tensor([1.0 + 0j]), torch.tensor([complex(float("inf"), 0.0)]), torch.tensor([1.0]), None),
            (torch.tensor([complex(float("nan"), 0.0)]), torch.tensor([1.0 + 0j]), torch.tensor([1.0]), None),
            (torch.tensor([1.0]), torch.tensor([1.1]), torch.tensor([float("nan")]), None),
        ):
            out = soft_decision_sinr(wanted, assumed, var, 4, metric_variance=mvar)
            self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(out.item(), 0.0)

    def test_extreme_snr_tiny_variance_overflow_stays_finite_cpu_and_cuda(self):
        devices = ["cpu", "cuda:0"] if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else ["cpu"]
        cases = (
            ("c64_amp", torch.complex64, 1e25 + 0j, 1.5e25 + 0j, 1e-30),
            ("c64_phase", torch.complex64, 1e25 + 0j, 1e25 * (math.cos(0.3) + 1j * math.sin(0.3)), 1e-30),
            ("c64_phase45", torch.complex64, 1e25 + 0j, 1e25 * (math.cos(0.8) + 1j * math.sin(0.8)), 1e-30),
            ("c128_amp", torch.complex128, 1e200 + 0j, 1.5e200 + 0j, 1e-200),
            ("c128_phase", torch.complex128, 1e200 + 0j, 1e200 * (math.cos(0.3) + 1j * math.sin(0.3)), 1e-200),
            ("c128_huge", torch.complex128, 1e300 + 0j, 1.5e300 + 0j, 1e-300),
            ("c128_asym", torch.complex128, 1.0 + 0j, 1e30 + 0j, 1.0),
        )
        cpu_vals = {}
        for dev in devices:
            for name, dt, w, a, v in cases:
                wt = torch.tensor([w], dtype=dt, device=dev)
                at = torch.tensor([a], dtype=dt, device=dev)
                vt = torch.tensor([v], dtype=wt.real.dtype, device=dev)
                for order in (2, 4, 6):
                    for clip in (True, False):
                        with self.subTest(dev=dev, case=name, order=order, clip=clip):
                            got = soft_decision_sinr(wt, at, vt, order, clip_llr=clip)
                            self.assertTrue(torch.isfinite(got).all())
                            self.assertGreaterEqual(got.item(), 0.0)
                            key = (name, order, clip)
                            if dev == "cpu":
                                cpu_vals[key] = got.item()
                            else:
                                self.assertTrue(math.isclose(got.item(), cpu_vals[key], rel_tol=1e-4, abs_tol=1e-4))


if __name__ == "__main__":
    unittest.main()
