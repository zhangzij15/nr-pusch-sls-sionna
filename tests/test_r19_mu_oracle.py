import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sls.r19_mu_oracle import check_mu_oracle


class SameGrantOracleTest(unittest.TestCase):
    def setUp(self):
        dtype = torch.complex64
        self.users = [3, 1]
        self.ranks = [0, 2, 0, 1]
        self.starts = [-1, 1, -1, 0]
        self.rx = SimpleNamespace(noise_w=4., prb_w=np.array([[0.], [8.], [0.], [4.]]),
                                  beam=torch.eye(4, dtype=dtype).repeat(4, 1, 1, 1))
        # The rank-two UE uses a unitary rotation within the second and
        # third modes. This preserves their joint rate, but creates linear
        # detection loss when their whitened magnitudes differ.
        self.rx.beam[1, 0] = torch.tensor([[0, 0, 1, 0], [1, 1, 0, 0],
                                           [1, -1, 0, 0], [0, 0, 0, 1]], dtype=dtype)
        self.rx.beam[1, 0, :, :2] /= np.sqrt(2.)
        self.h = torch.zeros((2, 2, 16, 4), dtype=dtype)
        self.h[0, :, 0, 0] = 2.
        self.amplitudes = np.array([[8., 4., 3., 2.], [2., 3., 4., 8.]])
        self.h[1, :, :4, :] = torch.diag_embed(torch.tensor(self.amplitudes, dtype=dtype))
        self.local = torch.zeros((2, 16, 4), dtype=dtype)
        self.local[..., 0] = self.h[0, ..., 0]
        self.local[..., 1:3] = self.h[1] @ self.rx.beam[1, 0, :, :2]
        self.external = torch.zeros((2, 16, 1), dtype=dtype)
        self.external[:, 1, 0] = 3j
        # Measure actual matched filters on the transmitted streams with
        # unit thermal noise independently of the oracle implementation.
        tx = self.local.numpy().astype(np.complex128)
        ext = self.external.numpy().astype(np.complex128)
        sinr = np.zeros((2, 4))
        for f in range(2):
            for p in range(3):
                w = tx[f, :, p].conj()
                interference = np.delete(w @ tx[f], p)
                sinr[f, p] = abs(w @ tx[f, :, p])**2 / (
                    sum(abs(interference)**2) + sum(abs(w @ ext[f])**2) + sum(abs(w)**2))
        self.sinr = torch.as_tensor(sinr)

    def check(self):
        return check_mu_oracle(self.rx, 164, 5, 0, self.users, self.ranks, self.starts,
                               self.h, self.local, self.external, self.sinr)

    def test_colored_interference_and_frequency_specific_top_modes(self):
        rows = self.check()
        self.assertEqual([(v["uid"], v["frequency"]) for v in rows], [(3, 0), (3, 1), (1, 0), (1, 1)])
        # Interference plus thermal noise in the first four RX directions
        # includes the local peer's 4 on axis 0 and external 9 on axis 1.
        mode_sinr = self.amplitudes**2 / np.array([5., 10., 1., 1.])
        for f, record in enumerate(rows[2:]):
            self.assertEqual((record["slot"], record["cell"], record["band"], record["rank"]), (164, 5, 0, 2))
            self.assertAlmostEqual(record["optimal_logdet"], np.log2(1 + np.sort(mode_sinr[f])[-2:]).sum(), places=6)
            self.assertAlmostEqual(record["precoder_logdet"], np.log2(1 + mode_sinr[f, 1:3]).sum(), places=6)
            self.assertAlmostEqual(record["receiver_rate"], np.log2(1 + self.sinr.numpy()[f, 1:3]).sum(), places=7)
            self.assertLess(record["receiver_rate"], record["precoder_logdet"])
        # The first UE's fixed beam already achieves its physical upper bound.
        for record in rows[:2]:
            for name in ("receiver_rate", "precoder_logdet", "optimal_logdet"):
                self.assertAlmostEqual(record[name], np.log2(5.), places=6)

    def test_rejects_non_semiunitary_precoder(self):
        self.rx.beam[1, 0, :, 0] *= 1.01
        with self.assertRaisesRegex(ValueError, "non-semiunitary"):
            self.check()

    def test_detects_wrong_power_or_ports(self):
        self.rx.prb_w[1, 0] *= 2
        with self.assertRaisesRegex(ArithmeticError, "physical/precoded stream mismatch"):
            self.check()

    def test_detects_impossible_decoded_sinr(self):
        self.sinr[:, 1] = 1e7
        with self.assertRaisesRegex(ArithmeticError, "same-grant rate bound violated"):
            self.check()

    def test_codebook_rank3_accepts_all_seven_tpmis_and_rejects_zero_or_underpowered(self):
        from sls.r19_ul_codebook import CODEBOOK_SUBSETS, FULL_POWER_MODES, codebook_matrices

        h = torch.eye(16, 4, dtype=torch.complex64)[None, None].expand(1, 2, 16, 4).clone()
        external = torch.zeros((2, 16, 0), dtype=torch.complex64)
        sinr = torch.zeros((2, 4), dtype=torch.float32)

        def run(precoder, mode):
            rx = SimpleNamespace(noise_w=1.0, prb_w=np.array([[3.0]]), precoding="codebook",
                                 full_power_mode=mode, precoder_for=lambda u, b, r, w=precoder: w)
            local = torch.zeros((2, 16, 4), dtype=torch.complex64)
            local[..., :3] = h[0] @ precoder
            return check_mu_oracle(rx, 164, 0, 0, [0], [3], [0], h, local, external, sinr)

        for mode in FULL_POWER_MODES:
            for subset in CODEBOOK_SUBSETS:
                if mode == "mode1" and subset == "fullyAndPartialAndNonCoherent":
                    continue
                cb = codebook_matrices(3, subset=subset, full_power_mode=mode, dtype=torch.complex64)
                for idx in range(cb.shape[0]):
                    rows = run(cb[idx], mode)
                    self.assertTrue(all(row["semiunitarity_error"] <= 1e-5 for row in rows))
            zero = torch.zeros((4, 3), dtype=torch.complex64)
            half = 0.5 * codebook_matrices(3, subset="partialAndNonCoherent", full_power_mode=mode, dtype=torch.complex64)[0]
            rank_def = torch.zeros((4, 3), dtype=torch.complex64)
            rank_def[0, 0] = rank_def[1, 1] = np.sqrt(1.5)
            for bad in (zero, half, rank_def):
                with self.assertRaisesRegex(ValueError, "non-semiunitary"):
                    run(bad, mode)
        # Mode-1 TPMI 0 (trace=2.25) is underpowered for full_power_mode="full".
        mode1_tpmi0 = codebook_matrices(3, subset="partialAndNonCoherent", full_power_mode="mode1", dtype=torch.complex64)[0]
        with self.assertRaisesRegex(ValueError, "non-semiunitary"):
            run(mode1_tpmi0, "full")

    def test_oracle_sinr_and_check_mu_oracle_collinear_1e10_channels_cpu_and_cuda(self):
        from sls.r19_mu_reference import oracle_sinr

        devices = ["cpu", "cuda:0"] if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else ["cpu"]
        for dev in devices:
            u = torch.tensor([0.3, 0.5, 0.7, 0.4, 0.1, 0.2, 0.6, 0.8], dtype=torch.complex128, device=dev)
            u = u / u.norm()
            g2 = torch.stack((u * 1e10, u * 1e10), dim=-1).unsqueeze(0)
            s2 = oracle_sinr(g2, [0, 1])
            self.assertTrue(torch.isfinite(s2).all())
            torch.testing.assert_close(s2, torch.ones((1, 2), dtype=torch.float64, device=dev), rtol=1e-6, atol=1e-6)

            v = torch.tensor([0.3, 0.5, 0.7, 0.4], dtype=torch.complex128, device=dev)
            v2 = v.abs().square()
            g4 = (torch.outer(u, v) * 1e10).unsqueeze(0)
            s4 = oracle_sinr(g4, [0, 1, 2, 3])[0]
            torch.testing.assert_close(s4, v2 / (v2.sum() - v2), rtol=1e-6, atol=1e-6)

            # Collinear 1e10 external & peer interferers inside check_mu_oracle never raise _LinAlgError.
            nbeam = 16
            dir_i = torch.zeros((nbeam,), dtype=torch.complex128, device=dev)
            dir_i[:8] = u
            dir_s = torch.zeros((nbeam,), dtype=torch.complex128, device=dev)
            dir_s[8] = 1.0
            rx = SimpleNamespace(
                noise_w=1.0,
                prb_w=np.array([[1.0], [1.0]]),
                beam=torch.eye(4, dtype=torch.complex128, device=dev).repeat(2, 1, 1, 1),
            )
            h = torch.zeros((2, 2, nbeam, 4), dtype=torch.complex128, device=dev)
            h[0, :, :, 0] = dir_s * 5.0
            h[1, :, :, 0] = dir_i * 1e10
            local = torch.zeros((2, nbeam, 4), dtype=torch.complex128, device=dev)
            local[:, :, 0] = h[0, :, :, 0]
            local[:, :, 1] = h[1, :, :, 0]
            external = torch.stack((dir_i * 1e10, dir_i * 1e10), dim=-1).unsqueeze(0).expand(2, nbeam, 2).contiguous()
            sinr = torch.zeros((2, 4), dtype=torch.float64, device=dev)
            sinr[:, 0] = 25.0
            sinr[:, 1] = 0.5
            rows = check_mu_oracle(rx, 164, 0, 0, [0, 1], [1, 1], [0, 1], h, local, external, sinr)
            self.assertEqual(len(rows), 4)
            for row in rows:
                self.assertTrue(np.isfinite(row["optimal_logdet"]))
                self.assertTrue(np.isfinite(row["precoder_logdet"]))
                self.assertLessEqual(row["receiver_rate"], row["precoder_logdet"] + 1e-3)
                self.assertLessEqual(row["precoder_logdet"], row["optimal_logdet"] + 1e-3)
