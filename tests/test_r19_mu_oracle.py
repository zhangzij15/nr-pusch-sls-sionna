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
