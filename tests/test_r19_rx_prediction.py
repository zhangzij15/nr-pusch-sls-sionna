"""Multi-panel (32R/64R/128R/256R) tests for R19 causal covariance and MU prediction."""
import unittest

import numpy as np
import torch

from sls.r19_causal_covariance import CausalMuCovariance, FrozenMuCovariance
from sls.r19_mu_prediction import MatchedPrediction, group_directions, select_directions


RX_PANEL_CASES = (
    (32, 4, 4),
    (64, 8, 4),
    (128, 8, 8),
    (256, 16, 8),
)


def _beam_energy(h, rows, cols):
    spectrum = torch.fft.fft2(h.unflatten(-2, (2, cols, rows)), dim=(-3, -2), norm="ortho")
    energy = spectrum.abs().square().sum((1, 2, -1)).reshape(len(h), rows * cols)
    return energy / energy.sum(-1, keepdim=True).clamp_min(1e-35)


def _reference_sinr(h, beams, snr, users, ranks, cov_lookup, rows, cols, *, dmrs=False, rank_beams=None):
    powers = _beam_energy(h[users], rows, cols).numpy()
    peaks = set(np.argsort(-powers, kind="stable")[:, :4].ravel().tolist())
    score = powers.astype(np.float64).sum(0)
    score[list(peaks)] += 3.0
    directions = np.argsort(-score, kind="stable")[:8]
    spectrum = torch.fft.fft2(
        h[users].to(torch.complex128).reshape(-1, 2, 2, cols, rows, 4),
        dim=(3, 4),
        norm="ortho",
    ).flatten(3, 4)
    columns = []
    for i, (ue, rank) in enumerate(zip(users, ranks)):
        sub = spectrum[i, :, :, directions].reshape(2, 16, 4)
        b_ue = rank_beams[ue, rank - 1, :, :rank] if rank_beams is not None else beams[ue, :, :rank]
        columns.append(sub @ b_ue.to(torch.complex128) * np.sqrt(snr[ue] / rank))
    streams = torch.cat(columns, dim=-1)
    cov = cov_lookup(directions)
    weights = torch.linalg.solve(cov + streams @ streams.mH, streams)
    if dmrs:
        cov = cov + sum(ranks) / 12.0 * cov
    out = []
    for i in range(sum(ranks)):
        w = weights[..., i:i + 1]
        power = (w.mH @ streams).abs().square().squeeze(-2)
        disturbance = (w.mH @ cov @ w).real.flatten()
        out.append(power[:, i] / (disturbance + power[:, :i].sum(1) + power[:, i + 1:].sum(1)))
    return torch.stack(out, dim=1).numpy()


class MultiPanelCovarianceAndPredictionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_causal_covariance_supports_all_rx_sizes_and_validates_bounds(self):
        eye16 = torch.eye(16, dtype=torch.complex128)
        for num_rx_ant, rows, cols in RX_PANEL_CASES:
            num_dirs = rows * cols
            with self.subTest(num_rx_ant=num_rx_ant):
                hist = CausalMuCovariance(2, 2, "cpu", num_rx_ant=num_rx_ant)
                self.assertEqual(hist.num_rx_ant, num_rx_ant)
                self.assertEqual(hist.num_directions, num_dirs)
                self.assertEqual(hist._mass.shape, (4 * num_rx_ant * num_rx_ant,))
                self.assertEqual(hist._diag_mass.shape, (4, num_rx_ant))

                cold = hist.snapshot(4)
                self.assertEqual(cold.num_rx_ant, num_rx_ant)
                self.assertEqual(cold.num_directions, num_dirs)

                dirs = np.arange(8, dtype=np.int64)[None]
                high_dirs = np.arange(num_dirs - 8, num_dirs, dtype=np.int64)[None]
                oob_dirs = np.array([[0, 1, 2, 3, 4, 5, 6, num_dirs]], dtype=np.int64)

                with self.assertRaises(ValueError):
                    cold.lookup([0], [0], oob_dirs)
                with self.assertRaises(ValueError):
                    hist.observe(4, [0], [0], oob_dirs, eye16.expand(1, 2, 16, 16))

                wave = torch.zeros((2, 16), dtype=torch.complex128)
                wave[:, 0], wave[:, 1], wave[:, 8] = 1.0, 0.5j, -1.5j
                wave[1] *= 1.5
                excess = wave[:, :, None] @ wave[:, None, :].conj()
                hist.observe(4, [1], [0], high_dirs, (eye16 + excess)[None])

                warm = hist.snapshot(5)
                self.assertEqual(warm.num_rx_ant, num_rx_ant)
                self.assertEqual(warm.num_directions, num_dirs)
                with self.assertRaises(ValueError):
                    warm.lookup([1], [0], oob_dirs)

                scale = 1.0 / (1.0 + 2.0 ** (1.0 / 160.0))
                prior = scale * wave.abs().square().mean(-1)
                expected = eye16 + scale * excess + ((1.0 - scale) * prior)[:, None, None] * eye16
                torch.testing.assert_close(warm.lookup([1], [0], high_dirs)[0], expected, atol=1e-6, rtol=1e-6)

                perm = np.array([7, 0, 5, 2, 6, 1, 4, 3], dtype=np.int64)
                p_idx = np.concatenate((perm, perm + 8))
                permuted_dirs = high_dirs[:, perm]
                torch.testing.assert_close(
                    warm.lookup([1], [0], permuted_dirs)[0],
                    expected[:, p_idx][:, :, p_idx],
                    atol=1e-6,
                    rtol=1e-6,
                )

                # Unobserved directions fall back to local diagonal prior.
                unseen = warm.lookup([1], [0], dirs)[0]
                expected_unseen = eye16 + prior[:, None, None] * eye16
                torch.testing.assert_close(unseen, expected_unseen, atol=1e-6, rtol=1e-6)

    def test_prediction_matches_exact_dft_reference_across_all_rx_sizes(self):
        for idx_case, (num_rx_ant, rows, cols) in enumerate(RX_PANEL_CASES):
            num_dirs = rows * cols
            with self.subTest(num_rx_ant=num_rx_ant):
                rng = torch.Generator().manual_seed(100 + idx_case)
                h = torch.randn((3, 2, num_rx_ant, 4), dtype=torch.complex64, generator=rng)
                beams = torch.linalg.qr(torch.randn((3, 4, 4), dtype=torch.complex64, generator=rng))[0]
                rank_beams = torch.linalg.qr(torch.randn((3, 4, 4, 4), dtype=torch.complex64, generator=rng))[0]
                snr = np.array([5.0, 11.0, 7.0])
                bands = np.array([0, 0, 1])
                energy = _beam_energy(h, rows, cols).numpy()
                self.assertEqual(energy.shape, (3, num_dirs))

                hist = CausalMuCovariance(1, 2, "cpu", num_rx_ant=num_rx_ant)
                for step in range(3):
                    d = ((np.arange(8) + step * 3) % num_dirs)[None]
                    f = torch.randn((1, 2, 16, 4), dtype=torch.complex64, generator=rng)
                    hist.observe(4 + 5 * step, [0], [0], d, f @ f.mH / 2.0 + torch.eye(16))
                snap = hist.snapshot(20)

                for use_rank_beams in (False, True):
                    for dmrs_csi in ("ice", "rce"):
                        pred = MatchedPrediction(
                            [0, 0, 0], [65, 13], "cpu",
                            dmrs_csi=dmrs_csi, num_rx_ant=num_rx_ant,
                        )
                        self.assertEqual(pred.num_rx_ant, num_rx_ant)
                        self.assertEqual(pred.num_directions, num_dirs)
                        self.assertEqual(pred.power.shape, (3, 2, num_dirs))
                        self.assertEqual(pred.response.shape, (3, 2, num_dirs, 2, 2, 4))
                        pred.publish(
                            np.arange(3), bands, h, beams, energy, snr, 20,
                            covariance=snap,
                            rank_beams=rank_beams if use_rank_beams else None,
                        )

                        res = pred.evaluate([0, 0, 2], [-1, 1, -1], [0, 0, 1])
                        for i, (u_list, pair, b_idx) in enumerate((([0], False, 0), ([0, 1], True, 0), ([2], False, 1))):
                            for m in range(4):
                                ranks = [m // 2 + 1, m % 2 + 1] if pair else [m + 1]
                                ref = _reference_sinr(
                                    h, beams, snr, u_list, ranks,
                                    lambda d, b_i=b_idx: snap.lookup([0], [b_i], d[None])[0],
                                    rows, cols,
                                    dmrs=(dmrs_csi == "rce"),
                                    rank_beams=rank_beams if use_rank_beams else None,
                                )
                                cursor = 0
                                for j, r in enumerate(ranks):
                                    np.testing.assert_allclose(res[i, m, j, :, :r], ref[:, cursor:cursor + r], rtol=2e-5)
                                    cursor += r

                        # Also exercise evaluate_groups on solo + pair.
                        g_users = np.array([[0, -1, -1, -1], [0, 1, -1, -1]])
                        g_ranks = np.array([[2, 0, 0, 0], [1, 2, 0, 0]])
                        g_bands = np.array([0, 0])
                        g_res = pred.evaluate_groups(g_users, g_ranks, g_bands)
                        np.testing.assert_allclose(g_res[0, 0, :, :2], res[0, 1, 0, :, :2], rtol=2e-5)
                        np.testing.assert_allclose(g_res[1, 0, :, :1], res[1, 1, 0, :, :1], rtol=2e-5)
                        np.testing.assert_allclose(g_res[1, 1, :, :2], res[1, 1, 1, :, :2], rtol=2e-5)

    def test_aging_and_republish_work_across_smaller_panels(self):
        for num_rx_ant, rows, cols in RX_PANEL_CASES[:3]:
            with self.subTest(num_rx_ant=num_rx_ant):
                rng = torch.Generator().manual_seed(300 + num_rx_ant)
                h1 = torch.randn((2, 2, num_rx_ant, 4), dtype=torch.complex64, generator=rng)
                h2 = torch.randn((2, 2, num_rx_ant, 4), dtype=torch.complex64, generator=rng)
                b1 = torch.linalg.qr(torch.randn((2, 4, 4), dtype=torch.complex64, generator=rng))[0]
                b2 = torch.linalg.qr(torch.randn((2, 4, 4), dtype=torch.complex64, generator=rng))[0]
                rb1 = torch.linalg.qr(torch.randn((2, 4, 4, 4), dtype=torch.complex64, generator=rng))[0]
                rb2 = torch.linalg.qr(torch.randn((2, 4, 4, 4), dtype=torch.complex64, generator=rng))[0]
                e1 = _beam_energy(h1, rows, cols).numpy()
                e2 = _beam_energy(h2, rows, cols).numpy()
                snap = CausalMuCovariance(1, 1, "cpu", num_rx_ant=num_rx_ant).snapshot(10)

                for use_rb in (False, True):
                    pred = MatchedPrediction([0, 0], [65], "cpu", speed_kmh=[30.0, 3.0], num_rx_ant=num_rx_ant)
                    self.assertEqual(pred.last_cfr.shape, (2, 1, 2, num_rx_ant, 4))
                    pred.publish([0, 1], [0, 0], h1, b1, e1, [5.0, 6.0], 3, covariance=snap,
                                 rank_beams=rb1 if use_rb else None)
                    pred.advance(9)
                    out1 = pred.evaluate([0], [1], [0])
                    self.assertTrue(np.isfinite(out1).all())
                    pred.publish([0, 1], [0, 0], h2, b2, e2, [5.0, 6.0], 103, covariance=snap,
                                 rank_beams=rb2 if use_rb else None)
                    pred.advance(109)
                    out2 = pred.evaluate([0], [1], [0])
                    self.assertTrue(np.isfinite(out2).all())

    def test_direction_selection_and_validation_across_rx_sizes(self):
        for num_rx_ant, rows, cols in RX_PANEL_CASES:
            num_dirs = rows * cols
            with self.subTest(num_rx_ant=num_rx_ant):
                rng = np.random.default_rng(num_rx_ant)
                p = rng.random((4, num_dirs), dtype=np.float32)
                d_solo = select_directions(p)
                self.assertEqual(d_solo.shape, (4, 8))
                self.assertTrue((d_solo >= 0).all() and (d_solo < num_dirs).all())
                d_grp = group_directions(p, np.array([0, 0, 1, 1]), 2)
                self.assertEqual(d_grp.shape, (2, 8))
                d_grp4 = group_directions(p, np.zeros(4, dtype=int), 1)
                self.assertEqual(d_grp4.shape, (1, 8))

        with self.assertRaises(ValueError):
            select_directions(np.ones((2, 7), dtype=np.float32))
        with self.assertRaises(ValueError):
            group_directions(np.ones((2, 7), dtype=np.float32), np.array([0, 1]), 2)

    def test_invalid_num_rx_ant_and_mismatched_dimensions_rejected(self):
        for bad in (16, 48, 0, -32, True, 64.0):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    CausalMuCovariance(1, 1, "cpu", num_rx_ant=bad)
                with self.assertRaises(ValueError):
                    FrozenMuCovariance(1, 1, None, None, None, "cpu", num_rx_ant=bad)
                with self.assertRaises(ValueError):
                    MatchedPrediction([0], [65], "cpu", num_rx_ant=bad)

        pred32 = MatchedPrediction([0], [65], "cpu", num_rx_ant=32)
        cov32 = CausalMuCovariance(1, 1, "cpu", num_rx_ant=32).snapshot(4)
        cov64 = CausalMuCovariance(1, 1, "cpu", num_rx_ant=64).snapshot(4)
        h32 = torch.zeros((1, 2, 32, 4), dtype=torch.complex64)
        h64 = torch.zeros((1, 2, 64, 4), dtype=torch.complex64)
        b = torch.eye(4, dtype=torch.complex64)[None]
        e16 = np.full((1, 16), 1.0 / 16.0, dtype=np.float32)
        e32 = np.full((1, 32), 1.0 / 32.0, dtype=np.float32)

        with self.assertRaises(ValueError):
            pred32.publish([0], [0], h64, b, e16, [1.0], 4, covariance=cov32)
        with self.assertRaises(ValueError):
            pred32.publish([0], [0], h32, b, e32, [1.0], 4, covariance=cov32)
        with self.assertRaises(ValueError):
            pred32.publish([0], [0], h32, b, e16, [1.0], 4, covariance=cov64)

    def test_panel_settings_are_local_to_each_instance(self):
        c32 = CausalMuCovariance(1, 1, "cpu", num_rx_ant=32)
        c256 = CausalMuCovariance(1, 1, "cpu")
        p64 = MatchedPrediction([0], [65], "cpu", num_rx_ant=64)
        p256 = MatchedPrediction([0], [65], "cpu")
        self.assertEqual((c32.num_rx_ant, c256.num_rx_ant), (32, 256))
        self.assertEqual((p64.num_rx_ant, p256.num_rx_ant), (64, 256))
        self.assertEqual((p64.panel_rows, p64.panel_cols), (8, 4))
        self.assertEqual((p256.panel_rows, p256.panel_cols), (16, 8))


if __name__ == "__main__":
    unittest.main()
