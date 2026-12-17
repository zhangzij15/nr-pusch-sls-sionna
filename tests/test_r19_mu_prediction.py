import unittest

import numpy as np
import torch

from sls.r19_mu_prediction import MatchedPrediction, group_directions, select_directions
from sls.r19_mu_radio import sounding_beam_energy


class FrozenCovariance:
    def __init__(self, covariance):
        self.matrix = covariance

    def lookup(self, cells, bands, directions):
        # Full fixture includes correlations across beams and polarizations.
        # Index the actual data-receiver order for the selected subarray.
        ports = np.concatenate((directions, directions+128), axis=-1)
        full = self.matrix[np.asarray(cells), np.asarray(bands)]
        return torch.stack([x[:, selected][:, :, selected] for x, selected in zip(full, ports)])


class MatchedPredictionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        rng = torch.Generator().manual_seed(25)
        cls.h = torch.randn((3, 2, 256, 4), dtype=torch.complex64, generator=rng)
        cls.beams = torch.linalg.qr(torch.randn((3, 4, 4), dtype=torch.complex64, generator=rng))[0]
        latent = torch.randn(1, 2, 2, 256, 3, dtype=torch.complex128, generator=rng)
        cls.r = FrozenCovariance(torch.eye(256) + latent @ latent.mH / 5)
        cls.snr = np.array([5., 12., 8.])
        cls.b = np.array([0, 0, 1])

    def predictor(self):
        pred = MatchedPrediction([0, 0, 0], [65, 13], "cpu")
        pred.publish(np.arange(3), self.b, self.h, self.beams, sounding_beam_energy(self.h).numpy(),
                     self.snr, 10, covariance=self.r)
        return pred

    def reference(self, users, ranks, *, dmrs=False):
        powers = sounding_beam_energy(self.h[users]).numpy()
        # Independent loop matching the original physical implementation's
        # union of protected per-user peaks and its original stable-index ties.
        peaks = set(np.argsort(-powers, kind="stable")[:, :4].ravel().tolist())
        score = powers.astype(np.float64).sum(0)
        score[list(peaks)] += 3.
        directions = np.argsort(-score, kind="stable")[:8]
        spectrum = torch.fft.fft2(self.h[users].to(torch.complex128).reshape(-1, 2, 2, 8, 16, 4),
                                  dim=(3, 4), norm="ortho").flatten(3,4)
        columns = []
        for i, (ue, rank) in enumerate(zip(users, ranks)):
            sub = spectrum[i, :, :, directions].reshape(2, 16, 4)
            columns.append(sub @ self.beams[ue, :, :rank].to(torch.complex128)
                           * np.sqrt(self.snr[ue]/rank))
        streams = torch.cat(columns, dim=-1)
        cov = self.r.lookup([0], [self.b[users[0]]], directions[None])[0]
        weights = torch.linalg.solve(cov + streams @ streams.mH, streams)
        if dmrs:
            cov = cov + sum(ranks) / 12. * cov
        out = []
        for i in range(sum(ranks)):
            w = weights[..., i:i+1]
            power = (w.mH @ streams).abs().square().squeeze(-2)
            disturbance = (w.mH @ cov @ w).real.flatten()
            out.append(power[:, i] / (disturbance + power[:, :i].sum(1) + power[:, i+1:].sum(1)))
        return torch.stack(out, dim=1).numpy()

    def test_joint_prediction_matches_measurement_space_weight_and_interference_quadratic(self):
        pred = self.predictor()
        result = pred.evaluate([0, 0, 1, 2], [-1, 1, 0, -1], [0, 0, 0, 1])
        for i, (users, pair) in enumerate([([0], False), ([0,1], True), ([1,0], True), ([2], False)]):
            for m in range(4):
                ranks = [m//2+1, m%2+1] if pair else [m+1]
                ref = self.reference(users, ranks)
                cursor = 0
                for j, rank in enumerate(ranks):
                    np.testing.assert_allclose(result[i,m,j,:,:rank], ref[:,cursor:cursor+rank], rtol=2.e-5)
                    self.assertFalse(result[i,m,j,:,rank:].any())
                    cursor += rank
                if not pair:
                    self.assertFalse(result[i,m,1].any())

    def test_calendar_and_release_guard(self):
        pred = self.predictor()
        self.assertEqual(pred.epoch, 1)
        with self.assertRaises(ValueError):
            pred.evaluate([0], [2], [0])
        with self.assertRaises(ValueError):
            pred.evaluate([1], [1], [0])
        h = self.h[:1]*.5
        old = pred.evaluate([0], [-1], [0])
        pred.publish([0], [0], h, self.beams[:1], sounding_beam_energy(h).numpy(),
                     self.snr[:1], 15, covariance=self.r)
        self.assertEqual(pred.epoch, 2)
        self.assertAlmostEqual(float(pred.evaluate([0], [-1], [0])[0,0,0,0,0] / old[0,0,0,0,0]), .25, places=6)
        with self.assertRaises(ValueError):
            pred.publish([0], [0], h, self.beams[:1], sounding_beam_energy(h).numpy(),
                         self.snr[:1], 14, covariance=self.r)

    def test_weak_report_has_nonzero_ice_and_rce_forecasts(self):
        h = torch.zeros((1, 2, 256, 4), dtype=torch.complex64)
        h[:, :, :128, 0] = 1.e-10 / np.sqrt(128)
        power = sounding_beam_energy(h).numpy()
        thermal = FrozenCovariance(torch.eye(256, dtype=torch.complex128).expand(1, 1, 2, 256, 256))
        for mode, disturbance in (("ice", 1.), ("rce", 1. + 1./12.)):
            pred = MatchedPrediction([0], [65], "cpu", dmrs_csi=mode)
            pred.publish([0], [0], h, torch.eye(4)[None], power, [1.], 3, covariance=thermal)
            actual = pred.evaluate([0], [-1], [0])[0, 0, 0, :, 0]
            np.testing.assert_allclose(actual, 1.e-20 / disturbance, rtol=1.e-5, atol=0.)

    def test_aged_forecast_uses_reported_snapshots_and_both_ue_speeds(self):
        pred = MatchedPrediction([0, 0, 0], [65, 13], "cpu", speed_kmh=[3., 30., 0.])
        users, partners, bands = np.array([0, 0, 2]), np.array([-1, 1, -1]), np.array([0, 0, 1])
        pred.publish(np.arange(3), self.b, self.h, self.beams, sounding_beam_energy(self.h).numpy(),
                     self.snr, 3, covariance=self.r)
        states = pred.evaluate(users, partners, bands, return_states=True)
        fresh = pred.evaluate(users, partners, bands)
        np.testing.assert_allclose(fresh, self.predictor().evaluate(users, partners, bands), rtol=1e-6)
        pred.advance(9)
        aged = pred.evaluate(users, partners, bands)
        self.assertGreater(pred.coherence[0, 0], pred.coherence[1, 0])
        self.assertEqual(pred.coherence[2, 1], 1.)
        self.assertTrue(np.any(aged[1] != fresh[1]))
        np.testing.assert_array_equal(aged[2], fresh[2])
        pred.advance(799)
        self.assertEqual(pred.coherence[0, 0], 0.)
        self.assertEqual(pred.coherence[1, 0], 0.)
        late = pred.evaluate(users, partners, bands)
        # At zero correlation the current SRS response cannot predict the
        # self-alignment of either user's precoder with the later channel.
        np.testing.assert_allclose(late[:2], np.expm1(states[[0, 1], [1, 3]]), rtol=1e-6)
        # Following a same-band revisit the old raw CFR must be expressed
        # in the newly selected transmit basis, including for ICE.
        next_beams = self.beams[:1].roll(1, -1)
        pred.publish([0], [0], self.h[:1]*.3, next_beams, sounding_beam_energy(self.h[:1]).numpy(),
                     self.snr[:1], 803, covariance=self.r)
        expected = MatchedPrediction([0, 0, 0], [65, 13], "cpu")
        expected.publish([0], [0], self.h[:1], next_beams, sounding_beam_energy(self.h[:1]).numpy(),
                         self.snr[:1], 3, covariance=self.r)
        state = pred.evaluate([0], [-1], [0], return_states=True)
        np.testing.assert_allclose(np.expm1(state[:,1]), expected.evaluate([0], [-1], [0]), rtol=2e-6)

    def test_scheduler_updates_age_without_resolving_receiver(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from sls.r19_link import BandLink
        from sls.r19_pair_scheduler import PairScheduler
        pred = MatchedPrediction([0, 0, 0], [65, 13], "cpu", speed_kmh=[3., 30., 0.])
        pred.publish(np.arange(3), self.b, self.h, self.beams, sounding_beam_energy(self.h).numpy(),
                     self.snr, 3, covariance=self.r)
        rx = SimpleNamespace(available=pred.last_report >= 0, mu_prediction=pred)
        link, members = BandLink((65, 13)), np.arange(3)[None]
        cached = PairScheduler(link, members)
        pred.advance(9)
        cached._refresh(rx)
        with patch.object(pred, "evaluate", side_effect=AssertionError("repeated MMSE solve")):
            pred.advance(154)
            cached._refresh(rx)
        reference = PairScheduler(link, members)
        reference._refresh(rx)
        for name in ("grid", "eff", "raw", "breaks"):
            np.testing.assert_array_equal(getattr(cached, name), getattr(reference, name))

    def test_dmrs_ls_uncertainty_scales_only_pilot_disturbance_per_active_layer(self):
        pred = MatchedPrediction([0, 0, 0], [65, 13], "cpu", dmrs_csi="rce")
        pred.publish(np.arange(3), self.b, self.h, self.beams, sounding_beam_energy(self.h).numpy(),
                     self.snr, 10, covariance=self.r)
        result = pred.evaluate([0, 0], [-1, 1], [0, 0])
        for trial, (users, ranks) in enumerate([([0], [4]), ([0, 1], [2, 2])]):
            ref = self.reference(users, ranks, dmrs=True)
            output = np.concatenate([result[trial, 3, i, :, :n] for i, n in enumerate(ranks)], axis=-1)
            np.testing.assert_allclose(output, ref, rtol=2e-5)

    def test_packing_and_legacy_ties_in_direction_selection(self):
        p = np.zeros((5, 128), np.float32)
        p[1, [6, 12, 13, 14]] = [.22, .22, .25, .31]
        p[3, [6, 12, 20, 30]] = [.21, .22, .24, .33]
        p[4, [35, 45, 77, 126]] = .25
        p[0, [45, 77, 126, 127]] = .25
        group = np.array([2, 0, 1, 0, 2])
        reference = np.zeros((3,128), dtype=np.float64)
        np.add.at(reference, group, p)
        top = np.argsort(-p, axis=1, kind="stable")[:, :4]
        reference[group[:, None], top] += 3.
        chosen = np.argsort(-reference, axis=1, kind="stable")[:, :8]
        np.testing.assert_array_equal(group_directions(p, group, 3), chosen)
        np.testing.assert_array_equal(select_directions(p[[1,2,0]], p[[3,4,4]], [True,False,True]), chosen)

    def test_same_slot_republish_preserves_alternate_response_for_svd_and_codebook(self):
        rng = torch.Generator().manual_seed(91)
        h1 = torch.randn((2, 2, 256, 4), dtype=torch.complex64, generator=rng)
        h2 = torch.randn((2, 2, 256, 4), dtype=torch.complex64, generator=rng)
        b1 = torch.linalg.qr(torch.randn((2, 4, 4), dtype=torch.complex64, generator=rng))[0]
        b2 = torch.linalg.qr(torch.randn((2, 4, 4), dtype=torch.complex64, generator=rng))[0]
        rb1 = torch.linalg.qr(torch.randn((2, 4, 4, 4), dtype=torch.complex64, generator=rng))[0]
        rb2 = torch.linalg.qr(torch.randn((2, 4, 4, 4), dtype=torch.complex64, generator=rng))[0]
        e1 = sounding_beam_energy(h1).numpy()
        e2 = sounding_beam_energy(h2).numpy()

        for use_rank_beams in (False, True):
            with self.subTest(use_rank_beams=use_rank_beams):
                pred = MatchedPrediction([0, 0], [65, 13], "cpu", speed_kmh=[30., 30.])
                pred.publish([0, 1], [0, 0], h1, b1, e1, [5., 6.], 3, covariance=self.r,
                             rank_beams=rb1 if use_rank_beams else None)
                # Advance only UE 0 to slot 163; UE 1 stays at slot 3.
                pred.publish([0], [0], h2[:1], b2[:1], e2[:1], [5.], 163, covariance=self.r,
                             rank_beams=rb2[:1] if use_rank_beams else None)
                alt_bank = pred.alternate_rank_response if use_rank_beams else pred.alternate_response
                alt_u0_before = alt_bank[0, 0].clone()
                # Re-publish UE 0 at same slot 163 while UE 1 advances from 3 -> 163.
                pred.publish([0, 1], [0, 0], h2, b2, e2, [5., 6.], 163, covariance=self.r,
                             rank_beams=rb2 if use_rank_beams else None)
                torch.testing.assert_close(alt_bank[0, 0], alt_u0_before, atol=0., rtol=0.)
                # Verify UE 1's alternate response matches precoding h1[1] with b2[1] (not h2[1].flip(1)).
                ref = MatchedPrediction([0], [65, 13], "cpu", speed_kmh=[30.])
                ref.publish([0], [0], h1[1:2], b1[1:2], e1[1:2], [6.], 3, covariance=self.r,
                            rank_beams=rb1[1:2] if use_rank_beams else None)
                ref.publish([0], [0], h2[1:2], b2[1:2], e2[1:2], [6.], 163, covariance=self.r,
                            rank_beams=rb2[1:2] if use_rank_beams else None)
                ref_bank = ref.alternate_rank_response if use_rank_beams else ref.alternate_response
                torch.testing.assert_close(alt_bank[1, 0], ref_bank[0, 0], atol=0., rtol=0.)
                # Re-publishing all entries at the same slot 163 leaves both alternate entries intact.
                alt_both_before = alt_bank[:, 0].clone()
                pred.publish([0, 1], [0, 0], h2, b2, e2, [5., 6.], 163, covariance=self.r,
                             rank_beams=rb2 if use_rank_beams else None)
                torch.testing.assert_close(alt_bank[:, 0], alt_both_before, atol=0., rtol=0.)

    def test_publish_empty_batch_updates_covariance_and_epoch_without_mkl_crash(self):
        rng = torch.Generator().manual_seed(123)
        h_empty = torch.empty((0, 2, 256, 4), dtype=torch.complex64)
        b_empty = torch.empty((0, 4, 4), dtype=torch.complex64)
        rb_empty = torch.empty((0, 4, 4, 4), dtype=torch.complex64)
        e_empty = np.empty((0, 128), dtype=np.float32)
        snr_empty = np.empty((0,), dtype=np.float32)
        cov2 = FrozenCovariance(2.0 * torch.eye(256, dtype=torch.complex128).expand(1, 2, 2, 256, 256))
        rb = torch.linalg.qr(torch.randn((3, 4, 4, 4), dtype=torch.complex64, generator=rng))[0]
        energy = sounding_beam_energy(self.h).numpy()

        for use_rank_beams in (False, True):
            for speed in (0.0, 30.0):
                with self.subTest(use_rank_beams=use_rank_beams, speed=speed):
                    pred = MatchedPrediction([0, 0, 0], [65, 13], "cpu", speed_kmh=speed)
                    pred.publish(np.empty(0, dtype=int), np.empty(0, dtype=int), h_empty, b_empty, e_empty,
                                 snr_empty, 4, covariance=self.r,
                                 rank_beams=rb_empty if use_rank_beams else None)
                    self.assertEqual(pred.epoch, 1)
                    self.assertIs(pred.covariance, self.r)
                    self.assertTrue((pred.last_report == -1).all())

                    # Publish real UEs, then an empty batch updating only covariance & epoch.
                    pred.publish(np.arange(3), self.b, self.h, self.beams, energy, self.snr, 9, covariance=self.r,
                                 rank_beams=rb if use_rank_beams else None)
                    ue_epoch_before = pred.user_epoch.copy()
                    resp_before = pred.response[np.arange(3), self.b].clone()
                    pred.publish([], [], h_empty, b_empty, e_empty, snr_empty, 14, covariance=cov2,
                                 rank_beams=rb_empty if use_rank_beams else None)
                    self.assertEqual(pred.epoch, 3)
                    self.assertIs(pred.covariance, cov2)
                    np.testing.assert_array_equal(pred.user_epoch, ue_epoch_before)
                    torch.testing.assert_close(pred.response[np.arange(3), self.b], resp_before, atol=0.0, rtol=0.0)

    def test_same_slot_republish_reprojects_prior_observation_with_updated_precoder(self):
        rng = torch.Generator().manual_seed(141)
        h1 = torch.randn((2, 2, 256, 4), dtype=torch.complex64, generator=rng)
        h2 = torch.randn((2, 2, 256, 4), dtype=torch.complex64, generator=rng)
        b1 = torch.linalg.qr(torch.randn((2, 4, 4), dtype=torch.complex64, generator=rng))[0]
        b2 = torch.linalg.qr(torch.randn((2, 4, 4), dtype=torch.complex64, generator=rng))[0]
        b3 = torch.linalg.qr(torch.randn((2, 4, 4), dtype=torch.complex64, generator=rng))[0]
        rb1 = torch.linalg.qr(torch.randn((2, 4, 4, 4), dtype=torch.complex64, generator=rng))[0]
        rb2 = torch.linalg.qr(torch.randn((2, 4, 4, 4), dtype=torch.complex64, generator=rng))[0]
        rb3 = torch.linalg.qr(torch.randn((2, 4, 4, 4), dtype=torch.complex64, generator=rng))[0]
        e1 = sounding_beam_energy(h1).numpy()
        e2 = sounding_beam_energy(h2).numpy()

        for use_rank_beams in (False, True):
            with self.subTest(use_rank_beams=use_rank_beams):
                pred = MatchedPrediction([0, 0], [65, 13], "cpu", speed_kmh=[30., 30.])
                pred.publish([0, 1], [0, 0], h1, b1, e1, [5., 6.], 3, covariance=self.r,
                             rank_beams=rb1 if use_rank_beams else None)
                pred.publish([0, 1], [0, 0], h2, b2, e2, [5., 6.], 163, covariance=self.r,
                             rank_beams=rb2 if use_rank_beams else None)
                # Same-slot republish with updated precoder (b3/rb3) and updated SNR must re-project h1, not h2.flip(1).
                pred.publish([0], [0], h2[:1], b3[:1], e2[:1], [9.], 163, covariance=self.r,
                             rank_beams=rb3[:1] if use_rank_beams else None)

                ref = MatchedPrediction([0], [65, 13], "cpu", speed_kmh=[30.])
                ref.publish([0], [0], h1[:1], b1[:1], e1[:1], [5.], 3, covariance=self.r,
                            rank_beams=rb1[:1] if use_rank_beams else None)
                ref.publish([0], [0], h2[:1], b3[:1], e2[:1], [9.], 163, covariance=self.r,
                            rank_beams=rb3[:1] if use_rank_beams else None)
                alt_pred = pred.alternate_rank_response[0, 0] if use_rank_beams else pred.alternate_response[0, 0]
                alt_ref = ref.alternate_rank_response[0, 0] if use_rank_beams else ref.alternate_response[0, 0]
                torch.testing.assert_close(alt_pred, alt_ref, atol=0., rtol=0.)

    def test_sinr_from_gram_L_extreme_snr_near_singular_stability(self):
        gen = torch.Generator().manual_seed(2026)
        for mode in ("ice", "rce"):
            pred = MatchedPrediction([0], [65], "cpu", dmrs_csi=mode)
            for L in (2, 3, 4):
                # 1) Collinear pair at extreme SNR + orthogonal streams:
                # Two identical streams at SNR S -> exact MSE = (1+S)/(1+2S) -> 0.5, exact SINR = 1.0!
                for snr in (1e16, 1e18, 1e20):
                    w = torch.zeros((1, 2, 16, L), dtype=torch.complex128)
                    w[..., 0, 0] = snr ** 0.5
                    w[..., 0, 1] = snr ** 0.5
                    if L >= 3:
                        w[..., 1, 2] = 10.0  # legitimate moderate orthogonal stream (SNR=100)
                    if L == 4:
                        w[..., 2, 3] = snr ** 0.5
                    g = w.mH @ w
                    out = pred._sinr_from_gram_L(g, L)
                    self.assertTrue(torch.isfinite(out).all(), msg=f"non-finite for mode={mode}, L={L}, snr={snr}")
                    torch.testing.assert_close(out[..., :2], torch.ones_like(out[..., :2]), rtol=1e-6, atol=1e-6)
                    if L >= 3:
                        expected_mod = 100.0 / (1.0 + pred.dmrs_variance * L)
                        torch.testing.assert_close(out[..., 2], torch.full_like(out[..., 2], expected_mod), rtol=1e-6, atol=1e-6)
                    if L == 4:
                        expected_hi = snr / (1.0 + pred.dmrs_variance * L)
                        torch.testing.assert_close(out[..., 3], torch.full_like(out[..., 3], expected_hi), rtol=1e-6, atol=0.0)

                # 2) General random rank-(L-1) Gram at 1e18..1e20 matches exact analytic nullspace limit.
                u = torch.randn((2, 2, 16, L - 1), dtype=torch.complex128, generator=gen)
                mix = torch.randn((2, 2, L - 1, L), dtype=torch.complex128, generator=gen)
                base_w = u @ mix
                _, _, vh = torch.linalg.svd(base_w, full_matrices=True)
                null_vec = vh[..., -1, :]
                null_sq = null_vec.real.square() + null_vec.imag.square()
                expected_asym = (1.0 - null_sq) / null_sq
                for scale in (1e9, 1e10):  # SNR ~1e18, ~1e20
                    g_hi = (base_w * scale).mH @ (base_w * scale)
                    got = pred._sinr_from_gram_L(g_hi, L)
                    self.assertTrue(torch.isfinite(got).all())
                    torch.testing.assert_close(got, expected_asym, rtol=1e-6, atol=1e-6)

    def test_strict_constructor_publish_and_advance_guards(self):
        for bad_kw in (
            dict(dmrs_symbols=True),
            dict(dmrs_symbols=1.0),
            dict(carrier_hz=True),
            dict(speed_kmh=[True, False, True]),
        ):
            with self.subTest(bad_kw=bad_kw), self.assertRaises(ValueError):
                MatchedPrediction([0, 0, 0], [65, 13], "cpu", **bad_kw)
        for bad_serv in ([True, False], [-1, 0]):
            with self.subTest(bad_serv=bad_serv), self.assertRaises(ValueError):
                MatchedPrediction(bad_serv, [65, 13], "cpu")
        for bad_bands in ([True, True], [0, 13], []):
            with self.subTest(bad_bands=bad_bands), self.assertRaises(ValueError):
                MatchedPrediction([0, 0], bad_bands, "cpu")

        pred = MatchedPrediction([0, 0, 0], [65, 13], "cpu", speed_kmh=30.0)
        energy = sounding_beam_energy(self.h[:1]).numpy()
        for bad_ids, bad_b, bad_slot in (
            ([-1], [0], 0),
            ([0], [-1], 0),
            ([3], [0], 0),
            ([0], [2], 0),
            ([True], [0], 0),
            ([0], [False], 0),
            ([0], [0], -1),
            ([0], [0], True),
            ([0], [0], float("nan")),
        ):
            with self.subTest(ids=bad_ids, bands=bad_b, slot=bad_slot), self.assertRaises(ValueError):
                pred.publish(bad_ids, bad_b, self.h[:1], self.beams[:1], energy, [5.0], bad_slot, covariance=self.r)
        self.assertIsNone(pred._rank_mode)
        self.assertFalse(pred._dirs_valid.any())
        for bad_adv in (float("nan"), float("inf"), -1, True, 1.5):
            with self.subTest(bad_adv=bad_adv), self.assertRaises(ValueError):
                pred.advance(bad_adv)


if __name__ == "__main__":
    unittest.main()
