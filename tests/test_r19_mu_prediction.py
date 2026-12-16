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


if __name__ == "__main__":
    unittest.main()
