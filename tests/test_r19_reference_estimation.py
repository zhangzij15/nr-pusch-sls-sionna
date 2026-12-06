"""SRS report timing and PUSCH DMRS pilot/combiner regression."""
import unittest

import numpy as np
import torch

from sls.r19_receiver import Receiver, _estimated_irc, _irc


class Channel:
    def __init__(self):
        self.serving = torch.tensor([0, 1, 0])
        self.pathloss_db = torch.tensor([105., 108., 106.])
        rng = torch.Generator().manual_seed(860)
        self.h = 1e-6 * torch.randn((2, 3, 10, 12, 4), dtype=torch.complex64, generator=rng)

    def links(self, sectors, users, frequencies, slot):
        return self.h[sectors, users, frequencies]


class ReferenceEstimationTest(unittest.TestCase):
    def test_exact_single_user_dmrs_retains_within_prb_delay(self):
        class DelayedChannel:
            serving = torch.tensor([0])
            pathloss_db = torch.tensor([105.])
            delay = 0.
            center = torch.zeros(256, 4, dtype=torch.complex64)
            center[:128, 0] = 1.e-5

            def links(self, cells, users, frequencies, slot):
                return self.center.expand(*torch.broadcast_shapes(cells.shape, users.shape, frequencies.shape), 256, 4)

            def beamspace_links(self, cells, users, bands, directions, slot, **kwargs):
                selected = self.center.new_zeros((len(cells), 2, 1, 16, 4))
                selected[:, :, 0, :8, 0] = (directions == 0)[:, None] * (128**.5 * 1.e-5)
                return selected

            def beamspace_dmrs(self, cells, users, bands, directions, slot, pilots):
                center = self.beamspace_links(cells, users, bands, directions, slot)
                tones = 12 * pilots.size(2)
                offsets = (torch.arange(tones).reshape(-1, 12) - (tones-1)/2) * 30_000.
                phase = torch.exp(-2j * torch.pi * self.delay * offsets)
                return (center @ pilots) * phase[:, None, :]

        class ObservedReceiver(Receiver):
            def _post_su(self, streams, desired_estimate, orders):
                self.estimate_used = desired_estimate
                self.data = streams
                return super()._post_su(streams, desired_estimate, orders)

        channel = DelayedChannel()
        rx = ObservedReceiver(channel, device="cpu", band_prbs=(16,), srs_csi="ice", dmrs_csi="rce")
        rx.update_srs(5)
        rx.physical(9, [0], [1])
        flat = rx.estimate_used.clone()
        channel.delay = 2.e-6
        rx.physical(9, [0], [1])
        # Both calls use the same noise and identical channel centers. Port 0's
        # six occupied tones directly determine the changed noiseless LS mean.
        hz = (torch.arange(0, 12, 2) - 5.5) * 30_000.
        change = torch.exp(-2j * torch.pi * channel.delay * hz).mean() - 1.
        expected = rx.data[..., -4] * change
        torch.testing.assert_close((rx.estimate_used - flat)[..., 0], expected, rtol=2.e-5, atol=1.e-6)

    def test_weak_layer_survives_projection_next_to_a_cochannel_interferer(self):
        for dtype in (torch.complex64, torch.complex128):
            streams = torch.zeros((2, 5), dtype=dtype)
            streams[0, 0] = 3.
            streams[:, 1] = torch.tensor([1.e-12, 2.e-12], dtype=dtype)
            # Interference plus thermal noise has diagonal [10, 1].
            reference = streams[0, 1].abs().square() / 10. + streams[1, 1].abs().square()
            sinr = _irc(streams, 4)
            torch.testing.assert_close(sinr[0], reference, rtol=1.e-5, atol=0.)
            self.assertFalse(sinr[1:].any())
            matched = _estimated_irc(streams, streams[:, 1:])
            torch.testing.assert_close(matched, sinr, rtol=1.e-5, atol=0.)

    def test_single_user_sounding_preserves_weak_sinr_and_capacity(self):
        channel = Channel()
        channel.h.zero_()
        rx = Receiver(channel, device="cpu", srs_csi="ice")
        gamma = 1.e-20
        channel.h[0, 0, :, 0, 0] = np.sqrt(gamma * rx.noise_w / rx.prb_w[0, 0])
        rx.update_srs(5)
        np.testing.assert_allclose(rx.pred[0, 0, 0, :, 0], gamma, rtol=1.e-5, atol=0.)
        np.testing.assert_allclose(rx.rates[0, 0], np.log1p(gamma) / np.log(2), rtol=1.e-5, atol=0.)

    def test_single_user_array_reception_preserves_high_order_qam(self):
        class BroadsideLink:
            serving = torch.tensor([0])
            pathloss_db = torch.tensor([105.])

            def links(self, sectors, users, frequencies, slot):
                return self.h.expand(*torch.broadcast_shapes(sectors.shape, users.shape, frequencies.shape), 256, 4)

        channel = BroadsideLink()
        receiver = Receiver(channel, device="cpu", seed=42, band_prbs=(65, 65),
                            srs_csi="ice", dmrs_csi="rce")
        # One on-grid spatial direction, with 20 linear SNR before pilot noise.
        channel.h = torch.zeros((256, 4), dtype=torch.complex64)
        channel.h[:128, 0] = np.sqrt(20. * receiver.noise_w / (128 * receiver.prb_w[0, 0]))
        receiver.update_srs(5)
        with self.assertRaisesRegex(ValueError, "released SRS report"):
            receiver.physical(9, [1], [1])
        self.assertFalse(receiver.physical(9, [1], [1], airtime_mask=[False]).any())
        for order in (4, 6):
            with self.subTest(order=order):
                result = receiver.physical(9, [0], [1], modulation_order=order)
                self.assertTrue((result[0, :, 0] > 5.).all(), result)
                slot = receiver.physical(9, [0], [1], modulation_order=order, whole_slot=True)
                self.assertEqual(slot.shape, (1, 2, 4, 3))
                controls = [receiver.physical(9, [0], [1], modulation_order=order, sample_symbols=s)
                            for s in (3, 7, 11)]
                np.testing.assert_array_equal(slot, np.stack(controls, axis=-1))

    def test_high_power_collinear_layers_preserve_the_perfect_csi_limit(self):
        rng = torch.Generator().manual_seed(7)
        v = torch.randn((2, 16, 2), dtype=torch.complex64, generator=rng)
        v /= v.norm(dim=-2, keepdim=True)
        home = v[..., :1].repeat(1, 1, 2) * torch.tensor([10., 10.**3.5])[:, None, None]
        home[..., 1] += 5*v[..., 1]
        streams = torch.cat((torch.zeros_like(home), home), -1)
        # Direct receive-space solution in double, scoring each column with
        # the other as interference. One batch entry stays on the fast path.
        h = home.cdouble()
        w = torch.linalg.solve(h @ h.mH + torch.eye(16), h)
        t = (w.mH @ h).abs().square()
        leak = torch.stack((t[:, 0, 1], t[:, 1, 0]), -1)
        ref = t.diagonal(dim1=-2, dim2=-1) / (w.abs().square().sum(-2) + leak)
        for value in (_irc(streams, 4), _estimated_irc(streams, streams)):
            torch.testing.assert_close(value[..., -2:].double(), ref, rtol=2e-4, atol=0.)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_estimated_irc_against_receive_space_and_perfect_limit(self):
        rng = torch.Generator().manual_seed(24)
        actual = torch.randn(3, 2, 12, 7, dtype=torch.complex128, generator=rng)
        actual[..., -1] = 0
        estimate = actual[..., -4:] + .4 * torch.randn(3, 2, 12, 4, dtype=actual.dtype, generator=rng)
        estimate[..., -1] = 0
        result = _estimated_irc(actual, estimate)
        design = torch.cat((actual[..., :-4], estimate), dim=-1)
        covariance = torch.eye(12, dtype=actual.dtype) + design @ design.mH
        for k in range(3):
            w = torch.linalg.solve(covariance, estimate[..., k:k+1])
            peers = torch.cat((actual[..., :3+k], actual[..., 4+k:]), dim=-1)
            gain = w.mH @ actual[..., 3+k:4+k]
            inferred = w.mH @ estimate[..., k:k+1]
            leak = (w.mH @ peers).abs().square().sum(dim=-1, keepdim=True)
            thermal = (w.mH @ w).real
            assumed_peers = torch.cat((design[..., :3+k], design[..., 4+k:]), dim=-1)
            model_noise = thermal + (w.mH @ assumed_peers).abs().square().sum(dim=-1, keepdim=True)
            from sls.r19_soft_qam import soft_decision_sinr
            expected = soft_decision_sinr(gain, inferred, leak+thermal, metric_variance=model_noise)
            torch.testing.assert_close(result[..., k], expected[..., 0, 0])
        self.assertTrue((result[..., 3] == 0).all())
        oracle = _irc(actual, 4)
        torch.testing.assert_close(_estimated_irc(actual, actual[..., -4:]), oracle)
        self.assertTrue((result <= oracle + 1e-12).all())

    def test_despread_pilot_error_covariance_including_foreign_transmission(self):
        n = 1800
        rx = Receiver(Channel(), device="cpu", seed=30, band_prbs=(65,)*n, dmrs_csi="rce", dmrs_model="legacy_ls")
        # Independent bands give many equivalent pilot observations with an
        # analytically known, nonwhite spatial error covariance.
        streams = torch.zeros(n, 2, 2, 5, dtype=torch.complex128)
        ext = torch.tensor([1., 2.j], dtype=streams.dtype)
        streams[..., 0] = ext
        streams[..., 1:3] = 2.
        active = torch.tensor([True, True, False, False])[None, None].expand(n, 1, 4)
        bands = torch.arange(n)
        cells = torch.zeros(n, dtype=torch.long)
        ports = np.full((n, 1), 4)
        estimate = rx._dmrs_estimate(streams, 9, bands, cells, ports, active)
        error = estimate - streams[..., -4:]
        self.assertTrue((error[..., 2:] == 0).all())
        expected = (torch.eye(2) + ext[:, None] @ ext[None, :].conj()) / 6.
        observations = error[..., :2].transpose(-2, -1).reshape(-1, 2)
        observed = observations.T @ observations.conj() / len(observations)
        torch.testing.assert_close(observed, expected, atol=.025, rtol=.035)
        # Orthogonal local pilots have independent despread errors in this model.
        cross = (error[..., 0] * error[..., 1].conj()).mean(dim=(0, 1))
        self.assertTrue((cross.abs() < .03).all())
        # Four times the pilot energy halves the error amplitude. Doubling
        # data-channel amplitude shifts the observation without scaling noise.
        rx.dmrs_pilot_re = 24
        streams[..., 1:] *= 2
        stronger = rx._dmrs_estimate(streams, 9, bands, cells, ports, active)
        torch.testing.assert_close(stronger - streams[..., -4:], error / 2)

    def test_srs_modes_obey_timing_and_keep_separate_random_streams(self):
        ch = Channel()
        options = dict(device="cpu", seed=77)
        ideal = Receiver(ch, srs_csi="ice", **options)
        baseline = Receiver(ch, **options)
        realistic = Receiver(ch, srs_csi="rce", dmrs_csi="rce", **options)
        for rx in (ideal, baseline, realistic):
            rx.update_srs(4)
            self.assertFalse(rx.available.any())
            rx.update_srs(5)
            self.assertEqual(rx.last_report[0, 0], 4)
            self.assertEqual(rx.available.sum(), 3)
        self.assertFalse(np.allclose(ideal.pred, baseline.pred))
        realistic.physical(9, [0, 1, 2], [2, 3, 1])
        for rx in (ideal, baseline, realistic):
            rx.update_srs(645)
            self.assertTrue(rx.available.all())
            np.testing.assert_array_equal(np.sort(rx.last_report, axis=-1)[0], [4, 164, 324, 484, 644])
        np.testing.assert_array_equal(baseline.pred, realistic.pred)
        torch.testing.assert_close(baseline.beam, realistic.beam, rtol=0, atol=0)

    def test_replayed_slot_active_set_and_interferer_identity(self):
        ch = Channel()
        ideal = Receiver(ch, device="cpu", srs_csi="ice")
        measured = Receiver(ch, device="cpu", srs_csi="ice", dmrs_csi="rce")
        for rx in (ideal, measured):
            rx.update_srs(805)
        ranks = [2, 3, 0]
        bands = [1, 1, -1]
        perfect = ideal.physical(809, bands, ranks)
        first = measured.physical(809, bands, ranks)
        self.assertTrue(np.all(first <= perfect + 1e-4))
        self.assertLess(first[0, 0, 0], perfect[0, 0, 0])
        self.assertEqual(np.count_nonzero(first[2]), 0)
        self.assertEqual(np.count_nonzero(first[0, :, 2:]), 0)
        different_slot = measured.physical(814, bands, ranks)
        self.assertFalse(np.array_equal(different_slot, first))
        measured.physical(814, bands, ranks, airtime_mask=[False, True, False])
        np.testing.assert_array_equal(first, measured.physical(809, bands, ranks))


if __name__ == "__main__":
    unittest.main()
