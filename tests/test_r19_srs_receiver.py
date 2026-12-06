"""End-to-end SRS acquisition checks with independently controllable uplink links."""
import unittest
from unittest.mock import patch
import json

import numpy as np
import torch

from sls.r19_receiver import Receiver
from sls.r19_srs import estimate_sounding


class FlatSoundingChannel:
    """Static rank-four links, exactly flat over the three local pilot PRBs."""

    def __init__(self, serving, band_prbs=(13,)):
        self.serving = torch.tensor(serving, dtype=torch.long)
        self.users = len(serving)
        cells = max(serving) + 1
        self.pathloss_db = torch.full((self.users,), 98.)
        self.subband_prbs = tuple(v for w in band_prbs for v in (w // 2, w - w // 2))
        rng = torch.Generator().manual_seed(418)
        signal = torch.randn(cells, self.users, len(self.subband_prbs), 256, 4,
                             dtype=torch.complex64, generator=rng)
        self.h = signal[:, :, :1].expand_as(signal).clone() * 1e-5
        self.h[torch.arange(cells)[:, None] != self.serving] = 0.

    def links(self, cells, users, frequencies, slot):
        return self.h[cells, users, frequencies]

    def srs_projected_links(self, cells, users, frequencies, pilots, projection, slot):
        return self.h[cells, users, 0] @ (pilots.transpose(-1, -2) @ projection)


class SoundingReceiverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def receiver(self, channel, **changes):
        settings = dict(device="cpu", seed=915, band_prbs=(13,), p0_dbm=-96., alpha=.8,
                        srs_model="pilot_ls", srs_csi="rce", dmrs_csi="ice", mu_irc=True)
        settings.update(changes)
        return Receiver(channel, **settings)

    def nmse(self, receiver, uid=0):
        return receiver.interference_stats()["srs_estimation"]["ue_ls_nmse_db"][uid]

    def test_weak_direction_uncertainty_matches_empirical_squared_error(self):
        rng = torch.Generator().manual_seed(2747)
        shape = (96, 2, 8, 16, 8)
        signal = .5 * torch.randn(shape, generator=rng, dtype=torch.complex64)
        observed = signal + torch.randn(shape, generator=rng, dtype=torch.complex64)
        def antennas(x):
            return torch.fft.ifft2(x, dim=(2, 3), norm="ortho").reshape(96, 256, 8)
        target = antennas(signal).unflatten(-1, (2, 4)).transpose(1, 2)
        fit, variance = estimate_sounding(antennas(observed), torch.ones(2))
        mse = (fit-target).abs().square().mean()
        self.assertGreater(variance.min(), 0)
        self.assertLess(abs(float(10*torch.log10(variance.mean()/mse))), .5)
        self.assertLess(float(mse), .23)
        exact, error = estimate_sounding(antennas(signal), torch.zeros(2))
        torch.testing.assert_close(exact, target)
        self.assertEqual(error.count_nonzero(), 0)

    def test_simultaneous_edge_hops_share_only_overlapping_thermal_res(self):
        from sls.r19_srs_pilots import full_hop_filters
        bands = (65, 65, 65, 65, 13)
        channel = FlatSoundingChannel([0]*5, bands)
        channel.h.zero_()
        rx = self.receiver(channel, band_prbs=bands)
        received = []

        def white(shape, *, dtype, device, generator):
            # Five disjoint identity blocks across the 256 receive ports
            # recover the joint noise covariance without Monte Carlo error.
            z = torch.zeros(shape, dtype=dtype, device=device)
            k = torch.arange(shape[-1])
            z[0, 32*len(received)+k, k] = 1
            return z

        def capture(observed, variance):
            received.append(observed[0].clone())
            return observed.new_zeros(1, 2, 256, 4), observed.real.new_zeros(1, 2, 128)

        with patch("sls.r19_srs.torch.randn", side_effect=white), patch("sls.r19_srs.estimate_sounding", side_effect=capture):
            rx.update_srs(9)
        # Hop 3 occupies CRBs 192..255; hop 4 starts at 253 on the
        # same sector and comb. Only 18 physical tone-noise samples overlap.
        first, second = (full_hop_filters(bands, i, 0, 1, "cpu")[1][0] for i in (3, 4))
        cross = first[-18:].mH @ second[:18]
        self.assertGreater(cross.abs().max().item(), 1e-5)
        torch.testing.assert_close(received[3].mH @ received[4], cross, rtol=2e-5, atol=2e-8)
        torch.testing.assert_close(received[4].mH @ received[4], second.mH @ second, rtol=3e-6, atol=2e-7)
        self.assertEqual((received[2].mH @ received[4]).count_nonzero(), 0)

    def test_report_availability_and_next_special_slot_for_third_same_band_ue(self):
        channel = FlatSoundingChannel([0, 0, 0])
        for mode in ("ice", "rce"):
            with self.subTest(mode=mode):
                rx = self.receiver(channel, srs_csi=mode)
                rx.update_srs(3)
                self.assertFalse(rx.available.any())
                with self.assertRaises(ValueError):
                    rx.estimate([0, -1, -1])
                rx.update_srs(4)
                self.assertFalse(rx.available.any())
                rx.update_srs(9)
                np.testing.assert_array_equal(rx.last_report[:, 0], [3, 3, -1])
                pred, ranks = rx.estimate([0, -1, -1])
                self.assertGreater(ranks[0], 0)
                self.assertTrue(np.isfinite(pred[0]).all())
                rx.update_srs(13)
                self.assertFalse(rx.available[2, 0])
                rx.update_srs(14)
                np.testing.assert_array_equal(rx.last_report[:, 0], [3, 3, 8])
                rx.update_srs(169)
                np.testing.assert_array_equal(rx.last_report[:, 0], [163, 163, 8])

    def test_comb_reuse_cross_cell_contamination_and_local_isolation(self):
        # PCI 3 reuses PCI 0's occasion. It swaps the two combs.
        ch = FlatSoundingChannel([0, 0, 3, 3])
        quiet = self.receiver(ch)
        quiet.update_srs(9)
        # Add 40 dB of received power on both same-cell and foreign opposite
        # combs. Neither should enter UE0's despreader or its spatial profile.
        ch.h[0, 1] *= 100.
        ch.h[0, 2] = 100. * ch.h[3, 2]
        opposite = self.receiver(ch)
        opposite.update_srs(9)
        self.assertAlmostEqual(self.nmse(opposite), self.nmse(quiet), places=5)
        np.testing.assert_allclose(opposite.spatial_srs[0], quiet.spatial_srs[0], rtol=1e-6, atol=1e-8)
        # Now add a co-comb neighbor of the same strength.
        ch.h[0, 3] = 100. * ch.h[3, 3]
        shared = self.receiver(ch)
        shared.update_srs(9)
        self.assertGreater(self.nmse(shared), self.nmse(quiet) + 10.)
        self.assertFalse(np.allclose(shared.spatial_srs[0], quiet.spatial_srs[0]))
        self.assertGreater(json.loads(json.dumps(shared.interference_stats(), allow_nan=False))["srs_estimation"]["cross_cell_links"], 0)

    def test_staggered_reuse_repeats_without_changing_the_hop_period(self):
        ch = FlatSoundingChannel([0, 1, 2, 3], (13, 13))
        rx = self.receiver(ch, band_prbs=(13, 13), srs_csi="ice")
        rx.update_srs(9)
        np.testing.assert_array_equal(rx.available[:, 0], [True, False, False, True])
        rx.update_srs(19)
        np.testing.assert_array_equal(rx.last_report[:, 0], [3, 8, 13, 3])
        rx.update_srs(179)
        np.testing.assert_array_equal(rx.last_report[:, 1], [163, 168, 173, 163])

    def test_power_and_noise_set_thermal_ls_error_independently_of_dmrs(self):
        ch = FlatSoundingChannel([0])
        def observe(**options):
            rx = self.receiver(ch, **options)
            rx.update_srs(9)
            return rx
        baseline = observe()
        low_power = observe(p0_dbm=-106.)
        high_noise = observe(noise_figure_db=15.)
        alternate_dmrs = observe(dmrs_csi="rce")
        # Identical pilots, normalized noise sample, channel, hopping and no
        # frequency interpolation error. 10 dB changes shift raw LS NMSE by 10 dB.
        self.assertAlmostEqual(self.nmse(low_power) - self.nmse(baseline), 10., delta=.01)
        self.assertAlmostEqual(self.nmse(high_noise) - self.nmse(baseline), 10., delta=.01)
        self.assertEqual(self.nmse(alternate_dmrs), self.nmse(baseline))
        np.testing.assert_array_equal(alternate_dmrs.pred, baseline.pred)
        np.testing.assert_array_equal(alternate_dmrs.spatial_srs, baseline.spatial_srs)

    def test_srs_posterior_variance_does_not_become_pusch_noise(self):
        channel = FlatSoundingChannel([0, 0])
        estimate = channel.h[0].clone()
        ids, bands, partners = [0, 0], [0, 0], [-1, 1]
        for dmrs in ("ice", "rce"):
            with self.subTest(dmrs=dmrs):
                forecasts = []
                for variance in (0., 1e-10):
                    rx = self.receiver(channel, dmrs_csi=dmrs, matched_mu=True)
                    rx.sounding.last_variance = torch.full((2, 2, 128), variance)
                    # Isolate the diagnostic posterior variance by supplying
                    # the same estimated channel in both sounding reports.
                    with patch.object(rx.sounding, "observe", return_value=estimate):
                        rx.update_srs(9)
                    forecasts.append(rx.mu_prediction.evaluate(ids, partners, bands))
                self.assertGreater(forecasts[0].max(), 0.)
                np.testing.assert_array_equal(*forecasts)

    def test_truth_used_for_labelling_nmse_does_not_feed_estimator(self):
        ch = FlatSoundingChannel([0, 0])
        measured = self.receiver(ch)
        measured.update_srs(9)
        original = ch.links
        # A deliberately wrong offline reference at the PUSCH data centers.
        # The noisy observations on the 3 actual pilot PRBs are identical.
        ch.links = lambda *args: original(*args) * 9.
        changed_reference = self.receiver(ch)
        changed_reference.update_srs(9)
        self.assertNotAlmostEqual(self.nmse(changed_reference), self.nmse(measured), places=2)
        np.testing.assert_array_equal(changed_reference.pred, measured.pred)
        np.testing.assert_array_equal(changed_reference.spatial_srs, measured.spatial_srs)


if __name__ == "__main__":
    unittest.main()
