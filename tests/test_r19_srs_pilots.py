"""Compare the three-PRB sufficient statistics with direct comb-RE LS."""
import unittest

import numpy as np
import torch

from sls.r19_srs_pilots import (
    full_hop_filters, srs_bandwidth_prbs, srs_hop_resources, srs_ls_projections, srs_pilot_grid, srs_pilot_matrices,
)
from sls.r19_srs import estimate_sounding
from sls.r19_dmrs import representative_prbs


class SoundingPilotTest(unittest.TestCase):
    def test_delayed_serving_path_stays_in_the_estimate_instead_of_the_noise_probe(self):
        bands = (65, 65, 65, 65, 13)
        delay = 3e-6
        for hop in (0, 4):
            for comb in (0, 1):
                with self.subTest(hop=hop, comb=comb):
                    pilots, projection, _, _ = full_hop_filters(bands, hop, comb, 1, "cpu")
                    tones = torch.arange(pilots.shape[1], dtype=torch.float64)
                    delayed_path = 100 * torch.exp(-2j * torch.pi * 60_000 * delay * tones)
                    # A clean echo on port 3 should retain its complex response at the two PRBs.
                    z = (pilots[0, :, 3] * delayed_path) @ projection[0].to(torch.complex128)
                    starts, _ = srs_hop_resources(bands)
                    centers = representative_prbs(bands)[2*hop:2*hop+2]
                    target = (centers - starts[hop])*6 + (5.5 - comb)/2
                    expected = torch.zeros((2, 4), dtype=torch.complex128)
                    expected[:, 3] = 100 * torch.exp(-2j * torch.pi * 60_000 * delay * torch.tensor(target))
                    nmse = (z[:8].reshape(2, 4) - expected).abs().square().sum() / expected.abs().square().sum()
                    self.assertLess(nmse.item(), 1e-3)
                    self.assertGreater(z.numel(), 8)
                    self.assertLess(z[8:].abs().square().mean().item(), 1.)

    def test_full_hop_separates_frequency_selective_ports_without_self_nulling(self):
        bands = (65, 65, 65, 65, 13)
        starts, _ = srs_hop_resources(bands)
        taps = torch.randn(3, 256, 4, dtype=torch.complex64,
                           generator=torch.Generator().manual_seed(912))
        delays = torch.tensor([0., .37e-6, 1.95e-6])
        def channel(index):
            angle = -2 * torch.pi * 60000. * index[:, None] * delays
            return torch.einsum("ft,tap->fap", torch.polar(torch.ones_like(angle), angle), taps)
        for hop in (0, 4):
            for comb in (0, 1):
                x, project, root, variance = full_hop_filters(bands, hop, comb, 3, "cpu")
                n = torch.arange(x.shape[1], dtype=torch.float32)
                y = torch.einsum("tap,tp->at", channel(n), x[1])
                z = y @ project[1]
                centers = representative_prbs(bands)[2*hop:2*hop+2]
                target = channel(torch.tensor((centers-starts[hop])*6 + (5.5-comb)/2, dtype=n.dtype))
                h, _ = estimate_sounding(1000.*z[None], variance)
                nmse = (h[0]/1000. - target).abs().square().sum() / target.abs().square().sum()
                self.assertLess(nmse.item(), 1e-3)
                self.assertGreater(z.shape[-1], 8)
                self.assertLess(z[..., 8:].abs().square().mean().item(), 1e-6)
                torch.testing.assert_close(root.mH @ root, project[1].mH @ project[1], atol=1e-6, rtol=1e-5)

    def test_full_carrier_resources_and_observation_windows(self):
        bands = (65, 65, 65, 65, 13)
        start, width = srs_hop_resources(bands)
        self.assertEqual(start, (0, 64, 128, 192, 253))
        self.assertEqual(width, (64, 64, 64, 64, 20))
        self.assertEqual(srs_bandwidth_prbs(bands), width)
        covered = np.zeros((5, 273), bool)
        for hop in range(5):
            covered[hop, start[hop]:start[hop]+width[hop]] = True
        self.assertTrue(covered.any(0).all())
        np.testing.assert_array_equal(np.where(covered.sum(0) > 1)[0], [253, 254, 255])
        # Each start below is an absolute physical CRB in the 273-PRB carrier.
        lower = [(14,47), (79,112), (144,177), (209,242), (261,268)]
        pilots, _ = srs_pilot_matrices(bands, 7, "cpu")
        for hop, windows in enumerate(lower):
            absolute = np.asarray(windows)[:, None] + np.arange(3)
            self.assertTrue(covered[hop, absolute].all())
            self.assertTrue((covered[:, absolute].sum(0) == 1).all())
            prime = 383 if width[hop] == 64 else 113
            root = 86 if width[hop] == 64 else 26
            # Generate the entire SRS resource independently, then extract
            # the two windows by absolute CRB and verify production matrices.
            n = np.arange(6*width[hop])
            m = n % prime
            base = np.exp(-1j * np.pi * root * m * (m + 1) / prime)
            full = base * np.exp(1j * np.pi/2 * np.arange(4)[:, None] * n)
            for sample, first in enumerate(windows):
                offset = (first - start[hop])*6
                np.testing.assert_allclose(pilots[hop, sample, 6], full[:, offset:offset+18], atol=6e-8)

    def test_12_prb_matlab_reference_and_local_decoder(self):
        # MATLAB 5G Toolbox nrSRS: CSRS=2, BSRS=0, NSRSID=17,
        # NumSRSPorts=4, KTC=2, CyclicShift=0. One-based symbol rows
        # [7,10,50,63] on the third port in the two local windows.
        pilots, decoder = (v.numpy() for v in srs_pilot_matrices((13,), 21, "cpu"))
        ref = np.array([.699241701004-.714885335964j, -.996086822075-.088380104597j,
                        .787707973317+.616048820121j, .240967702456+.970533135124j])
        np.testing.assert_allclose(pilots[0, [0,0,1,1], 17, 2, [0,3,1,14]], ref, atol=6e-8)
        np.testing.assert_allclose(pilots @ decoder, np.broadcast_to(np.eye(4), (1,2,21,4,4)), atol=1.5e-7)

    def test_sequence_and_crb_reference(self):
        self.assertEqual(srs_bandwidth_prbs((65, 13)), (64, 12))
        # Directly generate all 384 SRS symbols for a 64-PRB allocation,
        # PCI 6, v=0. ZC's prime length is 383 and its root is 86.
        n = np.arange(384)
        m = n % 383
        base = np.exp(-1j * np.pi * 86 * m * (m + 1) / 383)
        ports = base * np.exp(1j * np.pi / 2 * np.arange(4)[:, None] * n)
        for comb in (0, 1):
            grid = srs_pilot_grid(65, 6, comb)
            self.assertEqual(grid.shape, (2, 3, 4, 12))
            self.assertTrue(np.all(grid[..., 1-comb::2] == 0))
            for sample, start in enumerate((14, 47)):
                window = ports[:, 6*start:6*(start+3)].reshape(4, 3, 6)
                np.testing.assert_allclose(grid[sample, :, :, comb::2],
                                           window.transpose(1, 0, 2), atol=2e-10)

    def test_direct_frequency_selective_replay_and_noise(self):
        rng = np.random.default_rng(28)
        mix, root = (v.numpy() for v in srs_ls_projections((13,), 3, "cpu"))
        self.assertEqual(mix.shape, (1, 2, 3, 3, 3, 4, 4))
        self.assertEqual(root.shape, (1, 2, 3, 4, 4))
        h = rng.normal(size=(3, 2, 3, 7, 4)) + 1j*rng.normal(size=(3, 2, 3, 7, 4))
        for sample in (0, 1):
            for comb in (0, 1):
                symbols = np.stack([srs_pilot_grid(13, cell, comb)[sample] for cell in range(3)])
                opposite = np.stack([srs_pilot_grid(13, cell, 1-comb)[sample] for cell in range(3)])
                y = (h[:, 0] @ symbols + h[:, 1] @ opposite).sum(0).transpose(1, 0, 2).reshape(7, 36)
                for home in range(3):
                    local = symbols[home].transpose(1, 0, 2).reshape(4, 36)
                    despread = np.linalg.pinv(local)
                    actual = (h[:, 0] @ mix[0, sample, home]).sum((0, 1))
                    np.testing.assert_allclose(actual, y @ despread, atol=5e-7)
                    rho = root[0, sample, home]
                    np.testing.assert_allclose(rho.conj().T @ rho, despread.conj().T @ despread,
                                               rtol=1e-6, atol=1e-8)
                    # A frequency-flat serving channel, including every other local port,
                    # is recovered without bias. A same-comb neighbor is visible.
                    np.testing.assert_allclose(mix[0, sample, home, home].sum(0), np.eye(4), atol=1e-7)
                    self.assertGreater(np.linalg.norm(mix[0, sample, home, (home + 1) % 3]), .1)


if __name__ == "__main__":
    unittest.main()
