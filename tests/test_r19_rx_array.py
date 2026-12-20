"""Check the physical array, its beam projection and SRS at each supported size."""
import unittest

import torch

from sls.r19_array import recorded_rx_ant, rx_panel, rx_signature
from sls.r19_channel import R19Channel
from sls.r19_exact import R19ExactChannel
from sls.r19_mu_radio import sounding_beam_energy
from sls.r19_srs import estimate_sounding


class ReceivePanelTest(unittest.TestCase):
    def test_physical_and_beamspace_channels(self):
        for ports, rows, cols in ((32, 4, 4), (64, 8, 4), (128, 8, 8), (256, 16, 8)):
            self.assertEqual(rx_panel(ports), (rows, cols, 2))
            for model in (R19Channel, R19ExactChannel):
                with self.subTest(ports=ports, model=model.__name__):
                    channel = model(42, device="cpu", users_per_sector=1, num_rx_ant=ports)
                    self.assertEqual(channel.home(4).shape, (21, 10, ports, 4))
                    self.assertEqual(channel.cfr(4, band=2).shape, (21, 21, ports, 4))
                    h = channel.links(torch.tensor([[1], [2]]), torch.tensor([[0], [1]]),
                                      torch.tensor([[0, 1]]), 4)
                    self.assertEqual(h.shape, (2, 2, ports, 4))
                    power = sounding_beam_energy(h)
                    self.assertEqual(power.shape, (2, ports // 2))
                    torch.testing.assert_close(power.sum(1), torch.ones_like(power[:, 0]))
                    if model is R19ExactChannel:
                        dirs = torch.linspace(0, ports // 2 - 1, 8).long().repeat(2, 1)
                        actual = channel.beamspace_links([1, 2], [0, 1], [0, 0], dirs, 4)
                        spectrum = torch.fft.fft2(h.unflatten(-2, (2, cols, rows)), dim=(-3, -2), norm="ortho")
                        expected = spectrum.flatten(-3, -2).index_select(-2, dirs[0]).flatten(-3, -2)
                        error = torch.linalg.vector_norm(actual[:, :, 0] - expected, dim=(-2, -1))
                        ref = torch.linalg.vector_norm(expected, dim=(-2, -1))
                        self.assertTrue(torch.all(error < 2e-3 * ref))

    def test_srs_round_trip_and_empty_batch(self):
        gen = torch.Generator().manual_seed(8)
        for ports in (32, 64, 128, 256):
            for n in (0, 2):
                with self.subTest(ports=ports, users=n):
                    obs = torch.randn(n, ports, 12, dtype=torch.complex64, generator=gen)
                    estimate, variance = estimate_sounding(obs, torch.zeros(n, 2))
                    torch.testing.assert_close(estimate, obs[..., :8].unflatten(-1, (2, 4)).transpose(1, 2))
                    torch.testing.assert_close(variance, torch.zeros(n, 2, ports // 2))

    def test_panel_metadata_and_legacy_compatibility(self):
        self.assertEqual(recorded_rx_ant({}), 256)
        self.assertEqual(rx_signature(256), [])
        cfg = {"network": {"num_rx_ant": 64}, "bs_panel": [8, 4, 2]}
        self.assertEqual(recorded_rx_ant(cfg), 64)
        with self.assertRaises(ValueError):
            recorded_rx_ant(cfg, {"channel": {"rx_panel": [4, 4, 2]}})
        for value in (0, True, 64.0, 48, 512, "32", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                rx_panel(value)
