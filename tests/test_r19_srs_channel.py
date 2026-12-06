import unittest

import torch

from sls.r19_exact import R19ExactChannel


class SrsChannelTest(unittest.TestCase):
    def test_adjacent_absolute_prbs_before_and_after_mu_beamspace_conversion(self):
        torch.set_num_threads(3)
        channel = R19ExactChannel(42, users_per_sector=1, outdoor_only=True)
        distance = (channel.topology[0][0] - channel.topology[7][0]).norm(dim=-1)
        expected_delay = (distance-distance[channel.serving,channel._uids])/299792458.
        torch.testing.assert_close(channel.timing_offset_s, expected_delay, rtol=1e-5, atol=1.e-12)
        torch.testing.assert_close(channel._los_delays, expected_delay, rtol=1e-5, atol=1.e-12)
        self.assertTrue((expected_delay == 0)[channel.serving,channel._uids].all())
        self.assertGreater(expected_delay.abs().max().item(), 1.e-6)
        cells = torch.tensor([0, 4, 7, 9, 12])
        users = torch.tensor([0, 1, 7, 10, 11])
        bands = torch.arange(5)
        # Absolute PRB indices from the pilot plan, independently of the
        # channel interpolation. Covers local/foreign links, all five bands.
        centers = torch.tensor([[15, 48], [80, 113], [145, 178], [210, 243], [262, 269]])
        prbs = centers[..., None] + torch.arange(-1, 2)
        hz = (prbs.double() + .5 - 273 / 2) * 360000.
        slot = 9604
        t = slot * .0005
        reference = []
        for i, (c, u, b) in enumerate(zip(cells, users, bands)):
            times = t * channel._doppler[c, u].double()
            rot = times - 2 * torch.pi * hz[i, ..., None] * channel._delays[c, u].double()
            rays = torch.exp(1j * rot)
            fields = channel._fields[c, u].unflatten(-1, (2, 4)).to(torch.complex128)
            spatial = channel._steer[c, u].to(torch.complex128)
            dense = torch.einsum("fkr,rap,rn->fkanp", rays, fields, spatial).flatten(-3, -2)
            f = 2 * b + torch.arange(2)
            offset = hz[i] - channel.center_hz[f, None].double()
            los = channel._direct[c, u, f].unflatten(-1, (256, 4))
            los_phase = t * channel._direct_omega[c, u].double() - (
                2 * torch.pi * offset * channel._los_delays[c, u].double())
            reference.append(dense + (1j * los_phase).exp()[..., None, None] * los[:, None])
        expected = torch.stack(reference)
        # Independent dense per-tone receiver, including frequency-selective
        # mixing of all UE ports. Exercise the compressed sounding contraction.
        rng = torch.Generator().manual_seed(1512)
        x = torch.randn(1, 6, 4, dtype=torch.complex64, generator=rng)
        proj = torch.randn(1, 6, 9, dtype=torch.complex64, generator=rng)
        for i in range(len(cells)):
            compressed = channel.srs_projected_links(cells[i:i+1], users[i:i+1], hz[i].flatten(), x, proj, slot)
            wave = torch.einsum("fap,fp->af", expected[i].reshape(6, 256, 4), x[0].to(torch.complex128))
            dense = wave @ proj[0].to(torch.complex128)
            self.assertLess(((compressed[0]-dense).norm()/dense.norm()).item(), 4.e-4)
        order = torch.arange(99) % len(cells)
        for converted in (False, True):
            if converted:
                channel.beamspace_links(cells[:1], users[:1], bands[:1], torch.arange(8)[None], slot)
            measured = channel.srs_prb_links(cells[order], users[order], bands[order], slot)
            self.assertEqual(measured.shape, (99, 2, 3, 256, 4))
            relative_error = ((measured - expected[order]).flatten(1).norm(dim=1)
                              / expected[order].flatten(1).norm(dim=1))
            self.assertLess(relative_error.max().item(), 3.e-4)
        self.assertEqual(channel.srs_prb_links([], [], [], slot).shape, (0, 2, 3, 256, 4))
        with self.assertRaises(ValueError):
            channel.srs_prb_links([0, 1], [0], [0, 1], slot)


if __name__ == "__main__":
    unittest.main()
