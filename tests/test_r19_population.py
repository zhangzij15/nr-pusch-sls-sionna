"""210-UE population and high-index cross-cell CFR regression."""

import unittest
from unittest.mock import patch

import torch
from sionna.phy.channel.tr38901.rays import RaysGenerator

from sls.r19_exact import R19ExactChannel


class PopulationTest(unittest.TestCase):
    def outdoor_topology(self, seed, mixed_speeds):
        class NativeTopologyChecked(Exception):
            pass

        snapshot = {}

        def check_before_ray_draw(sampler, lsp):
            scenario = sampler._scenario
            self.assertEqual(scenario.indoor.shape, (1, 210))
            self.assertFalse(scenario.indoor.any().item())
            self.assertFalse(scenario.distance_2d_in.any().item())
            self.assertTrue((scenario.ut_loc[..., 2] == 1.5).all().item())
            torch.testing.assert_close(lsp.pathloss, scenario.basic_pathloss, atol=0, rtol=0)
            self.assertTrue((lsp.pathloss > 0).all().item())
            snapshot.update(positions=scenario.ut_loc, velocity=scenario.ut_velocities, pathloss=lsp.pathloss)
            raise NativeTopologyChecked

        # Check the inputs passed to native ray generation without allocating
        # the full 256R impulse responses for this population-only test.
        with patch.object(RaysGenerator, "__call__", check_before_ray_draw):
            with self.assertRaises(NativeTopologyChecked):
                R19ExactChannel(seed, device="cpu", users_per_sector=10,
                                outdoor_only=True, outdoor_mixed_speeds=mixed_speeds)
        return snapshot

    def test_outdoor_drop_has_zero_native_penetration_and_30_kmh(self):
        speed_kmh = self.outdoor_topology(43, False)["velocity"].norm(dim=-1) * 3.6
        torch.testing.assert_close(speed_kmh, torch.full_like(speed_kmh, 30.))

    def test_outdoor_speed_mix_is_seeded_and_preserves_other_channel_inputs(self):
        original = self.outdoor_topology(43, False)
        mixed = self.outdoor_topology(43, True)
        for field in ("positions", "pathloss"):
            torch.testing.assert_close(mixed[field], original[field], rtol=0, atol=0)
        speed_kmh = mixed["velocity"].norm(dim=-1) * 3.6
        slow = speed_kmh < 10.
        self.assertEqual(slow.sum().item(), 168)
        torch.testing.assert_close(speed_kmh, torch.where(slow, 3., 30.))
        torch.testing.assert_close(mixed["velocity"], original["velocity"] * torch.where(slow, .1, 1.)[..., None])
        replay = self.outdoor_topology(43, True)
        torch.testing.assert_close(mixed["velocity"], replay["velocity"], rtol=0, atol=0)
        other = self.outdoor_topology(44, True)
        self.assertFalse(torch.equal(slow, other["velocity"].norm(dim=-1) * 3.6 < 10.))

    def test_outdoor_speed_mix_requires_outdoor_population(self):
        with self.assertRaisesRegex(ValueError, "requires outdoor_only"):
            R19ExactChannel(43, outdoor_mixed_speeds=True)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() > 0, "large 256R exact-drop check uses CUDA")
    def test_210_user_drop_and_cross_cell_indexing(self):
        device = "cuda:0"
        channel = R19ExactChannel(43, device=device, users_per_sector=10)
        self.assertEqual(channel.drop_sector.bincount().tolist(), [10] * 21)
        torch.testing.assert_close(channel.pathloss_db, channel.coupling_loss_db.amin(0))
        self.assertEqual(channel.indoor.sum().item(), 168)
        self.assertEqual(channel.high_loss.sum().item(), 34)
        self.assertFalse((channel.high_loss & ~channel.indoor).any().item())
        self.assertTrue((channel.speed_kmh[channel.indoor] == 3.).all().item())
        self.assertTrue((channel.speed_kmh[~channel.indoor] == 30.).all().item())
        self.assertEqual(channel.coupling_loss_db.shape, (21, 210))
        c = torch.tensor([0, 1, 20, 0, 20], device=device)
        u = torch.tensor([105, 0, 209, 209, 4], device=device)
        b = torch.tensor([0, 0, 9, 7, 5], device=device)
        slot = 164
        observed = channel.links(c, u, b, slot)
        self.assertEqual(observed.shape, (5, 256, 4))
        # (0,105) and (1,0) collide if a packed link key still uses 105.
        # Independent elementwise contraction uses direct two-axis indexing.
        for i in range(len(c)):
            s, v, f = c[i], u[i], b[i]
            w = channel._doppler[s, v] * (slot * .0005)
            phase = torch.polar(torch.ones_like(w), w) * channel._freq[s, v, :, f]
            diffuse = torch.einsum("q,qa,qb->ab", phase, channel._steer[s, v],
                                   channel._fields[s, v])
            diffuse = diffuse.reshape(128, 2, 4).transpose(0, 1).reshape(256, 4)
            los_angle = channel._direct_omega[s, v] * (slot * .0005)
            los = channel._direct[s, v, f].reshape(256, 4) * torch.polar(
                torch.ones_like(los_angle), los_angle)
            reference = los + diffuse
            relative_error = (observed[i] - reference).norm() / reference.norm()
            self.assertLess(relative_error.item(), 2e-5)
        home = channel.home(slot)
        torch.testing.assert_close(channel.links(channel.serving[209], 209, 9, slot), home[209, 9])


if __name__ == "__main__":
    unittest.main()
