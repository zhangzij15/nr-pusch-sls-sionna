"""Validation of causal interference-aware PUSCH rank selection."""
import unittest

import numpy as np
import torch

from sls.r19_link import BandLink
from sls.r19_receiver import Receiver, _denoise_gram


class CollinearSectors:
    """Two sectors share one band. Both UEs have identical received subspaces."""
    def __init__(self):
        self.serving = torch.tensor([0, 1])
        self.pathloss_db = torch.full((2,), 110.)
        self.h = torch.zeros((2, 2, 2, 12, 4), dtype=torch.complex64)
        for k, gain in enumerate((1., .5, .15, .04)):
            self.h[:, :, :, k, k] = gain * 1.e-5

    def links(self, sectors, users, bands, slot):
        return self.h[sectors, users, bands]


class RankPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.link = BandLink((65,))

    def make(self, policy, **extra):
        return Receiver(CollinearSectors(), device="cpu", rank_policy=policy,
                        link=self.link, band_prbs=(65,), nmse_db=None,
                        srs_period_slots=10, **extra)

    def test_srs_error_debias_discards_white_noise_floor(self):
        eigen = torch.tensor([125., 3., 3., 3.], dtype=torch.float64)
        g = torch.diag(eigen).to(torch.complex128)
        corrected = _denoise_gram(g, .1)
        expected = (eigen-eigen.mean()*(.1/1.1)).clamp_min(0)
        torch.testing.assert_close(corrected.real, torch.diag(expected))
        torch.testing.assert_close(_denoise_gram(g, 0.), g)

    def test_interference_measurement_changes_only_later_report(self):
        shared = self.make("goodput")
        alone = self.make("goodput")
        for rx in (shared, alone):
            rx.update_srs(5)
        b, r = np.array([0,0]), np.ones(2,dtype=int)
        initial = shared.estimate(b,r)[0]
        suffered = shared.physical(14,b,r)
        clear = alone.physical(14,b,r,airtime_mask=np.array([True,False]))
        self.assertLess(suffered[0,0,0],clear[0,0,0])
        np.testing.assert_array_equal(shared.estimate(b,r)[0],initial)
        shared.update_srs(15)
        alone.update_srs(15)
        self.assertLess(shared.estimate(b,r)[0][0,0,0],alone.estimate(b,r)[0][0,0,0])
        self.assertGreater(shared.interference_stats()["mean_post_irc_loss_db"],0)
        self.assertEqual(shared.interference_stats()["cochannel_intersector_samples"],4)
        self.assertEqual(alone.interference_stats()["cochannel_intersector_samples"],0)
        shared.clear_interference_stats()
        self.assertEqual(shared.interference_stats()["layer_frequency_samples"],0)
        self.assertGreater(shared._loss_db.sum(),0)

    def test_headroom_gate_preserves_rank_one_and_retransmission_override(self):
        head = self.make("headroom", p0_dbm=-85.)
        head.update_srs(5)
        self.assertTrue((head.headroom_db < 0.).all())
        self.assertEqual(head.rank[:,0].tolist(),[1,1])
        self.assertEqual(head.estimate([0,0],[2,3])[1].tolist(),[2,3])
        # Compare the goodput decision to an independent call per candidate.
        free = self.make("goodput")
        free.update_srs(5)
        candidates = []
        for r in (1,2,3,4):
            grid, rank = free.estimate([0,0], [r,r])
            mcs = self.link.select(grid, np.zeros(2,dtype=int), rank)
            p, bits = self.link.probability(grid, np.zeros(2,dtype=int), rank, mcs)
            candidates.append(bits*(1.-p))
        expected = np.stack(candidates,axis=1).argmax(1)+1
        np.testing.assert_array_equal(free.rank[:,0],expected)

    def test_two_interfering_sectors_and_intra_ue_layers_against_direct_covariance(self):
        rng = torch.Generator().manual_seed(861)
        ch = CollinearSectors()
        ch.serving = torch.arange(3)
        ch.pathloss_db = torch.full((3,), 107.)
        ch.h = 1.e-6 * torch.randn((3,3,2,12,4), dtype=torch.complex64, generator=rng)
        rx = Receiver(ch,device="cpu",rank_policy="goodput",link=self.link,band_prbs=(65,),nmse_db=None)
        rx.update_srs(5)
        # Evolve the physical channel after the precoder has been chosen.
        ch.h = 1.e-6 * torch.randn(ch.h.shape, dtype=ch.h.dtype, generator=rng)
        ranks = np.array([2,1,3])
        actual = rx.physical(9,np.zeros(3,dtype=int),ranks)
        intra_sum = cross_sum = 0.
        for u in range(3):
            for f in range(2):
                received = [
                    (ch.h[u,v,f].to(torch.complex128) @ rx.beam[v,0,:,:r].to(torch.complex128))
                    * np.sqrt(rx.prb_w[v,0] / (r * rx.noise_w)) for v,r in enumerate(ranks)
                ]
                foreign = torch.cat([h for v,h in enumerate(received) if v != u],dim=1)
                for k in range(ranks[u]):
                    target = received[u][:, k]
                    peers = received[u][:, np.arange(ranks[u]) != k]
                    local = torch.eye(12,dtype=torch.complex128) + peers @ peers.mH
                    solo = float((target.conj() @ torch.linalg.solve(local, target)).real)
                    joint = float((target.conj() @ torch.linalg.solve(local + foreign @ foreign.mH, target)).real)
                    mrc = float(target.abs().square().sum())
                    np.testing.assert_allclose(actual[u,f,k],joint,rtol=5.e-4)
                    cross_sum += 10.*np.log10(solo / joint)
                    if ranks[u] > 1:
                        intra_sum += 10.*np.log10(mrc / solo)
        stats = rx.interference_stats()
        self.assertEqual(stats["cochannel_intersector_samples"],12)
        self.assertEqual(stats["multilayer_frequency_samples"],10)
        self.assertGreater(intra_sum,0.1)
        np.testing.assert_allclose(stats["sum_intra_ue_layer_loss_db"],intra_sum,atol=.001)
        np.testing.assert_allclose(stats["sum_post_irc_loss_db"],cross_sum,atol=.001)

    def test_pilot_ls_interference_loss_preserved_and_strictly_causal(self):
        class SoundingCollinear(CollinearSectors):
            def __init__(self):
                super().__init__()
                self.users = 2
                self.subband_prbs = (32, 33)

            def srs_projected_links(self, cells, users, frequencies, pilots, projection, slot):
                return self.h[cells, users, 0] @ (pilots.transpose(-1, -2) @ projection)

        b, r = np.array([0, 0]), np.ones(2, dtype=int)
        for precoding in ("svd", "codebook"):
            for policy in ("goodput", "headroom"):
                with self.subTest(precoding=precoding, policy=policy):
                    shared = Receiver(SoundingCollinear(), device="cpu", rank_policy=policy,
                                      link=self.link, band_prbs=(65,), srs_period_slots=10,
                                      srs_model="pilot_ls", srs_csi="ice", precoding=precoding)
                    alone = Receiver(SoundingCollinear(), device="cpu", rank_policy=policy,
                                     link=self.link, band_prbs=(65,), srs_period_slots=10,
                                     srs_model="pilot_ls", srs_csi="ice", precoding=precoding)
                    shared.update_srs(14)
                    alone.update_srs(14)
                    initial = shared.estimate(b, r)[0].copy()
                    # Slot 14 PUSCH records _loss_slot=14 (> SRS slot=13, < release calendar_slot=19).
                    shared.physical(14, b, r)
                    alone.physical(14, b, r, airtime_mask=np.array([True, False]))
                    self.assertEqual(shared._loss_slot[0, 0], 14)
                    self.assertGreater(shared._loss_db[0, 0].sum(), 0.)
                    shared.update_srs(19)
                    alone.update_srs(19)
                    self.assertLess(shared.estimate(b, r)[0][0, 0, 0], alone.estimate(b, r)[0][0, 0, 0])

                    # Strict causality: same-slot residual (_loss_slot == calendar_slot) must not leak.
                    causal = Receiver(SoundingCollinear(), device="cpu", rank_policy=policy,
                                      link=self.link, band_prbs=(65,), srs_period_slots=10,
                                      srs_model="pilot_ls", srs_csi="ice", precoding=precoding)
                    causal.update_srs(9)
                    causal._loss_db[:] = 20.
                    causal._loss_slot[:] = 14
                    causal.update_srs(14)
                    np.testing.assert_allclose(causal.estimate(b, r)[0], initial, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
