"""Regression for the 4T receive kernel, sounding clock and spatial power split."""

import unittest

import numpy as np
import torch

from sls.r19_receiver import Receiver, _irc


class Channel:
    def __init__(self, device="cpu"):
        self.device = device
        self.serving = torch.tensor([0,1,0], device=device)
        self.pathloss_db = torch.full((3,),110.,device=device)
        r = torch.Generator(device=device).manual_seed(51)
        self.h = torch.randn((2,3,10,12,4),dtype=torch.complex64,device=device,generator=r)*1e-5

    def links(self,sectors,users,bands,slot):
        # A pure scalar temporal phase has no effect on these test receivers.
        return self.h[sectors,users,bands]


class ReceiverTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_srs_hops_age_rank_and_band_power(self):
        radio = Channel()
        rx = Receiver(radio,device="cpu",seed=12,first_srs_slot=4,report_delay_slots=1,nmse_db=None)
        rx.update_srs(4)
        self.assertFalse(rx.available.any())
        rx.update_srs(5)
        np.testing.assert_array_equal(rx.available.sum(1), [1,1,1])
        np.testing.assert_array_equal(rx.last_report[np.arange(3),[0,1,2]],[4,4,4])
        rx.update_srs(644)
        np.testing.assert_array_equal(rx.available.sum(1), [4,4,4])
        rx.update_srs(645)
        self.assertTrue(rx.available.all())
        np.testing.assert_array_equal(np.sort(rx.last_report,axis=1),
                                      np.tile([4,164,324,484,644],(3,1)))
        pred, rank = rx.estimate([0,1,2], rank_override=[4,1,3])
        self.assertEqual(rank.tolist(), [4,1,3])
        self.assertTrue((pred[1,:,1:] == 0).all())
        expected = np.minimum(17., -90.+10*np.log10(2*np.array([65,65,65,65,13]))+.8*110.)
        np.testing.assert_allclose(rx.power_dbm,np.tile(expected,(3,1)))
        fixed = Receiver(radio,device="cpu",fixed_power=True)
        np.testing.assert_allclose(fixed.prb_w * fixed.band_prbs[None,:],10**(-1.3))
        self.assertLessEqual(rx.subwidth.sum(1).max(),65)

    def test_joint_irc_against_direct_receive_space_covariance(self):
        rng = torch.Generator().manual_seed(79)
        vectors = torch.randn((7,2,16,8),dtype=torch.complex128,generator=rng)
        estimates = _irc(vectors,4)
        for k in range(4):
            idx = 4+k
            other = vectors[..., [i for i in range(8) if i != idx]]
            wanted = vectors[...,idx]
            cov = torch.eye(16,dtype=other.dtype) + other @ other.mH
            direct = (wanted.conj()*torch.linalg.solve(cov,wanted)).sum(-1).real
            torch.testing.assert_close(estimates[...,k],direct)

    def test_physical_rejects_a_rank_exceeding_the_four_transmit_ports(self):
        rx = Receiver(Channel(), device="cpu")
        rx.update_srs(809)
        with self.assertRaisesRegex(ValueError, "rank 0 through 4"):
            rx.physical(809, [0, 1, 2], [1, 1, 5])

    def test_each_active_ue_power_layer_and_suppressed_transmitters(self):
        radio = Channel()
        rx = Receiver(radio,device="cpu",nmse_db=None)
        rx.update_srs(1000)
        b = np.array([2,2,-1])
        pred, rank = rx.estimate(b,[2,4,0])
        act = rx.physical(1010,b,rank)
        alone = rx.physical(1010,b,rank,airtime_mask=[True,False,False])
        self.assertTrue((alone[0,:,:2]+1e-4 >= act[0,:,:2]).all())
        self.assertTrue((alone[1:] == 0).all())
        np.testing.assert_allclose(alone[0,:,:2],pred[0,:,:2],rtol=2e-5)
        self.assertTrue((act[2]==0).all())
        for u in (0,1):
            for f in range(2):
                wanted = radio.h[u,u,4+f].to(torch.complex128) @ rx.beam[u,2,:,:rank[u]].to(torch.complex128)
                wanted *= np.sqrt(rx.prb_w[u,2]/rx.noise_w/rank[u])
                other = radio.h[u,1-u,4+f].to(torch.complex128) @ rx.beam[1-u,2,:,:rank[1-u]].to(torch.complex128)
                other *= np.sqrt(rx.prb_w[1-u,2]/rx.noise_w/rank[1-u])
                for layer in range(rank[u]):
                    peers = torch.cat((other,wanted[:,np.arange(rank[u])!=layer]),dim=-1)
                    cov = torch.eye(12,dtype=wanted.dtype)+peers@peers.mH
                    expected = (wanted[:,layer].conj() * torch.linalg.solve(cov,wanted[:,layer])).sum().real
                    np.testing.assert_allclose(act[u,f,layer],float(expected),rtol=2e-4)
        with self.assertRaisesRegex(ValueError,"one UE per sector"):
            rx.physical(1010,[2,2,2],[1,2,1])

    def test_codebook_precoder_for_accepts_sequences_and_rejects_bool_or_float(self):
        rx = Receiver(Channel(), device="cpu", precoding="codebook")
        rx.update_srs(809)
        expected = rx.precoder_for([0, 1, 2], [0, 1, 2], torch.tensor([1, 2, 3]))
        torch.testing.assert_close(rx.precoder_for([0, 1, 2], [0, 1, 2], [1, 2, 3]), expected)
        torch.testing.assert_close(rx.precoder_for([0, 1, 2], [0, 1, 2], (1, 2, 3)), expected)
        torch.testing.assert_close(rx.precoder_for([0, 1, 2], [0, 1, 2], np.array([1, 2, 3])), expected)
        torch.testing.assert_close(rx.precoder_for(0, 0, np.int64(2)), rx.precoder_for(0, 0, 2))
        for bad in (True, False, np.bool_(True), 1.0, 2.5, "1", 0, 5, [True, 2], [1.0, 2],
                    (0, 2), torch.tensor([True, False]), torch.tensor([1.0, 2.0]),
                    np.array([True, False]), np.array([1.0, 2.0])):
            with self.subTest(bad=bad), self.assertRaises((ValueError, TypeError)):
                rx.precoder_for(0, 0, bad)


if __name__ == "__main__":
    unittest.main()
