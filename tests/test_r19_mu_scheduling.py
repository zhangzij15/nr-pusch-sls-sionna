import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

from sls.engine import NETWORK, TrafficCase, allocate_mu
from sls.r19_link import BandLink
from sls.r19_pf_admission import AdmissionCache


class MuSchedulingTest(unittest.TestCase):
    def test_high_rate_solo_competes_with_feasible_pair(self):
        available = np.zeros((2, 5), dtype=bool)
        available[:, 0] = True
        solo = (available, np.full((2, 5), 4), np.broadcast_to([[16.], [.2]], (2, 5)))
        paired = (available, np.ones((2, 5), int), np.broadcast_to([[8.5], [.2]], (2, 5)))
        bands, ranks, _ = allocate_mu(solo, paired, np.ones(2), np.ones(2, bool),
                                      np.zeros_like(available), np.array([[0, 1]]),
                                      np.zeros(2, int), np.zeros(2, int))
        np.testing.assert_array_equal(bands, [0, -1])
        self.assertEqual(ranks[0], 4)

    def test_port_budget_and_solo_rank(self):
        n = 10
        ok = np.ones((n, 5), dtype=bool)
        retry = np.zeros_like(ok)
        retry[[0,1],[1,2]] = True
        rank = np.array([4,2]+[0]*8)
        port = np.array([0,2]+[0]*8)
        solo = (ok, np.full(ok.shape,4), np.full(ok.shape,10.))
        paired = (ok, np.full(ok.shape,2), np.full(ok.shape,3.))
        bands, ranks, starts = allocate_mu(solo, paired, np.ones(n), ~retry.any(1), retry,
                                           np.arange(n)[None,:], rank, port)
        self.assertEqual((bands == 1).sum(),1)
        self.assertEqual(ranks[0],4)
        self.assertEqual(starts[1],2)
        self.assertEqual((bands == 2).sum(),2)
        for b in range(5):
            u = np.flatnonzero(bands == b)
            self.assertLessEqual(len(u),2)
            self.assertLessEqual(ranks[u].sum(),4)
            physical_ports = [k for i in u for k in range(starts[i],starts[i]+ranks[i])]
            self.assertEqual(len(physical_ports),len(set(physical_ports)))
        # A sole fresh UE can still take all four layers.
        eligible = np.arange(n)==9
        bands,ranks,starts = allocate_mu(solo,paired,np.ones(n),eligible,np.zeros_like(retry),
                                         np.arange(n)[None,:],np.zeros(n,int),np.zeros(n,int))
        self.assertEqual(ranks[9],4)
        self.assertEqual((bands >= 0).sum(),1)

    def test_paired_candidates_use_rank_specific_rate_and_admission(self):
        torch.set_num_threads(2)
        link = BandLink()
        cache = AdmissionCache(link)
        pred = np.full((2,5,4,2,4), 10., dtype=np.float32)
        pred[1,:,1] = 1.e-7
        rx = SimpleNamespace(pred=pred, rank=np.full((2,5),4), available=np.ones((2,5),bool),
                             last_report=np.zeros((2,5),int), rank_policy="capacity")
        ok,ranks,rates = cache.paired_choices(rx,np.zeros(2),np.zeros(2,bool))
        self.assertTrue(ok.all())
        np.testing.assert_array_equal(ranks,[[2]*5,[1]*5])
        np.testing.assert_allclose(rates,ranks*np.log2(11.),rtol=1.e-6)
        rx.pred[1,:,0] = 1.e-7
        rx.last_report[1] += 1
        self.assertFalse(cache.paired_choices(rx,np.zeros(2),None)[0][1].any())

    def test_paired_nacks_retransmit_on_original_ports_and_count_physical_prbs_once(self):
        cfg = replace(NETWORK,num_rings=0,users_per_sector=2,harq_processes=1,harq_rtt_ul_slots=1)
        state = TrafficCase("full_buffer",42,np.repeat(np.arange(3),2),0,50,cfg,pf_admission=True,mu_irc=True)
        n = cfg.num_users
        ok = np.zeros((n,5),bool)
        ok[:,0] = True
        class Admission:
            def mask(self,rx,offset,probe):
                return ok
            def paired_choices(self,rx,offset,probe):
                return ok,np.full(ok.shape,self.rank),np.ones(ok.shape)
        class Radio:
            available,rates,rank = ok,np.ones(ok.shape),np.full(ok.shape,4)
            power_dbm,last_report = rates,np.zeros(ok.shape)
            def estimate(self,bands,rank_override):
                return np.ones((n,2,4)),rank_override
            def physical(self,slot,bands,ranks,airtime_mask,dmrs_port_start,sample_symbols,modulation_order,whole_slot):
                if sample_symbols is not None or not whole_slot:
                    raise AssertionError("MU transport blocks should use the fixed slot groups")
                self.grants.append(np.stack((bands,ranks,dmrs_port_start,modulation_order)))
                observations = np.array([2., 4., 0.] if slot == 4 else [1., 3., 0.])
                return np.broadcast_to(observations, (n, 2, 4, 3))
        class Link:
            modulation_order = np.full(29, 2)
            def select(self,pred,bands,ranks,offset):
                return np.where(bands >= 0,3,-1)
            def probability(self,pred,bands,ranks,mcs):
                self.combined = pred.copy()
                return np.where(mcs >= 0,self.failure,-1.),np.where(mcs >= 0,48,0)
        radio,link,admission = Radio(),Link(),Admission()
        state.admission_cache = admission
        radio.grants = []
        admission.rank, link.failure = 2,1.
        state.transmit(4,0,radio,link)
        admission.rank, link.failure = 1,0.
        state.transmit(9,1,radio,link)
        np.testing.assert_array_equal(radio.grants[0],radio.grants[1])
        self.assertTrue((radio.grants[1][1] == 2).all())
        np.testing.assert_array_equal(radio.grants[1][2], [0,2,0,2,0,2])
        expected = np.broadcast_to([3., 7., 0.], (n, 2, 4, 3))
        np.testing.assert_array_equal(link.combined, expected)
        self.assertEqual(state.counts["retries"],6)
        self.assertEqual(state.counts["mu_shared_ue_attempts"],12)
        self.assertEqual(state.counts["mu_shared_cell_band_slots"],6)
        self.assertEqual(state.counts["used_prb_slots"],6*65)

    def test_allocate_mu_empty_band_falls_back_to_single_paired_ue_when_solo_infeasible(self):
        # 1) Single-UE sector: solo fails, paired passes -> must schedule rank-2 on port 0.
        solo_ok = np.zeros((1, 5), dtype=bool)
        pair_ok = np.zeros((1, 5), dtype=bool)
        pair_ok[0, 0] = True
        solo = (solo_ok, np.full((1, 5), 4), np.full((1, 5), 10.))
        paired = (pair_ok, np.full((1, 5), 2), np.full((1, 5), 4.))
        bands, ranks, ports = allocate_mu(solo, paired, np.ones(1), np.ones(1, bool),
                                          np.zeros((1, 5), bool), np.array([[0]]),
                                          np.zeros(1, int), np.zeros(1, int))
        np.testing.assert_array_equal(bands, [0])
        np.testing.assert_array_equal(ranks, [2])
        np.testing.assert_array_equal(ports, [0])

        # 2) Multi-UE sector: solo fails for all UEs, only UE 1 passes paired -> schedule UE 1.
        solo_ok2 = np.zeros((2, 5), dtype=bool)
        pair_ok2 = np.zeros((2, 5), dtype=bool)
        pair_ok2[1, 0] = True
        solo2 = (solo_ok2, np.full((2, 5), 4), np.full((2, 5), 10.))
        paired2 = (pair_ok2, np.full((2, 5), 2), np.full((2, 5), 4.))
        bands2, ranks2, ports2 = allocate_mu(solo2, paired2, np.ones(2), np.ones(2, bool),
                                             np.zeros((2, 5), bool), np.array([[0, 1]]),
                                             np.zeros(2, int), np.zeros(2, int))
        np.testing.assert_array_equal(bands2, [-1, 0])
        np.testing.assert_array_equal(ranks2, [0, 2])
        np.testing.assert_array_equal(ports2, [0, 0])

    def test_traffic_case_mu_empty_band_fallback_matches_admissible_slots(self):
        torch.set_num_threads(2)
        link = BandLink()
        cfg = replace(NETWORK, num_rings=0, users_per_sector=1)
        state = TrafficCase("full_buffer", 42, np.arange(3), 0, 10, cfg,
                            pf_admission=True, rank1_rescue=False, mu_irc=True, matched_mu=False)
        state.offset[:] = -5.0
        pred = np.full((3, 5, 4, 2, 4), 1e-6, dtype=np.float32)
        pred[:, 0, 1, :, :2] = 5.0
        available = np.zeros((3, 5), dtype=bool)
        available[:, 0] = True

        class Radio:
            rates = np.ones((3, 5))
            rank = np.full((3, 5), 4, dtype=int)
            power_dbm = np.full((3, 5), 10.)
            last_report = np.zeros((3, 5), dtype=int)
            rank_policy = "capacity"

            def __init__(self):
                self.pred = pred
                self.available = available
                self.sent = []

            def estimate(self, bands, rank_override):
                out = np.zeros((3, 2, 4), dtype=np.float32)
                for u, (b, r) in enumerate(zip(bands, rank_override)):
                    if b >= 0:
                        out[u] = self.pred[u, b, r - 1]
                return out, rank_override

            def physical(self, slot, bands, ranks, airtime_mask, **kwargs):
                self.sent.append((bands.copy(), ranks.copy(), airtime_mask.copy()))
                return np.full((3, 2, 4, 3), 5.0, dtype=np.float32)

        rx = Radio()
        state.transmit(4, 0, rx, link)
        res = state.result()
        self.assertEqual(res["ue_admissible_slots"], [1, 1, 1])
        self.assertEqual(res["measurement_counts"]["first_attempts"], 3)
        np.testing.assert_array_equal(rx.sent[0][0], [0, 0, 0])
        np.testing.assert_array_equal(rx.sent[0][1], [2, 2, 2])


if __name__ == "__main__":
    unittest.main()
