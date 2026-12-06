import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sls.r19_link import BandLink
from sls.r19_pf_admission import AdmissionCache


class RankOneRescueTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.link = BandLink()

    def test_preferred_normal_then_single_normal_then_single_probe_then_preferred_probe(self):
        # Six users in each band cover both ranks, active probe timers, and
        # candidates whose original minimum-MCS support also fails.
        strong, weak, medium = 20., 1.e-6, 1.
        s = np.array([strong, strong, medium, weak, weak, strong])
        p = np.array([strong, weak, medium, medium, weak, weak])
        offset = np.array([0., 0., -20., -20., -20., 0.])
        rank = np.full((6, 5), 4)
        pred = np.zeros((6, 5, 4, 2, 4), dtype=np.float32)
        pred[:, :, 3] = p[:, None, None, None]
        pred[:, :, 0, :, 0] = s[:, None, None]
        available = np.ones_like(rank, dtype=bool)
        available[-1] = False
        receiver = SimpleNamespace(pred=pred, rank=rank, available=available, last_report=rank.copy(),
                                   rank_policy="capacity")
        rescue = AdmissionCache(self.link, rank1_rescue=True)
        for due in (np.zeros(6, dtype=bool), np.ones(6, dtype=bool)):
            expected_mask = np.zeros_like(available)
            expected_rank1 = np.zeros_like(available)
            for band in range(5):
                grants = np.where(available[:,band], band, -1)
                normal = np.zeros(6, dtype=bool)
                preferred = self.link.select(pred[:,band,3], grants, rank[:,band], offset, floor_probe=normal)
                could_probe = self.link.select(pred[:,band,3], grants, rank[:,band], offset, floor_probe=due)
                one = self.link.select(pred[:,band,0], grants, np.ones(6,int), offset, floor_probe=due)
                expected_mask[:,band] = (could_probe >= 0) | (one >= 0)
                expected_rank1[:,band] = (preferred < 0) & (one >= 0)
            actual = rescue.mask(receiver,offset,due)
            np.testing.assert_array_equal(actual,expected_mask)
            np.testing.assert_array_equal(rescue.rank1_mask,expected_rank1)
            np.testing.assert_array_equal(actual[:,0], [True,True,due[2],due[3],False,False])
            np.testing.assert_array_equal(rescue.rank1_mask[:,0], [False,True,due[2],False,False,False])
            np.testing.assert_allclose(rescue.rank1_pf_rates[available],
                                       np.broadcast_to(np.log2(1.+s[:,None]),rank.shape)[available],
                                       atol=1.e-7, rtol=1.e-6)
        receiver.last_report[1,:] += 1
        pred[1,:,0] = weak
        self.assertFalse(rescue.mask(receiver,offset)[1].any())
        self.assertFalse(rescue.rank1_mask[1].any())


if __name__ == "__main__":
    unittest.main()
