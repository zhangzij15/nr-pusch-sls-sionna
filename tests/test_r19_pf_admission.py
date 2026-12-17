import copy
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sls.r19_link import BandLink
from sls.r19_pf_admission import AdmissionCache


class AdmissionCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.link = BandLink()

    def receiver(self):
        rng = np.random.default_rng(1207)
        shape = (25, 5)
        reports = rng.integers(-1, 5, size=shape)
        return SimpleNamespace(
            last_report=reports, available=reports >= 0, rank=rng.integers(1, 5, size=shape),
            pred=np.exp(rng.normal(0, 1.3, size=(*shape, 4, 2, 4))).astype(np.float32)
        )

    def check(self, cache, receiver, offset, probe):
        mask = cache.mask(receiver, offset, probe)
        users = np.arange(len(offset))
        for band in range(mask.shape[1]):
            ranks = receiver.rank[:, band]
            pred = receiver.pred[users, band, ranks - 1]
            grants = np.where(receiver.available[:, band], band, -1)
            expected = cache.link.select(pred, grants, ranks, offset, floor_probe=probe) >= 0
            np.testing.assert_array_equal(mask[:, band], expected)

    def test_all_ranks_all_bands_probes_and_srs_replacement_match_select(self):
        receiver = self.receiver()
        rng = np.random.default_rng(342)
        cache = AdmissionCache(self.link)
        self.assertTrue(cache.upper_intervals)
        for epoch in range(3):
            for probe in (None, np.zeros(25, dtype=bool), rng.random(25) < .5):
                self.check(cache, receiver, rng.uniform(-20, 20, size=25), probe)
            receiver.available[:, epoch] = True
            receiver.last_report[:, epoch] = 100 + epoch
            receiver.rank[:, epoch] = rng.integers(1, 5, size=25)
            receiver.pred[:, epoch] *= .12

    def test_float32_lookup_boundaries(self):
        receiver = self.receiver()
        receiver.available.fill(True)
        receiver.last_report.fill(4)
        cache = AdmissionCache(self.link)
        off = np.zeros(25)
        probe = np.zeros(25, dtype=bool)
        self.check(cache, receiver, off, probe)
        # Selectively straddle the first admissible candidate in each band.
        for band in range(5):
            ratios = np.divide(cache.threshold[:, band], cache.effective[:, band])
            ratios = np.where(cache.valid[:, band], ratios, np.inf)
            edge = 10 * np.log10(ratios.min(axis=1))
            for shift in (-2.e-6, -2.e-8, 0., 2.e-8, 2.e-6):
                self.check(cache, receiver, edge + shift, probe)

    def test_nonmonotone_table_uses_exact_lookup(self):
        link = copy.copy(self.link)
        link.tbler = link.tbler.copy()
        link.tbler[..., 120] = 0.
        link.tbler[..., 121] = 1.
        cache = AdmissionCache(link)
        self.assertFalse(cache.upper_intervals)
        receiver = self.receiver()
        for offset in (-10., 0., 10.):
            self.check(cache, receiver, np.full(25, offset), np.zeros(25, dtype=bool))
        receiver.available.fill(False)
        self.check(cache, receiver, np.zeros(25), None)

    def test_tensor_available_supported_in_admission_cache_and_legacy_mu_grant(self):
        from dataclasses import replace
        from sls.engine import NETWORK, TrafficCase

        rx_np = self.receiver()
        rx_pt = copy.deepcopy(rx_np)
        rx_pt.available = torch.from_numpy(rx_np.available.copy())
        off = np.zeros(25)
        probe = np.zeros(25, dtype=bool)
        c_np = AdmissionCache(self.link, rank1_rescue=True)
        c_pt = AdmissionCache(self.link, rank1_rescue=True)
        np.testing.assert_array_equal(c_np.mask(rx_np, off, probe), c_pt.mask(rx_pt, off, probe))
        p_np = c_np.paired_choices(rx_np, off, probe)
        p_pt = c_pt.paired_choices(rx_pt, off, probe)
        for a, b in zip(p_np, p_pt):
            np.testing.assert_array_equal(a, b)

        # TrafficCase._legacy_grant with mu_irc=True, pf_admission=True, matched_mu=False and tensor receiver.available.
        cfg = replace(NETWORK, num_rings=0, users_per_sector=1)
        case = TrafficCase(
            "full_buffer", 42, np.arange(3), 0, 5, network=cfg,
            pf_admission=True, rank1_rescue=True, mu_irc=True, matched_mu=False,
        )
        stub = SimpleNamespace(
            available=torch.ones((3, 5), dtype=torch.bool),
            rates=torch.ones((3, 5), dtype=torch.float32),
            last_report=np.zeros((3, 5), dtype=np.int64),
            rank=np.full((3, 5), 2, dtype=np.int64),
            pred=np.full((3, 5, 4, 2, 4), 10.0, dtype=np.float32),
            rank_policy="capacity",
            power_dbm=np.full((3, 5), 10.0),
            estimate=lambda bands, rank_override=None: (
                np.full((3, 2, 4), 10.0, dtype=np.float32),
                np.where(bands >= 0, np.where(rank_override > 0, rank_override, 2), 0),
            ),
            physical=lambda *a, **kw: np.full((3, 2, 4, 3), 10.0, dtype=np.float32),
        )
        case.transmit(4, 0, stub, self.link)
        res = case.result()
        self.assertEqual(res["ue_free_band_slots"], [1, 1, 1])
        self.assertEqual(res["ue_admissible_slots"], [1, 1, 1])
