"""Regression tests for MAC / scheduling / engine / IO bugs fixed by mac-auditor."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from sls import engine
from sls.result_io import simulation_outputs
from sls.r19_causal_covariance import CausalMuCovariance
from sls.r19_fd_occ_scheduler import FDOCCScheduler
from sls.r19_link import BandLink
from sls.r19_mu_prediction import MatchedPrediction
from sls.r19_pair_scheduler import PairScheduler


class MacAuditorBugfixTest(unittest.TestCase):
    def test_zero_ue_padded_members_do_not_index_error_in_schedulers(self):
        """Zero-UE scheduling with -1-padded members must return empty grants without IndexError."""
        nbands = len(engine.BANDS)
        rates0 = np.empty((0, nbands), dtype=float)
        avail0 = np.empty((0, nbands), dtype=bool)
        ranks0 = np.empty((0, nbands), dtype=int)
        hist0 = np.empty(0, dtype=float)
        elig0 = np.empty(0, dtype=bool)
        retry0 = np.empty((0, nbands), dtype=bool)
        rr0 = np.empty(0, dtype=int)
        rp0 = np.empty(0, dtype=int)

        for members in (
            np.full((2, 1), -1, dtype=int),
            np.empty((2, 0), dtype=int),
            np.empty((0, 0), dtype=int),
        ):
            with self.subTest(members_shape=members.shape):
                assigned = engine.allocate(rates0, avail0, hist0, elig0, retry0, members)
                self.assertEqual(assigned.shape, (0,))

                bands, ranks, ports = engine.allocate_mu(
                    (avail0, ranks0, rates0),
                    (avail0, ranks0, rates0),
                    hist0,
                    elig0,
                    retry0,
                    members,
                    rr0,
                    rp0,
                )
                self.assertEqual(bands.shape, (0,))
                self.assertEqual(ranks.shape, (0,))
                self.assertEqual(ports.shape, (0,))

        members_pad = np.full((2, 1), -1, dtype=int)
        link1 = BandLink((65, 13), min_mcs=3, dmrs_symbols=1)
        link2 = BandLink((65, 13), min_mcs=3, dmrs_symbols=2)
        for dmrs_symbols, link, cls, n_ctx in (
            (1, link1, PairScheduler, 6),
            (2, link2, FDOCCScheduler, 7),
        ):
            for use_aging in (False, True):
                with self.subTest(cls=cls.__name__, use_aging=use_aging):
                    pred = MatchedPrediction(
                        np.empty(0, dtype=int),
                        (65, 13),
                        "cpu",
                        dmrs_csi="ice",
                        dmrs_symbols=dmrs_symbols,
                        num_rx_ant=32,
                    )
                    pred.use_aging = use_aging
                    cov = CausalMuCovariance(2, 2, "cpu", num_rx_ant=32).snapshot(0)
                    pred.covariance = cov
                    rx = SimpleNamespace(mu_prediction=pred, available=np.empty((0, 2), dtype=bool))
                    sched = cls(link, members_pad)
                    grant = sched.allocate(
                        rx,
                        np.empty(0, dtype=float),
                        np.empty(0, dtype=bool),
                        np.empty((0, 2), dtype=bool),
                        np.empty(0, dtype=int),
                        np.empty(0, dtype=int),
                        np.empty((0, n_ctx), dtype=float),
                        None,
                    )
                    self.assertEqual(grant.bands.shape, (0,))
                    self.assertEqual(grant.free.shape, (0,))
                    self.assertEqual(grant.admissible.shape, (0,))
                    grant2 = sched.allocate(
                        rx,
                        np.empty(0, dtype=float),
                        np.empty(0, dtype=bool),
                        np.empty((0, 2), dtype=bool),
                        np.empty(0, dtype=int),
                        np.empty(0, dtype=int),
                        np.empty((0, n_ctx), dtype=float),
                        None,
                    )
                    self.assertEqual(grant2.bands.shape, (0,))

    def test_traffic_case_validates_probe_slots(self):
        """TrafficCase must reject negative, bool, float, and int64-overflow probe_slots."""
        serving = np.zeros(engine.NETWORK.num_users, dtype=int)
        for valid in (None, 0, 800, np.int64(400)):
            tc = engine.TrafficCase("full_buffer", 42, serving, 0, 5, probe_slots=valid)
            expected = None if valid is None else int(valid)
            self.assertEqual(tc.probe_slots, expected)
            self.assertTrue(np.all(tc.last_first == -(expected or 0)))

        for bad in (-1, 1.5, True, np.bool_(True), "10", np.iinfo(np.int64).max + 1, 10**20):
            with self.subTest(probe_slots=bad), self.assertRaises(ValueError):
                engine.TrafficCase("full_buffer", 42, serving, 0, 5, probe_slots=bad)

    def test_simulation_outputs_does_not_conflate_bool_and_int_in_signature_prefix(self):
        """Bool-vs-int mismatch in seed_signature_prefix must trigger staged isolation."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            (root / "seeds").mkdir(parents=True)
            old_cfg = {
                "seed_signature_prefix": ["hash", 1, 10, True],
                "srs_csi": "ice",
                "dmrs_csi": "ice",
            }
            new_cfg = {
                "seed_signature_prefix": ["hash", True, 10, 1],
                "srs_csi": "ice",
                "dmrs_csi": "ice",
            }
            engine.save_json(root / "configuration.json", old_cfg)
            with simulation_outputs({("ice", "ice"): root}, {("ice", "ice"): new_cfg}, engine.save_json) as wd:
                self.assertNotEqual(wd["ice", "ice"], root)


if __name__ == "__main__":
    unittest.main()
