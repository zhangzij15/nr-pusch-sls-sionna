"""Independent receive-space bound and port ordering on the same MU grant."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from sls.r19_mu_irc import mu_pusch_sinr
from sls.r19_mu_reference import check_mu_reference


class SameGrantTest(unittest.TestCase):
    def test_unequal_ranks_two_ues_and_nontrivial_input_order(self):
        gen = torch.Generator().manual_seed(42)
        rand = lambda shape: torch.randn(shape, dtype=torch.complex128, generator=gen)
        h, v = rand((3, 2, 24, 4)), torch.linalg.qr(rand((3, 4, 4))).Q
        served = np.array([0, 1, 0])
        rank, start = np.array([2, 2, 1]), np.array([2, 0, 0])
        order = np.array([2, 1, 0])
        prb = np.array([.5, 2., 3.])
        rx = SimpleNamespace(channel=SimpleNamespace(links=lambda cell, u, f, slot: h[u, f]),
                             prb_w=prb[:, None], beam=v[:, None], noise_w=1., serving=served)
        q = torch.linalg.qr(rand((2, 24, 12))).Q
        beam_local = torch.zeros((1, 2, 12, 4), dtype=h.dtype)
        beam_external = torch.zeros((1, 2, 12, 8), dtype=h.dtype)
        streams = []
        for i in range(3):
            g = h[i] @ v[i, :, :rank[i]] * np.sqrt(prb[i]/rank[i])
            streams.append(g)
            offset = start[i] + 4*served[i]
            out = beam_external if served[i] else beam_local
            out[0, :, :, offset:offset+rank[i]] = q.mH @ g
        mask = np.array([[True, False, True, True]])
        _, stats = mu_pusch_sinr(beam_local, beam_external, mask, [0], [0], band_prbs=(9,),
                                 slot=4, seed=5, dmrs_csi="rce", num_cells=2, return_diagnostics=True)
        rows = check_mu_reference(rx, 4, 0, 0, order, rank, start, beam_local, beam_external, stats, 0)
        full = torch.cat(streams, dim=-1)
        independent = []
        for f in range(2):
            # Native order is UE 2 port 0, then UE 0 ports 0 and 1.
            for target in (4, 0, 1):
                g = full[f]
                foreign = g[:, np.arange(5) != target]
                c = foreign @ foreign.mH + torch.eye(24)
                expected = torch.vdot(g[:, target], torch.linalg.solve(c, g[:, target])).real
                independent.append(float(10 * expected.log10()))
        np.testing.assert_allclose(np.asarray(rows)[:, 0], independent, atol=1e-10)
        np.testing.assert_allclose(np.asarray(rows)[:, 3],
                                   10*stats["matched_rce_sinr"][0][:, [0,2,3]].flatten().log10().numpy())
        corrupted = dict(stats)
        corrupted["matched_ice_sinr"] = stats["matched_ice_sinr"] * 1e5
        with self.assertRaises(ArithmeticError):
            check_mu_reference(rx, 4, 0, 0, order, rank, start, beam_local, beam_external, corrupted, 0)
