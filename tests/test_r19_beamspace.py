import math
import unittest

import torch

from sls.engine import drop_fingerprint
from sls.r19_exact import R19ExactChannel


class BeamspaceTest(unittest.TestCase):
    def test_dmrs_observation_matches_exact_multipath_and_foreign_timing(self):
        torch.set_num_threads(3)
        ch = R19ExactChannel(42, device="cpu", users_per_sector=1, outdoor_only=True,
                             outdoor_mixed_speeds=True)
        # These links include both the serving and non-serving paths of a UE.
        users = torch.tensor([4, 4, 11])
        cells = torch.tensor([ch.serving[4], (ch.serving[4]+12) % 21, ch.serving[11]])
        bands = torch.tensor([0, 4, 2])
        beams = (torch.arange(8)[None] * 15 + 3*torch.arange(3)[:, None]) % 128
        slot = 804
        rng = torch.Generator().manual_seed(18)
        pilots = torch.randn((3, 2, 3, 4, 12), dtype=torch.complex64, generator=rng)
        actual = ch.beamspace_dmrs(cells, users, bands, beams, slot, pilots)
        time = (slot + 2.5/14) * .0005
        offsets = (torch.arange(36, dtype=torch.float64).reshape(3, 12) - 17.5) * 30000.
        panel = torch.arange(128, dtype=torch.float64)
        reference = []
        for c, u, b, d, x in zip(cells, users, bands, beams, pilots):
            f = 2*b + torch.arange(2)
            hz = ch.center_hz[f, None, None] + offsets
            phase = torch.exp(1j*(time*ch._doppler[c, u].double()
                                  - 2*torch.pi*hz[..., None]*ch._delays[c, u].double()))
            fields = ch._fields[c, u].unflatten(-1, (2, 4)).cdouble()
            steering = ch._steer[c, u].cdouble()
            dense = torch.einsum("fstr,rap,rk->fstakp", phase, fields, steering)
            direct_phase = torch.exp(1j*(time*ch._direct_omega[c, u].double()
                                   - 2*torch.pi*offsets*ch._los_delays[c, u].double()))
            direct = ch._direct[c, u, f].unflatten(-1, (2, 128, 4)).cdouble()
            dense += direct_phase[..., None, None, None] * direct[:, None, None]
            cycles = d[:, None]//16 * (panel//16)/8 + d[:, None]%16 * (panel%16)/16
            dft = torch.exp(-2j*torch.pi*cycles) / math.sqrt(128.)
            reference.append(torch.einsum("dk,fstakp,fspt->fsadt", dft, dense, x.cdouble()).flatten(2, 3))
        expected = torch.stack(reference)
        err = (actual-expected).flatten(1).norm(dim=1)/expected.flatten(1).norm(dim=1)
        self.assertLess(err.max().item(), 2.e-4)

    def test_absolute_frequencies_and_panel_dft_match_element_channel(self):
        torch.set_num_threads(3)
        ch = R19ExactChannel(42, device="cpu", users_per_sector=1, outdoor_only=True,
                             outdoor_mixed_speeds=True)
        c = torch.tensor([0,1,2,3,4,12])
        u = torch.tensor([0,6,11,15,4,9])
        bands = torch.tensor([0,1,2,3,4,4])
        beams = (torch.arange(8)[None,:] * 15 + torch.arange(6)[:,None]*3) % 128
        slot = 809
        data_f = 2*bands[:,None] + torch.arange(2)
        original = ch.links(c[:,None],u[:,None],data_f,slot)
        fingerprint = drop_fingerprint(ch)
        reference = []
        # Build complex128 CFR from absolute pilot frequencies and explicit
        # antenna-space Fourier sums, independently of the production FFT.
        widths = torch.tensor(ch.subband_prbs)
        starts = widths.cumsum(0)-widths
        for cell, uid, b, directions in zip(c, u, bands, beams):
            f = 2*b+torch.arange(2)
            center_prb = starts[f]+(widths[f]-1)//2
            pilot_hz = (center_prb[:,None]+torch.tensor([-1.,0.,1.])+.5-widths.sum()/2)*360000.
            absolute = torch.cat((ch.center_hz[f,None],pilot_hz),dim=1).double()
            times = slot*.0005 * ch._doppler[cell,uid].double()
            phase = torch.exp(1j*(times - 2*torch.pi*absolute[...,None]*ch._delays[cell,uid].double()))
            fields = ch._fields[cell,uid].unflatten(-1,(2,4)).to(torch.complex128)
            steering = ch._steer[cell,uid].to(torch.complex128)
            dense = torch.einsum("ftr,rap,rk->ftakp",phase,fields,steering)
            delta = absolute - ch.center_hz[f,None]
            direct_phase = torch.exp(1j*(slot*.0005*ch._direct_omega[cell,uid].double()
                                         - 2*torch.pi*delta*ch._los_delays[cell,uid].double()))
            dense += direct_phase[...,None,None,None] * ch._direct[cell,uid,f].unflatten(-1,(2,128,4))[:,None]
            panel = torch.arange(128).double()
            cycles = (directions[:,None]//16 * (panel//16)/8
                      + directions[:,None]%16 * (panel%16)/16)
            dft = torch.exp(-2j*torch.pi*cycles) / math.sqrt(128.)
            reference.append(torch.einsum("dk,ftakp->ftadp",dft,dense).flatten(2,3))
        order = torch.arange(166) % len(c)
        actual = ch.beamspace_links(c[order],u[order],bands[order],beams[order],slot)
        expected = torch.stack(reference)[order]
        err = ((expected-actual).flatten(1).norm(dim=1)/expected.flatten(1).norm(dim=1))
        self.assertLess(err.max().item(),2.e-4)
        restored = ch.links(c[:,None],u[:,None],data_f,slot)
        torch.testing.assert_close(original,restored,rtol=0,atol=0)
        # Exact ray Doppler on the data and pilot symbol centers.
        symbols = ch.beamspace_links(c,u,bands,beams,slot,data_symbol=13)
        def project(element):
            panel = torch.fft.fft2(element.unflatten(-2,(2,8,16)),dim=(-3,-2),norm="ortho").flatten(-3,-2)
            index = beams[:,None,None,:,None].expand(-1,2,2,8,4)
            return panel.gather(-2,index).flatten(-3,-2)
        for col,symbol in ((0,13),(2,2)):
            raw = ch.links(c[:,None],u[:,None],data_f,slot+(symbol+.5)/14)
            dense = project(raw)
            self.assertLess(((symbols[:,:,col]-dense).flatten(1).norm(dim=1)
                             /dense.flatten(1).norm(dim=1)).max().item(),2e-4)
        self.assertTrue(torch.allclose(ch.center_hz[(2*bands)],(starts[2*bands]+(widths[2*bands]-1)//2
                                                                +.5-widths.sum()/2)*360000.))
        cfr = ch.cfr(slot)
        torch.testing.assert_close(cfr[c[:,None],u[:,None],data_f], restored)
        self.assertEqual(drop_fingerprint(ch), fingerprint)
        self.assertEqual(ch.beamspace_links(c[:0],u[:0],bands[:0],beams[:0],slot).shape,(0,2,4,16,4))


if __name__ == "__main__":
    unittest.main()
