"""All-ray, four-port handheld to 256-port dual-polarized planar array channel."""

import torch

from .r19_channel import R19Channel, WIDTHS


class R19ExactChannel(R19Channel):
    """Retain the full Doppler, delays and Jones fields on *every* link.

    A plane ray has one spatial phase progression across the 128 BS locations
    and a separate complex field at the reference location for each BS
    polarization and UE port. These factors reproduce the 256×4 ray matrix.
    Store both in complex64. No beam, ray or interference source is discarded.
    """

    @torch.inference_mode()
    def __init__(self, seed, device="cpu", subband_prbs=WIDTHS, doppler_groups=1, *,
                 users_per_sector=5, outdoor_only=False, outdoor_mixed_speeds=False):
        super().__init__(seed, device, subband_prbs, doppler_groups=doppler_groups,
                         users_per_sector=users_per_sector, outdoor_only=outdoor_only,
                         outdoor_mixed_speeds=outdoor_mixed_speeds)
        self._direct = self._bank[:, :, :, -1].contiguous()
        self._direct_omega = self._omega[..., -1].contiguous()
        del self._bank, self._omega
        self.meta.update(time_evolution="all native Sionna rays, individual exact Doppler on every link",
                         diffuse_storage="complex64 reference-port Jones fields and common array steering",
                         doppler_diffuse_groups=None)

    def _keep_exact_rays(self, cells, users, hp, fw, omega, delays, los_delays):
        # Input [UE,sector,ray,256*4]; physical locations are contiguous
        # within each polarization in Sionna PanelArray.ant_pos.
        h = hp.unflatten(-1, (2,128,4))
        ref = h[:, :, :, :, 0, :]
        if not hasattr(self, "_steer"):
            n = hp.shape[2]
            shape = (21, self.users, n)
            tensor = dict(dtype=hp.dtype, device=self.device)
            self._steer = torch.empty((*shape,128),**tensor)
            self._fields = torch.empty((*shape,8),**tensor)
            self._freq = torch.empty((*shape,len(self.subband_prbs)),**tensor)
            self._doppler = torch.empty(shape,device=self.device)
            self._delays = torch.empty_like(self._doppler)
            self._los_delays = torch.empty(shape[:2],device=self.device)
        # Use the strongest nonzero reference entry to recover relative
        # phases accurately in deeply attenuated and cross-polarized rays.
        ref = ref.flatten(-2)
        best = ref.abs().argmax(-1)
        u, c, q = torch.meshgrid(*(torch.arange(n,device=self.device) for n in best.shape), indexing="ij")
        picked = h[u,c,q,best//4,:,best%4]
        amplitude = ref.gather(-1,best[...,None])
        steer = picked / torch.where(amplitude != 0, amplitude, 1.)
        self._steer[cells,users] = steer.transpose(0,1)
        self._fields[cells,users] = ref.transpose(0,1)
        self._freq[cells,users] = fw.permute(1,0,3,2)
        self._doppler[cells,users] = omega.transpose(0,1)
        self._delays[cells,users] = delays.transpose(0,1)
        self._los_delays[cells,users] = los_delays.T

    def home(self, slot):
        if self._home_slot != slot:
            phase = torch.polar(torch.ones_like(self._home_omega), self._home_omega * (slot * .0005))
            nlos = (self._home_freq * phase[:, None]) @ self._home_rays
            omega = self._direct_omega[self.serving, self._uids]
            direct = self._direct[self.serving, self._uids]
            los = direct * torch.polar(torch.ones_like(omega), omega * (slot * .0005))[:, None, None]
            self._home_cache = (nlos + los).unflatten(-1, (256, 4))
            self._home_slot = slot
        return self._home_cache

    @torch.inference_mode()
    def links(self, sectors, users, bands, slot):
        """Sparse query, with paired subband frequencies evaluated in one GEMM."""
        cs, us, bs = torch.broadcast_tensors(*(torch.as_tensor(v, device=self.device).long()
                                               for v in (sectors, users, bands)))
        if self._cached_slot == slot:
            return self._cached[cs,us,bs]
        if (cs == self.serving[us]).all():
            return self.home(slot)[us,bs]
        pairs = (len(self.subband_prbs) + 1) // 2
        ids, inverse = torch.unique(((cs*self.users+us)*pairs+bs//2).flatten(), return_inverse=True)
        values = []
        for keys in ids.split(96):
            uc, group = keys//pairs, keys%pairs
            c, u = uc//self.users, uc%self.users
            b = (group[:,None]*2 + torch.arange(2, device=self.device)).clamp_max(len(self.subband_prbs)-1)
            omega = self._doppler[c,u]
            phase = torch.polar(torch.ones_like(omega), omega * (slot*.0005))
            freq = self._freq[c[:,None],u[:,None],:,b]
            evolution = (freq * phase[:,None]).transpose(1,2)
            field = self._fields[c,u]
            tx = (evolution[...,None] * field[:,:,None]).flatten(-2)
            steering = self._steer[c,u].transpose(-1,-2)
            h = (steering @ tx).unflatten(-1, (2,2,4)).permute(0,2,3,1,4).flatten(2,3)
            w = self._direct_omega[c,u]
            los = self._direct[c[:,None],u[:,None],b].unflatten(-1,(256,4))
            h += torch.polar(torch.ones_like(w),w*(slot*.0005))[:,None,None,None] * los
            values.append(h)
        return torch.cat(values, dim=0)[inverse, bs.flatten()%2].reshape(*cs.shape,256,4)

    def _prepare_beamspace(self):
        if hasattr(self, "_beam_rows"):
            return
        # Each native far-field ray is separable on the rectangular panel.
        # Two small 1-D transforms provide any selected 2-D DFT bin and
        # keep the original element-domain ray bank bit-identical.
        shape = self._steer.shape[:-1]
        self._beam_rows = self._steer.new_empty((*shape,8))
        self._beam_cols = self._steer.new_empty((*shape,16))
        panel = self._steer.flatten(0,1).unflatten(-1,(8,16))
        rows, cols = self._beam_rows.flatten(0,1), self._beam_cols.flatten(0,1)
        for start in range(0,len(panel),64):
            block = slice(start,start+64)
            rows[block] = torch.fft.fft(panel[block,...,:,0].contiguous(),norm="ortho")
            transformed = torch.fft.fft(panel[block,...,0,:].contiguous(),norm="ortho")
            # Steering was normalized at antenna zero. Remove the residual
            # reference factor once, guarding the all-zero padded rays.
            origin = panel[block,...,0,0]
            cols[block] = transformed / torch.where(origin.abs()>0.,origin,1.)[...,None]
        los = self._direct[:, :, 0].unflatten(-1, (2, 8, 16, 4))
        self._beam_direct = torch.fft.fft2(los, dim=(-3,-2), norm="ortho").flatten(-3,-2)
        angle = -2 * torch.pi * self._los_delays[..., None] * (self.center_hz - self.center_hz[0])
        self._los_frequency = torch.polar(torch.ones_like(angle), angle)
        self._beam_frequency = torch.arange(2, device=self.device)
        self._prb_step = torch.polar(torch.ones_like(self._delays), -2*torch.pi*360000.*self._delays)
        self._los_prb_step = torch.polar(torch.ones_like(self._los_delays), -2*torch.pi*360000.*self._los_delays)

    @staticmethod
    def _pilot_frequencies(center, step):
        return torch.stack((center * step.conj()[:, None], center, center * step[:, None]), dim=2)

    def _selected_beams(self, cells, users, directions):
        rows = self._beam_rows[cells[:, None], users[:, None], :, directions//16]
        cols = self._beam_cols[cells[:, None], users[:, None], :, directions%16]
        index = directions[:, None, :, None].expand(-1, 2, -1, 4)
        direct = self._beam_direct[cells, users].gather(2, index).flatten(1, 2)
        return rows * cols, direct

    @torch.inference_mode()
    def srs_prb_links(self, cells, users, bands, slot):
        """Element-domain CFR [link, 2 frequency groups, 3 adjacent PRBs, 256, 4].

        Each three-PRB window is centered on the lower central PRB of its
        PUSCH frequency group, in increasing frequency order. The full-band
        SRS plan covers these windows at their absolute carrier PRBs. The caller
        can request the same UE at multiple receivers for pilot contamination.
        """
        c, u, b = (torch.as_tensor(x, device=self.device, dtype=torch.long)
                   for x in (cells, users, bands))
        widths = self.subband_prbs
        if len(widths) % 2 or min(widths) < 3:
            raise ValueError("SRS needs two frequency groups per band and at least three PRBs in each")
        if c.ndim != 1 or u.shape != c.shape or b.shape != c.shape:
            raise ValueError("provide one receiver cell, sounding UE and scheduling band per link")
        group = torch.arange(2, device=self.device)
        t = slot * .0005
        out = self._fields.new_empty((len(c), 2, 3, 256, 4))
        for i in range(0, len(c), 96):
            block = slice(i, i + 96)
            cell, user = c[block], u[block]
            f = 2 * b[block, None] + group
            phase = self._doppler[cell, user] * t
            data = self._freq[cell[:, None], user[:, None], :, f] * torch.polar(
                torch.ones_like(phase), phase)[:, None]
            angle = -2 * torch.pi * 360000. * self._delays[cell,user]
            step = torch.polar(torch.ones_like(angle), angle)
            los_angle = -2 * torch.pi * 360000. * self._los_delays[cell,user,None]
            los_step = torch.polar(torch.ones_like(los_angle), los_angle)
            steering = self._steer[cell,user].transpose(-1,-2)
            freq = self._pilot_frequencies(data, step)
            fields = self._fields[cell, user]
            tx = (freq.flatten(1, 2).transpose(1, 2)[..., None] * fields[:, :, None]).flatten(-2)
            h = (steering @ tx).unflatten(-1, (2, 3, 2, 4)).permute(0, 2, 3, 4, 1, 5)
            los_time = self._direct_omega[cell, user] * t
            rotation = torch.polar(torch.ones_like(los_time), los_time)[:, None, None].expand(-1, 2, 1)
            los_freq = self._pilot_frequencies(rotation, los_step)
            direct = self._direct[cell[:, None], user[:, None], f].unflatten(-1, (2, 128, 4))
            h = h + los_freq[..., None, None] * direct[:, :, None]
            out[block] = h.flatten(-3, -2)
        return out

    @torch.inference_mode()
    def beamspace_links(self, cells, users, bands, directions, slot, *, data_symbol=None, data_only=False):
        """Selected DFT beams, [link, 2 frequency groups, 4 tones, 16 beam ports, 4 TX].

        Tone order is data center, then the centers of the three PRBs around
        the representative pilot PRB. Directions index FFT bins of the 8×16
        panel, with the eight selected bins for polarization 0 preceding the
        same eight for polarization 1. When data_symbol is set, data is
        evaluated at that symbol center and the pilot centers at symbol 2.
        A vector selects a data symbol per link. data_only returns just that
        first tone. Use beamspace_dmrs for received per-RE pilot samples.
        """
        c, u, b, ids = (torch.as_tensor(x, device=self.device, dtype=torch.long)
                        for x in (cells, users, bands, directions))
        if c.ndim != 1 or u.shape != c.shape or b.shape != c.shape or ids.shape != (len(c),8):
            raise ValueError("provide one cell, user, scheduling band and eight beam directions per link")
        if len(self.subband_prbs) % 2:
            raise ValueError("each scheduling band must have two frequency groups")
        self._prepare_beamspace()
        physical_pilots = data_symbol is not None
        if data_only and not physical_pilots:
            raise ValueError("data_only requires a data symbol")
        if physical_pilots:
            symbols = torch.as_tensor(data_symbol, device=self.device)
            if (symbols.shape not in (torch.Size([]), c.shape) or symbols.is_floating_point()
                    or symbols.is_complex() or symbols.dtype == torch.bool or ((symbols < 0) | (symbols >= 14)).any()):
                raise ValueError("provide a normal-CP symbol from 0 through 13 per link")
            # Relative phase from DMRS (symbol 2), avoiding subtraction at large absolute times.
            delta_time = ((symbols.expand_as(c) - 2) * (.0005 / 14))[:, None]
        tones = 1 if data_only else 4
        out = self._fields.new_empty((len(c),2,tones,16,4))
        pilot_time = (slot + (2.5/14 if physical_pilots else 0.)) * .0005

        def tones_for(center, omega, step, block):
            angle = omega * pilot_time
            pilot_center = center * torch.polar(torch.ones_like(angle),angle)[:,None,:]
            if not physical_pilots:
                pilots = self._pilot_frequencies(pilot_center, step)
                return torch.cat((pilot_center[:,:,None], pilots), dim=2)
            delta = omega * delta_time[block]
            data = pilot_center * torch.polar(torch.ones_like(delta),delta)[:,None,:]
            if data_only:
                return data[:,:,None]
            pilots = self._pilot_frequencies(pilot_center, step)
            return torch.cat((data[:,:,None], pilots), dim=2)

        for i in range(0,len(c),128):
            block = slice(i,i+128)
            cell, user, band, beams = c[block], u[block], b[block], ids[block]
            f = band[:,None]*2 + self._beam_frequency
            center = self._freq[cell[:,None],user[:,None],:,f]
            freq = tones_for(center,self._doppler[cell,user],self._prb_step[cell,user],block)
            tx = (freq.flatten(1,2).transpose(1,2)[...,None] * self._fields[cell,user][:,:,None,:]).flatten(-2)
            steering, los = self._selected_beams(cell, user, beams)
            h = (steering @ tx).unflatten(-1,(2,tones,2,4)).permute(0,2,3,4,1,5).flatten(3,4)
            los_freq = tones_for(self._los_frequency[cell[:,None],user[:,None],f][...,None],
                                 self._direct_omega[cell,user,None], self._los_prb_step[cell,user,None], block)
            out[block] = h + los[:,None,None] * los_freq[...,None]
        return out

    @torch.inference_mode()
    def beamspace_dmrs(self, cells, users, bands, directions, slot, pilots, *, symbol=2):
        """Propagate precoded pilots [link, half, PRB, TX port, RE] at a DMRS symbol.

        Return received samples [link, half, PRB, beam port, RE]. Apply each
        ray's delay, including serving-referenced timing, at every RE. Contract
        with the transmitted pilots before summing the rays in beamspace.
        """
        c, u, b, ids = (torch.as_tensor(x, device=self.device, dtype=torch.long)
                        for x in (cells, users, bands, directions))
        if (c.ndim != 1 or u.shape != c.shape or b.shape != c.shape or ids.shape != (len(c), 8)
                or pilots.shape not in ((len(c), 2, 1, 4, 12), (len(c), 2, 3, 4, 12))):
            raise ValueError("provide one cell, UE, band, set of eight directions and pilot grid per link")
        self._prepare_beamspace()
        if symbol not in (2, 3):
            raise ValueError("Type-A DMRS is on symbol 2 or 3")
        t = (slot + (symbol + .5)/14) * .0005
        prbs = pilots.size(2)
        tones = 12 * prbs
        offset_hz = (torch.arange(tones, device=self.device, dtype=self._delays.dtype) - (tones-1)/2) * 30000.
        out = pilots.new_empty((len(c), 2, prbs, 16, 12))
        for i in range(0, len(c), 48):
            block = slice(i, i+48)
            cell, user = c[block], u[block]
            f = 2*b[block, None] + self._beam_frequency
            tx = pilots[block].transpose(-3, -2).flatten(-2)
            phase = (self._doppler[cell, user, :, None] * t
                     - 2*torch.pi * self._delays[cell, user, :, None] * offset_hz)
            center = self._freq[cell[:, None], user[:, None], :, f]
            evolution = center[..., None] * torch.polar(torch.ones_like(phase), phase)[:, None]
            fields = self._fields[cell, user].unflatten(-1, (2, 4)).transpose(1, 2)
            emission = fields[:, :, None] @ tx[:, None]
            steering, direct = self._selected_beams(cell, user, ids[block])
            received = (steering[:, None, None] @ (emission * evolution[:, None])).transpose(1, 2).flatten(2, 3)

            los_phase = (self._direct_omega[cell, user, None] * t
                         - 2*torch.pi * self._los_delays[cell, user, None] * offset_hz)
            los_rotation = self._los_frequency[cell[:, None], user[:, None], f, None] * torch.polar(
                torch.ones_like(los_phase), los_phase)[:, None]
            received += (direct[:, None] @ tx) * los_rotation[:, :, None]
            out[block] = received.unflatten(-1, (prbs, 12)).transpose(-3, -2)
        return out

    @torch.inference_mode()
    def cfr(self, slot, band=None):
        if self._cached_slot == slot:
            return self._cached if band is None else self._cached[:,:,band]
        if band is not None:
            return self.links(self._cells[:,None],self._uids[None],band,slot)
        self._cached = self.links(self._cells[:,None,None],self._uids[None,:,None],self._bands[None,None],slot)
        self._cached_slot = slot
        return self._cached

    @torch.inference_mode()
    def srs_projected_links(self, cells, users, frequency_hz, pilots, projection, symbol_slot):
        """Project full-comb received pilots before summing rays over antenna ports.

        pilots[link,tone,4] includes transmissions overlapping this receive
        window. projection[link,tone,statistic] uses only the known local SRS.
        Linear contraction gives exactly H(f)X(f) projected over all tones,
        without materializing the full [link,tone,256,4] channel.
        """
        c, u = (torch.as_tensor(v, dtype=torch.long, device=self.device) for v in (cells, users))
        freq = torch.as_tensor(frequency_hz, dtype=torch.float32, device=self.device)
        result = pilots.new_empty((len(c), 256, projection.shape[-1]))
        t = symbol_slot * .0005
        for i in range(0, len(c), 12):
            block = slice(i, i + 12)
            cell, user = c[block], u[block]
            phase = (self._doppler[cell, user, :, None] * t
                     - (2 * torch.pi * self._delays[cell, user, :, None]) * freq)
            evolution = torch.polar(torch.ones_like(phase), phase)
            fields = self._fields[cell, user].unflatten(-1, (2, 4)).permute(0, 2, 1, 3)
            emitted = fields @ pilots[block, None].transpose(-2, -1)
            compressed = (emitted * evolution[:, None]) @ projection[block, None]
            steering = self._steer[cell, user].transpose(-1, -2)
            received = (steering[:, None] @ compressed).flatten(1, 2)
            # _direct[...,0] includes the LOS phase at the first stored center.
            los_phase = (self._direct_omega[cell, user, None] * t
                         - (2 * torch.pi * self._los_delays[cell, user, None]) * (freq - self.center_hz[0]))
            los = torch.polar(torch.ones_like(los_phase), los_phase)
            los_symbols = (pilots[block] * los[..., None]).transpose(-1, -2) @ projection[block]
            result[block] = received + self._direct[cell, user, 0].unflatten(-1, (256, 4)) @ los_symbols
        return result

