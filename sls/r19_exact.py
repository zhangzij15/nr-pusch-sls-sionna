"""All-ray, four-port handheld to dual-polarized planar array channel."""

import numpy as np
import torch

from .r19_channel import R19Channel, WIDTHS


def _key_to_cpu(key):
    if torch.is_tensor(key):
        return key if key.device.type == "cpu" else key.cpu()
    if isinstance(key, tuple):
        return tuple(_key_to_cpu(k) for k in key)
    if isinstance(key, list):
        return [_key_to_cpu(k) for k in key]
    return key


def _as_cpu_long(x):
    if torch.is_tensor(x):
        return x.to(device="cpu", dtype=torch.long)
    return torch.as_tensor(x, device="cpu", dtype=torch.long)


def _as_cpu_int64_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.int64, copy=False)
    return np.asarray(x, dtype=np.int64)


class _PinnedOffloadProxy:
    """Read-only proxy over a pinned CPU tensor that transfers indexed slices to target_device."""

    __slots__ = ("_cpu", "_device")

    def __init__(self, cpu_tensor, target_device):
        self._cpu = cpu_tensor
        self._device = target_device

    @property
    def shape(self):
        return self._cpu.shape

    @property
    def dtype(self):
        return self._cpu.dtype

    @property
    def ndim(self):
        return self._cpu.ndim

    @property
    def device(self):
        return self._cpu.device

    def size(self, *args):
        return self._cpu.size(*args)

    def numel(self):
        return self._cpu.numel()

    def is_pinned(self):
        return self._cpu.is_pinned()

    def __len__(self):
        return len(self._cpu)

    def __getitem__(self, key):
        return self._cpu[_key_to_cpu(key)].to(self._device, non_blocking=True)


class R19ExactChannel(R19Channel):
    """Retain the full Doppler, delays and Jones fields on *every* link.

    A plane ray has one spatial phase progression across the BS element locations
    and a separate complex field at the reference location for each BS
    polarization and UE port. These factors reproduce the R×4 ray matrix.
    Store both in complex64. No beam, ray or interference source is discarded.
    """

    @torch.inference_mode()
    def __init__(self, seed, device="cpu", subband_prbs=WIDTHS, doppler_groups=1, *,
                 users_per_sector=5, outdoor_only=False, outdoor_mixed_speeds=False, num_rx_ant=256):
        super().__init__(seed, device, subband_prbs, doppler_groups=doppler_groups,
                         users_per_sector=users_per_sector, outdoor_only=outdoor_only,
                         outdoor_mixed_speeds=outdoor_mixed_speeds, keep_diffuse_bank=False, num_rx_ant=num_rx_ant)
        self._beam_frequency = torch.arange(2, device=self.device)
        self._home_direct_omega = self._direct_omega[self.serving, self._uids].contiguous()
        if self.device.type == "cuda":
            self._home_direct_cpu = self._direct_cpu[self._serving_cpu, self._uids_cpu].contiguous().pin_memory()
            self._direct = _PinnedOffloadProxy(self._direct_cpu, self.device)
            self._steer = _PinnedOffloadProxy(self._steer_cpu, self.device)
            torch.cuda.empty_cache()
        else:
            self._home_direct_cpu = self._direct_cpu[self.serving, self._uids].contiguous()
            self._direct = self._direct_cpu
            self._steer = self._steer_cpu
        self.meta.update(time_evolution="all native Sionna rays, individual exact Doppler on every link",
                         diffuse_storage="complex64 reference-port Jones fields and common array steering",
                         doppler_diffuse_groups=None)

    @property
    def _freq(self):
        return self._freq_br.transpose(-1, -2)

    def _keep_exact_rays(self, cells, users, hp, fw, omega, delays, los_delays):
        # Input [UE,sector,ray,R*4]; physical locations are contiguous
        # within each polarization in Sionna PanelArray.ant_pos.
        h = hp.unflatten(-1, (2, self.num_directions, 4))
        ref = h[:, :, :, :, 0, :]
        if not hasattr(self, "_steer_cpu"):
            n = hp.shape[2]
            shape = (21, self.users, n)
            tensor = dict(dtype=hp.dtype, device=self.device)
            if self.device.type == "cuda":
                self._steer_cpu = torch.empty((*shape, self.num_directions), dtype=hp.dtype, device="cpu", pin_memory=True)
            else:
                self._steer_cpu = torch.empty((*shape, self.num_directions), **tensor)
            self._fields = torch.empty((*shape, 8), **tensor)
            self._freq_br = torch.empty((21, self.users, len(self.subband_prbs), n), **tensor)
            self._doppler = torch.empty(shape, device=self.device)
            self._delays = torch.empty_like(self._doppler)
            self._los_delays = torch.empty(shape[:2], device=self.device)
        # Use the strongest nonzero reference entry to recover relative
        # phases accurately in deeply attenuated and cross-polarized rays.
        ref = ref.flatten(-2)
        best = ref.abs().argmax(-1)
        u, c, q = torch.meshgrid(*(torch.arange(n, device=self.device) for n in best.shape), indexing="ij")
        picked = h[u, c, q, best // 4, :, best % 4]
        amplitude = ref.gather(-1, best[..., None])
        steer = picked / torch.where(amplitude != 0, amplitude, 1.)
        if self.device.type == "cuda":
            self._steer_cpu[cells, users].copy_(steer.transpose(0, 1).contiguous())
        else:
            self._steer_cpu[cells, users] = steer.transpose(0, 1)
        self._fields[cells, users] = ref.transpose(0, 1)
        self._freq_br[cells, users] = fw.transpose(0, 1)
        self._doppler[cells, users] = omega.transpose(0, 1)
        self._delays[cells, users] = delays.transpose(0, 1)
        self._los_delays[cells, users] = los_delays.T

    def _compute_home(self, slot):
        t = slot * .0005
        los_phase = self._unit_polar(self._home_direct_omega * t)
        if self.device.type == "cuda":
            out = torch.empty((self.users, len(self.subband_prbs), self.num_rx_ant, 4), dtype=torch.complex64, device=self.device)
            for start in range(0, self.users, 32):
                sl = slice(start, start + 32)
                omega = self._home_omega[sl].to(self.device, non_blocking=True)
                freq = self._home_freq[sl].to(self.device, non_blocking=True)
                rays = self._home_rays[sl].to(self.device, non_blocking=True)
                direct = self._home_direct_cpu[sl].to(self.device, non_blocking=True)
                phase = self._unit_polar(omega * t)
                nlos = (freq * phase[:, None]) @ rays
                los = direct * los_phase[sl, None, None]
                out[sl] = (nlos + los).unflatten(-1, (self.num_rx_ant, 4))
            return out
        phase = self._unit_polar(self._home_omega * t)
        nlos = (self._home_freq * phase[:, None]) @ self._home_rays
        los = self._home_direct_cpu * los_phase[:, None, None]
        return (nlos + los).unflatten(-1, (self.num_rx_ant, 4))

    @staticmethod
    def _normalize_indices(indices, sizes):
        normalized = []
        oob = None
        for idx, size in zip(indices, sizes):
            norm = torch.where(idx < 0, idx + size, idx)
            bad = (norm < 0) | (norm >= size)
            oob = bad if oob is None else (oob | bad)
            normalized.append(norm)
        if bool(oob.any()):
            raise IndexError("channel index out of bounds")
        return tuple(normalized)

    def _compute_home_sparse(self, us, bs, slot, *, _normalized=False):
        n_bands = len(self.subband_prbs)
        if not _normalized:
            us, bs = self._normalize_indices((us, bs), (self.users, n_bands))
        flat_u = us.flatten()
        flat_b = bs.flatten()
        uniq_ub, inv_ub = torch.unique(flat_u * n_bands + flat_b, return_inverse=True)
        if uniq_ub.numel() * 2 >= self.users * n_bands:
            return self.home(slot)[us, bs]
        uniq_u = uniq_ub // n_bands
        uniq_b = uniq_ub % n_bands
        u_vals, counts = torch.unique_consecutive(uniq_u, return_counts=True)
        t = slot * .0005
        is_cuda = self.device.type == "cuda"
        if bool((counts == counts[0]).all()):
            k = int(counts[0].item())
            b_mat = uniq_b.reshape(len(u_vals), k)
            out = self._fields.new_empty((len(u_vals), k, self.num_rx_ant, 4))
            u_vals_cpu = u_vals.cpu() if is_cuda else u_vals
            b_mat_cpu = b_mat.cpu() if is_cuda else b_mat
            for start in range(0, len(u_vals), 32):
                sl = slice(start, start + 32)
                u_blk = u_vals[sl]
                u_c = u_vals_cpu[sl]
                b_c = b_mat_cpu[sl]
                omega = self._home_omega[u_c]
                freq = self._home_freq[u_c[:, None], b_c]
                rays = self._home_rays[u_c]
                direct = self._home_direct_cpu[u_c[:, None], b_c]
                if is_cuda:
                    omega = omega.to(self.device, non_blocking=True)
                    freq = freq.to(self.device, non_blocking=True)
                    rays = rays.to(self.device, non_blocking=True)
                    direct = direct.to(self.device, non_blocking=True)
                phase = self._unit_polar(omega * t)
                nlos = (freq * phase[:, None]) @ rays
                los_phase = self._unit_polar(self._home_direct_omega[u_blk] * t)
                out[sl] = (nlos + direct * los_phase[:, None, None]).unflatten(-1, (self.num_rx_ant, 4))
            return out.flatten(0, 1)[inv_ub].reshape(*us.shape, self.num_rx_ant, 4)
        # Ragged band counts per UE: compute all bands only for the requested UEs.
        unique_u, inv_u = torch.unique(flat_u, return_inverse=True)
        out = self._fields.new_empty((len(unique_u), n_bands, self.num_rx_ant, 4))
        u_cpu = unique_u.cpu() if is_cuda else unique_u
        for start in range(0, len(unique_u), 32):
            sl = slice(start, start + 32)
            u_blk = unique_u[sl]
            u_c = u_cpu[sl]
            omega = self._home_omega[u_c]
            freq = self._home_freq[u_c]
            rays = self._home_rays[u_c]
            direct = self._home_direct_cpu[u_c]
            if is_cuda:
                omega = omega.to(self.device, non_blocking=True)
                freq = freq.to(self.device, non_blocking=True)
                rays = rays.to(self.device, non_blocking=True)
                direct = direct.to(self.device, non_blocking=True)
            phase = self._unit_polar(omega * t)
            nlos = (freq * phase[:, None]) @ rays
            los_phase = self._unit_polar(self._home_direct_omega[u_blk] * t)
            out[sl] = (nlos + direct * los_phase[:, None, None]).unflatten(-1, (self.num_rx_ant, 4))
        return out[inv_u, flat_b].reshape(*us.shape, self.num_rx_ant, 4)

    def home(self, slot):
        if self._home_slot != slot:
            self._home_cache = self._compute_home(slot)
            self._home_slot = slot
        return self._home_cache

    @torch.inference_mode()
    def links(self, sectors, users, bands, slot):
        """Sparse query, with paired subband frequencies evaluated in one GEMM."""
        cs, us, bs = torch.broadcast_tensors(*(torch.as_tensor(v, device=self.device).long()
                                               for v in (sectors, users, bands)))
        if self._cached_slot == slot:
            return self._cached[cs, us, bs]
        if cs.numel() == 0:
            return self._fields.new_empty((*cs.shape, self.num_rx_ant, 4))
        cs, us, bs = self._normalize_indices((cs, us, bs), (21, self.users, len(self.subband_prbs)))
        if (cs == self.serving[us]).all():
            if self._home_slot == slot:
                return self._home_cache[us, bs]
            return self._compute_home_sparse(us, bs, slot, _normalized=True)
        pairs = (len(self.subband_prbs) + 1) // 2
        ids, inverse = torch.unique(((cs * self.users + us) * pairs + bs // 2).flatten(), return_inverse=True)
        values = []
        t = slot * .0005
        is_cuda = self.device.type == "cuda"
        for keys in ids.split(256):
            uc, group = keys // pairs, keys % pairs
            c, u = uc // self.users, uc % self.users
            b = (group[:, None] * 2 + self._beam_frequency).clamp_max(len(self.subband_prbs) - 1)
            omega = self._doppler[c, u]
            phase = self._unit_polar(omega * t)
            freq = self._freq_br[c[:, None], u[:, None], b]
            evolution = (freq * phase[:, None]).transpose(1, 2)
            field = self._fields[c, u]
            tx = (evolution[..., None] * field[:, :, None]).flatten(-2)
            if is_cuda:
                c_cpu, u_cpu, b_cpu = c.cpu(), u.cpu(), b.cpu()
                steering = self._steer_cpu[c_cpu, u_cpu].to(self.device, non_blocking=True).transpose(-1, -2)
                los = self._direct_cpu[c_cpu[:, None], u_cpu[:, None], b_cpu].to(
                    self.device, non_blocking=True).unflatten(-1, (self.num_rx_ant, 4))
            else:
                steering = self._steer_cpu[c, u].transpose(-1, -2)
                los = self._direct_cpu[c[:, None], u[:, None], b].unflatten(-1, (self.num_rx_ant, 4))
            h = (steering @ tx).unflatten(-1, (2, 2, 4)).permute(0, 2, 3, 1, 4).flatten(2, 3)
            w = self._direct_omega[c, u]
            h += self._unit_polar(w * t)[:, None, None, None] * los
            values.append(h)
        return torch.cat(values, dim=0)[inverse, bs.flatten() % 2].reshape(*cs.shape, self.num_rx_ant, 4)

    def _prepare_beamspace(self):
        if hasattr(self, "_beam_rows"):
            return
        # Each native far-field ray is separable on the rectangular panel.
        # Two small 1-D transforms provide any selected 2-D DFT bin and
        # keep the original element-domain ray bank bit-identical.
        n_sectors, n_users, n_rays = self._steer_cpu.shape[:-1]
        self._beam_rows = self._fields.new_empty((n_sectors, n_users, self.rx_cols, n_rays))
        self._beam_cols = self._fields.new_empty((n_sectors, n_users, self.rx_rows, n_rays))
        steer_flat = self._steer_cpu.flatten(0, 1)
        rows, cols = self._beam_rows.flatten(0, 1), self._beam_cols.flatten(0, 1)
        is_cuda = self.device.type == "cuda"
        for start in range(0, len(steer_flat), 512):
            block = slice(start, start + 512)
            chunk = steer_flat[block]
            if is_cuda:
                chunk = chunk.to(self.device, non_blocking=True)
            panel = chunk.unflatten(-1, (self.rx_cols, self.rx_rows))
            rows[block] = torch.fft.fft(panel[..., :, 0].contiguous(), norm="ortho").transpose(-1, -2)
            transformed = torch.fft.fft(panel[..., 0, :].contiguous(), norm="ortho")
            # Steering was normalized at antenna zero. Remove the residual
            # reference factor once, guarding the all-zero padded rays.
            origin = panel[..., 0, 0]
            cols[block] = (transformed / torch.where(origin.abs() > 0., origin, 1.)[..., None]).transpose(-1, -2)
        los = self._direct_cpu[:, :, 0]
        if is_cuda:
            los = los.to(self.device, non_blocking=True)
        los = los.unflatten(-1, (2, self.rx_cols, self.rx_rows, 4))
        self._beam_direct = torch.fft.fft2(los, dim=(-3, -2), norm="ortho").flatten(-3, -2)
        del los
        angle = -2 * torch.pi * self._los_delays[..., None] * (self.center_hz - self.center_hz[0])
        self._los_frequency = self._unit_polar(angle)
        self._prb_step = self._unit_polar(-2 * torch.pi * 360000. * self._delays)
        self._los_prb_step = self._unit_polar(-2 * torch.pi * 360000. * self._los_delays)
        if is_cuda:
            torch.cuda.empty_cache()

    @staticmethod
    def _pilot_frequencies(center, step):
        return torch.stack((center * step.conj()[:, None], center, center * step[:, None]), dim=2)

    def _selected_beams(self, cells, users, directions):
        rows = self._beam_rows[cells[:, None], users[:, None], directions // self.rx_rows]
        cols = self._beam_cols[cells[:, None], users[:, None], directions % self.rx_rows]
        index = directions[:, None, :, None].expand(-1, 2, -1, 4)
        direct = self._beam_direct[cells, users].gather(2, index).flatten(1, 2)
        return rows * cols, direct

    @torch.inference_mode()
    def srs_prb_links(self, cells, users, bands, slot):
        """Element-domain CFR [link, 2 frequency groups, 3 adjacent PRBs, R, 4].

        Each three-PRB window is centered on the lower central PRB of its
        PUSCH frequency group, in increasing frequency order. The full-band
        SRS plan covers these windows at their absolute carrier PRBs. The caller
        can request the same UE at multiple receivers for pilot contamination.
        """
        c_cpu = _as_cpu_long(cells)
        u_cpu = _as_cpu_long(users)
        b_cpu = _as_cpu_long(bands)
        c, u, b = (torch.as_tensor(x, device=self.device, dtype=torch.long)
                   for x in (cells, users, bands))
        widths = self.subband_prbs
        if len(widths) % 2 or min(widths) < 3:
            raise ValueError("SRS needs two frequency groups per band and at least three PRBs in each")
        if c.ndim != 1 or u.shape != c.shape or b.shape != c.shape:
            raise ValueError("provide one receiver cell, sounding UE and scheduling band per link")
        group = self._beam_frequency
        group_cpu = torch.arange(2, dtype=torch.long)
        t = slot * .0005
        out = self._fields.new_empty((len(c), 2, 3, self.num_rx_ant, 4))
        is_cuda = self.device.type == "cuda"
        for i in range(0, len(c), 96):
            block = slice(i, i + 96)
            cell, user = c[block], u[block]
            f = 2 * b[block, None] + group
            phase = self._doppler[cell, user] * t
            data = self._freq_br[cell[:, None], user[:, None], f] * self._unit_polar(phase)[:, None]
            angle = -2 * torch.pi * 360000. * self._delays[cell, user]
            step = self._unit_polar(angle)
            los_angle = -2 * torch.pi * 360000. * self._los_delays[cell, user, None]
            los_step = self._unit_polar(los_angle)
            if is_cuda:
                cc, uc = c_cpu[block], u_cpu[block]
                fc = 2 * b_cpu[block, None] + group_cpu
                steering = self._steer_cpu[cc, uc].to(self.device, non_blocking=True).transpose(-1, -2)
                direct = self._direct_cpu[cc[:, None], uc[:, None], fc].to(
                    self.device, non_blocking=True).unflatten(-1, (2, self.num_directions, 4))
            else:
                steering = self._steer_cpu[cell, user].transpose(-1, -2)
                direct = self._direct_cpu[cell[:, None], user[:, None], f].unflatten(-1, (2, self.num_directions, 4))
            freq = self._pilot_frequencies(data, step)
            fields = self._fields[cell, user]
            tx = (freq.flatten(1, 2).transpose(1, 2)[..., None] * fields[:, :, None]).flatten(-2)
            h = (steering @ tx).unflatten(-1, (2, 3, 2, 4)).permute(0, 2, 3, 4, 1, 5)
            los_time = self._direct_omega[cell, user] * t
            rotation = self._unit_polar(los_time)[:, None, None].expand(-1, 2, 1)
            los_freq = self._pilot_frequencies(rotation, los_step)
            h = h + los_freq[..., None, None] * direct[:, :, None]
            out[block] = h.flatten(-3, -2)
        return out

    def _validate_data_symbol(self, data_symbol, n_links):
        if torch.is_tensor(data_symbol):
            if (data_symbol.shape not in (torch.Size([]), torch.Size([n_links]))
                    or data_symbol.is_floating_point() or data_symbol.is_complex()
                    or data_symbol.dtype == torch.bool):
                raise ValueError("provide a normal-CP symbol from 0 through 13 per link")
            if data_symbol.device.type == "cpu":
                if ((data_symbol < 0) | (data_symbol >= 14)).any():
                    raise ValueError("provide a normal-CP symbol from 0 through 13 per link")
                return data_symbol.to(device=self.device, dtype=torch.long)
            symbols = data_symbol.to(device=self.device, dtype=torch.long)
            if ((symbols < 0) | (symbols >= 14)).any():
                raise ValueError("provide a normal-CP symbol from 0 through 13 per link")
            return symbols
        if isinstance(data_symbol, (bool, np.bool_)):
            raise ValueError("provide a normal-CP symbol from 0 through 13 per link")
        if isinstance(data_symbol, (int, np.integer)):
            val = int(data_symbol)
            if not 0 <= val < 14:
                raise ValueError("provide a normal-CP symbol from 0 through 13 per link")
            return torch.as_tensor(val, device=self.device, dtype=torch.long)
        arr = np.asarray(data_symbol)
        if arr.shape not in ((), (n_links,)) or arr.dtype.kind not in "iu" or ((arr < 0) | (arr >= 14)).any():
            raise ValueError("provide a normal-CP symbol from 0 through 13 per link")
        return torch.as_tensor(arr, device=self.device, dtype=torch.long)

    @torch.inference_mode()
    def beamspace_links(self, cells, users, bands, directions, slot, *, data_symbol=None, data_only=False):
        """Selected DFT beams, [link, 2 frequency groups, 4 tones, 16 beam ports, 4 TX].

        Tone order is data center, then the centers of the three PRBs around
        the representative pilot PRB. Directions index FFT bins of the spatial
        panel, with the eight selected bins for polarization 0 preceding the
        same eight for polarization 1. When data_symbol is set, data is
        evaluated at that symbol center and the pilot centers at symbol 2.
        A vector selects a data symbol per link. data_only returns just that
        first tone. Use beamspace_dmrs for received per-RE pilot samples.
        """
        c, u, b, ids = (torch.as_tensor(x, device=self.device, dtype=torch.long)
                        for x in (cells, users, bands, directions))
        if c.ndim != 1 or u.shape != c.shape or b.shape != c.shape or ids.shape != (len(c), 8):
            raise ValueError("provide one cell, user, scheduling band and eight beam directions per link")
        if len(self.subband_prbs) % 2:
            raise ValueError("each scheduling band must have two frequency groups")
        self._prepare_beamspace()
        physical_pilots = data_symbol is not None
        if data_only and not physical_pilots:
            raise ValueError("data_only requires a data symbol")
        if physical_pilots:
            symbols = self._validate_data_symbol(data_symbol, len(c))
            # Relative phase from DMRS (symbol 2), avoiding subtraction at large absolute times.
            delta_time = ((symbols.expand_as(c) - 2) * (.0005 / 14))[:, None]
        tones = 1 if data_only else 4
        out = self._fields.new_empty((len(c), 2, tones, 16, 4))
        pilot_time = (slot + (2.5 / 14 if physical_pilots else 0.)) * .0005

        def tones_for(center, omega, step, block):
            angle = omega * pilot_time
            pilot_center = center * self._unit_polar(angle)[:, None, :]
            if not physical_pilots:
                pilots = self._pilot_frequencies(pilot_center, step)
                return torch.cat((pilot_center[:, :, None], pilots), dim=2)
            delta = omega * delta_time[block]
            data = pilot_center * self._unit_polar(delta)[:, None, :]
            if data_only:
                return data[:, :, None]
            pilots = self._pilot_frequencies(pilot_center, step)
            return torch.cat((data[:, :, None], pilots), dim=2)

        for i in range(0, len(c), 512):
            block = slice(i, i + 512)
            cell, user, band, beams = c[block], u[block], b[block], ids[block]
            f = band[:, None] * 2 + self._beam_frequency
            center = self._freq_br[cell[:, None], user[:, None], f]
            freq = tones_for(center, self._doppler[cell, user], self._prb_step[cell, user], block)
            tx = (freq.flatten(1, 2).transpose(1, 2)[..., None] * self._fields[cell, user][:, :, None, :]).flatten(-2)
            steering, los = self._selected_beams(cell, user, beams)
            h = (steering @ tx).unflatten(-1, (2, tones, 2, 4)).permute(0, 2, 3, 4, 1, 5).flatten(3, 4)
            los_freq = tones_for(self._los_frequency[cell[:, None], user[:, None], f][..., None],
                                 self._direct_omega[cell, user, None], self._los_prb_step[cell, user, None], block)
            out[block] = h + los[:, None, None] * los_freq[..., None]
        return out

    @staticmethod
    def _detect_active_comb(pilots, active_comb):
        if active_comb is not None:
            return _as_cpu_int64_np(active_comb)
        even_nz = (pilots[..., 0::2] != 0).any(dim=(1, 2, 3, 4))
        odd_nz = (pilots[..., 1::2] != 0).any(dim=(1, 2, 3, 4))
        flags = torch.stack((even_nz, odd_nz), dim=0).cpu().numpy()
        return np.where(flags[0] & flags[1], 2, np.where(flags[0], 0, np.where(flags[1], 1, -1)))

    def _dmrs_re_phases(self, delays, comb_code, *, parity_grouped=False):
        """Build single-PRB DMRS RE frequency phases via 1 polar call + complex multiplications.

        Returns [..., 6] (comb 0 or 1) or [..., 12] (comb 2) in natural RE order,
        or [..., 2, 3] (parity even/odd x 3 REs) when parity_grouped=True for comb 0 or 1.
        """
        q1 = self._unit_polar((-2.0 * torch.pi * 15000.0) * delays)
        s30 = q1 * q1
        s60 = s30 * s30
        s60c = s60.conj()
        if comb_code == 0:
            p2 = q1 * s60
            p4 = p2 * s60
            m1 = q1 * s60c
            m3 = m1 * s60c
            m5 = m3 * s60c
            if parity_grouped:
                return torch.stack((m5, m1, p2, m3, q1, p4), dim=-1).unflatten(-1, (2, 3))
            return torch.stack((m5, m3, m1, q1, p2, p4), dim=-1)
        if comb_code == 1:
            q1c = q1.conj()
            p1 = q1c * s60
            p3 = p1 * s60
            p5 = p3 * s60
            m2 = q1c * s60c
            m4 = m2 * s60c
            if parity_grouped:
                return torch.stack((m4, q1c, p3, m2, p1, p5), dim=-1).unflatten(-1, (2, 3))
            return torch.stack((m4, m2, q1c, p1, p3, p5), dim=-1)
        q1c = q1.conj()
        p2 = q1 * s60
        p4 = p2 * s60
        m1 = q1 * s60c
        m3 = m1 * s60c
        m5 = m3 * s60c
        p1 = q1c * s60
        p3 = p1 * s60
        p5 = p3 * s60
        m2 = q1c * s60c
        m4 = m2 * s60c
        if parity_grouped:
            return (
                torch.stack((m5, m1, p2, m3, q1, p4), dim=-1).unflatten(-1, (2, 3)),
                torch.stack((m4, q1c, p3, m2, p1, p5), dim=-1).unflatten(-1, (2, 3)),
            )
        return torch.stack((m5, m4, m3, m2, m1, q1c, q1, p1, p2, p3, p4, p5), dim=-1)

    @torch.inference_mode()
    def beamspace_dmrs(self, cells, users, bands, directions, slot, pilots, *, symbol=2, active_comb=None):
        """Propagate precoded pilots [link, half, PRB, TX port, RE] at DMRS symbol(s).

        Return received samples [link, half, PRB, beam port, RE]. Apply each
        ray's delay, including serving-referenced timing, at every RE. Contract
        with the transmitted pilots before summing the rays in beamspace.
        Supports symbol=2, symbol=3, or fused symbol=(2, 3) with 24 REs.
        """
        c, u, b, ids = (torch.as_tensor(x, device=self.device, dtype=torch.long)
                        for x in (cells, users, bands, directions))
        if isinstance(symbol, (tuple, list)):
            if any(isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, np.integer)) for s in symbol):
                raise ValueError("Type-A DMRS is on symbol 2 or 3")
            sym_tuple = tuple(int(s) for s in symbol)
            if sym_tuple != (2, 3):
                raise ValueError("Type-A DMRS is on symbol 2 or 3")
        else:
            if (isinstance(symbol, (bool, np.bool_)) or not isinstance(symbol, (int, np.integer))
                    or int(symbol) not in (2, 3)):
                raise ValueError("Type-A DMRS is on symbol 2 or 3")
            sym_tuple = (int(symbol),)
        n_sym = len(sym_tuple)
        re_total = 12 * n_sym
        if (c.ndim != 1 or u.shape != c.shape or b.shape != c.shape or ids.shape != (len(c), 8)
                or pilots.shape not in ((len(c), 2, 1, 4, re_total), (len(c), 2, 3, 4, re_total))):
            raise ValueError("provide one cell, UE, band, set of eight directions and pilot grid per link")
        self._prepare_beamspace()
        prbs = pilots.size(2)
        out = pilots.new_zeros((len(c), 2, prbs, 16, re_total))
        if len(c) == 0:
            return out
        tones = 12 * prbs
        offset_hz = (torch.arange(tones, device=self.device, dtype=self._delays.dtype) - (tones - 1) / 2) * 30000.
        times = tuple((slot + (s + .5) / 14) * .0005 for s in sym_tuple)
        comb_np = self._detect_active_comb(pilots, active_comb)
        for comb_code in (0, 1, 2):
            grp_np = np.flatnonzero(comb_np == comb_code)
            if grp_np.size == 0:
                continue
            if comb_code == 2:
                re_slice = slice(None)
                re_per_prb = 12
            else:
                re_slice = slice(comb_code, None, 2)
                re_per_prb = 6
            n_re = prbs * re_per_prb
            offset_sub = offset_hz[re_slice]
            is_full_order = grp_np.size == len(c)
            grp_t = None if is_full_order else torch.as_tensor(grp_np, device=self.device, dtype=torch.long)
            for start in range(0, grp_np.size, 256):
                idx = slice(start, start + 256) if is_full_order else grp_t[start:start + 256]
                cell, user = c[idx], u[idx]
                f = 2 * b[idx, None] + self._beam_frequency
                doppler = self._doppler[cell, user]
                delays = self._delays[cell, user]
                center = self._freq_br[cell[:, None], user[:, None], f]
                fields_flat = self._fields[cell, user]
                steering, direct = self._selected_beams(cell, user, ids[idx])
                direct_omega = self._direct_omega[cell, user]
                los_delays = self._los_delays[cell, user]
                los_freq = self._los_frequency[cell[:, None], user[:, None], f]

                re_phase = self._dmrs_re_phases(delays, comb_code)
                if prbs == 3:
                    prb_step = self._prb_step[cell, user]
                    freq_phase = torch.cat(
                        (re_phase * prb_step.conj()[..., None], re_phase, re_phase * prb_step[..., None]), dim=-1,
                    )
                else:
                    freq_phase = re_phase
                tp_list = [self._unit_polar(doppler * t_s) for t_s in times]
                ct = torch.stack([center * tp[:, None, :] for tp in tp_list], dim=1).permute(0, 3, 1, 2)
                dmrs_v = (ct[..., None] * freq_phase[:, :, None, None, :]).flatten(2)
                W = (steering[:, :, None, :] * fields_flat.transpose(1, 2)[:, None, :, :]).flatten(1, 2)
                H_p = (W @ dmrs_v).unflatten(1, (8, 2, 4))

                pilots_blk = pilots[idx]
                if n_sym == 1:
                    tx_b = pilots_blk.transpose(-3, -2).flatten(-2)[..., re_slice].transpose(1, 2).flatten(2)
                else:
                    tx0 = pilots_blk[..., :12].transpose(-3, -2).flatten(-2)[..., re_slice]
                    tx1 = pilots_blk[..., 12:].transpose(-3, -2).flatten(-2)[..., re_slice]
                    tx_b = torch.stack((tx0, tx1), dim=1).permute(0, 3, 1, 2, 4).flatten(2)
                rec = (H_p * tx_b[:, None, None, :, :]).sum(dim=3)
                rec = rec.transpose(1, 2).flatten(1, 2).unflatten(-1, (n_sym, 2, n_re)).permute(0, 2, 3, 1, 4)

                los_da = 2 * torch.pi * los_delays[:, None] * offset_sub
                lrot = torch.stack(
                    [los_freq[..., None] * self._unit_polar(direct_omega[:, None] * t_s - los_da)[:, None]
                     for t_s in times],
                    dim=1,
                )
                rec = rec + (direct @ tx_b).unflatten(-1, (n_sym, 2, n_re)).permute(0, 2, 3, 1, 4) * lrot[:, :, :, None, :]
                rec_p = rec.unflatten(-1, (prbs, re_per_prb))
                for s_idx in range(n_sym):
                    res = rec_p[:, s_idx].transpose(-3, -2)
                    if comb_code == 2:
                        out[idx, ..., 12 * s_idx:12 * (s_idx + 1)] = res
                    else:
                        out[idx, ..., 12 * s_idx + comb_code:12 * (s_idx + 1):2] = res
        return out

    @torch.inference_mode()
    def beamspace_slot_observations(self, cells, users, bands, directions, slot, data_symbols,
                                    ue_pilots, tx_pos, *, dmrs_symbols=1, active_comb=None, dmrs_factors=None):
        """Fuse DMRS (1 or 2 sym, single-comb pruned) + data channels into one chunked pass.

        ue_pilots has shape [num_active_ue, 2, prbs, 4, 12 * dmrs_symbols] and tx_pos [link]
        maps each cochannel link to its transmitting UE row.
        data_symbols is either a tuple/list of scalar OFDM symbols (whole_slot=True -> returns
        h_data [len(data_symbols), link, 2, 16, 4]) or a 1D per-link symbol array (whole_slot=False
        -> returns h_data [1, link, 2, 16, 4]).
        When dmrs_factors=(ue_v, ue_seq) is supplied for Type-1 DMRS, uses the exact factored
        PRB-steering x (beam-contracted fields * time * intra-PRB RE) contraction.
        """
        c, u, b, ids, pos = (torch.as_tensor(x, device=self.device, dtype=torch.long)
                             for x in (cells, users, bands, directions, tx_pos))
        if (isinstance(dmrs_symbols, (bool, np.bool_)) or not isinstance(dmrs_symbols, (int, np.integer))
                or int(dmrs_symbols) not in (1, 2)):
            raise ValueError("DMRS length must be one or two symbols")
        dmrs_symbols = int(dmrs_symbols)
        if len(self.subband_prbs) % 2:
            raise ValueError("each scheduling band must have two frequency groups")
        re_total = 12 * dmrs_symbols
        if (c.ndim != 1 or u.shape != c.shape or b.shape != c.shape
                or ids.shape != (len(c), 8) or pos.shape != c.shape
                or not torch.is_tensor(ue_pilots) or ue_pilots.ndim != 5
                or ue_pilots.shape[1] != 2 or ue_pilots.shape[2] not in (1, 3)
                or ue_pilots.shape[3:] != (4, re_total)
                or (len(c) > 0 and ue_pilots.shape[0] == 0)):
            raise ValueError("provide one cell, UE, band, eight directions, tx_pos and valid ue_pilots per link")
        self._prepare_beamspace()
        prbs = ue_pilots.size(2)
        multi_strata = isinstance(data_symbols, (tuple, list))
        if multi_strata:
            n_strata = len(data_symbols)
            for s in data_symbols:
                if isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, np.integer)) or not 0 <= int(s) < 14:
                    raise ValueError("provide a normal-CP symbol from 0 through 13 per link")
            delta_times = torch.tensor([(int(s) - 2) * (.0005 / 14) for s in data_symbols],
                                       device=self.device, dtype=self._doppler.dtype)
        else:
            n_strata = 1
            sym_t = self._validate_data_symbol(data_symbols, len(c))
            delta_time_all = ((sym_t.expand_as(c) - 2) * (.0005 / 14))[:, None]
        h_data = self._fields.new_empty((n_strata, len(c), 2, 16, 4))
        dmrs_out = ue_pilots.new_zeros((len(c), 2, prbs, 16, re_total))
        if len(c) == 0:
            return h_data, dmrs_out
        tones = 12 * prbs
        offset_hz = (torch.arange(tones, device=self.device, dtype=self._delays.dtype) - (tones - 1) / 2) * 30000.
        sym_tuple = (2,) if dmrs_symbols == 1 else (2, 3)
        dmrs_times = tuple((slot + (s + .5) / 14) * .0005 for s in sym_tuple)
        pilot_time = dmrs_times[0]
        if active_comb is not None:
            comb_np = _as_cpu_int64_np(active_comb)
        else:
            ue_comb = self._detect_active_comb(ue_pilots, None)
            comb_np = ue_comb[_as_cpu_int64_np(tx_pos)]

        use_type1 = dmrs_factors is not None and prbs in (1, 3)
        if use_type1:
            ue_v_all, ue_seq_all = dmrs_factors

        for comb_code in (0, 1, 2, -1):
            grp_np = np.flatnonzero(comb_np == comb_code)
            if grp_np.size == 0:
                continue
            if comb_code == 2:
                re_slice = slice(None)
                re_per_prb = 12
            elif comb_code in (0, 1):
                re_slice = slice(comb_code, None, 2)
                re_per_prb = 6
            else:
                re_slice = None
                re_per_prb = 0
            n_re = prbs * re_per_prb
            offset_sub = None if re_slice is None else offset_hz[re_slice]
            is_full_order = grp_np.size == len(c)
            grp_t = None if is_full_order else torch.as_tensor(grp_np, device=self.device, dtype=torch.long)

            up_flat = None
            if re_slice is not None and not use_type1:
                if dmrs_symbols == 1:
                    up_flat = ue_pilots.transpose(-3, -2).flatten(-2)[..., re_slice].transpose(1, 2).contiguous().flatten(2)
                else:
                    up0 = ue_pilots[..., :12].transpose(-3, -2).flatten(-2)[..., re_slice]
                    up1 = ue_pilots[..., 12:].transpose(-3, -2).flatten(-2)[..., re_slice]
                    up_flat = torch.stack((up0, up1), dim=1).permute(0, 3, 1, 2, 4).contiguous().flatten(2)

            for start in range(0, grp_np.size, 256):
                idx = slice(start, start + 256) if is_full_order else grp_t[start:start + 256]
                cell, user = c[idx], u[idx]
                f = 2 * b[idx, None] + self._beam_frequency
                doppler = self._doppler[cell, user]
                center = self._freq_br[cell[:, None], user[:, None], f]
                fields_flat = self._fields[cell, user]
                steering, direct = self._selected_beams(cell, user, ids[idx])
                direct_omega = self._direct_omega[cell, user]
                los_freq = self._los_frequency[cell[:, None], user[:, None], f]

                tp0 = self._unit_polar(doppler * pilot_time)
                pilot_center = center * tp0[:, None, :]
                los_pilot_center = los_freq * self._unit_polar(direct_omega * pilot_time)[:, None]

                if re_slice is None or use_type1:
                    # 1) Data strata using the already-loaded beamspace tensors.
                    if multi_strata:
                        delta_phase = self._unit_polar(doppler[:, None, :] * delta_times[None, :, None])
                        data_freq = (pilot_center[:, :, None, :] * delta_phase[:, None, :, :]).permute(0, 3, 2, 1)
                        tx_data = (data_freq[..., None] * fields_flat[:, :, None, None, :]).flatten(2)
                        h_blk = (steering @ tx_data).unflatten(-1, (n_strata, 2, 2, 4)).permute(2, 0, 3, 4, 1, 5).flatten(3, 4)
                        los_delta = self._unit_polar(direct_omega[:, None] * delta_times[None, :])
                        los_data = (los_pilot_center[:, :, None] * los_delta[:, None, :]).permute(2, 0, 1)
                        h_data[:, idx] = h_blk + direct[None, :, None, :, :] * los_data[:, :, :, None, None]
                    else:
                        dt_blk = delta_time_all[idx]
                        data_freq = pilot_center * self._unit_polar(doppler * dt_blk)[:, None, :]
                        tx_data = (data_freq.transpose(1, 2)[..., None] * fields_flat[:, :, None, :]).flatten(-2)
                        h_blk = (steering @ tx_data).unflatten(-1, (2, 2, 4)).permute(0, 2, 3, 1, 4).flatten(2, 3)
                        los_data = los_pilot_center * self._unit_polar(direct_omega[:, None] * dt_blk)
                        h_data[0, idx] = h_blk + direct[:, None] * los_data[:, :, None, None]

                    if re_slice is None:
                        continue

                    # 2) Type-1 DMRS exact factored PRB-steering x (fields@v * ct * re_qp) contraction.
                    delays = self._delays[cell, user]
                    los_delays = self._los_delays[cell, user]
                    pos_b = pos[idx]
                    if prbs == 3:
                        prb_step = self._prb_step[cell, user]
                        A_prb = torch.cat(
                            (steering * prb_step.conj()[:, None, :], steering, steering * prb_step[:, None, :]), dim=1,
                        )
                    else:
                        A_prb = steering
                    if dmrs_symbols == 1:
                        ct = pilot_center.transpose(1, 2)[:, :, None, :]
                    else:
                        tp1 = self._unit_polar(doppler * dmrs_times[1])
                        ct = torch.stack((pilot_center, center * tp1[:, None, :]), dim=1).permute(0, 3, 1, 2)
                    fields_24 = fields_flat.unflatten(-1, (2, 4)).flatten(1, 2)
                    if comb_code == 2:
                        re_pair = self._dmrs_re_phases(delays, 2, parity_grouped=True)
                        sub_combs = ((0, re_pair[0]), (1, re_pair[1]))
                    else:
                        sub_combs = ((comb_code, self._dmrs_re_phases(delays, comb_code, parity_grouped=True)),)
                    for c_sub, re_qp in sub_combs:
                        v_b = ue_v_all[pos_b, c_sub]
                        f_eff = (fields_24 @ v_b).unflatten(1, (-1, 2)).unflatten(-1, (dmrs_symbols, 2))
                        D_mat = ((f_eff[:, :, :, :, None, :] * ct[:, :, None, :, :, None])[..., None]
                                 * re_qp[:, :, None, None, None, :, :]).flatten(2)
                        rec = (A_prb @ D_mat).unflatten(1, (prbs, 8)).unflatten(-1, (2, dmrs_symbols, 2, 2, 3))
                        rec = rec.permute(0, 1, 4, 5, 3, 2, 7, 6).flatten(4, 5)
                        seq_b = ue_seq_all[pos_b, c_sub]
                        rec = (rec * seq_b[:, :, :, :, None, :, :]).flatten(-2)

                        los_dir = (direct @ v_b).unflatten(-1, (dmrs_symbols, 2)).permute(0, 2, 1, 3)
                        los_da = 2 * torch.pi * los_delays[:, None] * offset_hz[c_sub::2]
                        lrot = torch.stack(
                            [los_freq[..., None] * self._unit_polar(direct_omega[:, None] * t_s - los_da)[:, None]
                             for t_s in dmrs_times],
                            dim=1,
                        ).unflatten(-1, (prbs, 3, 2)).permute(0, 3, 1, 2, 4, 5)
                        los_term = (los_dir[:, None, :, None, :, None, :]
                                    * (lrot * seq_b)[:, :, :, :, None, :, :]).flatten(-2)
                        rec = (rec + los_term).permute(0, 3, 1, 4, 2, 5)
                        for s_idx in range(dmrs_symbols):
                            dmrs_out[idx, ..., 12 * s_idx + c_sub:12 * (s_idx + 1):2] = rec[..., s_idx, :]
                else:
                    # General arbitrary-pilot path: fuse Data + DMRS into ONE wide GEMM W @ V.
                    delays = self._delays[cell, user]
                    los_delays = self._los_delays[cell, user]
                    if multi_strata:
                        delta_phase = self._unit_polar(doppler[:, None, :] * delta_times[None, :, None])
                        data_v = (pilot_center[:, :, None, :] * delta_phase[:, None, :, :]).permute(0, 3, 2, 1).flatten(2)
                        los_delta = self._unit_polar(direct_omega[:, None] * delta_times[None, :])
                        los_data = (los_pilot_center[:, :, None] * los_delta[:, None, :]).permute(2, 0, 1)
                    else:
                        dt_blk = delta_time_all[idx]
                        data_v = (pilot_center * self._unit_polar(doppler * dt_blk)[:, None, :]).transpose(1, 2)
                        los_data = los_pilot_center * self._unit_polar(direct_omega[:, None] * dt_blk)

                    re_phase = self._dmrs_re_phases(delays, comb_code)
                    if prbs == 3:
                        prb_step = self._prb_step[cell, user]
                        freq_phase = torch.cat(
                            (re_phase * prb_step.conj()[..., None], re_phase, re_phase * prb_step[..., None]), dim=-1,
                        )
                    else:
                        freq_phase = re_phase
                    if dmrs_symbols == 1:
                        ct = pilot_center.transpose(1, 2)[:, :, None, :]
                    else:
                        tp1 = self._unit_polar(doppler * dmrs_times[1])
                        ct = torch.stack((pilot_center, center * tp1[:, None, :]), dim=1).permute(0, 3, 1, 2)
                    dmrs_v = (ct[..., None] * freq_phase[:, :, None, None, :]).flatten(2)
                    n_data_cols = data_v.size(-1)
                    W = (steering[:, :, None, :] * fields_flat.transpose(1, 2)[:, None, :, :]).flatten(1, 2)
                    H_all = W @ torch.cat((data_v, dmrs_v), dim=-1)

                    if multi_strata:
                        H_d = H_all[:, :, :n_data_cols].unflatten(1, (8, 2, 4)).unflatten(-1, (n_strata, 2))
                        h_blk = H_d.permute(4, 0, 5, 2, 1, 3).flatten(3, 4)
                        h_data[:, idx] = h_blk + direct[None, :, None, :, :] * los_data[:, :, :, None, None]
                    else:
                        H_d = H_all[:, :, :n_data_cols].unflatten(1, (8, 2, 4))
                        h_blk = H_d.permute(0, 4, 2, 1, 3).flatten(2, 3)
                        h_data[0, idx] = h_blk + direct[:, None] * los_data[:, :, None, None]

                    H_p = H_all[:, :, n_data_cols:].unflatten(1, (8, 2, 4))
                    tx_b = up_flat[pos[idx]]
                    rec = (H_p * tx_b[:, None, None, :, :]).sum(dim=3)
                    rec = rec.transpose(1, 2).flatten(1, 2).unflatten(-1, (dmrs_symbols, 2, n_re)).permute(0, 2, 3, 1, 4)

                    los_da = 2 * torch.pi * los_delays[:, None] * offset_sub
                    lrot = torch.stack(
                        [los_freq[..., None] * self._unit_polar(direct_omega[:, None] * t_s - los_da)[:, None]
                         for t_s in dmrs_times],
                        dim=1,
                    )
                    rec = rec + (direct @ tx_b).unflatten(-1, (dmrs_symbols, 2, n_re)).permute(0, 2, 3, 1, 4) * lrot[:, :, :, None, :]
                    rec_p = rec.unflatten(-1, (prbs, re_per_prb))
                    for s_idx in range(dmrs_symbols):
                        res = rec_p[:, s_idx].transpose(-3, -2)
                        if comb_code == 2:
                            dmrs_out[idx, ..., 12 * s_idx:12 * (s_idx + 1)] = res
                        else:
                            dmrs_out[idx, ..., 12 * s_idx + comb_code:12 * (s_idx + 1):2] = res
        return h_data, dmrs_out

    @torch.inference_mode()
    def cfr(self, slot, band=None):
        if self._cached_slot == slot:
            return self._cached if band is None else self._cached[:, :, band]
        if band is not None:
            return self.links(self._cells[:, None], self._uids[None], band, slot)
        self._cached = self.links(self._cells[:, None, None], self._uids[None, :, None], self._bands[None, None], slot)
        self._cached_slot = slot
        return self._cached

    @torch.inference_mode()
    def srs_projected_links(self, cells, users, frequency_hz, pilots, projection, symbol_slot):
        """Project full-comb received pilots before summing rays over antenna ports.

        pilots[link,tone,4] includes transmissions overlapping this receive
        window. projection[link,tone,statistic] uses only the known local SRS.
        Linear contraction gives exactly H(f)X(f) projected over all tones,
        without materializing the full [link,tone,R,4] channel.
        """
        c, u = (torch.as_tensor(v, dtype=torch.long, device=self.device) for v in (cells, users))
        freq = torch.as_tensor(frequency_hz, dtype=torch.float32, device=self.device)
        n_stat = projection.shape[-1]
        result = pilots.new_empty((len(c), self.num_rx_ant, n_stat))
        if len(c) == 0:
            return result
        t = symbol_slot * .0005
        is_cuda = self.device.type == "cuda"
        if is_cuda:
            # Reconstruct angular steering directly on GPU from separable _beam_rows/_beam_cols
            # to eliminate ~240 MB/slot PCIe transfers of _steer_cpu/_direct_cpu.
            self._prepare_beamspace()
            chunk = 48
            for i in range(0, len(c), chunk):
                block = slice(i, i + chunk)
                cell, user = c[block], u[block]
                phase = (self._doppler[cell, user, :, None] * t
                         - (2 * torch.pi * self._delays[cell, user, :, None]) * freq)
                evolution = self._unit_polar(phase)
                xp = (pilots[block, :, :, None] * projection[block, :, None, :]).flatten(2)
                e_xp = (evolution @ xp).unflatten(-1, (4, n_stat))
                fields = self._fields[cell, user].unflatten(-1, (2, 4))
                comp = (fields @ e_xp).flatten(2)
                rows = self._beam_rows[cell, user]
                cols = self._beam_cols[cell, user]
                steer_ang = (rows[:, :, None, :] * cols[:, None, :, :]).flatten(1, 2)
                rec_ang = (steer_ang @ comp).unflatten(-1, (2, n_stat)).transpose(1, 2)
                los_phase = (self._direct_omega[cell, user, None] * t
                             - (2 * torch.pi * self._los_delays[cell, user, None]) * (freq - self.center_hz[0]))
                los = self._unit_polar(los_phase)
                los_symbols = (pilots[block] * los[..., None]).transpose(-1, -2) @ projection[block]
                los_ang = self._beam_direct[cell, user] @ los_symbols[:, None, :, :]
                tot_ang = (rec_ang + los_ang).unflatten(2, (self.rx_cols, self.rx_rows))
                result[block] = torch.fft.ifft2(tot_ang, dim=(2, 3), norm="ortho").flatten(1, 3)
            return result
        for i in range(0, len(c), 12):
            block = slice(i, i + 12)
            cell, user = c[block], u[block]
            phase = (self._doppler[cell, user, :, None] * t
                     - (2 * torch.pi * self._delays[cell, user, :, None]) * freq)
            evolution = self._unit_polar(phase)
            xp = (pilots[block, :, :, None] * projection[block, :, None, :]).flatten(2)
            e_xp = (evolution @ xp).unflatten(-1, (4, n_stat))
            fields = self._fields[cell, user].unflatten(-1, (2, 4))
            comp = (fields @ e_xp).flatten(2)
            steering = self._steer_cpu[cell, user].transpose(-1, -2)
            direct0 = self._direct_cpu[cell, user, 0].unflatten(-1, (self.num_rx_ant, 4))
            received = (steering @ comp).unflatten(-1, (2, n_stat)).transpose(1, 2).flatten(1, 2)
            # _direct[...,0] includes the LOS phase at the first stored center.
            los_phase = (self._direct_omega[cell, user, None] * t
                         - (2 * torch.pi * self._los_delays[cell, user, None]) * (freq - self.center_hz[0]))
            los = self._unit_polar(los_phase)
            los_symbols = (pilots[block] * los[..., None]).transpose(-1, -2) @ projection[block]
            result[block] = received + direct0 @ los_symbols
        return result
