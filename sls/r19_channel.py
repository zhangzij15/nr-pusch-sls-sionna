"""UMa Rel-19 ray draw for the 6.7 GHz, dual-polarized 4T uplink study."""

import math

import torch
from sionna.phy import config as phy_config
from sionna.phy.channel.tr38901 import HandheldUTArray, PanelArray, UMa
from sionna.phy.channel.tr38901.channel_coefficients import Topology
from sionna.phy.channel.tr38901.rays import Rays
from sionna.sys import gen_tr38901_multicell_topology

from .r19_array import rx_panel


WIDTHS = (32, 33, 32, 33, 32, 33, 32, 33, 6, 7)


class R19Channel:
    """Absolute, co-polarized and cross-polarized CFR at subband centers.

    Each diffuse ray retains its original delay, initial phase, XPR, power,
    angles and all port responses. For fast long traces only the Doppler is
    quantized to the power-weighted centroid within a link-specific bin on
    other-cell links. Serving links retain every original ray Doppler; all
    LOS components keep their exact Doppler. All times reference slot 0.
    """

    @torch.inference_mode()
    def __init__(self, seed, device="cpu", subband_prbs=WIDTHS, doppler_groups=4, *,
                 users_per_sector=5, outdoor_only=False, outdoor_mixed_speeds=False,
                 keep_diffuse_bank=True, num_rx_ant=256):
        self.rx_rows, self.rx_cols, _ = rx_panel(num_rx_ant)
        self.num_rx_ant = int(num_rx_ant)
        self.num_directions = self.num_rx_ant // 2
        device = "cuda:0" if str(device) == "cuda" else str(device)
        self.device = torch.device(device)
        self._one = torch.ones((), device=self.device, dtype=torch.float32)
        self.subband_prbs = tuple(subband_prbs)
        if (not self.subband_prbs or min(self.subband_prbs) <= 0
                or sum(self.subband_prbs) != 273 or doppler_groups < 1):
            raise ValueError("expected 273 PRBs divided into positive widths and at least one Doppler group")
        self.seed = int(seed)
        if isinstance(users_per_sector, bool) or not isinstance(users_per_sector, int) or users_per_sector < 1:
            raise ValueError("users_per_sector must be a positive integer")
        if outdoor_mixed_speeds and not outdoor_only:
            raise ValueError("outdoor_mixed_speeds requires outdoor_only")
        self.users = 21 * users_per_sector
        n_indoor = 0 if outdoor_only else (4 * self.users + 2) // 5
        fc = 6.7e9
        phy_config.seed = self.seed
        rng = phy_config.torch_rng(device)
        # Conditional sampling preserves indoor depth, floor level and
        # position rejection rules associated with each person's indoor state.
        while True:
            topology = gen_tr38901_multicell_topology(
                "uma", 1, users_per_sector, fc, num_rings=1, isd=500., bs_height=25.,
                indoor_probability=0. if outdoor_only else .8, device=device)
            if int(topology[5].sum()) == n_indoor:
                break
        self.topology = topology
        self.indoor = topology[5][0].clone()
        self.speed_kmh = torch.where(self.indoor, 3., 30.)
        if outdoor_mixed_speeds:
            n_slow = (4 * self.users + 2) // 5
            # Keep geometry, headings and channel draws paired with the all-30 km/h case.
            speed_rng = torch.Generator(device="cpu").manual_seed(self.seed ^ 0x53706565)
            slow_ids = torch.randperm(self.users, generator=speed_rng, device="cpu")[:n_slow]
            self.speed_kmh[slow_ids.to(device)] = 3.
        indoor_ids = torch.where(self.indoor)[0]
        # Rotate fractional counts across drops, giving exactly 20% of all
        # indoor UEs in any five consecutive seeds.
        high_floor, remainder = divmod(n_indoor, 5)
        n_high = high_floor + int(seed % 5 >= 5 - remainder)
        self.high_loss = torch.zeros_like(self.indoor)
        self.high_loss[indoor_ids[torch.randperm(n_indoor, generator=rng, device=device)[:n_high]]] = True
        self.drop_sector = torch.arange(21, device=device).repeat_interleave(users_per_sector)
        self.serving = torch.zeros_like(self.drop_sector)
        strongest_gain = torch.full((self.users,), -1., device=device)
        self._uids = torch.arange(self.users, device=device)
        self._cells = torch.arange(21, device=device)
        self._bands = torch.arange(len(subband_prbs), device=device)
        topology[3][..., 1] = math.radians(4)
        hdg = torch.rand(self.users, generator=rng, device=device) * (2 * math.pi)
        topology[4][0, :, 0] = self.speed_kmh / 3.6 * hdg.cos()
        topology[4][0, :, 1] = self.speed_kmh / 3.6 * hdg.sin()
        topology[2][..., 0] = torch.rand(self.users, generator=rng, device=device) * (2 * math.pi)
        tx = HandheldUTArray(fc, polarization="dual", polarization_type="cross", antenna_locations=(1, 5),
                             antenna_pattern="omni", device=device)
        rx = PanelArray(self.rx_rows, self.rx_cols, "dual", "cross", "38.901", fc, device=device)
        channel = UMa(fc, "low", tx, rx, direction="uplink", spec_version="19.2", device=device)
        channel.set_topology(*topology)
        sc, lsp, gen = channel._scenario, channel._lsp, channel._cir_sampler
        if not outdoor_only:
            high_pl = sc.basic_pathloss + channel._lsp_sampler._o2i_high_loss()
            lsp.pathloss = torch.where(self.high_loss[None, None, :], high_pl, lsp.pathloss)
        rays = channel._ray_sampler(lsp)
        phi = rays.phases if rays.phases is not None else gen._step_10(rays.aoa.shape)
        widths = torch.tensor(subband_prbs, device=device)
        # SRS, DMRS and data all address the center of this same native PRB.
        center_prb = widths.cumsum(0) - widths + (widths - 1) // 2
        frequencies = (center_prb + .5 - sum(subband_prbs)/2.) * 360000.
        self.center_hz = frequencies
        # One extra group contains only the deterministic LOS component.
        ray_count = math.prod(rays.aoa.shape[-2:])
        if self.device.type == "cuda":
            self._home_rays = torch.empty((self.users, ray_count, self.num_rx_ant * 4), dtype=torch.complex64,
                                          device="cpu", pin_memory=True)
            self._home_freq = torch.empty((self.users, len(widths), ray_count), dtype=torch.complex64,
                                          device="cpu", pin_memory=True)
            self._home_omega = torch.empty((self.users, ray_count), dtype=torch.float32,
                                           device="cpu", pin_memory=True)
        else:
            self._home_rays = torch.empty((self.users, ray_count, self.num_rx_ant * 4), dtype=torch.complex64, device=device)
            self._home_freq = torch.empty((self.users, len(widths), ray_count), dtype=torch.complex64, device=device)
            self._home_omega = torch.empty((self.users, ray_count), device=device)
        if keep_diffuse_bank:
            bins = doppler_groups + 1
            self._bank = torch.empty((21, self.users, len(widths), bins, self.num_rx_ant * 4), dtype=torch.complex64, device=device)
            self._omega = torch.empty((21, self.users, bins), device=device)
        else:
            if self.device.type == "cuda":
                self._direct_cpu = torch.empty((21, self.users, len(widths), self.num_rx_ant * 4), dtype=torch.complex64,
                                               device="cpu", pin_memory=True)
            else:
                self._direct_cpu = torch.empty((21, self.users, len(widths), self.num_rx_ant * 4), dtype=torch.complex64, device=device)
            self._direct_omega = torch.empty((21, self.users), device=device)
        gain = channel._step_12(torch.ones_like(lsp.sf.transpose(1, 2)), lsp.sf.transpose(1, 2),
                                lsp.pathloss)[0].T
        spread = sc.get_param("cDS")[0] * 1e-9
        self.coupling_loss_db = torch.empty((21, self.users), device=device)
        # Generate original full-port Sionna rays for bounded blocks of UE/BS links so
        # its high-dimensional field and array-offset intermediates stay under ~1.3 GB VRAM.
        # Covering all 21 sectors per UE block finds the winning serving sector in one pass
        # without per-block torch.where syncs or redundant pinned home-ray overwrites.
        zero = frequencies.new_zeros(1)
        nr = rays.aoa.shape[-1]
        offsets = frequencies.new_zeros(nr)
        for i, indices in enumerate((gen._sub_cl_1_ind, gen._sub_cl_2_ind, gen._sub_cl_3_ind)):
            offsets[indices] = gen._sub_cl_delay_offsets[i]
        c_step, u_step = (3, 7) if (keep_diffuse_bank and self.users > 105) else (21, 3)
        for c in range(0, 21, c_step):
            cs = slice(c, min(c + c_step, 21))
            for u in range(0, self.users, u_step):
                us = slice(u, min(u + u_step, self.users))
                def part(a):
                    return a[:, cs, us].transpose(1, 2)
                rt = Rays(delays=part(rays.delays), powers=part(rays.powers), aoa=part(rays.aod),
                          aod=part(rays.aoa), zoa=part(rays.zod), zod=part(rays.zoa), xpr=part(rays.xpr))
                top = Topology(topology[4][:, us], "tx", part(sc.los_aod).deg2rad(),
                               part(sc.los_aoa).deg2rad(), part(sc.los_zod).deg2rad(),
                               part(sc.los_zoa).deg2rad(), part(sc.los), part(sc.distance_3d),
                               topology[2][:, us], topology[3][:, cs])
                hp = gen._step_11_nlos(part(phi), top, rt, zero)[0, ..., 0]
                direct = gen._step_11_los(top, zero)[0, :, :, 0, ..., 0]
                k = part(lsp.k_factor)[0]
                los = top.los[0]
                scale = gain[cs, us].T
                hp *= (torch.where(los, torch.rsqrt(1 + k), 1.) * scale)[..., None, None, None, None]
                direct *= (los * torch.sqrt(k / (1 + k)) * scale)[..., None, None]
                strong = (part(rays.strongest_cluster_indices) if rays.strongest_cluster_indices is not None
                          else rt.powers.argsort(-1, descending=True)[..., :2])
                strongest = torch.zeros_like(rt.powers, dtype=torch.bool).scatter_(3, strong, True)
                delays = (rt.delays[..., None] + strongest[..., None] * spread[cs, us].T[None, :, :, None, None]
                          * offsets).flatten(-2)[0]
                velocity = topology[4][:, us, None, None, None, :]
                dirs = gen._unit_sphere_vector(rt.zod, rt.aod).squeeze(-1)
                omega = ((dirs * velocity).sum(-1) * (2 * math.pi / gen._lambda_0))[0].flatten(-2)
                los_dirs = gen._unit_sphere_vector(top.los_zod, top.los_aod).squeeze(-1)
                omega_los = (los_dirs * topology[4][:, us, None, :]).sum(-1)[0] * (2 * math.pi / gen._lambda_0)
                angle = -2 * math.pi * frequencies[:, None] * delays[:, :, None, :]
                fw = self._unit_polar(angle)
                hp = hp.flatten(2, 3).flatten(-2)
                if hasattr(self, "_keep_exact_rays"):
                    self._keep_exact_rays(cs, us, hp, fw, omega, delays, rt.delays.amin(-1)[0])
                # Equal reference powers across sectors: use array-averaged long-term
                # received power, summing ray powers incoherently. Save the winning
                # ray bank as the blocks are generated, without drawing a second channel.
                ray_gain = hp.abs().square().mean(-1).sum(-1) + direct.abs().square().mean((-1, -2))
                self.coupling_loss_db[cs, us] = -10. * ray_gain.T.clamp_min(1e-35).log10()
                best, best_cell = ray_gain.max(dim=1)
                if c_step >= 21:
                    self.serving[us] = best_cell
                    strongest_gain[us] = best
                    u_local = torch.arange(len(best_cell), device=device)
                    if self.device.type == "cuda":
                        self._home_rays[us].copy_(hp[u_local, best_cell].contiguous())
                        self._home_freq[us].copy_(fw[u_local, best_cell].contiguous())
                        self._home_omega[us].copy_(omega[u_local, best_cell].contiguous())
                    else:
                        self._home_rays[us] = hp[u_local, best_cell]
                        self._home_freq[us] = fw[u_local, best_cell]
                        self._home_omega[us] = omega[u_local, best_cell]
                else:
                    better = best > strongest_gain[us]
                    self.serving[us] = torch.where(better, c + best_cell, self.serving[us])
                    strongest_gain[us] = torch.where(better, best, strongest_gain[us])
                    local_u = torch.where(better)[0]
                    if local_u.numel():
                        local_c = best_cell[local_u]
                        if self.device.type == "cuda":
                            dst_u = (u + local_u).cpu()
                            self._home_rays[dst_u] = hp[local_u, local_c].cpu()
                            self._home_freq[dst_u] = fw[local_u, local_c].cpu()
                            self._home_omega[dst_u] = omega[local_u, local_c].cpu()
                        else:
                            self._home_rays[u + local_u] = hp[local_u, local_c]
                            self._home_freq[u + local_u] = fw[local_u, local_c]
                            self._home_omega[u + local_u] = omega[local_u, local_c]
                if keep_diffuse_bank:
                    max_doppler = (self.speed_kmh[us] / 3.6 * 2 * math.pi / gen._lambda_0)[:, None, None]
                    group_ids = ((omega / max_doppler + 1.) * (doppler_groups / 2)).long().clamp(0, doppler_groups - 1)
                    w = rt.powers[0].repeat_interleave(nr, dim=-1)
                    for j in range(doppler_groups):
                        weights = w * (group_ids == j)
                        mean = (weights * omega).sum(-1) / weights.sum(-1).clamp_min(1e-30)
                        self._omega[cs, us, j] = mean.T
                        block = (fw * (group_ids == j)[:, :, None, :]) @ hp
                        self._bank[cs, us, :, j] = block.transpose(0, 1)
                angle_los = -2 * math.pi * frequencies * rt.delays.amin(-1)[0, :, :, None]
                freq_los = self._unit_polar(angle_los)
                los_block = (direct.flatten(-2)[:, :, None] * freq_los[..., None]).transpose(0, 1)
                if keep_diffuse_bank:
                    self._omega[cs, us, -1] = omega_los.T
                    self._bank[cs, us, :, -1] = los_block
                else:
                    self._direct_omega[cs, us] = omega_los.T
                    if self.device.type == "cuda":
                        self._direct_cpu[cs, us].copy_(los_block.contiguous())
                    else:
                        self._direct_cpu[cs, us] = los_block
        self.pathloss_db = self.coupling_loss_db[self.serving, self._uids]
        self._serving_cpu = self.serving.cpu()
        self._uids_cpu = self._uids.cpu()
        # All synchronous sites use the UE's serving-site timing advance.
        # Sionna's cluster delays are relative to each link's first ray;
        # restore the differential geometric delay using wrap-around distance.
        distance = sc.distance_3d[0]
        self.timing_offset_s = (distance - distance[self.serving, self._uids]) / 299792458.
        angle = -2 * math.pi * self.timing_offset_s[..., None] * frequencies
        timing_phase = self._unit_polar(angle)
        if keep_diffuse_bank:
            self._bank.mul_(timing_phase[..., None, None])
        else:
            if self.device.type == "cuda":
                for c in range(21):
                    d_gpu = self._direct_cpu[c].to(self.device, non_blocking=True)
                    d_gpu.mul_(timing_phase[c, :, :, None])
                    self._direct_cpu[c].copy_(d_gpu)
                del d_gpu
            else:
                self._direct_cpu.mul_(timing_phase[..., None])
        if hasattr(self, "_freq_br"):
            self._freq_br.mul_(timing_phase[:, :, :, None])
            self._delays.add_(self.timing_offset_s[..., None])
            self._los_delays.add_(self.timing_offset_s)
        elif hasattr(self, "_freq"):
            self._freq.mul_(timing_phase[:, :, None, :])
            self._delays.add_(self.timing_offset_s[..., None])
            self._los_delays.add_(self.timing_offset_s)
        self._cached_slot = self._cached = None
        self._home_slot = self._home_cache = None
        self.meta = dict(seed=self.seed, sites=7, sectors=21, users=self.users, users_per_sector=users_per_sector,
                         isd_m=500, bs_height_m=25,
                         downtilt_deg=4., carrier_ghz=6.7, scs_khz=30, model="Sionna TR38.901 UMa v19.2",
                         indoor=n_indoor, outdoor=self.users-n_indoor, high_loss=n_high, low_loss=n_indoor-n_high,
                         outdoor_only=outdoor_only,
                         indoor_kmh=3., outdoor_kmh=30., rx_panel=list(rx_panel(self.num_rx_ant)),
                         tx_corner_locations=[1,5], tx_polarization="dual cross", tx_gain_dbi=0.,
                         tx_orientation="uniform azimuth, zero tilt and roll", subband_prbs=list(subband_prbs),
                         doppler_diffuse_groups=doppler_groups, los_doppler="exact",
                         time_evolution="serving links: exact per-ray Doppler; other-cell diffuse rays: power-weighted Doppler bins",
                         association="strongest long-term reference power",
                         uplink_timing="serving-site first arrival; relative geometric delay at other sites",
                         attached_users_per_sector=self.serving.bincount(minlength=21).tolist(), wraparound=True)
        if outdoor_mixed_speeds:
            self.meta.update(outdoor_mixed_speeds=True, indoor_kmh=None, outdoor_kmh=None,
                             speed_counts_kmh={"3": n_slow, "30": self.users - n_slow})

    def _unit_polar(self, phase):
        if phase.dtype == torch.float32 and phase.device == self._one.device:
            return torch.polar(self._one.expand_as(phase), phase)
        return torch.polar(phase.new_ones(()).expand_as(phase), phase)

    def _require_diffuse_bank(self):
        if not hasattr(self, "_bank"):
            raise RuntimeError(
                "R19Channel was initialized with keep_diffuse_bank=False; "
                "diffuse-bank CFR methods require keep_diffuse_bank=True or R19ExactChannel"
            )

    def _compute_home(self, slot):
        self._require_diffuse_bank()
        t = slot * .0005
        los_angle = self._omega[self.serving, self._uids, -1] * t
        los_phase = self._unit_polar(los_angle)
        los = self._bank[self.serving, self._uids, :, -1] * los_phase[:, None, None]
        if self.device.type == "cuda":
            out = torch.empty((self.users, len(self.subband_prbs), self.num_rx_ant, 4), dtype=torch.complex64, device=self.device)
            for start in range(0, self.users, 32):
                sl = slice(start, start + 32)
                omega = self._home_omega[sl].to(self.device, non_blocking=True)
                freq = self._home_freq[sl].to(self.device, non_blocking=True)
                rays = self._home_rays[sl].to(self.device, non_blocking=True)
                phase = self._unit_polar(omega * t)
                nlos = (freq * phase[:, None]) @ rays
                out[sl] = (nlos + los[sl]).unflatten(-1, (self.num_rx_ant, 4))
            return out
        angle = self._home_omega * t
        phase = self._unit_polar(angle)
        nlos = (self._home_freq * phase[:, None]) @ self._home_rays
        return (nlos + los).unflatten(-1, (self.num_rx_ant, 4))

    def home(self, slot):
        """Return [UE,B,R,4] with exact individual Doppler for every serving ray."""
        if self._home_slot != slot:
            self._home_cache = self._compute_home(slot)
            self._home_slot = slot
        return self._home_cache

    def links(self, sectors, users, bands, slot):
        """Broadcast indices; output [...,R,4]. Each slot is 0.5 ms."""
        self._require_diffuse_bank()
        cs, us, bs = torch.broadcast_tensors(*(torch.as_tensor(v, device=self.device).long()
                                               for v in (sectors, users, bands)))
        if self._cached_slot == slot:
            return self._cached[cs, us, bs]
        coef = self._bank[cs, us, bs]
        angle = self._omega[cs, us] * (slot * .0005)
        phase = self._unit_polar(angle)
        approx = (phase.unsqueeze(-2) @ coef).squeeze(-2).unflatten(-1, (self.num_rx_ant, 4))
        cs_norm = torch.where(cs < 0, cs + 21, cs)
        same = self.serving[us] == cs_norm
        return torch.where(same[..., None, None], self.home(slot)[us, bs], approx)

    def cfr(self, slot, band=None):
        """Full network [21,UE,B,R,4], or one band [21,UE,R,4]."""
        self._require_diffuse_bank()
        if self._cached_slot == slot:
            return self._cached if band is None else self._cached[:, :, band]
        if band is not None:
            return self.links(self._cells[:, None], self._uids[None, :], band, slot)
        phase = self._omega * (slot * .0005)
        rot = self._unit_polar(phase)
        self._cached = (rot[:, :, None, None, :] @ self._bank).squeeze(-2).unflatten(-1, (self.num_rx_ant, 4))
        self._cached[self.serving, self._uids] = self.home(slot)
        self._cached_slot = slot
        return self._cached

