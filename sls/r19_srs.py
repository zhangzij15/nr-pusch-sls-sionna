"""Full-hop, four-port SRS observation at two representative PUSCH frequencies."""
import numpy as np
import torch

from .r19_array import rx_panel
from .r19_srs_pilots import full_hop_filters, overlapping_noise_roots, srs_hop_resources


SRS_SYMBOL_CENTER = 13.5 / 14


def estimate_sounding(observations, ls_variance):
    """Angular Wiener shrinkage using out-of-delay-subspace pilot observations.

    All observations are in receiver noise units. The first eight statistics
    contain the four separated ports at both data frequencies. Each remaining
    statistic has unit thermal variance. Magnitudes and disturbance powers
    are pooled over polarization. CFRs retain complex phase at each frequency.
    """
    if observations.ndim != 3 or observations.shape[2] < 8:
        raise ValueError(f"expected observations [n, R, >=8], got {tuple(observations.shape)}")
    n, ports, n_stat = observations.shape
    rows, cols, _ = rx_panel(ports)
    directions = ports // 2
    if n == 0:
        ls_var = ls_variance[:, None, :] if ls_variance.ndim == 2 else ls_variance
        torch.broadcast_shapes((0, directions, 2), tuple(ls_var.shape))
        var_dtype = torch.result_type(observations.real, ls_var)
        out_dtype = torch.result_type(observations, ls_var)
        return (
            torch.empty((0, 2, ports, 4), dtype=out_dtype, device=observations.device),
            torch.empty((0, 2, directions), dtype=var_dtype, device=observations.device),
        )
    var_dtype = torch.result_type(observations.real, ls_variance)
    out_dtype = torch.result_type(observations, ls_variance)
    angular = torch.fft.fft2(observations.reshape(n, 2, cols, rows, n_stat), dim=(2, 3), norm="ortho")
    angular = angular.flatten(2, 3)
    raw = angular[..., :8].unflatten(-1, (2, 4))
    residual = angular[..., 8:]
    raw_d = raw.to(torch.complex128)
    if residual.shape[-1]:
        disturbance = residual.to(torch.complex128).abs().square().mean((1, 3)).clamp_min(1.)
    else:
        disturbance = torch.ones((n, directions), dtype=torch.float64, device=observations.device)
    ls_var = (ls_variance[:, None, :] if ls_variance.ndim == 2 else ls_variance).to(torch.float64)
    variance = disturbance[:, :, None] * ls_var
    power = raw_d.abs().square().mean((1, 4))
    # Empirical Bayes across all directions of the same UE/frequency.
    # Eight complex LS coefficients per direction provide a noisy estimate
    # of power. Integrate over its latent SNR instead of treating a clipped
    # plug-in power as known. The noise scale remains direction-specific.
    ratio = torch.where(variance > 0, power / variance.clamp_min(1e-30), 0.)
    high = (2 * ratio.amax(1, keepdim=True)).clamp_min(1.).log2()
    fraction = torch.linspace(0., 1., 32, device=power.device, dtype=torch.float64)
    snr = torch.exp2(-8. + (high[..., None]+8.) * fraction)
    # A pooled first-moment component is accurate for broadly distributed
    # weak scattering. The remaining mixture can resolve sparse strong beams.
    pooled = (ratio.mean(1, keepdim=True) - 1.).clamp_min(0.)[..., None]
    snr = torch.cat((pooled, torch.zeros_like(pooled), snr), dim=-1)
    shrink = snr / (1. + snr)
    samples = raw.shape[1] * raw.shape[-1]
    log_likelihood = -samples * (snr.log1p() + ratio[..., None] / (1. + snr))
    likelihood = (log_likelihood - log_likelihood.amax(-1, keepdim=True)).exp()
    prior = torch.full_like(snr, .5 / (snr.shape[-1]-1))
    prior[..., 0] = .5
    for _ in range(12):
        posterior = likelihood * prior
        posterior = posterior / posterior.sum(-1, keepdim=True).clamp_min(1e-30)
        prior = posterior.mean(1, keepdim=True)
    weight = (posterior * shrink).sum(-1)
    # Law of total variance: uncertainty of the conditional mean adds a
    # second term even at the same measured LS power.
    uncertainty = weight * variance + power * (posterior * (shrink-weight[..., None]).square()).sum(-1)
    weight = torch.where(variance > 0, weight, 1.)
    uncertainty = torch.where(variance > 0, uncertainty, 0.)
    smooth = raw.to(out_dtype) * weight.to(var_dtype)[:, None, :, :, None]
    smooth = torch.fft.ifft2(smooth.unflatten(2, (cols, rows)), dim=(2, 3), norm="ortho")
    h = smooth.flatten(1, 3).transpose(1, 2)
    if var_dtype == torch.float32 and bool((uncertainty > torch.finfo(torch.float32).max).any().item()):
        return h, uncertainty.transpose(1, 2)
    return h, uncertainty.to(var_dtype).transpose(1, 2)


_DEFAULT_ESTIMATE_SOUNDING = estimate_sounding


class PilotSounding:
    def __init__(self, rx, p0, alpha, max_dbm, fixed_power):
        self.bands = tuple(rx.band_prbs)
        starts, widths = srs_hop_resources(self.bands)
        self.starts, self.widths = np.asarray(starts), np.asarray(widths)
        # The 273-PRB sweep has one overlap at the carrier edge. The
        # standalone resource plans partition bands into disjoint hops.
        self.overlap = {b: b-1 for b in range(1, len(starts)) if starts[b] < starts[b-1]+widths[b-1]}
        self.loss = np.asarray(rx.channel.pathloss_db.to("cpu") if torch.is_tensor(rx.channel.pathloss_db)
                               else rx.channel.pathloss_db)
        requested = p0 + 10*np.log10(2*self.widths)[None, :] + alpha*self.loss[:, None]
        self.total_dbm = np.minimum(max_dbm, requested)
        if fixed_power:
            self.total_dbm.fill(max_dbm)
        self.capped = self.total_dbm >= max_dbm
        per_port_re_w = 10**((self.total_dbm-30)/10) / (4*6*self.widths)
        self.amplitude = np.sqrt(per_port_re_w / (rx.noise_w/12))
        self.comb = np.empty(rx.users, dtype=int)
        group = np.empty(rx.users, dtype=int)
        n_special = (rx.period + 4) // 5
        for cell in np.unique(rx.serving):
            ids = np.flatnonzero(rx.serving == cell)
            local = np.arange(len(ids))
            rx.offset[ids] = local % rx.band_count
            replica = local // rx.band_count
            if replica.max() // 2 >= n_special:
                raise ValueError("Too many UEs for the two SRS combs and available special slots")
            self.comb[ids] = (cell + replica) % 2
            group[ids] = (cell % 3 + replica // 2) % n_special
        self.phases = np.unique(group)
        self.groups = [np.flatnonzero(group == i) for i in self.phases]
        self.last_variance = None
        self.reset()

    def reset(self):
        self.count = np.zeros(len(self.loss), dtype=int)
        self.energy = np.zeros((len(self.loss), 4), dtype=np.float64)
        self.cross_links = self.cap_count = 0

    def stats(self):
        def nmse(column):
            return [float(10*np.log10(max(row[column]/row[0], 1e-30))) if row[0] > 0 else None
                    for row in self.energy]
        return dict(reports=int(self.count.sum()), ue_reports=self.count.tolist(),
                    ue_nmse_db=nmse(1), ue_ls_nmse_db=nmse(2), ue_foreign_ls_nmse_db=nmse(3),
                    ue_coupling_loss_db=self.loss.tolist(), cross_cell_links=int(self.cross_links),
                    power_capped_reports=self.cap_count)

    def observe(self, rx, ids, bands, slot, truth):
        """Use the complete allocated comb, including inter-hop overlap at the carrier edge."""
        dev = rx.device
        cells, combs = rx.serving[ids], self.comb[ids]
        amplitudes = torch.as_tensor(self.amplitude[ids, bands].astype(np.float32), device=dev)
        output = torch.empty_like(truth)
        uncertainty = truth.real.new_empty((len(ids), 2, truth.shape[-2] // 2))
        energy_gpu = torch.zeros((len(ids), 4), dtype=torch.float64, device=dev)
        previous_noise = {}
        batch_estimate = estimate_sounding is _DEFAULT_ESTIMATE_SOUNDING
        pending_batches = {}
        for band, comb in np.unique(np.stack((bands, combs), 1), axis=0):
            pilots, projection, root, variance = full_hop_filters(self.bands, band, comb, rx.cells, dev)
            target = np.flatnonzero((bands == band) & (combs == comb))
            first, width = self.starts[band], self.widths[band]
            crb_end = self.starts[bands] + self.widths[bands]
            sources = np.flatnonzero((combs == comb) & (self.starts[bands] < first+width) & (crb_end > first))
            # All target sectors receive these transmitted REs, including any
            # overlap between distinct hops (3 PRBs in the 273-PRB resource plan).
            src_bands = bands[sources]
            uniq_src_bands = np.unique(src_bands)
            if uniq_src_bands.size == 1 and int(uniq_src_bands[0]) == int(band):
                tx = pilots[torch.as_tensor(cells[sources], device=dev, dtype=torch.long)]
            else:
                tx = pilots.new_zeros((len(sources), 6*width, 4))
                for source_band in uniq_src_bands:
                    source_rows = np.flatnonzero(src_bands == source_band)
                    a, b = self.starts[source_band], self.starts[source_band]+self.widths[source_band]
                    lo, hi = max(a, first), min(b, first+width)
                    source_pilots = (pilots if source_band == band else
                                     full_hop_filters(self.bands, source_band, comb, rx.cells, dev)[0])
                    sb_idx = torch.as_tensor(
                        np.stack((source_rows, cells[sources[source_rows]]), axis=0),
                        device=dev, dtype=torch.long,
                    )
                    tx[sb_idx[0], 6*(lo-first):6*(hi-first)] = source_pilots[sb_idx[1], 6*(lo-a):6*(hi-a)]
            tone_hz = (12*first + torch.arange(6*width, device=dev)*2 + comb + .5
                       - 6*sum(self.bands)) * 30000.
            target_pos = np.arange(len(target)).repeat(len(sources))
            source_pos = np.tile(np.arange(len(sources)), len(target))
            dest, src = target[target_pos], sources[source_pos]
            pair_idx = torch.as_tensor(
                np.stack((source_pos, cells[dest], src), axis=0), device=dev, dtype=torch.long,
            )
            source_pos_t, dest_cells_t, src_t = pair_idx[0], pair_idx[1], pair_idx[2]
            own_pos = np.flatnonzero(dest == src)
            t_own_idx = torch.as_tensor(np.stack((target, own_pos), axis=0), device=dev, dtype=torch.long)
            target_t, own_pos_t = t_own_idx[0], t_own_idx[1]
            selected = rx.channel.srs_projected_links(cells[dest], ids[src], tone_hz, tx[source_pos_t],
                                                      projection[dest_cells_t], slot + SRS_SYMBOL_CENTER)
            waves = selected * amplitudes[src_t, None, None]
            received = waves.reshape(len(target), len(sources), truth.shape[-2], -1).sum(1)
            own = waves[own_pos_t]
            noise = torch.randn(received.shape, dtype=received.dtype, device=dev, generator=rx.generator)
            projected_noise = noise @ root
            previous = previous_noise.get((self.overlap.get(band), comb))
            if previous is not None:
                prev_cells, prev_noise = previous
                common, left, right = np.intersect1d(prev_cells, cells[target], return_indices=True)
                if len(common):
                    a, b = overlapping_noise_roots(self.bands, self.overlap[band], band, comb, rx.cells, dev)
                    ov_idx = torch.as_tensor(np.stack((common, left, right), axis=0), device=dev, dtype=torch.long)
                    key, left_t, right_t = ov_idx[0], ov_idx[1], ov_idx[2]
                    projected_noise[right_t] = prev_noise[left_t] @ a[key] + noise[right_t] @ b[key]
            if band in self.overlap.values():
                previous_noise[band, comb] = cells[target], noise
            measured = received + projected_noise
            scale = amplitudes[target_t, None, None, None]
            if batch_estimate:
                n_stat = measured.shape[-1]
                pending_batches.setdefault(n_stat, []).append((target_t, measured, variance, scale, received - own))
            else:
                fitted, error = estimate_sounding(measured, variance)
                est_t = fitted / scale
                output[target_t] = est_t
                uncertainty[target_t] = error / scale[:, 0].square()
                raw = measured[..., :8].unflatten(-1, (2, 4)).transpose(1, 2) / scale
                foreign = (received - own)[..., :8].unflatten(-1, (2, 4)).transpose(1, 2) / scale
                ref = truth[target_t]
                energy_gpu[target_t] = torch.stack([
                    v.abs().square().double().sum((1, 2, 3)) for v in (ref, est_t - ref, raw - ref, foreign)
                ], dim=-1)
            self.cross_links += np.count_nonzero(cells[dest] != cells[src])
        if pending_batches:
            for items in pending_batches.values():
                if len(items) == 1:
                    target_t, measured, variance, scale, foreign_raw = items[0]
                    fitted, error = estimate_sounding(measured, variance)
                    est_t = fitted / scale
                    output[target_t] = est_t
                    uncertainty[target_t] = error / scale[:, 0].square()
                    raw = measured[..., :8].unflatten(-1, (2, 4)).transpose(1, 2) / scale
                    foreign = foreign_raw[..., :8].unflatten(-1, (2, 4)).transpose(1, 2) / scale
                    ref = truth[target_t]
                    energy_gpu[target_t] = torch.stack([
                        v.abs().square().double().sum((1, 2, 3)) for v in (ref, est_t - ref, raw - ref, foreign)
                    ], dim=-1)
                else:
                    target_all = torch.cat([it[0] for it in items], dim=0)
                    meas_all = torch.cat([it[1] for it in items], dim=0)
                    var_all = torch.cat([it[2][None].expand(len(it[0]), -1) for it in items], dim=0)
                    scale_all = torch.cat([it[3] for it in items], dim=0)
                    for_all = torch.cat([it[4] for it in items], dim=0)
                    fitted, error = estimate_sounding(meas_all, var_all)
                    est_all = fitted / scale_all
                    output[target_all] = est_all
                    uncertainty[target_all] = error / scale_all[:, 0].square()
                    raw = meas_all[..., :8].unflatten(-1, (2, 4)).transpose(1, 2) / scale_all
                    foreign = for_all[..., :8].unflatten(-1, (2, 4)).transpose(1, 2) / scale_all
                    ref = truth[target_all]
                    energy_gpu[target_all] = torch.stack([
                        v.abs().square().double().sum((1, 2, 3)) for v in (ref, est_all - ref, raw - ref, foreign)
                    ], dim=-1)
        self.energy[ids] += energy_gpu.cpu().numpy()
        self.last_variance = uncertainty
        self.count[ids] += 1
        self.cap_count += int(self.capped[ids, bands].sum())
        return output
