"""Grant SINR predictions from released SRS and an earlier DMRS covariance snapshot."""
import numpy as np
import torch
from scipy.special import j0


def select_directions(first, second=None, paired=None):
    """Return the eight production DFT directions for each proposed solo/pair grant."""
    first = np.asarray(first)
    if first.ndim != 2 or first.shape[1] != 128:
        raise ValueError("expected 128 DFT-direction powers per user")
    # Float64 and a stable ordering preserve the operations and tie breaks of
    # the physical receiver. Shared top-four directions get the bonus once.
    score = first.astype(np.float64)
    preferred = np.zeros(score.shape, dtype=bool)
    best_first = np.argsort(-first, axis=-1, kind="stable")[:, :4]
    np.put_along_axis(preferred, best_first, True, axis=1)
    if second is not None:
        second = np.asarray(second)
        if second.shape != first.shape:
            raise ValueError("both users need a direction profile for every candidate")
        mask = np.ones(len(score), dtype=bool) if paired is None else np.asarray(paired, dtype=bool)
        if mask.shape != (len(score),):
            raise ValueError("provide one pairing flag per candidate")
        score[mask] += second[mask]
        best_second = np.argsort(-second[mask], axis=-1, kind="stable")[:, :4]
        preferred[np.flatnonzero(mask)[:, None], best_second] = True
    score += 3. * preferred
    return np.argsort(-score, axis=1, kind="stable")[:, :8]


def group_directions(powers, inverse, n_groups):
    """Pack occupied cell-band groups for the identical physical direction rule."""
    inverse = np.asarray(inverse)
    count = np.bincount(inverse, minlength=n_groups)
    if len(count) != n_groups or np.any((count < 1) | (count > 2)):
        raise ValueError("each occupied group must have one or two users")
    order = np.argsort(inverse, kind="stable")
    end = np.cumsum(count)
    first = order[end - count]
    second = order[end - 1]
    return select_directions(powers[first], powers[second], paired=count == 2)


class MatchedPrediction:
    """Hold the latest reported channel per UE/band for pre-grant joint MMSE scoring.

    evaluate never queries propagation or the current grant's DMRS. Reports
    can have different ages within a pair. The disturbance snapshot is frozen
    at publication so the scheduler can cache scores until epoch changes.
    """
    def __init__(self, serving, band_prbs, device, *, dmrs_csi="ice", speed_kmh=None, carrier_hz=6.7e9):
        self.serving = np.asarray(serving, dtype=int).copy()
        self.device = torch.device(device)
        shape = (len(serving), len(band_prbs))
        self.last_report = np.full(shape, -1, dtype=np.int64)
        self.power = np.zeros((*shape, 128), dtype=np.float32)
        # Direction is indexed before frequency and polarization to gather
        # just the eight required bins per candidate.
        self.response = torch.empty((*shape, 128, 2, 2, 4), dtype=torch.complex64, device=self.device)
        speed = np.zeros(len(serving)) if speed_kmh is None else np.broadcast_to(speed_kmh, (len(serving),))
        if not np.isfinite(speed).all() or (speed < 0).any() or not np.isfinite(carrier_hz) or carrier_hz <= 0:
            raise ValueError("A finite nonnegative UE speed and positive carrier are required")
        self.doppler_hz = speed * (carrier_hz / (3.6 * 299792458.))
        self.use_aging = bool(np.any(self.doppler_hz > 0))
        self.coherence = np.ones(shape, dtype=np.float32)
        self.age_epoch = 0
        if self.use_aging:
            self.last_cfr = torch.empty((*shape, 2, 256, 4), dtype=torch.complex64, device=self.device)
            self.alternate_response = torch.empty_like(self.response)
        self.epoch = 0
        self.covariance = None
        if dmrs_csi not in ("ice", "rce"):
            raise ValueError("DMRS CSI must be ice or rce")
        from .r19_dmrs import DMRS_NOISE_VARIANCE
        # The adaptive receiver can use just its central PRB (six pilots,
        # twice data EPRE). Use that conservative variance before seeing this grant. The
        # independent-pilot approximation uses historical data Ruu; coherent
        # pilot reuse and age are not forecast from current-slot observations.
        self.dmrs_variance = DMRS_NOISE_VARIANCE if dmrs_csi == "rce" else 0.
        solo_ranks = np.arange(1, 5)[:, None]
        solo_scales = (np.arange(4)[None, :] < solo_ranks) / np.sqrt(solo_ranks)
        pair_ranks = np.array([[1, 1], [1, 2], [2, 1], [2, 2]])[:, :, None]
        pair_scales = (np.arange(2)[None, None, :] < pair_ranks) / np.sqrt(pair_ranks)
        self.scales = [torch.as_tensor(s, dtype=torch.float64, device=self.device)
                       for s in (solo_scales, pair_scales.reshape(4, 4))]

    @torch.inference_mode()
    def publish(self, ids, bands, h, beams, beam_energy, prb_w_over_noise, slot, *, covariance):
        """Publish local estimated H, actual TX eigenbasis and PUSCH PRB/thermal ratio.

        h is [UE,2,256,4]; beams is [UE,4,4]. covariance.lookup(cells,bands,
        directions) returns [candidates,2,16,16] in thermal-noise units, with
        polarization 0's eight directions preceding polarization 1's.
        """
        ids, bands = np.asarray(ids, dtype=int), np.asarray(bands, dtype=int)
        if ids.ndim != 1 or ids.shape != bands.shape or h.shape != (len(ids), 2, 256, 4):
            raise ValueError("provide two local 256-by-4 channel estimates for every report")
        if covariance is None:
            raise ValueError("publishing a forecast requires a frozen pre-grant covariance")
        if np.any(self.last_report[ids,bands] > slot):
            raise ValueError("cannot overwrite a released SRS with an older one")
        ratio = torch.as_tensor(prb_w_over_noise, dtype=torch.float32, device=self.device)
        idx = torch.as_tensor(ids, device=self.device)
        band = torch.as_tensor(bands, device=self.device)
        h = h.to(torch.complex64)
        def precoded_response(cfr):
            response = (cfr @ beams.to(torch.complex64)[:, None]) * ratio.sqrt()[:, None, None, None]
            transformed = torch.fft.fft2(response.unflatten(-2, (2, 8, 16)), dim=(-3, -2), norm="ortho")
            return transformed.flatten(-3,-2).permute(0, 3, 1, 2, 4)
        if self.use_aging:
            # Re-evaluate a past observation under the *current* precoder.
            # The other measured frequency supplies a cold-start sample.
            previous_slot = self.last_report[ids,bands]
            seen = torch.as_tensor((previous_slot >= 0) & (previous_slot < slot), device=self.device)
            earlier = h.flip(1)
            earlier[seen] = self.last_cfr[idx[seen], band[seen]]
            self.alternate_response[idx, band] = precoded_response(earlier)
            self.last_cfr[idx, band] = h
        self.response[idx, band] = precoded_response(h)
        self.power[ids, bands] = np.asarray(beam_energy, dtype=np.float32)
        self.last_report[ids, bands] = slot
        self.covariance = covariance
        self.epoch += 1

    def advance(self, slot):
        """Isotropic-scattering power correlation at mean grant symbol time.

        Quantization changes the admission cache only when the correlation
        changes by a meaningful amount. Neither report nor RF state is read
        from the current physical PUSCH.
        """
        if not self.use_aging:
            return
        from .r19_srs import SRS_SYMBOL_CENTER
        elapsed = np.maximum(0., slot + .5 - self.last_report - SRS_SYMBOL_CENTER) * .0005
        correlation = j0(2 * np.pi * self.doppler_hz[:, None] * elapsed) ** 2
        updated = np.where(self.last_report >= 0, np.rint(16 * correlation) / 16, 1.).astype(np.float32)
        if not np.array_equal(updated, self.coherence):
            self.coherence = updated
            self.age_epoch += 1

    def _columns(self, users, bands, directions, earlier):
        u = torch.as_tensor(users, device=self.device)[:, None]
        b = torch.as_tensor(bands, device=self.device)[:, None]
        # [candidate,frequency,polarization*direction,all four UE eigenmodes].
        bank = self.alternate_response if earlier else self.response
        return bank[u, b, directions].permute(0, 2, 3, 1, 4).flatten(2, 3)

    def _batch(self, users, partners, bands, paired, selected, chol, earlier, peer_earlier):
        columns = self._columns(users, bands, selected, earlier)
        if paired:
            other = self._columns(partners, bands, selected, peer_earlier)
            columns = torch.cat((columns[..., :2], other[..., :2]), dim=-1)
        # At strong-signal UEs the Gram can have a very large eigenvalue.
        # Whiten and solve in double precision for nearly collinear layers.
        white = torch.linalg.solve_triangular(chol, columns.to(torch.complex128), upper=False)
        gram = white.mH @ white
        scale = self.scales[int(paired)]
        normalization = (scale[:, :, None] * scale[:, None, :])[None, :, None]
        r = gram[:, None] * normalization
        inverse = torch.linalg.inv(r + torch.eye(4, device=self.device, dtype=r.dtype))
        mse = inverse.diagonal(dim1=-2, dim2=-1).real
        transfer = r @ inverse
        desired = transfer.diagonal(dim1=-2, dim2=-1).real.clamp_min(0.)
        if self.dmrs_variance:
            # Score the same forecast filters with an additional LS mismatch
            # power L*w^H Ruu w/12 derived from the whitened Gram.
            power = (inverse.mH @ transfer).diagonal(dim1=-2, dim2=-1).real.clamp_min(0.)
            count = scale.count_nonzero(-1)[None, :, None, None]
            variance = desired * mse + self.dmrs_variance * count * power
            sinr = desired.square() / torch.where(variance > 0, variance, 1.)
        else:
            sinr = desired / mse
        return sinr.float().cpu().numpy()

    @torch.inference_mode()
    def evaluate(self, users, partners, bands, *, return_states=False):
        """Return linear SINR [group,4 rank modes,2 users,2 frequencies,4 layers].

        partner=-1 indicates a solo grant with modes rank 1,2,3,4. Pair modes
        are (1,1), (1,2), (2,1), (2,2) in that order. Padding is exactly zero.
        """
        users, partners, bands = (np.asarray(a, dtype=int) for a in (users, partners, bands))
        if users.ndim != 1 or users.shape != partners.shape or users.shape != bands.shape:
            raise ValueError("candidate user, partner and band vectors must match")
        n, b = self.last_report.shape
        paired = partners >= 0
        if (np.any((users < 0) | (users >= n) | (partners < -1) | (partners >= n))
                or np.any((bands < 0) | (bands >= b))):
            raise ValueError("invalid candidate identity or band")
        if (np.any(users == partners) or np.any(self.serving[users[paired]] != self.serving[partners[paired]])
                or np.any(self.last_report[users,bands] < 0) or np.any(self.last_report[partners[paired],bands[paired]] < 0)):
            raise ValueError("candidate requires released SRS reports and distinct same-sector users")
        states = 4 if self.use_aging else 1
        result = np.zeros((len(users), states, 4, 2, 2, 4), dtype=np.float32)
        for use_pair in (False, True):
            indices = np.flatnonzero(paired == use_pair)
            for start in range(0, len(indices), 512):
                idx = indices[start:start+512]
                u, v, b = users[idx], partners[idx], bands[idx]
                directions = select_directions(self.power[u,b], self.power[v,b] if use_pair else None)
                selected = torch.as_tensor(directions, device=self.device)
                disturbance = self.covariance.lookup(self.serving[u], b, directions)
                # SRS supplies the precoder, selected receive directions and
                # an estimate of the future channel. Data detection uses DMRS,
                # so sounding-estimator noise is not a PUSCH disturbance.
                chol = torch.linalg.cholesky(disturbance.to(torch.complex128))
                for state in range(states if use_pair else min(states, 2)):
                    values = self._batch(u, v, b, use_pair, selected, chol, state & 1, state & 2)
                    if use_pair:
                        result[idx, state, :, 0, :, :2] = values[..., :2]
                        result[idx, state, :, 1, :, :2] = values[..., 2:]
                    else:
                        result[idx, state, :, 0] = values
        if not self.use_aging:
            return result[:, 0]
        log_rates = np.log1p(result)
        return log_rates if return_states else self.mix(log_rates, users, partners, bands)

    def mix(self, log_rates, users, partners, bands):
        """Interpolate per-layer spectral efficiency, preserving joint MMSE reception.

        Each UE's current observation has power correlation rho². The
        complementary weight goes to a proxy for a decorrelated response in
        the same transmit basis. A pair uses separate weights for its UEs.
        """
        tail = (slice(None),) + (None,) * 4
        a = (1.-self.coherence[users, bands])[tail]
        b = np.where(partners >= 0, 1.-self.coherence[partners.clip(min=0), bands], 0.)[tail]
        fresh_peer = (1.-a)*log_rates[:, 0] + a*log_rates[:, 1]
        old_peer = (1.-a)*log_rates[:, 2] + a*log_rates[:, 3]
        return np.expm1((1.-b)*fresh_peer + b*old_peer)
