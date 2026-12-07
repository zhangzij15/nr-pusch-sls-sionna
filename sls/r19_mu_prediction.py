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
    if len(count) != n_groups or np.any((count < 1) | (count > 4)):
        raise ValueError("each occupied group must contain one to four users")
    order = np.argsort(inverse, kind="stable")
    end = np.cumsum(count)
    if np.any(count > 2):
        position = end[:, None] - count[:, None] + np.arange(4)
        valid = position < end[:, None]
        return _select_group_directions(powers[order[np.minimum(position, len(order) - 1)]], valid)
    first = order[end - count]
    second = order[end - 1]
    return select_directions(powers[first], powers[second], paired=count == 2)


def _select_group_directions(profiles, present):
    """Combine normalized beam powers and give each UE's best directions a bonus."""
    score = (profiles.astype(np.float64) * present[..., None]).sum(1)
    top = np.argsort(-profiles, axis=-1, kind="stable")[..., :4]
    groups, users = np.nonzero(present)
    preferred = np.zeros_like(score, dtype=bool)
    preferred[groups[:, None], top[groups, users]] = True
    return np.argsort(-(score + 3. * preferred), axis=-1, kind="stable")[:, :8]


class MatchedPrediction:
    """Hold the latest reported channel per UE/band for pre-grant joint MMSE scoring.

    evaluate never queries propagation or the current grant's DMRS. Reports
    can have different ages within a pair. The disturbance snapshot is frozen
    at publication so the scheduler can cache scores until epoch changes.
    """
    def __init__(self, serving, band_prbs, device, *, dmrs_csi="ice", speed_kmh=None, carrier_hz=6.7e9,
                 dmrs_symbols=1):
        self.serving = np.asarray(serving, dtype=int).copy()
        self.device = torch.device(device)
        shape = (len(serving), len(band_prbs))
        self.last_report = np.full(shape, -1, dtype=np.int64)
        self.power = np.zeros((*shape, 128), dtype=np.float32)
        # Direction is indexed before frequency and polarization to gather
        # just the eight required bins per candidate.
        self.response = torch.empty((*shape, 128, 2, 2, 4), dtype=torch.complex64, device=self.device)
        self.rank_response = None
        self.alternate_rank_response = None
        self._rank_mode = None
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
        if dmrs_symbols not in (1, 2):
            raise ValueError("DMRS must use one or two symbols")
        from .r19_dmrs import DMRS_NOISE_VARIANCE
        # The adaptive receiver can use just its central PRB (six pilots,
        # twice data EPRE). Use that conservative variance before seeing this grant. The
        # independent-pilot approximation uses historical data Ruu; coherent
        # pilot reuse and age are not forecast from current-slot observations.
        self.dmrs_variance = DMRS_NOISE_VARIANCE / dmrs_symbols if dmrs_csi == "rce" else 0.
        solo_ranks = np.arange(1, 5)[:, None]
        solo_scales = (np.arange(4)[None, :] < solo_ranks) / np.sqrt(solo_ranks)
        pair_ranks = np.array([[1, 1], [1, 2], [2, 1], [2, 2]])[:, :, None]
        pair_scales = (np.arange(2)[None, None, :] < pair_ranks) / np.sqrt(pair_ranks)
        self.scales = [torch.as_tensor(s, dtype=torch.float64, device=self.device)
                       for s in (solo_scales, pair_scales.reshape(4, 4))]

    @torch.inference_mode()
    def publish(self, ids, bands, h, beams, beam_energy, prb_w_over_noise, slot, *, covariance, rank_beams=None):
        """Publish local estimated H, actual TX eigenbasis (or per-rank TPMI beams) and PUSCH PRB/thermal ratio.

        h is [UE,2,256,4]; beams is [UE,4,4]; optional rank_beams is [UE,4,4,4].
        covariance.lookup(cells,bands,directions) returns [candidates,2,16,16]
        in thermal-noise units, with polarization 0's eight directions preceding
        polarization 1's.
        """
        ids, bands = np.asarray(ids, dtype=int), np.asarray(bands, dtype=int)
        if ids.ndim != 1 or ids.shape != bands.shape or h.shape != (len(ids), 2, 256, 4):
            raise ValueError("provide two local 256-by-4 channel estimates for every report")
        if covariance is None:
            raise ValueError("publishing a forecast requires a frozen pre-grant covariance")
        if np.any(self.last_report[ids,bands] > slot):
            raise ValueError("cannot overwrite a released SRS with an older one")
        uses_rank_beams = rank_beams is not None
        if self._rank_mode is None:
            self._rank_mode = uses_rank_beams
        elif self._rank_mode != uses_rank_beams:
            raise ValueError("MatchedPrediction cannot mix rank-independent beams and per-rank rank_beams")
        ratio = torch.as_tensor(prb_w_over_noise, dtype=torch.float32, device=self.device)
        idx = torch.as_tensor(ids, device=self.device)
        band = torch.as_tensor(bands, device=self.device)
        h = h.to(torch.complex64)
        if uses_rank_beams:
            rb = torch.as_tensor(rank_beams, dtype=torch.complex64, device=self.device)
            if rb.shape != (len(ids), 4, 4, 4):
                raise ValueError(f"rank_beams must have shape [{len(ids)}, 4, 4, 4], got {tuple(rb.shape)}")
            if self.rank_response is None:
                shape = self.last_report.shape
                self.rank_response = torch.empty((*shape, 4, 128, 2, 2, 4), dtype=torch.complex64, device=self.device)
                if self.use_aging:
                    self.alternate_rank_response = torch.empty_like(self.rank_response)
            def precoded_rank_response(cfr):
                scaled = cfr * ratio.sqrt()[:, None, None, None]
                transformed = torch.fft.fft2(scaled.unflatten(-2, (2, 8, 16)), dim=(-3, -2), norm="ortho")
                basis = transformed.flatten(-3, -2).permute(0, 3, 1, 2, 4).reshape(len(ids), 1, 512, 4)
                return (basis @ rb).reshape(len(ids), 4, 128, 2, 2, 4)
            if self.use_aging:
                previous_slot = self.last_report[ids, bands]
                seen = torch.as_tensor((previous_slot >= 0) & (previous_slot < slot), device=self.device)
                earlier = h.flip(1)
                earlier[seen] = self.last_cfr[idx[seen], band[seen]]
                self.alternate_rank_response[idx, band] = precoded_rank_response(earlier)
                self.last_cfr[idx, band] = h
            rank_resp = precoded_rank_response(h)
            self.rank_response[idx, band] = rank_resp
            self.response[idx, band] = rank_resp[:, 3]
        else:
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

    def _rank_columns(self, users, bands, directions, earlier, *, rank_indices):
        u = torch.as_tensor(users, device=self.device)[:, None, None]
        b = torch.as_tensor(bands, device=self.device)[:, None, None]
        r = torch.as_tensor(rank_indices, device=self.device)[None, :, None]
        bank = self.alternate_rank_response if earlier else self.rank_response
        return bank[u, b, r, directions[:, None]].permute(0, 1, 3, 4, 2, 5).flatten(3, 4)

    def _batch(self, users, partners, bands, paired, selected, chol, earlier, peer_earlier):
        if self.rank_response is not None:
            if paired:
                first = self._rank_columns(users, bands, selected, earlier, rank_indices=(0, 1))[..., :2]
                other = self._rank_columns(partners, bands, selected, peer_earlier, rank_indices=(0, 1))[..., :2]
                columns = torch.cat((first[:, [0, 0, 1, 1]], other[:, [0, 1, 0, 1]]), dim=-1)
            else:
                columns = self._rank_columns(users, bands, selected, earlier, rank_indices=(0, 1, 2, 3))
            white = torch.linalg.solve_triangular(chol[:, None], columns.to(torch.complex128), upper=False)
            scale = self.scales[int(paired)]
            white = white * scale[None, :, None, None, :]
            r = white.mH @ white
            count = scale.count_nonzero(-1)[None, :, None, None]
            return self._sinr_from_gram(r, count).float().cpu().numpy()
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
        count = scale.count_nonzero(-1)[None, :, None, None]
        return self._sinr_from_gram(r, count).float().cpu().numpy()

    def _sinr_from_gram(self, r, count):
        inverse = torch.linalg.inv(r + torch.eye(4, device=self.device, dtype=r.dtype))
        mse = inverse.diagonal(dim1=-2, dim2=-1).real
        transfer = r @ inverse
        desired = transfer.diagonal(dim1=-2, dim2=-1).real.clamp_min(0.)
        if self.dmrs_variance:
            # Score the same forecast filters with an additional LS mismatch
            # power L*w^H Ruu w/12 derived from the whitened Gram.
            power = (inverse.mH @ transfer).diagonal(dim1=-2, dim2=-1).real.clamp_min(0.)
            variance = desired * mse + self.dmrs_variance * count * power
            sinr = desired.square() / torch.where(variance > 0, variance, 1.)
        else:
            sinr = desired / mse
        return sinr

    @torch.inference_mode()
    def evaluate_groups(self, users, ranks, bands):
        """Forecast up to four streams, using -1/0 for unused user/rank slots."""
        users, ranks, bands = (np.asarray(a, dtype=int) for a in (users, ranks, bands))
        shape = (len(bands), 4)
        if users.shape != shape or ranks.shape != shape or bands.ndim != 1:
            raise ValueError("provide four candidate positions and one band per group")
        present = users >= 0
        counts = present.sum(1)
        layers = ranks.sum(1)
        n, b = self.last_report.shape
        if (np.any((users < -1) | (users >= n)) or np.any((bands < 0) | (bands >= b))
                or np.any((ranks > 0) != present) or np.any(ranks < 0)
                or np.any((counts < 1) | (layers > 4)) or np.any((counts > 1) & (ranks.max(1) > 2))
                or np.any(~present[:, :1]) or np.any(np.diff(present.astype(int), axis=1) > 0)):
            raise ValueError("a group needs one to four distinct users and at most four layers")
        safe = users.clip(min=0)
        if (np.any(present & (self.serving[safe] != self.serving[users[:, :1]]))
                or np.any(present & (self.last_report[safe, bands[:, None]] < 0))
                or np.any((np.diff(users, axis=1) <= 0) & present[:, 1:])):
            raise ValueError("candidate users must be ordered, distinct, served by the same cell, and have released SRS")
        result = np.zeros((*shape, 2, 4), dtype=np.float32)
        if not len(bands):
            return result
        unique, inverse = np.unique(np.column_stack((users, bands)), axis=0, return_inverse=True)
        group_users, group_bands = unique[:, :4], unique[:, 4]
        directions = _select_group_directions(self.power[group_users.clip(min=0), group_bands[:, None]], group_users >= 0)
        for start in range(0, len(bands), 512):
            end = min(start + 512, len(bands))
            section = slice(start, end)
            ids, inv = np.unique(inverse[section], return_inverse=True)
            covariance = self.covariance.lookup(self.serving[group_users[ids, 0]], group_bands[ids], directions[ids])
            chol = torch.linalg.cholesky(covariance.to(device=self.device, dtype=torch.complex128))[inv]
            values, rows, owners, stream, layer = self._forecast_group_batch(
                safe[section], ranks[section], bands[section], directions[inverse[section]], chol)
            result[rows + start, owners, :, layer] = values[rows, :, stream]
        return result

    def _forecast_group_batch(self, users, ranks, bands, directions, chol):
        rows, owners, layer = np.nonzero(np.arange(4) < ranks[..., None])
        start_stream = ranks.cumsum(1) - ranks
        stream = start_stream[rows, owners] + layer
        stream_users = np.broadcast_to(users[:, :1], users.shape).copy()
        stream_users[rows, stream] = users[rows, owners]
        stream_layers = np.zeros_like(users)
        stream_layers[rows, stream] = layer
        stream_rank_idx = np.zeros_like(users)
        stream_rank_idx[rows, stream] = ranks[rows, owners] - 1
        scales = np.zeros_like(ranks, dtype=float)
        scales[rows, stream] = ranks[rows, owners].astype(float) ** -.5
        tensor = lambda x: torch.as_tensor(x, device=self.device)
        use_rank = self.rank_response is not None

        def white(bank):
            if use_rank:
                cfr = bank[tensor(stream_users[:, :, None]), tensor(bands[:, None, None]),
                           tensor(stream_rank_idx[:, :, None]), tensor(directions[:, None])]
            else:
                cfr = bank[tensor(stream_users[:, :, None]), tensor(bands[:, None, None]),
                           tensor(directions[:, None])]
            cfr = torch.take_along_dim(cfr, tensor(stream_layers[:, :, None, None, None, None]), dim=-1).squeeze(-1)
            columns = cfr.permute(0, 3, 4, 2, 1).flatten(2, 3).to(torch.complex128)
            return torch.linalg.solve_triangular(chol, columns * tensor(scales[:, None, None]), upper=False)

        current = white(self.rank_response if use_rank else self.response)
        count = tensor(ranks.sum(1)[:, None, None])
        if not self.use_aging:
            values = self._sinr_from_gram(current.mH @ current, count)
        else:
            previous = white(self.alternate_rank_response if use_rank else self.alternate_response)
            weights = np.where(ranks > 0, self.coherence[users, bands[:, None]], 1.)
            stream_owner = np.zeros_like(users)
            stream_owner[rows, stream] = owners
            rate = current.real.new_zeros((len(bands), 2, 4))
            states = 1 << int((ranks > 0).sum(1).max())
            for state in range(states):
                older = (state & (1 << np.arange(4))) != 0
                weight = np.where(older, 1. - weights, weights).prod(1)
                if not np.any(weight):
                    continue
                white_channels = torch.where(tensor(older[stream_owner])[:, None, None], previous, current)
                sinr = self._sinr_from_gram(white_channels.mH @ white_channels, count)
                rate += tensor(weight[:, None, None]) * torch.log1p(sinr)
            values = torch.expm1(rate)
        return values.float().cpu().numpy(), rows, owners, stream, layer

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
