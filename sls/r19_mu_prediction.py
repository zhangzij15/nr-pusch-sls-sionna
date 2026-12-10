"""Grant SINR predictions from released SRS and an earlier DMRS covariance snapshot."""
import numpy as np
import torch
from scipy.special import j0

from .r19_srs import SRS_SYMBOL_CENTER


_OLDER_4 = np.array([[(state >> j) & 1 != 0 for j in range(4)] for state in range(16)], dtype=bool)

# Collision-free per-group stream slot IDs in 0..9 across all valid (owner, rank, layer):
# solo (owner=0, r=1..4) -> 0..9; multi-user (owners 0..3, r<=2) -> 0..2, 3..5, 6..8, 9.
_SLOT_TABLE = np.full((4, 4, 4), -1, dtype=np.int64)
_SLOT_TABLE[0, 0, 0] = 0
_SLOT_TABLE[0, 1, 0], _SLOT_TABLE[0, 1, 1] = 1, 2
_SLOT_TABLE[0, 2, 0], _SLOT_TABLE[0, 2, 1], _SLOT_TABLE[0, 2, 2] = 3, 4, 5
_SLOT_TABLE[0, 3, 0], _SLOT_TABLE[0, 3, 1], _SLOT_TABLE[0, 3, 2], _SLOT_TABLE[0, 3, 3] = 6, 7, 8, 9
_SLOT_TABLE[1, 0, 0] = 3
_SLOT_TABLE[1, 1, 0], _SLOT_TABLE[1, 1, 1] = 4, 5
_SLOT_TABLE[2, 0, 0] = 6
_SLOT_TABLE[2, 1, 0], _SLOT_TABLE[2, 1, 1] = 7, 8
_SLOT_TABLE[3, 0, 0] = 9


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
        self.top4 = np.zeros((*shape, 4), dtype=np.intp)
        self.solo_dirs = np.zeros((*shape, 8), dtype=np.intp)
        self._dirs_valid = np.zeros(shape, dtype=bool)
        # Direction is indexed before frequency and polarization to gather
        # just the eight required bins per candidate.
        self.response = torch.empty((*shape, 128, 2, 2, 4), dtype=torch.complex64, device=self.device)
        self._eye4 = torch.eye(4, device=self.device, dtype=torch.complex128)
        self._older_4_t = torch.as_tensor(_OLDER_4, device=self.device)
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
        p = np.asarray(beam_energy, dtype=np.float32)
        self.power[ids, bands] = p
        if len(ids):
            top4 = np.argsort(-p, axis=-1, kind="stable")[:, :4]
            self.top4[ids, bands] = top4
            score = p.astype(np.float64)
            score[np.arange(len(p))[:, None], top4] += 3.
            self.solo_dirs[ids, bands] = np.argsort(-score, axis=-1, kind="stable")[:, :8]
            self._dirs_valid[ids, bands] = True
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
        inverse = torch.linalg.inv(r + self._eye4)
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

    def _select_group_directions_cached(self, group_users, group_bands):
        present = group_users >= 0
        safe_u = group_users.clip(min=0)
        if not np.all(~present | self._dirs_valid[safe_u, group_bands[:, None]]):
            return _select_group_directions(self.power[safe_u, group_bands[:, None]], present)
        directions = np.empty((len(group_bands), 8), dtype=np.intp)
        solo = group_users[:, 1] < 0
        if solo.any():
            directions[solo] = self.solo_dirs[group_users[solo, 0], group_bands[solo]]
        if not solo.all():
            m_idx = np.flatnonzero(~solo)
            u_m = group_users[m_idx]
            b_m = group_bands[m_idx]
            score = self.power[u_m[:, 0], b_m].astype(np.float64)
            score += self.power[u_m[:, 1], b_m]
            preferred = np.zeros_like(score, dtype=bool)
            r_m = np.arange(len(m_idx))[:, None]
            preferred[r_m, self.top4[u_m[:, 0], b_m]] = True
            preferred[r_m, self.top4[u_m[:, 1], b_m]] = True
            has2 = u_m[:, 2] >= 0
            if has2.any():
                i2 = np.flatnonzero(has2)
                score[i2] += self.power[u_m[i2, 2], b_m[i2]]
                preferred[i2[:, None], self.top4[u_m[i2, 2], b_m[i2]]] = True
                has3 = u_m[:, 3] >= 0
                if has3.any():
                    i3 = np.flatnonzero(has3)
                    score[i3] += self.power[u_m[i3, 3], b_m[i3]]
                    preferred[i3[:, None], self.top4[u_m[i3, 3], b_m[i3]]] = True
            score += 3. * preferred
            directions[m_idx] = np.argsort(-score, axis=-1, kind="stable")[:, :8]
        return directions

    def _prepare_group_queries(self, users, ranks, bands):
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
        if not len(bands):
            return users, ranks, bands, safe, None, None, None, None
        if n + 1 <= 4096 and b <= 32768:
            u_off = (users + 1).astype(np.int64)
            keys = (((((u_off[:, 0] << 12) | u_off[:, 1]) << 12) | u_off[:, 2]) << 12
                    | u_off[:, 3]) << 15 | bands.astype(np.int64)
            _, unique_idx, inverse = np.unique(keys, return_index=True, return_inverse=True)
            group_users, group_bands = users[unique_idx], bands[unique_idx]
        else:
            unique, inverse = np.unique(np.column_stack((users, bands)), axis=0, return_inverse=True)
            group_users, group_bands = unique[:, :4], unique[:, 4]
        directions = self._select_group_directions_cached(group_users, group_bands)
        return users, ranks, bands, safe, group_users, group_bands, directions, inverse

    def _whiten_group_batch(self, users, ranks, bands, group_users, group_bands, group_directions, inv, chol_unique,
                            *, need_previous):
        rows, owners, layer = np.nonzero(np.arange(4) < ranks[..., None])
        start_stream = ranks.cumsum(1) - ranks
        stream = start_stream[rows, owners] + layer
        m = len(bands)
        u_count = len(group_bands)
        use_rank = self.rank_response is not None
        cur_bank = self.rank_response if use_rank else self.response
        prev_bank = (self.alternate_rank_response if use_rank else self.alternate_response) if need_previous else None

        raw_slot = _SLOT_TABLE[owners, ranks[rows, owners] - 1, layer]
        used_slots = np.unique(raw_slot)
        k = len(used_slots)
        if k > 0 and (u_count * k) < (m * 4):
            remap = np.empty(10, dtype=np.int64)
            remap[used_slots] = np.arange(k, dtype=np.int64)
            compact = remap[raw_slot]
            g_stream = inv[rows]
            u_users = np.broadcast_to(group_users[:, :1].clip(min=0), (u_count, k)).copy()
            u_layers = np.zeros((u_count, k), dtype=np.int64)
            u_rank_idx = np.zeros((u_count, k), dtype=np.int64)
            u_scales = np.zeros((u_count, k), dtype=np.float64)
            u_users[g_stream, compact] = users[rows, owners]
            u_layers[g_stream, compact] = layer
            u_rank_idx[g_stream, compact] = ranks[rows, owners] - 1
            u_scales[g_stream, compact] = ranks[rows, owners].astype(np.float64) ** -.5
            stream_slot = np.full((m, 4), k, dtype=np.int64)
            stream_slot[rows, stream] = compact

            u_users_t = torch.as_tensor(u_users[:, :, None], dtype=torch.long, device=self.device)
            g_bands_t = torch.as_tensor(group_bands[:, None, None], dtype=torch.long, device=self.device)
            g_dirs_t = torch.as_tensor(group_directions[:, None], dtype=torch.long, device=self.device)
            u_layers_t = torch.as_tensor(u_layers[:, :, None, None, None, None], dtype=torch.long, device=self.device)
            u_scales_t = torch.as_tensor(u_scales[:, None, None], dtype=torch.float64, device=self.device)
            u_rank_t = (torch.as_tensor(u_rank_idx[:, :, None], dtype=torch.long, device=self.device)
                        if use_rank else None)
            inv_t = torch.as_tensor(inv, dtype=torch.long, device=self.device)
            slot_t = torch.as_tensor(stream_slot, dtype=torch.long, device=self.device)

            def build_cols(bank):
                if use_rank:
                    cfr = bank[u_users_t, g_bands_t, u_rank_t, g_dirs_t]
                else:
                    cfr = bank[u_users_t, g_bands_t, g_dirs_t]
                cfr = torch.take_along_dim(cfr, u_layers_t, dim=-1).squeeze(-1)
                return cfr.permute(0, 3, 4, 2, 1).flatten(2, 3).to(torch.complex128) * u_scales_t

            if need_previous:
                cols_both = torch.cat((build_cols(cur_bank), build_cols(prev_bank)), dim=-1)
                w_both = torch.linalg.solve_triangular(chol_unique, cols_both, upper=False)
                zero_col = w_both.new_zeros((u_count, 2, 16, 1))
                w_cur_pad = torch.cat((w_both[..., :k], zero_col), dim=-1).permute(0, 3, 1, 2)
                w_prev_pad = torch.cat((w_both[..., k:], zero_col), dim=-1).permute(0, 3, 1, 2)
                current = w_cur_pad[inv_t[:, None], slot_t].permute(0, 2, 3, 1).contiguous()
                previous = w_prev_pad[inv_t[:, None], slot_t].permute(0, 2, 3, 1).contiguous()
            else:
                w_cur = torch.linalg.solve_triangular(chol_unique, build_cols(cur_bank), upper=False)
                zero_col = w_cur.new_zeros((u_count, 2, 16, 1))
                w_cur_pad = torch.cat((w_cur, zero_col), dim=-1).permute(0, 3, 1, 2)
                current = w_cur_pad[inv_t[:, None], slot_t].permute(0, 2, 3, 1).contiguous()
                previous = None
            return current, previous, rows, owners, stream, layer

        stream_users = np.broadcast_to(users[:, :1], users.shape).copy()
        stream_users[rows, stream] = users[rows, owners]
        stream_layers = np.zeros_like(users)
        stream_layers[rows, stream] = layer
        stream_rank_idx = np.zeros_like(users)
        stream_rank_idx[rows, stream] = ranks[rows, owners] - 1
        scales = np.zeros_like(ranks, dtype=float)
        scales[rows, stream] = ranks[rows, owners].astype(float) ** -.5

        su_t = torch.as_tensor(stream_users[:, :, None], dtype=torch.long, device=self.device)
        b_t = torch.as_tensor(bands[:, None, None], dtype=torch.long, device=self.device)
        d_t = torch.as_tensor(group_directions[inv][:, None], dtype=torch.long, device=self.device)
        sl_t = torch.as_tensor(stream_layers[:, :, None, None, None, None], dtype=torch.long, device=self.device)
        sc_t = torch.as_tensor(scales[:, None, None], dtype=torch.float64, device=self.device)
        sr_t = (torch.as_tensor(stream_rank_idx[:, :, None], dtype=torch.long, device=self.device)
                if use_rank else None)
        if u_count == m and np.array_equal(inv, np.arange(m)):
            chol = chol_unique
        else:
            chol = chol_unique[torch.as_tensor(inv, dtype=torch.long, device=self.device)]

        def build_direct(bank):
            if use_rank:
                cfr = bank[su_t, b_t, sr_t, d_t]
            else:
                cfr = bank[su_t, b_t, d_t]
            cfr = torch.take_along_dim(cfr, sl_t, dim=-1).squeeze(-1)
            return cfr.permute(0, 3, 4, 2, 1).flatten(2, 3).to(torch.complex128) * sc_t

        if need_previous:
            cols_both = torch.cat((build_direct(cur_bank), build_direct(prev_bank)), dim=-1)
            w_both = torch.linalg.solve_triangular(chol, cols_both, upper=False)
            current, previous = w_both[..., :4].contiguous(), w_both[..., 4:].contiguous()
        else:
            current = torch.linalg.solve_triangular(chol, build_direct(cur_bank), upper=False)
            previous = None
        return current, previous, rows, owners, stream, layer

    @torch.inference_mode()
    def evaluate_groups(self, users, ranks, bands):
        """Forecast up to four streams, using -1/0 for unused user/rank slots."""
        users, ranks, bands, safe, group_users, group_bands, directions, inverse = self._prepare_group_queries(
            users, ranks, bands)
        result = np.zeros((*users.shape, 2, 4), dtype=np.float32)
        if not len(bands):
            return result
        cov_lookup = (None if self.covariance is None
                      else getattr(self.covariance, "_lookup_unchecked", self.covariance.lookup))
        for start in range(0, len(bands), 512):
            end = min(start + 512, len(bands))
            section = slice(start, end)
            ids, inv = np.unique(inverse[section], return_inverse=True)
            covariance = cov_lookup(self.serving[group_users[ids, 0]], group_bands[ids], directions[ids])
            chol_unique = torch.linalg.cholesky(covariance.to(device=self.device, dtype=torch.complex128))
            values, rows, owners, stream, layer = self._forecast_group_batch(
                safe[section], ranks[section], bands[section],
                group_users[ids], group_bands[ids], directions[ids], inv, chol_unique)
            result[rows + start, owners, :, layer] = values[rows, :, stream]
        return result

    def _forecast_group_batch(self, users, ranks, bands, group_users, group_bands, group_directions, inv, chol_unique):
        current, previous, rows, owners, stream, layer = self._whiten_group_batch(
            users, ranks, bands, group_users, group_bands, group_directions, inv, chol_unique,
            need_previous=self.use_aging)
        count = torch.as_tensor(ranks.sum(1)[:, None, None], device=self.device)
        if not self.use_aging:
            values = self._sinr_from_gram(current.mH @ current, count)
        else:
            m = len(bands)
            weights = np.where(ranks > 0, self.coherence[users, bands[:, None]], 1.)
            stream_owner = np.zeros_like(users)
            stream_owner[rows, stream] = owners
            stream_owner_t = torch.as_tensor(stream_owner, dtype=torch.long, device=self.device)
            rate = current.real.new_zeros((m, 2, 4))
            states = 1 << int((ranks > 0).sum(1).max())
            state_weights = np.where(
                _OLDER_4[:states, None, :], 1. - weights[None, :, :], weights[None, :, :]).prod(axis=2)
            state_weights_t = torch.as_tensor(state_weights, dtype=torch.float64, device=self.device)
            for state in range(states):
                active = np.flatnonzero(state_weights[state] > 0.)
                if not active.size:
                    continue
                if active.size == m:
                    if state == 0:
                        white_channels = current
                    else:
                        white_channels = torch.where(
                            self._older_4_t[state][stream_owner_t][:, None, None], previous, current)
                    sinr = self._sinr_from_gram(white_channels.mH @ white_channels, count)
                    rate += state_weights_t[state, :, None, None] * torch.log1p(sinr)
                else:
                    act_t = torch.as_tensor(active, dtype=torch.long, device=self.device)
                    if state == 0:
                        white_channels = current[act_t]
                    else:
                        white_channels = torch.where(
                            self._older_4_t[state][stream_owner_t[act_t]][:, None, None],
                            previous[act_t], current[act_t])
                    sinr = self._sinr_from_gram(white_channels.mH @ white_channels, count[act_t])
                    rate[act_t] += state_weights_t[state, act_t, None, None] * torch.log1p(sinr)
            values = torch.expm1(rate)
        return values.float().cpu().numpy(), rows, owners, stream, layer

    @torch.inference_mode()
    def evaluate_group_states(self, users, ranks, bands):
        """Return per-group float64 log1p(sinr) arrays of shape [2^K, 2, 4] (stream layout)."""
        users, ranks, bands, safe, group_users, group_bands, directions, inverse = self._prepare_group_queries(
            users, ranks, bands)
        if not len(bands):
            return []
        cov_lookup = (None if self.covariance is None
                      else getattr(self.covariance, "_lookup_unchecked", self.covariance.lookup))
        out = []
        for start in range(0, len(bands), 512):
            end = min(start + 512, len(bands))
            section = slice(start, end)
            ids, inv = np.unique(inverse[section], return_inverse=True)
            covariance = cov_lookup(self.serving[group_users[ids, 0]], group_bands[ids], directions[ids])
            chol_unique = torch.linalg.cholesky(covariance.to(device=self.device, dtype=torch.complex128))
            sec_users = safe[section]
            sec_ranks = ranks[section]
            sec_bands = bands[section]
            current, previous, rows, owners, stream, _ = self._whiten_group_batch(
                sec_users, sec_ranks, sec_bands,
                group_users[ids], group_bands[ids], directions[ids], inv, chol_unique,
                need_previous=self.use_aging)
            m = len(sec_bands)
            count = torch.as_tensor(sec_ranks.sum(1)[:, None, None], device=self.device)
            if not self.use_aging:
                log_s = torch.log1p(self._sinr_from_gram(current.mH @ current, count)).cpu().numpy()
                for i in range(m):
                    out.append(log_s[i:i + 1].copy())
            else:
                stream_owner = np.zeros_like(sec_users)
                stream_owner[rows, stream] = owners
                stream_owner_t = torch.as_tensor(stream_owner, dtype=torch.long, device=self.device)
                n_states_row = 1 << (sec_ranks > 0).sum(1)
                max_states = int(n_states_row.max())
                buf_t = current.real.new_zeros((m, max_states, 2, 4))
                for state in range(max_states):
                    active = np.flatnonzero(state < n_states_row)
                    if active.size == m:
                        if state == 0:
                            white_channels = current
                        else:
                            white_channels = torch.where(
                                self._older_4_t[state][stream_owner_t][:, None, None], previous, current)
                        sinr = self._sinr_from_gram(white_channels.mH @ white_channels, count)
                        buf_t[:, state] = torch.log1p(sinr)
                    else:
                        act_t = torch.as_tensor(active, dtype=torch.long, device=self.device)
                        if state == 0:
                            white_channels = current[act_t]
                        else:
                            white_channels = torch.where(
                                self._older_4_t[state][stream_owner_t[act_t]][:, None, None],
                                previous[act_t], current[act_t])
                        sinr = self._sinr_from_gram(white_channels.mH @ white_channels, count[act_t])
                        buf_t[act_t, state] = torch.log1p(sinr)
                buf = buf_t.cpu().numpy()
                for i in range(m):
                    out.append(buf[i, :int(n_states_row[i])].copy())
        return out

    @torch.inference_mode()
    def mix_group_rates(self, rates):
        """Convert float64 mixed log1p-SINR rates to float32 linear SINR on self.device."""
        t = torch.from_numpy(np.ascontiguousarray(rates, dtype=np.float64))
        if self.device.type != "cpu":
            t = t.to(self.device)
        return torch.expm1(t).float().cpu().numpy()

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
        if len(users):
            cov_lookup = (None if self.covariance is None
                          else getattr(self.covariance, "_lookup_unchecked", self.covariance.lookup))
            for use_pair in (False, True):
                indices = np.flatnonzero(paired == use_pair)
                for start in range(0, len(indices), 512):
                    idx = indices[start:start+512]
                    u, v, b = users[idx], partners[idx], bands[idx]
                    if not use_pair and self._dirs_valid[u, b].all():
                        directions = self.solo_dirs[u, b]
                    elif use_pair and self._dirs_valid[u, b].all() and self._dirs_valid[v, b].all():
                        score = self.power[u, b].astype(np.float64)
                        score += self.power[v, b]
                        preferred = np.zeros_like(score, dtype=bool)
                        r_p = np.arange(len(u))[:, None]
                        preferred[r_p, self.top4[u, b]] = True
                        preferred[r_p, self.top4[v, b]] = True
                        score += 3. * preferred
                        directions = np.argsort(-score, axis=-1, kind="stable")[:, :8]
                    else:
                        directions = select_directions(self.power[u,b], self.power[v,b] if use_pair else None)
                    selected = torch.as_tensor(directions, device=self.device)
                    disturbance = cov_lookup(self.serving[u], b, directions)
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
