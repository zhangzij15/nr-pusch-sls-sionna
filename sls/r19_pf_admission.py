"""Cache the R19 first-transmission MCS admission test for PF scheduling."""

import weakref

import numpy as np


class AdmissionCache:
    """Mark exactly the UE/band pairs for which BandLink.select gives an MCS.

    A released SRS report fixes the predicted SINR and capacity-selected rank
    on its band until the next report. Only the UE's OLLA offset and probe
    timer may change within that interval. HARQ retransmissions do not use
    this mask and keep their original resources.
    """

    def __init__(self, link, rank1_rescue=False):
        self.link = link
        self.reports = None
        self._receiver_ref = None
        self._receiver_obj = None
        acceptable = link.tbler <= link.target
        # BandLink casts its input to the table's edge precision and uses
        # right insertion. An upper interval is exactly a >= comparison.
        self.upper_intervals = not (acceptable[..., :-1] & ~acceptable[..., 1:]).any()
        self.has_admissible_cell = acceptable.any(axis=-1)
        boundaries = np.r_[np.float32(0.0), link.snr_boundaries]
        self.thresholds = boundaries[acceptable.argmax(axis=-1)]
        measured = getattr(link, "grant_thresholds", {})
        if link.min_mcs == 0 or measured:
            # Native select rounds linear SINR to float32 before lookup.
            # Express its transitions in float64 alongside the continuous
            # low-MCS table, retaining IEEE ties-to-even at float32 midpoints.
            native = self.thresholds
            midpoint = (np.nextafter(native, np.float32(0.)).astype(float) + native) * .5
            native_edges = np.where(midpoint.astype(np.float32) < native,
                                    np.nextafter(midpoint, np.inf), midpoint)
            self.thresholds = native_edges
        if link.min_mcs == 0:
            self.thresholds = np.concatenate((link.low_threshold, self.thresholds), axis=-1)
            self.has_admissible_cell = np.concatenate((link.low_has_cell, self.has_admissible_cell), axis=-1)
            self.upper_intervals &= link.low_upper_intervals
        for (rank, mcs), edge in measured.items():
            self.thresholds[link.measured_band, rank-1, mcs-link.min_mcs] = edge
            self.has_admissible_cell[link.measured_band, rank-1, mcs-link.min_mcs] = True
        self._rank1_cache = AdmissionCache(link) if rank1_rescue else None
        self._paired_caches = None
        self.rank1_mask = self.rank1_pf_rates = None

    def _same_receiver(self, receiver):
        if self._receiver_ref is not None:
            return self._receiver_ref() is receiver
        return self._receiver_obj is receiver

    def _bind_receiver(self, receiver):
        try:
            self._receiver_ref = weakref.ref(receiver)
            self._receiver_obj = None
        except TypeError:
            self._receiver_ref = None
            self._receiver_obj = receiver

    @staticmethod
    def _available_mask(receiver):
        avail = receiver.available
        if hasattr(avail, "detach"):
            avail = avail.detach().cpu().numpy()
        return np.asarray(avail, dtype=bool)

    @staticmethod
    def _validate_and_scale(offset_db, floor_probe, n_users):
        if isinstance(offset_db, (list, tuple)) and any(isinstance(v, (bool, np.bool_)) for v in offset_db):
            raise ValueError("pass one finite OLLA offset in dB per UE")
        raw_offset = np.asarray(offset_db)
        if raw_offset.dtype.kind == "b":
            raise ValueError("pass one finite OLLA offset in dB per UE")
        offset = np.asarray(raw_offset, dtype=float)
        if offset.shape != (n_users,) or not np.isfinite(offset).all():
            raise ValueError("pass one finite OLLA offset in dB per UE")
        due = True
        if floor_probe is not None:
            due = np.asarray(floor_probe)
            if due.shape != offset.shape or due.dtype.kind != "b":
                raise ValueError("pass one boolean floor_probe flag per UE")
            due = due[:, None]
        scale = 10.0 ** np.clip(offset[:, None, None] / 10.0, -300.0, 300.0)
        return scale, due

    def _refresh(self, receiver, *, fixed_rank=None):
        shape = receiver.last_report.shape
        if self.reports is None or not self._same_receiver(receiver) or self.reports.shape != shape:
            self._bind_receiver(receiver)
            self.reports = np.full(shape, -1, dtype=np.int64)
            candidate_shape = (*shape, len(self.link.mcs))
            self.effective = np.zeros(candidate_shape, dtype=np.float64)
            self.valid = np.zeros(candidate_shape, dtype=bool)
            self.threshold = np.zeros(candidate_shape, dtype=self.thresholds.dtype)
            self.can_probe = np.zeros(shape, dtype=bool)
            if fixed_rank:
                self.fixed_pf_rates = np.zeros(shape)
        reported = self._available_mask(receiver)
        users, bands = np.nonzero(reported & (self.reports != receiver.last_report))
        if not len(users):
            return
        ranks = np.full_like(bands, fixed_rank) if fixed_rank else receiver.rank[users, bands]
        prediction = receiver.pred[users, bands, ranks - 1]
        x, _, _, _ = self.link._inputs(prediction, bands, ranks)
        effective = self.link._effective(x, bands, ranks, self.link.beta[None])
        original = self.link._prob(effective, bands, ranks, self.link.columns[None])
        self.effective[users, bands] = effective
        self.valid[users, bands] = np.isfinite(original) & self.has_admissible_cell[bands, ranks - 1]
        self.threshold[users, bands] = self.thresholds[bands, ranks - 1]
        self.can_probe[users, bands] = original[:, 0] <= self.link.target
        if fixed_rank:
            if getattr(receiver, "rank_policy", "capacity") == "capacity":
                per_frequency = np.log2(1. + prediction[..., :fixed_rank]).sum(axis=-1)
                rates = (self.link.weights[bands] * per_frequency).sum(axis=1)
            else:
                re_per_prb = float(getattr(self.link, "re_per_prb", 156))
                mcs = self.link.select(prediction, bands, ranks)
                p, bits = self.link.probability(prediction, bands, ranks, mcs)
                rates = bits * (1. - p) / (re_per_prb * self.link.widths[bands])
            self.fixed_pf_rates[users, bands] = rates
        self.reports[users, bands] = receiver.last_report[users, bands]

    def _normal(self, receiver, scale, *, fixed_rank=None):
        with np.errstate(over="ignore"):
            adjusted = self.effective * scale
            if self.upper_intervals:
                levels = adjusted.astype(self.threshold.dtype, copy=False)
                feasible = ((levels >= self.threshold) & self.valid).any(axis=2)
            else:
                # Other lookup tables or BLER targets can have disconnected
                # admissible intervals. Evaluate their actual cells in that case.
                users, bands = np.nonzero(self._available_mask(receiver))
                ranks = np.full_like(bands, fixed_rank) if fixed_rank else receiver.rank[users, bands]
                probs = self.link._prob(adjusted[users, bands], bands, ranks, self.link.columns[None])
                feasible = np.zeros_like(self.can_probe)
                feasible[users, bands] = ((probs <= self.link.target) & self.valid[users, bands]).any(axis=1)
        return feasible

    def mask(self, receiver, offset_db, floor_probe=None):
        """Prefer normal admission at SRS-selected rank, then normal rank one.

        When the timer allows probing, try the lowest MCS on rank one before
        the original rank. Rescue exposes its required rank and PF metric to
        the scheduler. Retransmissions keep their existing grant and rank.
        """
        scale, due = self._validate_and_scale(offset_db, floor_probe, receiver.last_report.shape[0])
        self._refresh(receiver)
        preferred = self._normal(receiver, scale)
        avail = self._available_mask(receiver)
        eligible = avail & (preferred | (self.can_probe & due))
        if self._rank1_cache is not None:
            single = self._rank1_cache
            single._refresh(receiver, fixed_rank=1)
            fallback = single._normal(receiver, scale, fixed_rank=1) | (single.can_probe & due)
            self.rank1_mask = avail & (receiver.rank != 1) & ~preferred & fallback
            self.rank1_pf_rates = single.fixed_pf_rates
            eligible |= self.rank1_mask
        return eligible

    def paired_choices(self, receiver, offset_db, floor_probe):
        """Choose a feasible rank up to two for each UE/band in a two-user grant."""
        scale, due = self._validate_and_scale(offset_db, floor_probe, receiver.last_report.shape[0])
        if self._paired_caches is None:
            self._paired_caches = (self._rank1_cache or AdmissionCache(self.link), AdmissionCache(self.link))
        normal, probe = [], []
        for rank, cache in enumerate(self._paired_caches, start=1):
            cache._refresh(receiver, fixed_rank=rank)
            normal.append(cache._normal(receiver, scale, fixed_rank=rank))
            probe.append(cache.can_probe & due)
        one, two = self._paired_caches
        if getattr(receiver, "rank_policy", "capacity") == "headroom":
            if hasattr(receiver, "has_rank_headroom"):
                has_power = receiver.has_rank_headroom(2)
            else:
                has_power = receiver.headroom_db >= 10 * np.log10(2.)
            normal[1] &= has_power
            probe[1] &= has_power
        use_two = normal[1] & (~normal[0] | (two.fixed_pf_rates > one.fixed_pf_rates))
        use_two |= ~normal[0] & ~normal[1] & ~probe[0] & probe[1]
        allowed = self._available_mask(receiver) & (normal[0] | normal[1] | probe[0] | probe[1])
        return allowed, np.where(use_two, 2, 1), np.where(use_two, two.fixed_pf_rates, one.fixed_pf_rates)
