"""Core 5G NR Rel-19 6.7 GHz UMa multi-antenna uplink PUSCH simulation engine."""

from collections import Counter, deque
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch

from sls.config import SimConfig
from sls.harq import HarqManager, _serving_sector_array
from sls.link_adapt import LinkResult
from sls.r19_array import channel_rx_ant, recorded_rx_ant
from sls.traffic import FTP3Traffic, FullBufferSource


BANDS = (65, 65, 65, 65, 13)
FREQUENCIES = tuple(part for n in BANDS for part in (n // 2, n - n // 2))
NETWORK = SimConfig(
    scenario="uma",
    num_rings=1,
    users_per_sector=5,
    carrier_hz=6.7e9,
    num_prbs=273,
    downtilt_deg=4.0,
    max_power_dbm=17.0,
    noise_figure_db=5.0,
    phase=2,
    scheduler="pf",
    link_adaptation="olla",
    harq_max_attempts=4,
    ftp_file_bytes=500_000,
    ftp_lambda_per_ue=0.2,
    drops=1,
)
NATIVE_DMRS_RE_MODEL = "native_ray_phase"
STRATIFIED_DATA_TIMING = "three fixed data strata aligned through Chase retries"
SLOT_CONSTANT_DATA_TIMING = "slot-constant CFR shared by all Chase strata"


def as_numpy(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def save_json(path, record):
    """Write a JSON record atomically without allowing NaN or Infinity."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    out = NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False)
    tmp = Path(out.name)
    try:
        with out:
            out.write(payload)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _strict_equal(left, right):
    """Compare JSON-compatible values without conflating bool with int/float."""
    if isinstance(left, (bool, np.bool_)) or isinstance(right, (bool, np.bool_)):
        return (
            isinstance(left, (bool, np.bool_))
            and isinstance(right, (bool, np.bool_))
            and bool(left) is bool(right)
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_strict_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(_strict_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_strict_equal(left[k], right[k]) for k in left)
    if isinstance(left, (int, np.integer, float, np.floating)) and isinstance(
        right, (int, np.integer, float, np.floating)
    ):
        if isinstance(left, (float, np.floating)) or isinstance(right, (float, np.floating)):
            return float(left) == float(right)
        return int(left) == int(right)
    return type(left) is type(right) and left == right


def _is_strict_int(value):
    return not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, np.integer))


def _valid_nonneg_int_list(values, expected_len=None):
    if not isinstance(values, list):
        return False
    if expected_len is not None and len(values) != expected_len:
        return False
    return not any(not _is_strict_int(v) or int(v) < 0 for v in values)


def resumable_seed(
    path,
    seed,
    signature,
    srs,
    dmrs,
    srs_model,
    *,
    only_full=True,
    num_users=None,
    num_rx_ant=256,
    dmrs_symbols=1,
    precoding="svd",
    codebook_subset="fullyAndPartialAndNonCoherent",
    full_power_mode="full",
    ruu_mode="flat",
):
    """Treat incomplete or mismatched cached results as unfinished seeds."""
    from sls.reporting import read_seed, summarize_single_run

    try:
        row = read_seed(path)
        if recorded_rx_ant({}, row) != num_rx_ant:
            return None
    except (FileNotFoundError, ValueError):
        return None
    if "payload_sha256" not in row:
        return None
    fingerprint = row.get("drop_fingerprint_sha256")
    row_seed = row.get("seed")
    row_dmrs_symbols = row.get("dmrs_symbols", 1)
    if (
        not _is_strict_int(row_seed)
        or not _strict_equal(row_seed, seed)
        or not _strict_equal(row.get("signature"), signature)
        or not _strict_equal((row.get("srs_csi"), row.get("dmrs_csi"), row.get("srs_model")), (srs, dmrs, srs_model))
        or not _is_strict_int(row_dmrs_symbols)
        or not _strict_equal(row_dmrs_symbols, dmrs_symbols)
        or not _strict_equal(row.get("precoding", "svd"), precoding)
        or not _strict_equal(row.get("codebook_subset", "fullyAndPartialAndNonCoherent"), codebook_subset)
        or not _strict_equal(row.get("full_power_mode", "full"), full_power_mode)
        or not _strict_equal(row.get("ruu_mode", "flat"), ruu_mode)
        or not isinstance(fingerprint, str)
        or re.fullmatch("[0-9a-f]{64}", fingerprint) is None
    ):
        return None

    expected = {"full_buffer"} if only_full else {"full_buffer", "ftp3"}
    try:
        warm, measure, device = signature[1:4]
        channel_seed = row["channel"]["seed"]
        runtime = row["runtime_seconds"]
        if (
            not _strict_equal(row["warmup_seconds"], warm * NETWORK.slot_seconds)
            or not _strict_equal(row["measurement_seconds"], measure * NETWORK.slot_seconds)
            or not _strict_equal(row["device"], device)
            or not _is_strict_int(channel_seed)
            or not _strict_equal(channel_seed, seed)
            or isinstance(runtime, (bool, np.bool_))
            or not np.isfinite(runtime)
            or runtime < 0
        ):
            return None
        cases = row["cases"]
        if not isinstance(cases, dict) or set(cases) != expected:
            return None
        fb_bits = cases["full_buffer"]["ue_bits"]
        if not _valid_nonneg_int_list(fb_bits, num_users) or not fb_bits:
            return None
        if num_users is not None:
            channel_users = row["channel"]["users"]
            if not _is_strict_int(channel_users) or not _strict_equal(channel_users, num_users):
                return None
        if not only_full:
            ftp_bits = cases["ftp3"]["ue_bits"]
            ftp_arrivals = cases["ftp3"]["ue_arrived_bits"]
            if not _valid_nonneg_int_list(ftp_bits, len(fb_bits)) or not _valid_nonneg_int_list(
                ftp_arrivals, len(fb_bits)
            ):
                return None
        summarize_single_run([row], traffic="full_buffer")
        if not only_full:
            summarize_single_run([row], traffic="ftp3")
            arrivals = np.asarray(cases["ftp3"]["ue_arrived_bits"])
            if (
                arrivals.ndim != 1
                or arrivals.size != len(fb_bits)
                or arrivals.dtype.kind not in "ui"
                or np.any(arrivals < 0)
            ):
                return None
    except (KeyError, IndexError, AttributeError, TypeError, ValueError, ArithmeticError):
        return None
    return row


def allocate(rates, available, history, eligible, retry, members):
    """Assign at most one contiguous band per user and one user per cell/band."""
    u, n = rates.shape
    assignment = np.where(retry.any(1), retry.argmax(1), -1)
    if u == 0 or len(members) == 0 or members.shape[1] == 0:
        return assignment
    priority = (rates * np.asarray(BANDS) / history[:, None])[members]
    present = (members >= 0)[:, :, None]
    occupied = (retry[members] & present).any(1)
    allowed = (available & eligible[:, None])[members] & present & ~occupied[:, None, :]
    priority = np.where(allowed, priority, -np.inf)
    cells = np.arange(len(members))
    for _ in range(min(n, members.shape[1])):
        best = priority.reshape(len(cells), -1).argmax(axis=1)
        ue, band = np.divmod(best, n)
        selected = np.isfinite(priority[cells, ue, band])
        if not selected.any():
            break
        c, i, b = cells[selected], ue[selected], band[selected]
        assignment[members[c, i]] = b
        priority[c, i, :] = -np.inf
        priority[c, :, b] = -np.inf
    return assignment


def allocate_mu(solo, paired, history, eligible, retry, members, retry_rank, retry_port):
    """Choose the largest feasible solo or paired PF score for each band.

    Each puts at most two layers on a distinct two-port group. A solo new
    grant can use all four ports. Retransmissions retain their port group.
    """
    solo_ok, solo_rank, solo_rate = solo
    pair_ok, pair_rank, pair_rate = paired
    bands = np.where(retry.any(1), retry.argmax(1), -1)
    ranks, ports = retry_rank.copy(), retry_port.copy()
    if len(history) == 0 or len(members) == 0 or members.shape[1] == 0:
        return bands, ranks, ports
    priority_scale = np.asarray(BANDS) / history[:, None]
    available = eligible[:, None] & ~retry.any(axis=1)[:, None]
    sp = np.where(available & solo_ok, solo_rate * priority_scale, -np.inf)[members]
    pp = np.where(available & pair_ok, pair_rate * priority_scale, -np.inf)[members]
    present = (members >= 0)[:, :, None]
    sp = np.where(present, sp, -np.inf)
    pp = np.where(present, pp, -np.inf)
    occupied0 = ((retry & ((ports == 0) | (ranks > 2))[:, None])[members] & present).any(1)
    occupied2 = ((retry & ((ports == 2) | (ranks > 2))[:, None])[members] & present).any(1)
    open_band = ~(occupied0 & occupied2)
    empty = ~occupied0 & ~occupied2
    cells, n_users, n_bands = pp.shape
    cs = np.arange(cells)
    for _ in range(n_bands):
        order = np.argsort(-pp, axis=1, kind="stable")[:, :2]
        pair_scores = np.take_along_axis(pp, order, axis=1)
        first = order[:, 0]
        second = order[:, -1]
        pair_total = pair_scores.sum(axis=1)
        solo_best = sp.max(axis=1)
        double = empty & (n_users >= 2) & np.isfinite(pair_total) & (pair_total >= solo_best)
        pair_single_better = np.isfinite(pair_scores[:, 0]) & (pair_scores[:, 0] > solo_best)
        use_pair_rank = double | ~empty | pair_single_better
        best_solo = sp.argmax(axis=1)
        best = np.where(use_pair_rank, first, best_solo)
        score = np.where(double, pair_total, np.where(use_pair_rank, pair_scores[:, 0], solo_best))
        score = np.where(open_band, score, -np.inf)
        proposed = score.argmax(axis=1)
        c = cs[np.isfinite(score[cs, proposed])]
        if not c.size:
            break
        b = proposed[c]
        i = best[c, b]
        user = members[c, i]
        bands[user] = b
        ranks[user] = np.where(use_pair_rank[c, b], pair_rank[user, b], solo_rank[user, b])
        ports[user] = np.where(occupied0[c, b], 2, 0)
        sp[c, i, :] = pp[c, i, :] = -np.inf
        open_band[c, b] = False
        p = double[c, b]
        c, b = c[p], b[p]
        j = second[c, b]
        user = members[c, j]
        bands[user], ranks[user], ports[user] = b, pair_rank[user, b], 2
        sp[c, j, :] = pp[c, j, :] = -np.inf
    return bands, ranks, ports


class TrafficCase:
    def __init__(
        self,
        name,
        seed,
        serving,
        start,
        end,
        network=NETWORK,
        probe_slots=None,
        trace_slots=0,
        pf_admission=False,
        min_mcs=0,
        rank1_rescue=False,
        mu_irc=False,
        matched_mu=False,
        *,
        dmrs_symbols=1,
    ):
        from sls.r19_dmrs import slot_data_layout

        if not _is_strict_int(start) or not _is_strict_int(end) or int(start) < 0 or int(end) <= int(start):
            raise ValueError("measurement window requires integer boundaries with 0 <= start < end")
        start, end = int(start), int(end)
        cfg = replace(network, traffic=name, seed=seed)
        serving_np = _serving_sector_array(serving, cfg.num_users, cfg.num_sectors)
        self.data_symbols, _ = slot_data_layout(dmrs_symbols)
        self.dmrs_symbols = dmrs_symbols
        if dmrs_symbols == 2 and not (mu_irc and matched_mu and cfg.re_per_prb == 144):
            raise ValueError("Two DMRS symbols require receiver-matched MU and 144 data RE per PRB")
        self.cfg = cfg
        self.traffic = (
            FTP3Traffic(cfg, seed ^ 0x345E, cohort_slots=(start, end))
            if name == "ftp3"
            else FullBufferSource(cfg.num_users)
        )
        # A MAC resource index addresses a full scheduling band, not a PRB.
        self.mac = HarqManager(replace(cfg, num_prbs=len(BANDS)), torch.from_numpy(serving_np))
        groups = [np.flatnonzero(serving_np == s) for s in range(cfg.num_sectors)]
        self.members = np.full((len(groups), max(map(len, groups), default=0)), -1, dtype=int)
        for cell, group in enumerate(groups):
            self.members[cell, : len(group)] = group
        self.present = (self.members >= 0)[:, :, None]
        self.rng = np.random.default_rng(seed ^ 0x458A)
        self.history = np.ones(cfg.num_users)
        self.offset = np.zeros(cfg.num_users)
        self.feedback = deque()
        if probe_slots is not None:
            if not _is_strict_int(probe_slots) or not 0 <= int(probe_slots) <= np.iinfo(np.int64).max:
                raise ValueError("probe_slots must be a non-negative int64 integer or None")
            probe_slots = int(probe_slots)
        self.probe_slots = probe_slots
        self.pf_admission = pf_admission
        self.rank1_rescue = rank1_rescue
        self.mu_irc = mu_irc
        self.matched_mu = matched_mu
        # Independent loops for solo ranks 1/2/3/4 and paired ranks 1/2.
        contexts = 7 if dmrs_symbols == 2 else 6
        self.rank_offsets = np.zeros((cfg.num_users, contexts)) if matched_mu else None
        self.last_context = np.zeros(cfg.num_users, dtype=int)
        self.repeat_probe = np.zeros(cfg.num_users, dtype=bool)
        self.pair_scheduler = None
        self.forecast_errors = []
        if rank1_rescue and not pf_admission:
            raise ValueError("rank-1 recovery requires PF admission")
        if matched_mu and not (pf_admission and mu_irc):
            raise ValueError("receiver-matched MU requires PF admission and MU-IRC")
        self.min_mcs = min_mcs
        self.admission_cache = None
        if pf_admission:
            self.free_band_slots = np.zeros(cfg.num_users, dtype=np.int64)
            self.admissible_slots = np.zeros_like(self.free_band_slots)
        self.last_first = np.full(cfg.num_users, -int(probe_slots or 0), dtype=np.int64)
        self.trace = None
        if trace_slots:
            from sls.r19_feedback_trace import FeedbackTrace

            self.trace = FeedbackTrace(
                cfg.num_users,
                start,
                end,
                trace_slots,
                cfg.slot_seconds,
                min_mcs,
                initial_offset=self.rank_offsets if matched_mu else self.offset,
            )
        self.measured = np.zeros(cfg.num_users, dtype=np.int64)
        self.all_delivered = np.zeros_like(self.measured)
        self.rank_hist = Counter()
        self.counts = Counter()
        self.tx_dbm_sum = 0.0
        self.max_tx_dbm = None
        self.srs_ages = Counter()
        self.attempt_grid = np.zeros((2, 29, 4), dtype=np.int64)
        self.nack_grid = np.zeros_like(self.attempt_grid)
        self.ue_initial_rank_counts = np.zeros((cfg.num_users, 4), dtype=np.int64)
        self.ue_initial_capped_count = np.zeros(cfg.num_users, dtype=np.int64)
        self.ue_initial_target_capped_count = np.zeros(cfg.num_users, dtype=np.int64)
        self.ue_initial_target_dbm_sum = np.zeros(cfg.num_users)
        self.ue_initial_mcs_sum = np.zeros(cfg.num_users, dtype=np.int64)
        self.ue_initial_power_dbm_sum = np.zeros(cfg.num_users)
        self.ue_attempt_rank_counts = np.zeros_like(self.ue_initial_rank_counts)
        self.round_counts = np.zeros((cfg.harq_max_attempts, 2), dtype=np.int64)
        self.cohort_ack = self.cohort_exhausted = 0
        self.pre_window_tbs = None
        self.start = start
        self.ids = np.arange(cfg.num_users)

    def _legacy_grant(self, slot, receiver, link, eligible, retry, probe, overrides, ports):
        mac = self.mac
        rescue = floor = None
        raw_available = as_numpy(receiver.available)
        available = raw_available
        rates = as_numpy(receiver.rates)
        if self.pf_admission or self.mu_irc:
            from sls.r19_pf_admission import AdmissionCache

            if self.admission_cache is None:
                self.admission_cache = AdmissionCache(link, rank1_rescue=self.rank1_rescue)
        if self.pf_admission:
            allowed = self.admission_cache.mask(receiver, self.offset, probe)
            if self.rank1_rescue:
                rates = np.where(self.admission_cache.rank1_mask, self.admission_cache.rank1_pf_rates, rates)
            if slot >= self.start and not self.mu_irc:
                # Count one opportunity per UE/UL slot before competition with other fresh TBs.
                occupied = (retry[self.members] & self.present).any(axis=1)
                free = ~occupied[mac.sector] & eligible.numpy()[:, None]
                self.free_band_slots += (available & free).any(axis=1)
                self.admissible_slots += (allowed & free).any(axis=1)
            available = allowed
        if self.mu_irc:
            paired = self.admission_cache.paired_choices(receiver, self.offset, probe)
            solo_ranks = (
                np.where(self.admission_cache.rank1_mask, 1, receiver.rank)
                if self.rank1_rescue
                else receiver.rank
            )
            if slot >= self.start and self.pf_admission:
                count = (retry[self.members] & self.present).sum(1)
                wide = ((retry & (overrides > 2)[:, None])[self.members] & self.present).any(1)
                empty = count[mac.sector] == 0
                space = (count[mac.sector] < 2) & ~wide[mac.sector]
                self.free_band_slots += (raw_available & space & eligible.numpy()[:, None]).any(1)
                self.admissible_slots += (
                    ((available & empty) | (paired[0] & space)) & eligible.numpy()[:, None]
                ).any(1)
            bands, overrides, ports = allocate_mu(
                (available, solo_ranks, rates),
                paired,
                self.history,
                eligible.numpy(),
                retry,
                self.members,
                overrides,
                ports,
            )
        else:
            bands = allocate(rates, available, self.history, eligible.numpy(), retry, self.members)
        if self.rank1_rescue:
            fresh = (bands >= 0) & ~retry.any(1)
            rescue = fresh & self.admission_cache.rank1_mask[self.ids, bands.clip(min=0)]
            if self.mu_irc:
                rescue &= overrides == 1
            else:
                overrides[rescue] = 1
        pred, ranks = receiver.estimate(bands, rank_override=overrides)
        ranks = np.asarray(ranks, dtype=int)
        if self.trace is not None or self.probe_slots is not None:
            mcs, floor = link.select(pred, bands, ranks, self.offset, floor_probe=probe, return_floor=True)
        else:
            mcs = link.select(pred, bands, ranks, self.offset)
        return bands, ranks, ports, pred, mcs, floor, rescue

    def matched_scheduler(self, link):
        if self.pair_scheduler is None:
            if self.dmrs_symbols == 2:
                from sls.r19_fd_occ_scheduler import FDOCCScheduler

                self.pair_scheduler = FDOCCScheduler(link, self.members)
            else:
                from sls.r19_pair_scheduler import PairScheduler

                self.pair_scheduler = PairScheduler(link, self.members)
        return self.pair_scheduler

    def transmit(self, slot, ul_index, receiver, link):
        t, mac = self.traffic, self.mac
        if slot >= self.start and self.pre_window_tbs is None:
            # Keep these objects alive so their identities cannot be recycled.
            self.pre_window_tbs = {id(tb): tb for tb in mac.pending.values()}
            self.first_measurement_ul = ul_index
        mac.advance(ul_index, t)
        if self.trace is not None:
            self.trace.begin(slot, self.rank_offsets if self.matched_mu else self.offset)
        visible_bits = np.zeros(self.cfg.num_users, dtype=np.int64)
        while self.feedback and self.feedback[0][0] <= ul_index:
            _, sent, first, floor_feedback, context, delivered_feedback = self.feedback.popleft()
            visible_bits += delivered_feedback
            current = self.rank_offsets[self.ids, context] if self.matched_mu else self.offset
            ack_step = self.cfg.olla_step_db * self.cfg.bler_target / (1.0 - self.cfg.bler_target)
            proposed = current + ((first == 1) * ack_step - (first == 0) * self.cfg.olla_step_db)
            updated = proposed.clip(-20, 20)
            if self.matched_mu:
                self.rank_offsets[self.ids, context] = updated
                self.last_context[first >= 0] = context[first >= 0]
                self.offset = self.rank_offsets[self.ids, self.last_context]
            else:
                self.offset = updated
            self.repeat_probe |= floor_feedback & (first == 1) & (self.last_first == sent)
            if self.trace is not None:
                self.trace.feedback(first, proposed, updated)
        beta = self.cfg.pf_beta
        self.history = np.maximum(1.0, beta * self.history + (1.0 - beta) * visible_bits)
        retry_t, eligible = mac.plan(
            ul_index, t.active_mask(), spatial_retries=self.mu_irc, fd_occ=self.dmrs_symbols == 2
        )
        retry = retry_t.numpy()
        probe = (
            None
            if self.probe_slots is None
            else ((slot - self.last_first >= self.probe_slots) | self.repeat_probe)
        )
        overrides, ports = np.zeros(self.cfg.num_users, int), np.zeros(self.cfg.num_users, int)
        for ue, tb in mac.scheduled_retries:
            overrides[ue] = tb.rank
            ports[ue] = tb.dmrs_port_start
        if self.matched_mu:
            scheduler = self.matched_scheduler(link)
            grant = scheduler.allocate(
                receiver,
                self.history,
                eligible.numpy(),
                retry,
                overrides,
                ports,
                self.rank_offsets,
                probe,
                scheduled_retries=mac.scheduled_retries,
                available_bits=t.available_bits,
            )
            bands, ranks, ports = grant.bands, grant.ranks, grant.ports
            pred, mcs, floor, rescue = grant.pred, grant.mcs, grant.floor, grant.rescue
            if slot >= self.start:
                self.free_band_slots += grant.free
                self.admissible_slots += grant.admissible
        else:
            bands, ranks, ports, pred, mcs, floor, rescue = self._legacy_grant(
                slot, receiver, link, eligible, retry, probe, overrides, ports
            )
        prior = np.full(len(bands), -1.0)
        from sls.r19_mu_radio import slot_mean_sinr

        for ue, tb in mac.scheduled_retries:
            mcs[ue] = tb.mcs
            prior[ue] = tb.cumulative_tbler
        on_air = mcs >= 0
        port_args = {"dmrs_port_start": ports} if self.mu_irc else {}
        modulation = np.full(len(bands), 2, dtype=int)
        modulation[on_air] = link.modulation_order[mcs[on_air]]
        physical = (
            receiver.physical(
                slot,
                bands,
                ranks,
                airtime_mask=on_air,
                sample_symbols=None,
                modulation_order=modulation,
                whole_slot=True,
                **port_args,
            )
            if on_air.any()
            else np.zeros((*pred.shape, len(self.data_symbols)), dtype=pred.dtype)
        )
        if self.matched_mu and slot >= self.start and (ul_index - self.first_measurement_ul) % 37 == 0:
            # Compare forecasts on identical, actually transmitted fresh rank-two layers.
            sel = self.ids[on_air & ~retry.any(1) & (ranks == 2)]
            old = receiver.pred[sel, bands[sel], 1, :, :2]
            new = pred[sel, :, :2]
            truth = slot_mean_sinr(physical[sel, :, :2], self.dmrs_symbols)
            positive = (old > 0) & (new > 0) & (truth > 0)
            if len(sel):
                errors = [10 * (np.log10(x[positive]) - np.log10(truth[positive])) for x in (old, new)]
                self.forecast_errors.append((truth.size, *errors))
        combined = physical.copy()
        for ue, tb in mac.scheduled_retries:
            combined[ue] += tb.summed_sinr.numpy()[0]
        probability, capacity = link.probability(combined, bands, ranks, mcs)
        marginal = probability.copy()
        is_retry = prior > 0
        marginal[is_retry] = np.minimum(marginal[is_retry], prior[is_retry])
        probability[is_retry] = marginal[is_retry] / prior[is_retry]
        # Draw by UE/slot for common random numbers in the two traffic cases.
        ack = np.where(on_air, self.rng.random(len(bands)) >= probability, -1).astype(np.int32)
        if slot >= self.start:
            round_index = np.zeros(len(bands), dtype=int)
            if self.rank1_rescue:
                self.counts["rank1_recovery_first"] += int((rescue & on_air).sum())
                self.counts["rank1_recovery_first_nacks"] += int((rescue & (ack == 0)).sum())
            belongs = on_air.copy()
            for ue, tb in mac.scheduled_retries:
                round_index[ue] = tb.attempts
                belongs[ue] = id(tb) not in self.pre_window_tbs
            np.add.at(self.round_counts[:, 0], round_index[on_air], 1)
            np.add.at(self.round_counts[:, 1], round_index[on_air], ack[on_air] == 0)
            self.cohort_ack += int((belongs & (ack == 1)).sum())
            final_round = round_index == self.cfg.harq_max_attempts - 1
            self.cohort_exhausted += int((belongs & final_round & (ack == 0)).sum())
        sample = LinkResult(
            *(
                torch.as_tensor(x)
                for x in (
                    mcs,
                    probability,
                    capacity,
                    ack,
                    np.where(ack == 1, capacity, 0),
                    (bands >= 0) & ~on_air,
                    marginal,
                )
            )
        )
        fresh = replace(sample, mcs=sample.mcs.masked_fill(retry_t.any(1), -1))
        grant = np.zeros_like(retry)
        grant[self.ids[on_air], bands[on_air]] = True
        obs = np.zeros((*retry.shape, *physical.shape[1:]), dtype=physical.dtype)
        obs[self.ids[on_air], bands[on_air]] = physical[on_air]
        context = np.zeros(len(bands), dtype=int)
        if self.matched_mu:
            key = mac.sector[on_air] * len(BANDS) + bands[on_air]
            context[on_air] = ranks[on_air] - 1 + 4 * (np.bincount(key)[key] > 1)
            nacks = self.ids[ack == 0]
            forecast_offset = np.where(floor[nacks], 0.0, self.rank_offsets[nacks, context[nacks]])
            port_args["scheduling_forecasts"] = self.pair_scheduler.nack_forecasts(
                nacks, pred[nacks], bands[nacks], ranks[nacks], mcs[nacks], forecast_offset
            )
        delivered = mac.finish(
            ul_index,
            slot + 1,
            torch.from_numpy(grant & ~retry),
            torch.from_numpy(obs),
            fresh,
            sample,
            t,
            ranks=ranks,
            **port_args,
        ).numpy()
        self.all_delivered += delivered
        if slot >= self.start:
            self.measured += delivered
            active = self.ids[on_air]
            target = receiver.power_dbm[active, bands[active]]
            emitted = target
            if getattr(receiver, "precoding", "svd") == "codebook":
                emitted = receiver.emitted_power_dbm(active, bands[active], ranks[active])
            first = ~is_retry[active]
            initial = active[first]
            dbm = emitted[first]
            self.ue_initial_target_capped_count[initial] += target[first] >= self.cfg.max_power_dbm
            self.ue_initial_target_dbm_sum[initial] += target[first]
            self.ue_initial_rank_counts[initial, ranks[initial] - 1] += 1
            self.ue_initial_capped_count[initial] += dbm >= self.cfg.max_power_dbm
            self.ue_initial_power_dbm_sum[initial] += dbm
            self.ue_initial_mcs_sum[initial] += mcs[initial]
            self.rank_hist.update(ranks[on_air].tolist())
            self.ue_attempt_rank_counts[self.ids[on_air], ranks[on_air] - 1] += 1
            index = (is_retry[on_air].astype(int), mcs[on_air], ranks[on_air] - 1)
            np.add.at(self.attempt_grid, index, 1)
            np.add.at(self.nack_grid, index, ack[on_air] == 0)
            self.counts["first_attempts"] += int((on_air & ~is_retry).sum())
            self.counts["first_nacks"] += int(((ack == 0) & ~is_retry).sum())
            self.counts["retries"] += int(is_retry.sum())
            self.counts["outage"] += int(((bands >= 0) & ~on_air).sum())
            if self.mu_irc:
                key = mac.sector[on_air] * len(BANDS) + bands[on_air]
                freq, multiplicity = np.unique(key, return_counts=True)
                self.counts["used_prb_slots"] += int(np.asarray(BANDS)[freq % len(BANDS)].sum())
                self.counts["occupied_cell_band_slots"] += len(freq)
                shared = multiplicity > 1
                self.counts["mu_shared_cell_band_slots"] += int(shared.sum())
                self.counts["mu_shared_ue_attempts"] += int(multiplicity[shared].sum())
                if self.dmrs_symbols == 2:
                    for size in (2, 3, 4):
                        self.counts[f"mu_shared_groups_{size}"] += int((multiplicity == size).sum())
                joint_layers = np.bincount(key, weights=ranks[on_air])[freq[multiplicity == 2]]
                for count in (2, 3, 4):
                    self.counts[f"mu_pair_layers_{count}"] += int((joint_layers == count).sum())
            else:
                self.counts["used_prb_slots"] += int(np.asarray(BANDS)[bands[on_air]].sum())
            self.counts["power_target_capped_attempts"] += int(np.count_nonzero(target >= self.cfg.max_power_dbm))
            if emitted.size:
                self.tx_dbm_sum += float(emitted.sum())
                peak = float(emitted.max())
                self.max_tx_dbm = peak if self.max_tx_dbm is None else max(self.max_tx_dbm, peak)
                self.counts["power_capped_attempts"] += int(np.count_nonzero(emitted >= self.cfg.max_power_dbm))
                age = slot - receiver.last_report[self.ids[on_air], bands[on_air]]
                self.srs_ages.update(age.tolist())
        self.last_first[on_air & ~is_retry] = slot
        self.repeat_probe[on_air & ~is_retry] = False
        if self.trace is not None:
            self.trace.record(
                bands,
                BANDS,
                mcs,
                ack,
                is_retry,
                floor,
                delivered,
                self.rank_offsets if self.matched_mu else self.offset,
            )
        self.feedback.append(
            (
                ul_index + self.cfg.harq_rtt_ul_slots,
                slot,
                np.where(is_retry, -1, ack),
                np.zeros(len(bands), dtype=bool) if floor is None else floor.copy(),
                context,
                delivered,
            )
        )

    def result(self):
        arrivals = None
        ledger = self.traffic.report()
        if ledger is not None:
            ids = [file[0] for file in self.traffic.cohort]
            arrivals = (np.bincount(ids, minlength=len(self.ids)) * self.cfg.ftp_file_bytes * 8).tolist()
            if ledger["delivered_bits"] != int(self.all_delivered.sum()) or (
                ledger["arrived_bits"] != ledger["pending_bits"] + ledger["delivered_bits"]
            ):
                raise RuntimeError("FTP payload accounting mismatch")
        radio_counts = [
            dict(
                attempt=("initial", "retry")[i],
                mcs=int(j),
                rank=int(k + 1),
                tbs_count=int(self.attempt_grid[i, j, k]),
                nacks=int(self.nack_grid[i, j, k]),
            )
            for i, j, k in zip(*np.nonzero(self.attempt_grid))
        ]
        pending = sum(
            id(tb) not in self.pre_window_tbs
            for tb in self.mac.pending.values()
            if self.pre_window_tbs is not None
        )
        if self.counts["first_attempts"] != self.cohort_ack + self.cohort_exhausted + pending:
            raise RuntimeError("measurement-cohort transport block accounting mismatch")
        diagnostics = {"ue_offset_end_db": self.offset.tolist()}
        if self.trace is not None:
            diagnostics["windows"] = self.trace.result()
        if self.pf_admission:
            diagnostics.update(
                ue_free_band_slots=self.free_band_slots.tolist(),
                ue_admissible_slots=self.admissible_slots.tolist(),
            )
        if self.matched_mu:
            diagnostics["ue_olla_by_context_db"] = self.rank_offsets.tolist()
            diagnostics["ue_last_olla_context"] = self.last_context.tolist()
            points = sum(row[0] for row in self.forecast_errors)
            stats = {"total_layer_frequency_points": points, "sample_interval_slots": 185, "rank": 2}
            for index, key in enumerate(("previous_su", "matched_mu"), 1):
                errors = (
                    np.concatenate([row[index] for row in self.forecast_errors])
                    if self.forecast_errors
                    else np.empty(0)
                )
                stats[key] = dict(
                    points=len(errors),
                    mean_abs_db=float(np.abs(errors).mean()) if len(errors) else None,
                    signed_p5_p50_p95_db=np.percentile(errors, [5, 50, 95]).tolist() if len(errors) else [],
                )
            diagnostics["same_grant_forecast_error"] = stats
        return dict(
            **diagnostics,
            min_mcs=self.min_mcs,
            ue_bits=self.measured.tolist(),
            ue_arrived_bits=arrivals,
            rank_attempts=dict(self.rank_hist),
            ue_attempt_rank_counts=self.ue_attempt_rank_counts.tolist(),
            harq_cohort=dict(
                initial=self.counts["first_attempts"],
                resolved_ack=self.cohort_ack,
                exhausted=self.cohort_exhausted,
                pending=pending,
            ),
            harq_rounds=[
                dict(attempt=i + 1, tbs_count=int(v[0]), nacks=int(v[1]))
                for i, v in enumerate(self.round_counts)
            ],
            radio_counts=radio_counts,
            ue_initial_rank_counts=self.ue_initial_rank_counts.tolist(),
            power_statistics_basis="radiated_after_precoding",
            ue_initial_target_capped_count=self.ue_initial_target_capped_count.tolist(),
            ue_initial_target_dbm_sum=self.ue_initial_target_dbm_sum.tolist(),
            ue_initial_capped_count=self.ue_initial_capped_count.tolist(),
            ue_initial_power_dbm_sum=self.ue_initial_power_dbm_sum.tolist(),
            ue_initial_mcs_sum=self.ue_initial_mcs_sum.tolist(),
            srs_age_slots_by_attempt=dict(self.srs_ages),
            maximum_emitted_dbm=self.max_tx_dbm,
            mean_attempt_dbm=self.tx_dbm_sum / sum(self.rank_hist.values()) if self.rank_hist else None,
            measurement_counts=dict(self.counts),
            whole_run_harq=self.mac.report(),
            whole_run_ftp=ledger,
        )


def draw_channel(seed, device, channel_model, network, outdoor_only, outdoor_mixed_speeds):
    from sls.r19_channel import R19Channel
    from sls.r19_exact import R19ExactChannel

    if (network.scenario, network.num_rings, network.carrier_hz, network.downtilt_deg) != (
        NETWORK.scenario,
        NETWORK.num_rings,
        NETWORK.carrier_hz,
        NETWORK.downtilt_deg,
    ):
        raise ValueError("R19 channel draws require the 6.7 GHz seven-site UMa layout and 4-degree downtilt")
    if channel_model not in ("exact", "four-group"):
        raise ValueError("R19 channel model must be exact or four-group")
    channel_class = R19ExactChannel if channel_model == "exact" else R19Channel
    return channel_class(
        seed,
        device=device,
        subband_prbs=FREQUENCIES,
        users_per_sector=network.users_per_sector,
        num_rx_ant=network.num_rx_ant,
        outdoor_only=outdoor_only,
        outdoor_mixed_speeds=outdoor_mixed_speeds,
    )


def drop_fingerprint(channel):
    """Hash drop geometry, velocities, large-scale coupling and a time-zero CFR sample."""
    digest = hashlib.sha256()
    # Sample eight positions per polarization. Preserve the 256R archive fingerprint.
    ports = channel_rx_ant(channel)
    if ports != 256:
        digest.update(f"rx={ports}".encode("ascii"))
    for values in (*channel.topology[:6], channel.coupling_loss_db, channel.home(0)[::10, 0, ::ports // 16]):
        digest.update(np.ascontiguousarray(as_numpy(values)).tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def simulate(
    seed,
    warm,
    slots,
    device,
    link,
    channel_model,
    network=NETWORK,
    rank_policy="capacity",
    only_full=False,
    probe_slots=None,
    trace_slots=0,
    pf_admission=False,
    outdoor_only=False,
    outdoor_mixed_speeds=False,
    srs_csi="rce",
    dmrs_csi="ice",
    channel=None,
    dmrs_model="nr_ls",
    rank1_rescue=False,
    mu_irc=False,
    srs_model=None,
    mu_prediction=None,
    *,
    dmrs_symbols=1,
    precoding="svd",
    codebook_subset="fullyAndPartialAndNonCoherent",
    full_power_mode="full",
    ruu_mode="flat",
):
    from sls.r19_dmrs import slot_data_layout
    from sls.r19_receiver import Receiver
    from sls.r19_ul_codebook import validate_codebook_config

    started = time.perf_counter()
    slot_data_layout(dmrs_symbols)
    if precoding not in ("svd", "codebook"):
        raise ValueError("precoding must be 'svd' or 'codebook'")
    validate_codebook_config(codebook_subset, full_power_mode)
    if precoding != "codebook" and (
        codebook_subset != "fullyAndPartialAndNonCoherent" or full_power_mode != "full"
    ):
        raise ValueError("non-default codebook_subset or full_power_mode requires precoding='codebook'")
    if ruu_mode not in ("flat", "linear"):
        raise ValueError("ruu_mode must be 'flat' or 'linear'")
    if ruu_mode == "linear" and not mu_irc:
        raise ValueError("ruu_mode='linear' requires mu_irc=True")
    if (
        network.tdd_pattern != "DDDSU"
        or network.scs_hz != 30_000
        or network.num_prbs != sum(BANDS)
        or network.re_per_prb != 12 * (14 - dmrs_symbols)
        or network.scheduler != "pf"
        or network.link_adaptation != "olla"
    ):
        raise ValueError("R19 simulation requires DDDSU, 30 kHz SCS, 273 PRBs, matching DMRS overhead and PF/OLLA")
    link_min_mcs = getattr(link, "min_mcs", None)
    if (
        not np.array_equal(link.widths, BANDS)
        or link.target != network.bler_target
        or getattr(link, "dmrs_symbols", 1) != dmrs_symbols
        or (link_min_mcs is not None and link_min_mcs != network.min_mcs)
    ):
        raise ValueError(
            "R19 link bands, min_mcs, DMRS overhead and BLER target must match the radio allocation and OLLA"
        )
    if srs_model is None:
        srs_model = "pilot_ls" if channel_model == "exact" else "fixed_nmse"
    if mu_prediction is None:
        mu_prediction = "receiver" if mu_irc and srs_model == "pilot_ls" else "single_user"
    matched_mu = mu_prediction == "receiver"
    if mu_prediction not in ("receiver", "single_user") or (
        matched_mu and not (mu_irc and pf_admission and rank1_rescue)
    ):
        raise ValueError("receiver-matched prediction requires MU-IRC and PF rank admission")
    if dmrs_symbols == 2 and not (
        matched_mu
        and srs_model == "pilot_ls"
        and channel_model == "exact"
        and dmrs_model == "nr_ls"
        and rank_policy == "capacity"
    ):
        raise ValueError("Two DMRS symbols require receiver-matched MU with physical Type-1 DMRS and exact propagation")
    if channel is not None and channel_rx_ant(channel) != network.num_rx_ant:
        raise ValueError("Channel num_rx_ant does not match the network configuration")
    if channel is None:
        channel = draw_channel(seed, device, channel_model, network, outdoor_only, outdoor_mixed_speeds)
    knobs = {} if rank_policy == "capacity" else dict(rank_policy=rank_policy, link=link)
    serving = as_numpy(channel.serving).astype(int)
    names = ("full_buffer",) if only_full else ("full_buffer", "ftp3")
    states = {
        name: TrafficCase(
            name,
            seed,
            serving,
            warm,
            warm + slots,
            network,
            probe_slots,
            trace_slots,
            pf_admission,
            int(link.mcs[0]),
            rank1_rescue,
            mu_irc=mu_irc,
            matched_mu=matched_mu,
            dmrs_symbols=dmrs_symbols,
        )
        for name in names
    }
    receivers = {
        name: Receiver(
            channel,
            device=device,
            seed=seed ^ 0x715C,
            band_prbs=BANDS,
            points_per_band=2,
            fixed_power=False,
            p0_dbm=network.p0_dbm,
            alpha=network.alpha,
            max_dbm=network.max_power_dbm,
            noise_figure_db=network.noise_figure_db,
            srs_csi=srs_csi,
            dmrs_csi=dmrs_csi,
            dmrs_model=dmrs_model,
            mu_irc=mu_irc,
            srs_model=srs_model,
            matched_mu=matched_mu,
            dmrs_symbols=dmrs_symbols,
            precoding=precoding,
            codebook_subset=codebook_subset,
            full_power_mode=full_power_mode,
            ruu_mode=ruu_mode,
            **knobs,
        )
        for name in names
    }
    ul_index = 0
    for slot in range(warm + slots):
        if slot == warm:
            for rx in receivers.values():
                rx.clear_interference_stats()
        for state in states.values():
            state.traffic.step_arrivals(slot)
        if slot % 5 != 4:
            continue
        for name, state in states.items():
            rx = receivers[name]
            rx.update_srs(slot)
            state.transmit(slot, ul_index, rx, link)
        ul_index += 1
    record = dict(
        seed=seed,
        min_mcs=int(link.mcs[0]),
        measurement_seconds=slots * network.slot_seconds,
        warmup_seconds=warm * network.slot_seconds,
        device=device,
        channel=channel.meta,
        srs_csi=srs_csi,
        dmrs_csi=dmrs_csi,
        srs_model=srs_model,
        ue_metadata=dict(
            serving=serving.tolist(),
            indoor=as_numpy(channel.indoor).tolist(),
            high_loss=as_numpy(channel.high_loss).tolist(),
            speed_kmh=as_numpy(channel.speed_kmh).tolist(),
        ),
        cases={
            name: state.result()
            | (
                {"interference": receivers[name].interference_stats()}
                if hasattr(receivers[name], "interference_stats")
                else {}
            )
            for name, state in states.items()
        },
        runtime_seconds=time.perf_counter() - started,
    )
    if dmrs_symbols == 2:
        record["dmrs_symbols"] = dmrs_symbols
    if precoding == "codebook":
        record["precoding"] = precoding
        record["codebook_subset"] = codebook_subset
        record["full_power_mode"] = full_power_mode
    if ruu_mode == "linear":
        record["ruu_mode"] = ruu_mode
    return record


def simulation_hash(
    pf_admission,
    mu_irc,
    srs_model,
    mu_prediction,
    min_mcs,
    *,
    dmrs_symbols=1,
    precoding="svd",
    codebook_subset="fullyAndPartialAndNonCoherent",
    full_power_mode="full",
    ruu_mode="flat",
):
    """Hash core engine sources, calibration data, and dependency versions for cache safety."""
    source = hashlib.sha256()
    source.update(f"table1.min_mcs={min_mcs}\n".encode())
    from importlib.metadata import PackageNotFoundError, version
    from importlib.resources import files
    from sls.pusch_bler_table import DATA as cb_calibration
    from sls.r19_low_mcs import source_files

    def package_version(name):
        try:
            return version(name)
        except PackageNotFoundError:
            if name == "sionna":
                return version("sionna-no-rt")
            raise

    pkg_dir = Path(__file__).resolve().parent
    core_files = (
        "engine.py",
        "r19_array.py",
        "r19_link.py",
        "r19_receiver.py",
        "r19_dmrs.py",
        "r19_channel.py",
        "r19_exact.py",
        "harq.py",
        "traffic.py",
        "tdd_traffic.py",
        "config.py",
        "r19_feedback_trace.py",
        "link_adapt.py",
        "pusch_bler_table.py",
        "pusch_low_lookup.py",
        "r19_mu_irc.py",
        "r19_mu_radio.py",
        "r19_mu_prediction.py",
        "r19_soft_qam.py",
    )
    def read_text_bytes(path):
        return (path if hasattr(path, "read_bytes") else Path(path)).read_bytes().replace(b"\r\n", b"\n")

    for name in [
        *(pkg_dir / f for f in core_files),
        cb_calibration,
        cb_calibration.with_name("r19_edge_awgn.json"),
        *source_files(),
    ]:
        source.update(read_text_bytes(name))
    for dependency in ("sionna", "torch", "numpy", "scipy"):
        source.update(f"{dependency}={package_version(dependency)}\n".encode())
    source.update(read_text_bytes(files("sionna.sys").joinpath("bler_tables", "PDSCH_table1.json")))
    if pf_admission or mu_irc:
        source.update(read_text_bytes(pkg_dir / "r19_pf_admission.py"))
    if mu_irc:
        for name in ("r19_mu_reference.py", "r19_mu_oracle.py"):
            source.update(read_text_bytes(pkg_dir / name))
    if srs_model == "pilot_ls":
        for name in ("r19_srs.py", "r19_srs_pilots.py"):
            source.update(read_text_bytes(pkg_dir / name))
    if mu_prediction == "receiver":
        for name in ("r19_pair_scheduler.py", "r19_causal_covariance.py"):
            source.update(read_text_bytes(pkg_dir / name))
    if dmrs_symbols == 2:
        source.update(b"dmrs.symbols=2\n")
        source.update(read_text_bytes(pkg_dir / "r19_fd_occ_scheduler.py"))
        source.update(read_text_bytes(cb_calibration.with_name("low_mcs_awgn_144.json")))
    if precoding == "codebook":
        source.update(f"precoding=codebook;subset={codebook_subset};power={full_power_mode}\n".encode())
        source.update(read_text_bytes(pkg_dir / "r19_ul_codebook.py"))
    if ruu_mode == "linear":
        source.update(b"ruu-mode=linear\n")
    return source.hexdigest()
