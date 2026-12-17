"""Asynchronous uplink stop-and-wait processes with per-PRB Chase combining."""

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch


def _require_nonneg_int(value, name="value") -> int:
    if isinstance(value, torch.Tensor):
        if value.ndim != 0 or value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
            raise ValueError(f"{name} must be a non-negative integer")
        val = int(value.item())
    elif isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer")
    else:
        val = int(value)
    if val < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return val


def _serving_sector_array(serving, num_users: int, num_sectors: int) -> np.ndarray:
    if isinstance(serving, torch.Tensor):
        if serving.dtype == torch.bool or serving.is_floating_point() or serving.is_complex():
            raise ValueError("serving must contain integer sector indices")
        sector = serving.detach().cpu().numpy().astype(np.int64, copy=True)
    else:
        if isinstance(serving, (bool, np.bool_)):
            raise ValueError("serving must contain integer sector indices")
        if isinstance(serving, (list, tuple)) and any(isinstance(x, (bool, np.bool_)) for x in serving):
            raise ValueError("serving must contain integer sector indices")
        raw = np.asarray(serving)
        if raw.dtype.kind not in "iu":
            raise ValueError("serving must contain integer sector indices")
        sector = raw.astype(np.int64, copy=True)
    if sector.shape != (num_users,) or (sector.size and ((sector < 0) | (sector >= num_sectors)).any()):
        raise ValueError("serving must provide one valid sector index in 0..num_sectors-1 per UE")
    return sector


@dataclass
class SchedulingForecast:
    """Pre-grant Chase quality retained for PF after a NACK, separate from decoder state."""
    sinr: np.ndarray
    effective: float
    adjusted: float
    marginal_bler: float


@dataclass
class PendingTB:
    ue: int
    pid: int
    retry_at: int
    attempts: int
    mcs: int
    tbs_bits: int
    prbs: np.ndarray
    summed_sinr: torch.Tensor
    cumulative_tbler: float
    token: object
    data_symbols: int | None = None
    rank: int | None = None
    dmrs_port_start: int = 0
    sample_symbol: int | None = None
    scheduling_forecast: SchedulingForecast | None = None


class HarqManager:
    """Track ownership of reserved application bits and availability of UE processes.

    The receiver delivers successfully decoded payload at the slot end. The
    transmitter can reuse the process or act on a NACK only after the RTT.
    """

    def __init__(self, cfg, serving: torch.Tensor):
        self.cfg = cfg
        self.sector = _serving_sector_array(serving, cfg.num_users, cfg.num_sectors)
        self.available_at = np.zeros((cfg.num_users, cfg.harq_processes), dtype=np.int64)
        self.pending: dict[tuple[int, int], PendingTB] = {}
        self.awaiting_release = deque()
        self.first_attempts = self.first_nacks = 0
        self.retransmission_attempts = self.retransmission_nacks = self.exhausted_tbs = 0
        self._slot = None
        self._retries = {}
        self._fresh_pid = {}

    @property
    def scheduled_retries(self):
        return self._retries.items()

    def reset_users(self, changed, traffic):
        """Release old-cell payload and discard soft buffers on a MAC reset."""
        changed = np.asarray(changed, dtype=bool)
        if self._slot is not None or changed.shape != (self.cfg.num_users,):
            raise ValueError("reset requires a per-UE mask between scheduling decisions")
        flushed = 0
        for key, tb in list(self.pending.items()):
            if changed[tb.ue]:
                traffic.release(tb.token)
                del self.pending[key]
                flushed += 1
        retained = deque()
        for due, token in self.awaiting_release:
            if changed[token.ue]:
                traffic.release(token)
            else:
                retained.append((due, token))
        self.awaiting_release = retained
        self.available_at[changed] = 0
        return flushed

    def advance(self, ul_index, traffic):
        """Publish final NACK feedback and make its payload schedulable again."""
        ul_index = _require_nonneg_int(ul_index, "ul_index")
        while self.awaiting_release and self.awaiting_release[0][0] <= ul_index:
            _, token = self.awaiting_release.popleft()
            traffic.release(token)

    def plan(self, ul_index, active_unreserved, *, retry_allowed=None, spatial_retries=False, fd_occ=False):
        ul_index = _require_nonneg_int(ul_index, "ul_index")
        if self._slot is not None:
            raise RuntimeError("Finish the previous HARQ scheduling decision before planning again")
        retries = {}
        cfg = self.cfg
        if isinstance(active_unreserved, torch.Tensor):
            if active_unreserved.dtype != torch.bool or active_unreserved.shape != (cfg.num_users,):
                raise ValueError("active_unreserved must be a per-UE boolean mask")
            active_np = active_unreserved.detach().cpu().numpy()
        else:
            active_np = np.asarray(active_unreserved)
            if active_np.dtype != np.bool_ or active_np.shape != (cfg.num_users,):
                raise ValueError("active_unreserved must be a per-UE boolean mask")
        busy = np.zeros((cfg.num_sectors, cfg.num_prbs), dtype=np.uint8)
        retry = np.zeros((cfg.num_users, cfg.num_prbs), dtype=bool)
        idle_pid = self.available_at <= ul_index
        fresh_pid = idle_pid.argmax(axis=1)
        eligible = active_np & idle_pid.any(axis=1)
        # Sorting by due time gives a previously blocked retry priority over
        # newly eligible retries on the same PRBs. Each UE sends at most one TB.
        due = sorted((tb for tb in self.pending.values() if tb.retry_at <= ul_index),
                     key=lambda tb: (tb.retry_at, tb.ue, tb.pid))
        for tb in due:
            ue, sector = tb.ue, self.sector[tb.ue]
            if retry_allowed is not None and not retry_allowed(tb):
                continue
            eligible[ue] = False
            group = 15
            if fd_occ and spatial_retries:
                from .r19_dmrs import DOUBLE_GRANT_MASK
                group = (None if (isinstance(tb.rank, (bool, np.bool_))
                                  or not isinstance(tb.rank, (int, np.integer))
                                  or isinstance(tb.dmrs_port_start, (bool, np.bool_))
                                  or not isinstance(tb.dmrs_port_start, (int, np.integer)))
                         else DOUBLE_GRANT_MASK.get(int(tb.rank), {}).get(int(tb.dmrs_port_start)))
                if group is None:
                    raise ValueError("invalid FD-OCC port reservation")
                # Eight pilot sequences are available, but the receiver supports four layers.
                if any(int(mask | group).bit_count() > 4 for mask in busy[sector, tb.prbs]):
                    continue
            elif spatial_retries:
                if (isinstance(tb.rank, (bool, np.bool_))
                        or not isinstance(tb.rank, (int, np.integer))
                        or int(tb.rank) not in (1, 2, 3, 4)):
                    raise ValueError("invalid single-symbol spatial retry rank")
                rank_val = int(tb.rank)
                if rank_val in (1, 2):
                    if (isinstance(tb.dmrs_port_start, (bool, np.bool_))
                            or not isinstance(tb.dmrs_port_start, (int, np.integer))
                            or int(tb.dmrs_port_start) not in (0, 2)):
                        raise ValueError("invalid single-symbol spatial retry port reservation")
                    group = 3 << int(tb.dmrs_port_start)
                else:
                    if (isinstance(tb.dmrs_port_start, (bool, np.bool_))
                            or not isinstance(tb.dmrs_port_start, (int, np.integer))
                            or int(tb.dmrs_port_start) != 0):
                        raise ValueError("invalid single-symbol spatial retry port reservation")
            if ue in retries or (busy[sector, tb.prbs] & group).any():
                continue
            retries[ue] = tb
            retry[ue, tb.prbs] = True
            busy[sector, tb.prbs] |= group
        self._slot = ul_index
        self._retries = retries
        self._fresh_pid = fresh_pid
        return torch.from_numpy(retry), torch.from_numpy(eligible)

    def combine(self, sinr, retry_allocation):
        """Combine linear observations of the same coded symbols before EESM."""
        combined = sinr.masked_fill(~retry_allocation, 0)
        mcs = torch.full((self.cfg.num_users,), -1, dtype=torch.int32)
        previous_tbler = sinr.new_full((self.cfg.num_users,), -1)
        for ue, tb in self._retries.items():
            combined[ue, tb.prbs] += tb.summed_sinr
            mcs[ue] = tb.mcs
            previous_tbler[ue] = tb.cumulative_tbler
        return combined, mcs, previous_tbler

    def finish(self, ul_index, slot_end, allocation, sinr, fresh, retry, traffic, *, data_symbols=None, ranks=None,
               dmrs_port_start=None, sample_symbols=None, scheduling_forecasts=None):
        """Commit outcomes and return uniquely delivered payload per UE [bits]."""
        ul_index = _require_nonneg_int(ul_index, "ul_index")
        slot_end = _require_nonneg_int(slot_end, "slot_end")
        if self._slot != ul_index:
            raise RuntimeError("HARQ outcomes must match the planned UL opportunity")
        future = ul_index + self.cfg.harq_rtt_ul_slots
        delivered = torch.zeros(self.cfg.num_users, dtype=torch.int64)
        try:
            in_flight = getattr(traffic, "_in_flight", None)
            queues = getattr(traffic, "_queues", None)
            avail = getattr(traffic, "_available", None)
            retry_plan = []
            for ue, tb in self._retries.items():
                if tb.sample_symbol is not None and (sample_symbols is None or int(sample_symbols[ue]) != tb.sample_symbol):
                    raise ValueError("A Chase retransmission must retain the first transmission's sampled OFDM symbol")
                if retry is None or int(retry.mcs[ue]) != tb.mcs or int(retry.tbs_bits[ue]) != tb.tbs_bits:
                    raise ValueError("A retransmission must retain its original MCS and TBS")
                ack = int(retry.ack[ue])
                if ack not in (0, 1):
                    raise ValueError("Missing feedback for retransmission")
                resolved = bool(ack or tb.attempts + 1 >= self.cfg.harq_max_attempts)
                if resolved:
                    if ack and tb.token is not None and getattr(tb.token, "bits", 0):
                        if isinstance(in_flight, dict):
                            fragments = in_flight.get(tb.token)
                            if fragments is None:
                                raise ValueError("reservation is no longer in flight")
                            if any(slot_end <= file.arrival_slot for file, _ in fragments):
                                raise ValueError("reception must follow file arrival")
                        elif isinstance(in_flight, set) and tb.token not in in_flight:
                            raise ValueError("reservation is no longer in flight")
                    retry_plan.append((ue, tb, ack, True, None, None, None))
                else:
                    retry_sinr = sinr[ue, tb.prbs]
                    if retry_sinr.shape != tb.summed_sinr.shape:
                        raise ValueError("Retransmission SINR observation shape must match pending TB")
                    combined_sinr = tb.summed_sinr + retry_sinr
                    cum_tbler = float(retry.cumulative_tbler[ue])
                    forecast = scheduling_forecasts.get(ue) if scheduling_forecasts is not None else None
                    retry_plan.append((ue, tb, ack, False, combined_sinr, cum_tbler, forecast))

            fresh_plan = []
            if fresh is not None:
                for ue in (fresh.mcs >= 0).nonzero().flatten().tolist():
                    ack = int(fresh.ack[ue])
                    pid = self._fresh_pid[ue]
                    if ack not in (0, 1) or ue in self._retries or self.available_at[ue, pid] > ul_index:
                        raise ValueError("Invalid feedback or unavailable process for new transport block")
                    tbs = _require_nonneg_int(fresh.tbs_bits[ue], "fresh.tbs_bits")
                    mcs = int(fresh.mcs[ue])
                    if ack and tbs > 0 and queues is not None and avail is not None:
                        remaining = min(tbs, int(avail[ue]))
                        for file in queues[ue]:
                            if remaining <= 0:
                                break
                            count = min(file.available, remaining)
                            if count:
                                if slot_end <= file.arrival_slot:
                                    raise ValueError("reception must follow file arrival")
                                remaining -= count
                    if ack or self.cfg.harq_max_attempts <= 1:
                        fresh_plan.append((ue, pid, ack, mcs, tbs, None))
                    else:
                        alloc_row = (
                            allocation[ue].detach().cpu().numpy()
                            if isinstance(allocation, torch.Tensor)
                            else np.asarray(allocation[ue])
                        )
                        prbs = np.flatnonzero(alloc_row)
                        if prbs.size == 0:
                            raise ValueError("A fresh NACK must specify at least one allocated PRB")
                        pending_args = (
                            prbs,
                            sinr[ue, prbs],
                            float(fresh.tbler[ue]),
                            None if data_symbols is None else int(data_symbols[ue]),
                            None if ranks is None else int(ranks[ue]),
                            0 if dmrs_port_start is None else int(dmrs_port_start[ue]),
                            None if sample_symbols is None else int(sample_symbols[ue]),
                            None if scheduling_forecasts is None else scheduling_forecasts.get(ue),
                        )
                        fresh_plan.append((ue, pid, ack, mcs, tbs, pending_args))

            fresh_tokens = []
            confirmed_fresh = set()
            try:
                for ue, _pid, _ack, _mcs, tbs, _pending_args in fresh_plan:
                    fresh_tokens.append(traffic.reserve(ue, tbs))
                for _ue, tb, ack, resolved, _combined_sinr, _cum_tbler, _forecast in retry_plan:
                    if resolved and ack:
                        traffic.confirm(tb.token, slot_end)
                for idx, (_ue, _pid, ack, _mcs, _tbs, _pending_args) in enumerate(fresh_plan):
                    if ack:
                        traffic.confirm(fresh_tokens[idx], slot_end)
                        confirmed_fresh.add(idx)
            except Exception:
                for idx in range(len(fresh_tokens) - 1, -1, -1):
                    if idx not in confirmed_fresh:
                        try:
                            traffic.release(fresh_tokens[idx])
                        except Exception:
                            pass
                raise

            for ue, tb, ack, resolved, combined_sinr, cum_tbler, forecast in retry_plan:
                self.retransmission_attempts += 1
                self.retransmission_nacks += 1 - ack
                tb.attempts += 1
                if resolved:
                    del self.pending[ue, tb.pid]
                    self.available_at[ue, tb.pid] = future
                    if ack:
                        delivered[ue] = tb.token.bits
                    else:
                        self.exhausted_tbs += 1
                        self.awaiting_release.append((future, tb.token))
                else:
                    tb.summed_sinr = combined_sinr
                    tb.cumulative_tbler = cum_tbler
                    if scheduling_forecasts is not None:
                        tb.scheduling_forecast = forecast
                    tb.retry_at = future

            for (ue, pid, ack, mcs, tbs, pending_args), token in zip(fresh_plan, fresh_tokens):
                self.first_attempts += 1
                self.first_nacks += 1 - ack
                self.available_at[ue, pid] = future
                if ack:
                    delivered[ue] = token.bits
                elif self.cfg.harq_max_attempts <= 1:
                    self.exhausted_tbs += 1
                    self.awaiting_release.append((future, token))
                else:
                    prbs, sinr_obs, tbler, data_sym, rank, port_start, samp_sym, forecast = pending_args
                    self.pending[ue, pid] = PendingTB(
                        ue, pid, future, 1, mcs, tbs, prbs,
                        sinr_obs, tbler, token,
                        data_sym, rank, port_start,
                        sample_symbol=samp_sym,
                        scheduling_forecast=forecast,
                    )
                    # Keep ownership of the process until the TB resolves, even
                    # if the original PRBs are busy at the next opportunity.
                    self.available_at[ue, pid] = np.iinfo(np.int64).max
            return delivered
        finally:
            self._slot = None
            self._retries = {}
            self._fresh_pid = {}

    def report(self):
        return {
            "first_attempts": self.first_attempts, "first_nacks": self.first_nacks,
            "retransmission_attempts": self.retransmission_attempts,
            "retransmission_nacks": self.retransmission_nacks,
            "exhausted_tbs": self.exhausted_tbs, "pending_tbs": len(self.pending),
            "pending_payload_bits": sum(tb.token.bits for tb in self.pending.values()),
            "awaiting_release_bits": sum(token.bits for _, token in self.awaiting_release),
        }
