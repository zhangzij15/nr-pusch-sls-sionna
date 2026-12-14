"""Asynchronous uplink stop-and-wait processes with per-PRB Chase combining."""

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch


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
        self.sector = serving.numpy()
        self.available_at = np.zeros((cfg.num_users, cfg.harq_processes), dtype=np.int64)
        self.pending: dict[tuple[int, int], PendingTB] = {}
        self.awaiting_release = deque()
        self.first_attempts = self.first_nacks = 0
        self.retransmission_attempts = self.retransmission_nacks = self.exhausted_tbs = 0
        self._slot = None
        self._retries = {}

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
        while self.awaiting_release and self.awaiting_release[0][0] <= ul_index:
            _, token = self.awaiting_release.popleft()
            traffic.release(token)

    def plan(self, ul_index, active_unreserved, *, retry_allowed=None, spatial_retries=False, fd_occ=False):
        if self._slot is not None:
            raise RuntimeError("Finish the previous HARQ scheduling decision before planning again")
        self._slot = ul_index
        self._retries = {}
        cfg = self.cfg
        busy = np.zeros((cfg.num_sectors, cfg.num_prbs), dtype=np.uint8)
        retry = np.zeros((cfg.num_users, cfg.num_prbs), dtype=bool)
        idle_pid = self.available_at <= ul_index
        self._fresh_pid = idle_pid.argmax(axis=1)
        eligible = active_unreserved.numpy() & idle_pid.any(axis=1)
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
                group = DOUBLE_GRANT_MASK.get(tb.rank, {}).get(tb.dmrs_port_start)
                if group is None:
                    raise ValueError("invalid FD-OCC port reservation")
                # Eight pilot sequences are available, but the receiver supports four layers.
                if any(int(mask | group).bit_count() > 4 for mask in busy[sector, tb.prbs]):
                    continue
            elif spatial_retries and tb.rank in (1, 2):
                if (isinstance(tb.dmrs_port_start, bool)
                        or not isinstance(tb.dmrs_port_start, (int, np.integer))
                        or tb.dmrs_port_start not in (0, 2)):
                    raise ValueError("invalid single-symbol spatial retry port reservation")
                group = 3 << tb.dmrs_port_start
            if ue in self._retries or (busy[sector, tb.prbs] & group).any():
                continue
            self._retries[ue] = tb
            retry[ue, tb.prbs] = True
            busy[sector, tb.prbs] |= group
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
        if self._slot != ul_index:
            raise RuntimeError("HARQ outcomes must match the planned UL opportunity")
        future = ul_index + self.cfg.harq_rtt_ul_slots
        delivered = torch.zeros(self.cfg.num_users, dtype=torch.int64)
        for ue, tb in self._retries.items():
            if tb.sample_symbol is not None and (sample_symbols is None or int(sample_symbols[ue]) != tb.sample_symbol):
                raise ValueError("A Chase retransmission must retain the first transmission's sampled OFDM symbol")
            if retry is None or int(retry.mcs[ue]) != tb.mcs or int(retry.tbs_bits[ue]) != tb.tbs_bits:
                raise ValueError("A retransmission must retain its original MCS and TBS")
            ack = int(retry.ack[ue])
            if ack not in (0, 1):
                raise ValueError("Missing feedback for retransmission")
            self.retransmission_attempts += 1
            self.retransmission_nacks += 1 - ack
            tb.attempts += 1
            if ack or tb.attempts == self.cfg.harq_max_attempts:
                del self.pending[ue, tb.pid]
                self.available_at[ue, tb.pid] = future
                if ack:
                    traffic.confirm(tb.token, slot_end)
                    delivered[ue] = tb.token.bits
                else:
                    self.exhausted_tbs += 1
                    self.awaiting_release.append((future, tb.token))
            else:
                tb.summed_sinr += sinr[ue, tb.prbs]
                tb.cumulative_tbler = float(retry.cumulative_tbler[ue])
                if scheduling_forecasts is not None:
                    tb.scheduling_forecast = scheduling_forecasts.get(ue)
                tb.retry_at = future

        if fresh is not None:
            for ue in (fresh.mcs >= 0).nonzero().flatten().tolist():
                ack = int(fresh.ack[ue])
                pid = self._fresh_pid[ue]
                if ack not in (0, 1) or ue in self._retries or self.available_at[ue, pid] > ul_index:
                    raise ValueError("Invalid feedback or unavailable process for new transport block")
                tbs = int(fresh.tbs_bits[ue])
                token = traffic.reserve(ue, tbs)
                self.first_attempts += 1
                self.first_nacks += 1 - ack
                self.available_at[ue, pid] = future
                if ack:
                    traffic.confirm(token, slot_end)
                    delivered[ue] = token.bits
                elif self.cfg.harq_max_attempts == 1:
                    self.exhausted_tbs += 1
                    self.awaiting_release.append((future, token))
                else:
                    prbs = np.flatnonzero(allocation[ue].numpy())
                    self.pending[ue, pid] = PendingTB(
                        ue, pid, future, 1, int(fresh.mcs[ue]), tbs, prbs,
                        sinr[ue, prbs], float(fresh.tbler[ue]), token,
                        None if data_symbols is None else int(data_symbols[ue]),
                        None if ranks is None else int(ranks[ue]),
                        0 if dmrs_port_start is None else int(dmrs_port_start[ue]),
                        sample_symbol=None if sample_symbols is None else int(sample_symbols[ue]),
                        scheduling_forecast=None if scheduling_forecasts is None else scheduling_forecasts.get(ue),
                    )
                    # Keep ownership of the process until the TB resolves, even
                    # if the original PRBs are busy at the next opportunity.
                    self.available_at[ue, pid] = np.iinfo(np.int64).max
        self._slot = None
        return delivered

    def report(self):
        return {
            "first_attempts": self.first_attempts, "first_nacks": self.first_nacks,
            "retransmission_attempts": self.retransmission_attempts,
            "retransmission_nacks": self.retransmission_nacks,
            "exhausted_tbs": self.exhausted_tbs, "pending_tbs": len(self.pending),
            "pending_payload_bits": sum(tb.token.bits for tb in self.pending.values()),
            "awaiting_release_bits": sum(token.bits for _, token in self.awaiting_release),
        }
