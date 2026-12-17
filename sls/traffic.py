"""Payload ownership and file arrivals for system-level uplink traffic."""

from collections import deque
from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Protocol, runtime_checkable

import numpy as np
import torch

from .tdd_traffic import FullBufferTraffic


_MAX_INT64 = int(np.iinfo(np.int64).max)


def _require_nonneg_int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer, Integral)):
        raise ValueError(f"{name} must be a non-negative integer")
    val = int(value)
    if val < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return val


@dataclass(eq=False, frozen=True, slots=True)
class Reservation:
    """Unique application payload held by one HARQ transport block."""

    ue: int
    bits: int


@runtime_checkable
class MacTrafficModel(Protocol):
    """Hold each fresh TB's payload through HARQ feedback and retries."""
    def step_arrivals(self, slot: int) -> None: ...
    def active_mask(self) -> torch.Tensor: ...
    def reserve(self, ue: int, capacity_bits: int) -> Reservation: ...
    def confirm(self, token: Reservation, end_slot: int) -> None: ...
    def release(self, token: Reservation) -> None: ...
    def report(self) -> dict | None: ...


@dataclass(eq=False, slots=True)
class _File:
    arrival_slot: int
    available: int
    undelivered: int
    cohort_index: int | None = None


class FullBufferSource(FullBufferTraffic):
    """An infinite source for the same reserve/ACK interface as finite FTP queues."""

    def __init__(self, num_users: int):
        super().__init__(num_users)
        self._in_flight: set[Reservation] = set()

    @property
    def available_bits(self) -> None:
        """An infinite backlog can fill any fresh grant."""
        return None

    def reserve(self, ue: int, capacity_bits: int) -> Reservation:
        if isinstance(ue, (bool, np.bool_)) or not isinstance(ue, (int, np.integer, Integral)):
            raise ValueError("invalid UE or grant capacity")
        ue = int(ue)
        capacity_bits = _require_nonneg_int(capacity_bits, "capacity_bits")
        if not 0 <= ue < len(self._active):
            raise ValueError("invalid UE or grant capacity")
        token = Reservation(ue, capacity_bits)
        if token.bits:
            self._in_flight.add(token)
        return token

    def confirm(self, token: Reservation, end_slot: int) -> None:
        _require_nonneg_int(end_slot, "end_slot")
        self.release(token)

    def release(self, token: Reservation) -> None:
        if token.bits:
            if token not in self._in_flight:
                raise ValueError("reservation is no longer in flight")
            self._in_flight.remove(token)

    def report(self) -> None:
        return None


class FTP3Traffic:
    """3GPP TR 36.872 FTP Model 3 with a Poisson stream per UE.

    Counts per calendar slot are independent Poisson(lambda * slot_seconds).
    All arrivals in a bin enter the FIFO at its start. Multiple in-flight TBs
    can reference different portions of one file. The last received portion
    completes the file at the supplied exclusive slot boundary.
    """

    def __init__(self, cfg, seed: int, cohort_slots: tuple[int, int] | None = None):
        num_users = _require_nonneg_int(cfg.num_users, "num_users")
        if (isinstance(cfg.slot_seconds, (bool, np.bool_))
                or not isinstance(cfg.slot_seconds, (Real, np.floating, np.integer))
                or not math.isfinite(float(cfg.slot_seconds)) or float(cfg.slot_seconds) <= 0.0):
            raise ValueError("slot_seconds must be a positive finite number")
        if (isinstance(cfg.ftp_lambda_per_ue, (bool, np.bool_))
                or not isinstance(cfg.ftp_lambda_per_ue, (Real, np.floating, np.integer))
                or not math.isfinite(float(cfg.ftp_lambda_per_ue))
                or not 0.0 <= float(cfg.ftp_lambda_per_ue) <= 1e5):
            raise ValueError("ftp_lambda_per_ue must be finite and within [0, 1e5]")
        file_bytes = _require_nonneg_int(cfg.ftp_file_bytes, "ftp_file_bytes")
        if not 1 <= file_bytes <= 10**12:
            raise ValueError("ftp_file_bytes must be within [1, 10**12]")
        lam = float(cfg.ftp_lambda_per_ue)
        slot_seconds = float(cfg.slot_seconds)
        rate_per_slot = lam * slot_seconds
        if not math.isfinite(rate_per_slot) or rate_per_slot < 0.0:
            raise ValueError("FTP arrival rate per slot must be finite and non-negative")
        seed = _require_nonneg_int(seed, "seed")
        if cohort_slots is not None:
            if not isinstance(cohort_slots, (tuple, list)) or len(cohort_slots) != 2:
                raise ValueError("cohort_slots must be a 2-tuple of ordered non-negative integers")
            c_start = _require_nonneg_int(cohort_slots[0], "cohort_slots[0]")
            c_end = _require_nonneg_int(cohort_slots[1], "cohort_slots[1]")
            if c_end < c_start:
                raise ValueError("cohort_slots end must be >= start")
            cohort_slots = (c_start, c_end)
        self._rng = np.random.default_rng(seed)
        self._slot_seconds = slot_seconds
        self._rate_per_slot = rate_per_slot
        self._file_bits = 8 * file_bytes
        self._nominal_mbps = lam * self._file_bits * num_users / 1e6
        self._queues = [deque() for _ in range(num_users)]
        self._available = np.zeros(num_users, dtype=np.int64)
        self._in_flight: dict[Reservation, list[tuple[_File, int]]] = {}
        self._arrived = 0
        self._delivered = 0
        self._completion_delays = []
        # Stable arrival order identifies individual files even when several
        # arrive for the same UE in one slot and finish out of order.
        self._cohort_slots = cohort_slots
        self.cohort: list[list[int | None]] = []

    def step_arrivals(self, slot: int) -> None:
        slot = _require_nonneg_int(slot, "slot")
        counts = self._rng.poisson(self._rate_per_slot, size=len(self._queues))
        nonzero = counts.nonzero()[0]
        for ue in nonzero:
            count = int(counts[ue])
            if count < 0:
                raise ValueError("arrival count must be non-negative")
            if int(self._available[ue]) + count * self._file_bits > _MAX_INT64:
                raise OverflowError(f"FTP3 queued bits for UE {int(ue)} exceed int64 capacity")
        for ue in nonzero:
            count = int(counts[ue])
            for _ in range(count):
                cohort_index = None
                if self._cohort_slots is not None and self._cohort_slots[0] <= slot < self._cohort_slots[1]:
                    cohort_index = len(self.cohort)
                    self.cohort.append([int(ue), slot, None])
                self._queues[ue].append(_File(slot, self._file_bits, self._file_bits, cohort_index))
            self._arrived += count
            self._available[ue] += count * self._file_bits

    def active_mask(self) -> torch.Tensor:
        return torch.from_numpy(self._available > 0)

    @property
    def available_bits(self) -> np.ndarray:
        """Unreserved application payload that could be sent in a fresh TB."""
        available = self._available.view()
        available.setflags(write=False)
        return available

    def reserve(self, ue: int, capacity_bits: int) -> Reservation:
        if isinstance(ue, (bool, np.bool_)) or not isinstance(ue, (int, np.integer, Integral)):
            raise ValueError("invalid UE or grant capacity")
        ue = int(ue)
        capacity_bits = _require_nonneg_int(capacity_bits, "capacity_bits")
        if not 0 <= ue < len(self._queues):
            raise ValueError("invalid UE or grant capacity")
        payload = min(capacity_bits, int(self._available[ue]))
        token = Reservation(ue, payload)
        if payload:
            remaining = payload
            fragments = []
            for file in self._queues[ue]:
                count = min(file.available, remaining)
                if count:
                    file.available -= count
                    remaining -= count
                    fragments.append((file, count))
                if remaining == 0:
                    break
            self._in_flight[token] = fragments
            self._available[ue] -= payload
        return token

    def confirm(self, token: Reservation, end_slot: int) -> None:
        end_slot = _require_nonneg_int(end_slot, "end_slot")
        if not token.bits:
            return
        fragments = self._in_flight.get(token)
        if fragments is None:
            raise ValueError("reservation is no longer in flight")
        if any(end_slot <= file.arrival_slot for file, _ in fragments):
            raise ValueError("reception must follow file arrival")
        del self._in_flight[token]
        for file, count in fragments:
            file.undelivered -= count
            if file.undelivered == 0:
                if file.cohort_index is not None:
                    self.cohort[file.cohort_index][2] = end_slot
                self._completion_delays.append((end_slot - file.arrival_slot) * self._slot_seconds)
                self._queues[token.ue].remove(file)
        self._delivered += token.bits

    def release(self, token: Reservation) -> None:
        """Make exhausted payload schedulable again at its original FIFO position."""
        if not token.bits:
            return
        fragments = self._in_flight.get(token)
        if fragments is None:
            raise ValueError("reservation is no longer in flight")
        if int(self._available[token.ue]) + token.bits > _MAX_INT64:
            raise OverflowError(f"FTP3 queued bits for UE {token.ue} exceed int64 capacity")
        del self._in_flight[token]
        for file, count in fragments:
            file.available += count
        self._available[token.ue] += token.bits

    def report(self) -> dict:
        reserved = sum(token.bits for token in self._in_flight)
        return {
            "nominal_offered_mbps": self._nominal_mbps,
            "arrived_files": self._arrived,
            "completed_files": len(self._completion_delays),
            "unfinished_files": sum(len(queue) for queue in self._queues),
            "arrived_bits": self._arrived * self._file_bits,
            "delivered_bits": self._delivered,
            "pending_bits": sum(int(x) for x in self._available) + reserved,
            "reserved_bits": reserved,
            "completion_delays_s": self._completion_delays.copy(),
            "file_upt_mbps": [self._file_bits / (delay * 1e6) for delay in self._completion_delays],
        }
