"""TDD slot timing and traffic interface. Traffic uses the calendar-slot clock."""

from dataclasses import dataclass
from numbers import Integral
from typing import Protocol, runtime_checkable

import numpy as np
import torch


@dataclass(frozen=True)
class TDDPattern:
    total_slots: int
    ul_indices: list[int]

    @classmethod
    def build(cls, pattern: str, ul_slots: int):
        if (not isinstance(pattern, str)
                or isinstance(ul_slots, bool)
                or not isinstance(ul_slots, Integral)):
            raise ValueError("expected a valid D/S/U pattern and a positive UL slot count")
        ul_slots = int(ul_slots)
        offsets = [i for i, kind in enumerate(pattern) if kind == "U"]
        if not offsets or set(pattern) - set("DSU") or ul_slots <= 0:
            raise ValueError("expected a valid D/S/U pattern and a positive UL slot count")
        periods, tail = divmod(ul_slots, len(offsets))
        total = periods * len(pattern) + (offsets[tail - 1] + 1 if tail else 0)
        return cls(total, [i for i in range(total) if pattern[i % len(pattern)] == "U"])


@runtime_checkable
class TrafficModel(Protocol):
    """Immediate-delivery source for simulations without the MAC."""
    def step_arrivals(self, slot: int) -> None: ...
    def active_mask(self) -> torch.Tensor: ...
    def consume_delivered(self, bits: torch.Tensor) -> torch.Tensor: ...


class FullBufferTraffic:
    def __init__(self, num_users: int):
        if isinstance(num_users, (bool, np.bool_)) or not isinstance(num_users, (int, np.integer, Integral)):
            raise ValueError("num_users must be a non-negative integer")
        n = int(num_users)
        if n < 0:
            raise ValueError("num_users must be a non-negative integer")
        self._active = torch.ones(n, dtype=torch.bool)

    def step_arrivals(self, slot: int) -> None:
        if isinstance(slot, (bool, np.bool_)) or not isinstance(slot, (int, np.integer, Integral)) or int(slot) < 0:
            raise ValueError("slot must be a non-negative integer")

    def active_mask(self):
        return self._active

    def consume_delivered(self, bits):
        return bits
