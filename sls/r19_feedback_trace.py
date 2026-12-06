"""Calendar-window observations of full-buffer link adaptation."""

import numpy as np


class FeedbackTrace:
    def __init__(self, users, start, end, window_slots, slot_seconds, min_mcs=3, *, initial_offset=None):
        if window_slots <= 0 or not 0 <= start <= end:
            raise ValueError("Trace requires positive window length and ordered calendar boundaries")
        self.start = start
        self.end = end
        self.width = window_slots
        self.slot_seconds = slot_seconds
        self.users = users
        self.min_mcs = min_mcs
        self.windows = []
        self.current = None
        self.offset_state = self._offset_state(np.zeros(users) if initial_offset is None else initial_offset)

    @staticmethod
    def _offset_state(offset):
        state = {"offset_end_sum_db": float(offset.sum())}
        lower, upper = offset <= -20., offset >= 20.
        if offset.ndim == 2:
            state["at_lower_contexts"], state["at_upper_contexts"] = int(lower.sum()), int(upper.sum())
            lower, upper = lower.any(axis=1), upper.any(axis=1)
        state["at_lower"], state["at_upper"] = int(lower.sum()), int(upper.sum())
        return state

    def _new_windows(self, slot):
        left = self.current["end_slot"] if self.current is not None else 0
        while left <= slot and left < self.end:
            right = min(left + self.width, self.start if left < self.start else self.end)
            window = dict(start_slot=left, end_slot=right, seconds=(right-left)*self.slot_seconds,
                          offset_start_sum_db=self.offset_state["offset_end_sum_db"], **self.offset_state,
                          feedback_ack=0, feedback_nack=0, clipped_lower_db=0., clipped_upper_db=0.,
                          widths={}, counts={})
            for key in ("first", "nacks", "outage", "bits"):
                window["ue_" + key] = np.zeros(self.users, dtype=np.int64)
            yield window
            left = right

    def begin(self, slot, offset):
        if self.current is None or slot >= self.current["end_slot"]:
            self.offset_state = self._offset_state(offset)
            for window in self._new_windows(slot):
                self.windows.append(window)
                self.current = window

    def feedback(self, ack, proposed, clipped):
        w = self.current
        w["feedback_ack"] += int((ack == 1).sum())
        w["feedback_nack"] += int((ack == 0).sum())
        difference = clipped - proposed
        w["clipped_lower_db"] += float(np.maximum(0., difference).sum())
        w["clipped_upper_db"] += float(np.maximum(0., -difference).sum())

    def record(self, bands, widths, mcs, ack, is_retry, floor, delivered, offset):
        w = self.current
        first = (mcs >= 0) & ~is_retry
        bad = first & (ack == 0)
        rejected = (bands >= 0) & (mcs < 0)
        floor = first & floor
        for key, values in [("first", first), ("nacks", bad), ("outage", rejected), ("bits", delivered)]:
            w["ue_" + key] += values
        masks = [(f"mcs{i}", mcs == i) for i in (0, 1, 2, 3, 28)]
        for key, mask in [*masks, ("lowest_mcs", mcs == self.min_mcs), ("floor", floor)]:
            for suffix, group in [("_first", first), ("_nack", bad)]:
                name = key + suffix
                w["counts"][name] = w["counts"].get(name, 0) + int((mask & group).sum())
        allocated = np.asarray(widths)[bands]
        for width in set(widths):
            counts = w["widths"].setdefault(str(width), np.zeros(3, dtype=np.int64))
            candidate = allocated == width
            counts += [int((candidate & mask).sum()) for mask in (first, bad, rejected)]
        self.offset_state = self._offset_state(offset)
        w.update(self.offset_state)

    def result(self):
        rows = []
        # Partial final DDDSU periods can have no UL. Include their calendar
        # duration and the last observed OLLA state without synthesizing grants.
        for w in [*self.windows, *self._new_windows(self.end-1)]:
            row = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in w.items()}
            row["widths"] = {k: v.tolist() for k, v in row["widths"].items()}
            rows.append(row)
        return rows
