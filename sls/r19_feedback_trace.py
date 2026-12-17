"""Calendar-window observations of full-buffer link adaptation."""

import numpy as np


def _strict_int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"Trace {name} must be an integer")
    return int(value)


def _offset_array(offset, users: int) -> np.ndarray:
    if isinstance(offset, (bool, np.bool_)):
        raise ValueError("Trace OLLA offset must be finite real numbers")
    if isinstance(offset, (list, tuple)) and any(isinstance(x, (bool, np.bool_)) for x in np.asarray(offset, dtype=object).ravel()):
        raise ValueError("Trace OLLA offset must be finite real numbers")
    if hasattr(offset, "detach") and hasattr(offset, "cpu"):
        raw = offset.detach().cpu().numpy()
    else:
        raw = np.asarray(offset)
    if raw.dtype.kind == "b":
        raise ValueError("Trace OLLA offset must be finite real numbers")
    arr = np.asarray(raw, dtype=float)
    valid_shape = (arr.ndim == 1 and arr.shape == (users,)) or (arr.ndim == 2 and arr.shape[0] == users and arr.shape[1] >= 1)
    if not valid_shape or not np.isfinite(arr).all():
        raise ValueError("Trace OLLA offset must be finite per-UE real numbers")
    return arr


class FeedbackTrace:
    def __init__(self, users, start, end, window_slots, slot_seconds, min_mcs=3, *, initial_offset=None):
        if (isinstance(users, (bool, np.bool_)) or not isinstance(users, (int, np.integer))
                or int(users) < 1):
            raise ValueError("Trace requires a positive integer UE count")
        if (isinstance(slot_seconds, (bool, np.bool_))
                or not isinstance(slot_seconds, (int, float, np.number))
                or not np.isfinite(float(slot_seconds)) or float(slot_seconds) <= 0.0):
            raise ValueError("Trace requires a positive finite slot duration in seconds")
        start = _strict_int(start, "start")
        end = _strict_int(end, "end")
        window_slots = _strict_int(window_slots, "window_slots")
        if window_slots <= 0 or not 0 <= start < end:
            raise ValueError("Trace requires positive window length and ordered calendar boundaries")
        self.start = start
        self.end = end
        self.width = window_slots
        self.slot_seconds = float(slot_seconds)
        self.users = int(users)
        self.min_mcs = min_mcs
        self.windows = []
        self.current = None
        self._last_slot = -1
        init_arr = np.zeros(self.users) if initial_offset is None else _offset_array(initial_offset, self.users)
        self.offset_state = self._offset_state(init_arr)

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
        slot = _strict_int(slot, "slot")
        if slot < 0 or slot >= self.end:
            raise ValueError(f"Trace slot {slot} out of calendar range [0, {self.end})")
        if slot < self._last_slot:
            raise ValueError(f"Trace slots must be non-decreasing ({slot} < {self._last_slot})")
        offset_arr = _offset_array(offset, self.users)
        self._last_slot = slot
        if self.current is None or slot >= self.current["end_slot"]:
            self.offset_state = self._offset_state(offset_arr)
            for window in self._new_windows(slot):
                self.windows.append(window)
                self.current = window

    def feedback(self, ack, proposed, clipped):
        w = self.current
        if w is None:
            raise RuntimeError("FeedbackTrace.begin must be called before recording feedback")
        w["feedback_ack"] += int((ack == 1).sum())
        w["feedback_nack"] += int((ack == 0).sum())
        difference = clipped - proposed
        w["clipped_lower_db"] += float(np.maximum(0., difference).sum())
        w["clipped_upper_db"] += float(np.maximum(0., -difference).sum())

    def record(self, bands, widths, mcs, ack, is_retry, floor, delivered, offset):
        w = self.current
        if w is None:
            raise RuntimeError("FeedbackTrace.begin must be called before recording grants")
        bands_arr = np.asarray(bands)
        mcs_arr = np.asarray(mcs)
        widths_arr = np.asarray(widths)
        if (bands_arr.shape != (self.users,) or bands_arr.dtype.kind not in "iu"
                or mcs_arr.shape != (self.users,) or mcs_arr.dtype.kind not in "iu"
                or ((bands_arr < -1) | (bands_arr >= len(widths_arr))).any()
                or ((bands_arr < 0) & (mcs_arr >= 0)).any()):
            raise ValueError("Expected valid integer band (-1 for idle) and matching MCS per UE")
        first = (mcs_arr >= 0) & ~np.asarray(is_retry, dtype=bool)
        bad = first & (np.asarray(ack) == 0)
        rejected = (bands_arr >= 0) & (mcs_arr < 0)
        floor = np.zeros(len(first), dtype=bool) if floor is None else (first & np.asarray(floor, dtype=bool))
        for key, values in [("first", first), ("nacks", bad), ("outage", rejected), ("bits", delivered)]:
            w["ue_" + key] += values
        masks = [(f"mcs{i}", mcs_arr == i) for i in (0, 1, 2, 3, 28)]
        for key, mask in [*masks, ("lowest_mcs", mcs_arr == self.min_mcs), ("floor", floor)]:
            for suffix, group in [("_first", first), ("_nack", bad)]:
                name = key + suffix
                w["counts"][name] = w["counts"].get(name, 0) + int((mask & group).sum())
        has_band = bands_arr >= 0
        allocated = (
            np.where(has_band, widths_arr[bands_arr.clip(min=0)], -1)
            if widths_arr.size
            else np.full(self.users, -1, dtype=np.int64)
        )
        for width in set(widths):
            counts = w["widths"].setdefault(str(width), np.zeros(3, dtype=np.int64))
            candidate = has_band & (allocated == width)
            counts += [int((candidate & mask).sum()) for mask in (first, bad, rejected)]
        offset_arr = _offset_array(offset, self.users)
        self.offset_state = self._offset_state(offset_arr)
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
