"""Evaluate measured PUSCH curves on the same device as link adaptation."""

import numpy as np
import torch

from .pusch_bler_table import measured_grant_mask, measured_grant_profiles, tbler_from_cbler


class MeasuredGrantLookup:
    """Index exact (rank, MCS, K, E) fits once for each supported resource allocation."""

    def __init__(self, min_mcs, candidates, cb_sizes, num_cb, tbs, coded_bits, re_per_prb=156, max_layers=4):
        if (isinstance(re_per_prb, (bool, np.bool_)) or not isinstance(re_per_prb, (int, np.integer))
                or int(re_per_prb) <= 0):
            raise ValueError("re_per_prb must be a positive integer")
        if (isinstance(max_layers, (bool, np.bool_)) or not isinstance(max_layers, (int, np.integer))
                or not 1 <= int(max_layers) <= 4):
            raise ValueError("max_layers must be an integer in 1..4")
        if (isinstance(min_mcs, (bool, np.bool_)) or not isinstance(min_mcs, (int, np.integer))
                or not 0 <= int(min_mcs) <= 28):
            raise ValueError("min_mcs must be an integer in 0..28")
        self.min_mcs = int(min_mcs)
        self.re_per_prb = int(re_per_prb)
        self.max_layers = int(max_layers)
        self.fit_ids = torch.zeros((self.max_layers, *cb_sizes.shape), dtype=torch.long, device=cb_sizes.device)
        # ID zero denotes an uncalibrated grant. Finite dummy parameters keep
        # the batched lookup on-device without synchronizing to test a mask.
        midpoints, slopes = [0.], [1.]
        profiles = (tuple(row for rank in range(1, self.max_layers + 1)
                          for row in measured_grant_profiles(self.re_per_prb, rank))
                    if self.re_per_prb in (156, 144) else ())
        self.profile_ranks = torch.tensor([0] + [r.get("rank", 1) for r in profiles], device=cb_sizes.device)
        for i, row in enumerate(profiles, start=1):
            rank = row.get("rank", 1)
            mask = measured_grant_mask(row, candidates, cb_sizes, num_cb, tbs, coded_bits, rank)
            self.fit_ids[rank - 1] = torch.where(mask, i, self.fit_ids[rank - 1])
            midpoints.append(row["midpoint_db"])
            slopes.append(row["logit_slope_per_db"])
        self.midpoints = torch.tensor(midpoints, dtype=torch.float64, device=cb_sizes.device)
        self.slopes = torch.tensor(slopes, dtype=torch.float64, device=cb_sizes.device)

    def apply(self, base, mcs, units, effective, layers):
        device = self.fit_ids.device
        layers_t = torch.as_tensor(layers, device=device).long()
        layer_idx = layers_t - 1
        units_idx = torch.as_tensor(units, device=device).long()
        mcs_long = torch.as_tensor(mcs, device=device).long()
        mcs_idx = mcs_long - self.min_mcs
        in_range = (
            (layer_idx >= 0) & (layer_idx < self.max_layers)
            & (units_idx > 0) & (units_idx < self.fit_ids.shape[1])
            & (mcs_idx >= 0) & (mcs_idx < self.fit_ids.shape[2]) & (mcs_long <= 28)
        )
        safe_layer = layer_idx.clamp(0, self.max_layers - 1)
        safe_units = units_idx.clamp(0, self.fit_ids.shape[1] - 1)
        safe_mcs = mcs_idx.clamp(0, self.fit_ids.shape[2] - 1)
        fit = torch.where(in_range, self.fit_ids[safe_layer, safe_units, safe_mcs], 0)
        db = 10 * torch.log10(effective.double())
        measured = torch.sigmoid((self.midpoints[fit] - db) * self.slopes[fit])
        return torch.where((fit != 0) & (layers_t == self.profile_ranks[fit]), measured.to(base.dtype), base)


class LowMCSLookup:
    def __init__(self, cb_sizes, num_cb, coded_bits_per_unit, max_layers=1, re_per_prb=156, min_mcs=0):
        from .r19_low_mcs import low_mcs_curve, low_mcs_source_grant

        if (isinstance(re_per_prb, (bool, np.bool_)) or not isinstance(re_per_prb, (int, np.integer))
                or int(re_per_prb) <= 0):
            raise ValueError("re_per_prb must be a positive integer")
        if (isinstance(min_mcs, (bool, np.bool_)) or not isinstance(min_mcs, (int, np.integer))
                or not 0 <= int(min_mcs) < 3):
            raise ValueError("min_mcs for LowMCSLookup must be an integer in 0..2")
        if (isinstance(max_layers, (bool, np.bool_)) or not isinstance(max_layers, (int, np.integer))
                or int(max_layers) < 1):
            raise ValueError("max_layers must be a positive integer")
        max_layers = int(max_layers)
        self.min_mcs = int(min_mcs)
        self.re_per_prb = int(re_per_prb)
        table_re = 144 if self.re_per_prb == 144 else 156
        n_low = 3 - self.min_mcs
        if (not torch.is_tensor(cb_sizes) or cb_sizes.ndim != 2
                or cb_sizes.shape[0] < 2 or cb_sizes.shape[1] < n_low):
            raise ValueError("cb_sizes must be a non-empty 2-D tensor with at least one unit row and 3 - min_mcs columns")
        if not torch.is_tensor(num_cb) or num_cb.shape != cb_sizes.shape:
            raise ValueError("num_cb must match cb_sizes shape")
        sizes = cb_sizes[:, :n_low].detach().cpu().numpy().astype(np.int64)
        blocks = num_cb[:, :n_low].detach().cpu().numpy().astype(np.int64)
        shape = (max_layers, len(sizes), 3, 2)
        ids = np.zeros(shape, dtype=np.int64)
        multiplicity = np.zeros(shape, dtype=np.int64)
        curves = []
        by_size = {}
        for layers in range(1, max_layers + 1):
            step = 2 * layers  # Qm × Nl for QPSK
            for unit in range(1, len(sizes)):
                if unit % layers:
                    continue  # unsupported dimension product for this rank
                bits = coded_bits_per_unit * unit
                for col, mcs in enumerate(range(self.min_mcs, 3)):
                    n = int(blocks[unit, col])
                    e, longer = divmod(bits // step, n)
                    for j, count in enumerate((n - longer, longer)):
                        if count:
                            length = (e + j) * step
                            measured = low_mcs_source_grant(mcs, int(sizes[unit, col]), length, re_per_prb=table_re)
                            key = (mcs, *measured)
                            if key not in by_size:
                                by_size[key] = len(curves)
                                curves.append(low_mcs_curve(*key, re_per_prb=table_re))
                            ids[layers - 1, unit, mcs, j] = by_size[key]
                            multiplicity[layers - 1, unit, mcs, j] = count
        if not curves:
            raise ValueError("cb_sizes and num_cb produced no supported low-MCS resource curves")
        width = max(len(x) for x, _ in curves)
        knots = np.full((len(curves), width), np.inf)
        probabilities = np.zeros_like(knots)
        for i, (x, y) in enumerate(curves):
            knots[i, :len(x)] = x
            probabilities[i, :len(x)] = y
        self.db_knots = np.unique(knots[np.isfinite(knots)])
        device = cb_sizes.device
        self.ids = torch.as_tensor(ids, device=device)
        self.count = torch.as_tensor(multiplicity, device=device)
        self.knots = torch.as_tensor(knots, device=device)
        self.errors = torch.as_tensor(probabilities, device=device)
        self.last = torch.tensor([len(x) - 1 for x, _ in curves], device=device)

    def tbler(self, mcs, units, linear, layers):
        indices = (layers.long() - 1, units.long(), mcs.long())
        curves = self.ids[indices]
        n = self.count[indices]
        is_nan = torch.isnan(linear)
        safe_linear = torch.where(linear < 0, torch.zeros_like(linear), linear)
        db = (10 * torch.log10(safe_linear.double())).unsqueeze(-1).expand_as(curves)
        knots = self.knots[curves]
        upper = torch.searchsorted(knots, db.unsqueeze(-1).contiguous(), right=True).squeeze(-1)
        last = self.last[curves]
        lo = (upper - 1).clamp_min(0).minimum(last)
        hi = upper.minimum(last)
        x0, x1 = self.knots[curves, lo], self.knots[curves, hi]
        y0, y1 = self.errors[curves, lo], self.errors[curves, hi]
        span = torch.where(hi == lo, 1., x1 - x0)
        interpolated = ((x1 - db)*y0 + (db - x0)*y1) / span
        at_edge = torch.where(hi == lo, y0, interpolated)
        cbler = torch.where(db > self.knots[curves, last], 0.,
                            torch.where(upper == 0, 1., at_edge))
        p = torch.where(n > 0, cbler.clamp(0., 1.), 0.)
        out = (-torch.expm1((n * torch.log1p(-p)).sum(-1))).float()
        return torch.where(is_nan, out.new_full((), float("nan")), out)


def measured_tbler(phy, low, mcs, effective, units, cb_size, ncb, layers=1, *, grants):
    device = effective.device
    index, levels, count, rank = torch.broadcast_tensors(
        torch.as_tensor(mcs, device=device), effective, torch.as_tensor(units, device=device),
        torch.as_tensor(layers, device=device))
    # Sionna's bundled curves start at 3. Replace the placeholder evaluations
    # for indices 0..2 with their measured low-rate TBLER on actual resources.
    cbler = phy.get_bler(index.clamp_min(3), 1, 1, cb_size, levels)
    probability = tbler_from_cbler(cbler, ncb)
    if low is not None:
        use_low = (index >= low.min_mcs) & (index < 3)
        probability[use_low] = low.tbler(index[use_low], count[use_low], levels[use_low], rank[use_low])
    return grants.apply(probability, index, count, levels, rank)
