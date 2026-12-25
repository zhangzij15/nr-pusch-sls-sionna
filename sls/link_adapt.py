"""First-transmission link adaptation and Chase combining for CP-OFDM PUSCH.

Small blocks use Sionna's Table 1 AWGN curves. Additional BG1/BG2 link
measurements cover large blocks and the finite-SNR waterfall tail.
"""

from dataclasses import dataclass
from functools import cached_property
import math
import numbers

import numpy as np
import torch
from sionna.phy.nr.utils import calculate_tb_size, decode_mcs_index
from sionna.sys import EESM
from .pusch_bler_table import PuschTable1, _MAX_FLOAT32_SINR, center_grant_sinr
from .pusch_low_lookup import LowMCSLookup, MeasuredGrantLookup, measured_tbler


def _finite_real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a finite real number")
    return val


def encodable_code_rate(cb_size, cw_lengths):
    """Match the Sionna TBEncoder's LDPC code-rate limit for its longest CB."""
    return 20 * cb_size <= 19 * cw_lengths.amax(dim=-1)


@dataclass
class LinkResult:
    """Per-UE slot results. Idle and outage both carry ACK/MCS/TBLER = -1."""

    mcs: torch.Tensor
    tbler: torch.Tensor
    tbs_bits: torch.Tensor
    ack: torch.Tensor
    delivered_bits: torch.Tensor
    outage: torch.Tensor
    # Marginal probability that the same TB still fails after all rounds.
    # tbler is the conditional error probability used for this attempt's draw.
    cumulative_tbler: torch.Tensor | None = None


class OuterLoop:
    """Per-UE first-transmission OLLA, with positive offsets increasing the MCS.

    Sionna's OuterLoopLinkAdaptation couples feedback with a scalar previous
    effective SINR and an internal MCS selection. Here the same offset update
    is separate so the scheduler can use each candidate's current EESM beta.
    """

    def __init__(self, cfg):
        bler_target = _finite_real(cfg.bler_target, "bler_target")
        olla_step_db = _finite_real(cfg.olla_step_db, "olla_step_db")
        if not 0 < bler_target < 1 or olla_step_db <= 0:
            raise ValueError("OLLA requires a BLER target in (0,1) and a positive NACK step")
        self.nack_step_db = olla_step_db
        self.ack_step_db = self.nack_step_db * bler_target / (1 - bler_target)
        self.offset_db = torch.zeros(cfg.num_users)

    def update(self, ack: torch.Tensor) -> None:
        if (
            not isinstance(ack, torch.Tensor)
            or ack.dtype == torch.bool
            or ack.is_floating_point()
            or ack.is_complex()
            or ack.shape != self.offset_db.shape
            or not torch.all((ack == -1) | (ack == 0) | (ack == 1))
        ):
            raise ValueError("Expected integer first-transmission ACK feedback in {-1, 0, 1} for each UE")
        self.offset_db += (ack == 1) * self.ack_step_db - (ack == 0) * self.nack_step_db
        self.offset_db.clamp_(-20, 20)


class LinkAdapter:
    """Select the highest MCS that meets the predicted TB error target."""

    def __init__(self, cfg, rng: torch.Generator | None = None):
        bler_target = _finite_real(cfg.bler_target, "bler_target")
        if not 0 < bler_target < 1:
            raise ValueError("bler_target must be finite and in (0, 1)")
        self.bler_target = bler_target
        self.rng = rng
        min_mcs = getattr(cfg, "min_mcs", 3)
        if (isinstance(min_mcs, (bool, np.bool_)) or not isinstance(min_mcs, (int, np.integer))
                or not 0 <= int(min_mcs) <= 28):
            raise ValueError("min_mcs must be an integer in 0..28")
        self.min_mcs = int(min_mcs)
        self.mcs = torch.arange(self.min_mcs, 29, dtype=torch.int32)
        self.eesm = EESM(sinr_eff_max_db=60., precision="double", device="cpu")
        # CP-OFDM PUSCH uses TS 38.214 Table 5.1.3.1-1. Sionna stores
        # the matching category-1 AWGN curves under the PDSCH filename.
        self.phy = PuschTable1(self.eesm, "cpu", cfg.re_per_prb)
        # Grant sizes and MCS determine all NR payload/segmentation quantities.
        # Precompute once on [PRB count, MCS candidate] for the entire run.
        prbs = torch.arange(cfg.num_prbs + 1, dtype=torch.int32)[:, None]
        order, rate = decode_mcs_index(
            self.mcs, table_index=1, is_pusch=True, transform_precoding=False, device="cpu",
        )
        order = order.expand(prbs.shape[0], -1)
        coded_bits = order * prbs * cfg.re_per_prb
        self.tbs, self.cb_size, self.num_cb, _, _, cw_lengths = calculate_tb_size(
            order, rate.expand_as(order), num_coded_bits=coded_bits,
            num_layers=1, return_cw_length=True, device="cpu",
        )
        self.encodable = encodable_code_rate(self.cb_size, cw_lengths)
        self.measured_grants = MeasuredGrantLookup(self.min_mcs, self.mcs, self.cb_size, self.num_cb,
                                                   self.tbs, coded_bits, re_per_prb=cfg.re_per_prb, max_layers=1)
        self.low = (LowMCSLookup(self.cb_size, self.num_cb, 2 * cfg.re_per_prb,
                                 re_per_prb=cfg.re_per_prb, min_mcs=self.min_mcs)
                    if self.min_mcs < 3 else None)

    @staticmethod
    def _grant_sinr(sinr, allocation):
        if sinr.ndim != 2 or sinr.shape != allocation.shape or allocation.dtype != torch.bool:
            raise ValueError("Expected matching [user, PRB] SINR and boolean allocation")
        if not torch.is_floating_point(sinr):
            raise ValueError("Expected real, floating-point SINR")
        if torch.any(allocation & (~torch.isfinite(sinr) | (sinr < 0))):
            raise ValueError("Allocated SINR must be finite, real and nonnegative")
        # Sionna marks zero inputs as unused. Keep a granted PRB in a deep
        # null in the EESM average, even when its measured SINR is exactly 0.
        return torch.where(allocation, sinr.clamp_min(torch.finfo(sinr.dtype).tiny), 0)

    def effective_sinr(self, sinr: torch.Tensor, allocation: torch.Tensor) -> torch.Tensor:
        """Map [user, PRB] linear SINR to [user, candidate MCS] linear SINR."""
        sinr = self._grant_sinr(sinr, allocation)
        sinr, shift = center_grant_sinr(sinr)
        num_users = sinr.shape[0]
        candidates = self.mcs[:, None].expand(-1, num_users)
        # [candidate, OFDM symbol, PRB centre, user, layer]
        sinr_grid = sinr.T[None, None, :, :, None].expand(len(self.mcs), -1, -1, -1, -1)
        return self.eesm(
            sinr_grid, candidates, mcs_table_index=1, mcs_category=1,
        ).T + shift[:, None]

    def __call__(self, sinr: torch.Tensor, allocation: torch.Tensor) -> LinkResult:
        return self.first_transmission(sinr, allocation)

    def _tbler(self, mcs, effective, counts, columns):
        probability = measured_tbler(self.phy, self.low, mcs, effective, counts, self.cb_size[counts, columns],
                                     self.num_cb[counts, columns], grants=self.measured_grants)
        return torch.where(self.encodable[counts, columns], probability, torch.inf)

    @cached_property
    def min_mcs_sinr_by_prbs(self) -> torch.Tensor:
        """Minimum flat linear SINR meeting the lowest encodable MCS target for each width.

        Sionna rounds to the nearest interpolation-grid index. Find the first
        admissible grid cell, then refine its lower edge in the lookup's own
        float32 precision. An empty grant or absent qualifying cell has +inf.
        """
        phy_db = torch.arange(*self.phy.snr_db_interp_min_max_delta, dtype=torch.float64)
        if self.low is not None:
            knots = torch.as_tensor(self.low.db_knots, dtype=torch.float64)
            grid_db = torch.unique(torch.cat((knots[:1] - 10., knots, knots[-1:] + 10., phy_db)), sorted=True)
        else:
            grid_db = phy_db
        grid = torch.unique((10 ** (grid_db / 10)).float(), sorted=True)
        widths = torch.arange(1, self.tbs.shape[0])
        first_col = self.encodable[widths].int().argmax(dim=1)
        first_mcs = self.mcs[first_col]
        levels = grid.expand(len(widths), -1)
        acceptable = (
            self._tbler(first_mcs[:, None], levels, widths[:, None].expand_as(levels), first_col[:, None])
            <= self.bler_target
        )
        first = acceptable.int().argmax(dim=1)
        upper = grid[first]
        lower = grid[(first - 1).clamp_min(0)]
        for _ in range(32):
            mid = (upper + lower) / 2
            ok = self._tbler(first_mcs, mid, widths, first_col) <= self.bler_target
            upper, lower = torch.where(ok, mid, upper), torch.where(ok, lower, mid)
        # Values below the source grid are clamped to the first grid cell.
        threshold = torch.where(first == 0, 0., upper)
        threshold = torch.where(acceptable.any(dim=1), threshold, torch.inf)
        return torch.cat((threshold.new_full((1,), torch.inf), threshold))

    def first_transmission(self, sinr, allocation, offset_db=None, *, measure=None, admitted=None) -> LinkResult:
        """Select an MCS, optionally measuring physical SINR after admission."""
        result, _ = self._first_transmission(sinr, allocation, offset_db, measure, admitted)
        return result

    def select_first(self, sinr, allocation, offset_db=None):
        """Predict an MCS without sampling ACKs or updating usage counters."""
        return self._select_first(sinr, allocation, offset_db)[0]

    def _select_first(self, sinr, allocation, offset_db):
        effective = self.effective_sinr(sinr, allocation)
        counts = allocation.sum(dim=1)
        mcs_grid = self.mcs.expand(len(counts), -1)
        columns = (mcs_grid - self.min_mcs).long()
        baseline = self._tbler(mcs_grid, effective, counts[:, None], columns)
        predicted = baseline
        if offset_db is not None:
            if offset_db.dtype == torch.bool or offset_db.shape != counts.shape or not torch.isfinite(offset_db).all():
                raise ValueError("Expected one finite SINR offset per UE")
            scale = torch.pow(10.0, offset_db.double().clamp(-300., 300.)[:, None] / 10.0)
            adjusted = (effective.double().clamp_max(_MAX_FLOAT32_SINR / scale) * scale).clamp_max(_MAX_FLOAT32_SINR)
            predicted = self._tbler(mcs_grid, adjusted, counts[:, None], columns)
        eligible = (counts[:, None] > 0) & (predicted <= self.bler_target) & baseline.isfinite()
        selected = torch.where(eligible, mcs_grid, -1).amax(dim=1)
        if offset_db is not None:
            # An overly pessimistic controller would otherwise never get new
            # feedback. The lowest encodable MCS must still meet its unshifted target.
            ue = torch.arange(len(counts), device=counts.device)
            first_col = self.encodable[counts].int().argmax(dim=1)
            recover = (selected == -1) & (counts > 0) & (baseline[ue, first_col] <= self.bler_target)
            selected = torch.where(recover, self.mcs[first_col], selected)
        return selected, baseline, counts

    def _first_transmission(self, sinr, allocation, offset_db, measure, admitted):
        selected, baseline, counts = self._select_first(sinr, allocation, offset_db)
        if admitted is not None:
            if not isinstance(admitted, torch.Tensor) or admitted.dtype != torch.bool or admitted.shape != counts.shape:
                raise ValueError("Expected one boolean admission flag per UE")
            selected = torch.where(admitted, selected, -1)
        ue = torch.arange(len(counts))
        col = (selected - self.min_mcs).clamp_min(0).long()
        physical = measure(selected) if measure is not None else sinr
        if physical is sinr:
            tbler = baseline[ue, col]
        else:
            eff = self.effective_sinr(physical, allocation)[ue, col]
            tbler = self._tbler(self.mcs[col], eff, counts, col)
        return self._sample(counts, selected, tbler, tbler), physical

    def retransmission(self, combined_sinr, allocation, mcs, previous_tbler=None) -> LinkResult:
        """Decode the original MCS/width after PRB-wise Chase SINR accumulation.

        When prior marginal failure probabilities are supplied, sample from
        the conditional probability of another failure given the prior NACK.
        Monotone nested failures are the lightweight Chase abstraction here.
        """
        sinr = self._grant_sinr(combined_sinr, allocation)
        counts = allocation.sum(dim=1)
        if mcs.shape != counts.shape or mcs.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected one integer original MCS per UE")
        active = counts > 0
        if torch.any(torch.where(active, (mcs < self.min_mcs) | (mcs > 28), mcs != -1)):
            raise ValueError(f"Each retry needs an original MCS in {self.min_mcs}..28; idle UEs use -1")
        original = mcs.clamp_min(self.min_mcs)
        sinr, shift = center_grant_sinr(sinr)
        effective = self.eesm(sinr.T[None, :, :, None], original, mcs_table_index=1, mcs_category=1) + shift
        marginal = self._tbler(original, effective, counts, (original - self.min_mcs).long())
        if not torch.isfinite(marginal[active]).all():
            raise ValueError("No calibrated curve or unsupported LDPC code rate for original transport block")
        conditional = marginal
        if previous_tbler is not None:
            if previous_tbler.dtype == torch.bool or previous_tbler.shape != counts.shape:
                raise ValueError("Expected one prior cumulative TBLER per UE")
            prior = previous_tbler[active]
            if not torch.all((prior > 0) & (prior <= 1)):
                raise ValueError("Prior cumulative TBLER of a NACK must be in (0, 1]")
            # Quantization and finite-sample tables can occasionally disagree
            # with strict monotonicity; retaining another observation cannot hurt.
            marginal = torch.minimum(marginal, previous_tbler)
            conditional = marginal.clone()
            conditional[active] = marginal[active] / prior
        return self._sample(counts, mcs.int(), conditional, marginal)

    def _sample(self, counts, selected, attempt_tbler, cumulative_tbler):
        valid = selected >= 0
        col = (selected - self.min_mcs).clamp_min(0).long()
        selected_tbler = torch.where(valid, attempt_tbler, -1.0)
        payload = torch.where(valid, self.tbs[counts, col], 0)
        ack = torch.full_like(selected, -1)
        error_probability = selected_tbler[valid]
        uniform = torch.rand(error_probability.shape, dtype=error_probability.dtype,
                             device=error_probability.device, generator=self.rng)
        ack[valid] = (uniform >= error_probability).int()
        return LinkResult(
            mcs=selected, tbler=selected_tbler, tbs_bits=payload, ack=ack,
            delivered_bits=torch.where(ack == 1, payload, 0),
            outage=(counts > 0) & ~valid,
            cumulative_tbler=torch.where(valid, cumulative_tbler, -1.0),
        )
