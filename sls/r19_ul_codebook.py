"""3GPP TS 38.211 §6.3.1.5 4-port UL codebook (TPMI) & TS 38.213 §7.1.1 power scaling.

Verbatim 4-antenna-port uplink precoding matrices without transform precoding
from 3GPP TS 38.211 V19.2.0 §6.3.1.5:
- Table 6.3.1.5-3: 1 layer, 28 TPMIs (0..27)
- Table 6.3.1.5-5: 2 layers, 22 TPMIs (0..21)
- Table 6.3.1.5-6: 3 layers, 7 TPMIs (0..6)
- Table 6.3.1.5-7: 4 layers, 5 TPMIs (0..4)

Codebook subsets follow 3GPP TS 38.214 §6.1.1.1 / TS 38.331 ``codebookSubset``:
- ``"nonCoherent"``: 4 / 6 / 1 / 1 TPMIs (12 total)
- ``"partialAndNonCoherent"``: 12 / 14 / 3 / 3 TPMIs (32 total)
- ``"fullyAndPartialAndNonCoherent"``: 28 / 22 / 7 / 5 TPMIs (62 total)

Power scaling convention (3GPP TS 38.213 §7.1.1):
In TS 38.211 §6.3.1.5, every active antenna port row of a raw precoding matrix
``W_raw`` has squared norm ``1/4`` (and inactive ports have ``0``), so
``||W_raw||_F^2 = rho / 4`` where ``rho in {1, 2, 3, 4}`` is the number of
antenna ports with non-zero PUSCH transmission.

Because this simulator's radio pipeline multiplies the precoder ``W`` by
``sqrt(P_PRB / (rank * N_0))`` (so the effective precoder applied to
unit-energy layer symbols is ``W_eff = W / sqrt(rank)``):
- ``full_power_mode="mode1"`` (TS 38.213 §7.1.1 baseline per-PA scaling):
  ``W = sqrt(rank) * W_raw``, so ``W_eff = W_raw``. Every active antenna port
  radiates ``P_PUSCH / 4`` and total radiated power is ``(rho / 4) * P_PUSCH``
  (exact ``-6.02 dB``, ``-3.01 dB``, ``-1.25 dB``, ``0.00 dB`` for
  ``rho = 1, 2, 3, 4``).
- ``full_power_mode="full"`` (ideal full radiated power ``P_PUSCH``):
  ``W = sqrt(4 * rank / rho) * W_raw = sqrt(4 / rho) * W_mode1``, so every
  active port radiates ``P_PUSCH / rho`` and total radiated power is
  ``||W||_F^2 / rank * P_PUSCH = P_PUSCH``.

Note on Table 6.3.1.5-6 partial-coherent Rank-3 TPMIs 1 and 2 (``rho = 4``):
In TS 38.211, these two matrices map layer 0 coherently across ports ``{0, 2}``
and layers 1 and 2 onto single ports ``{1}`` and ``{3}`` with common prefactor
``1/2`` so all four PAs operate at equal power ``P_PUSCH / 4``. Their three
columns are strictly mutually orthogonal with ``W^H W = diag(3/2, 3/4, 3/4)``
and ``trace(W^H W) = 3 = rank`` in both ``"mode1"`` and ``"full"`` modes. All
other 60 TPMIs have equal column norms: ``W^H W = (rho / 4) * I_r`` in
``"mode1"`` and ``W^H W = I_r`` in ``"full"``.
"""
from functools import lru_cache
import math
import numbers

import torch


CODEBOOK_SUBSETS = (
    "nonCoherent",
    "partialAndNonCoherent",
    "fullyAndPartialAndNonCoherent",
)

FULL_POWER_MODES = ("full", "mode1")

# Prefix counts per (subset, rank) from TS 38.211 §6.3.1.5 / TS 38.214 §6.1.1.1.
_SUBSET_COUNTS = {
    "nonCoherent": {1: 4, 2: 6, 3: 1, 4: 1},
    "partialAndNonCoherent": {1: 12, 2: 14, 3: 3, 4: 3},
    "fullyAndPartialAndNonCoherent": {1: 28, 2: 22, 3: 7, 4: 5},
}


def _build_raw_tables():
    """Construct verbatim TS 38.211 V19.2.0 §6.3.1.5 raw precoders (complex128)."""
    s2 = math.sqrt(2.0)
    s3 = math.sqrt(3.0)

    # Table 6.3.1.5-3: 4 antenna ports, 1 layer (28 TPMIs, prefactor 1/2).
    r1_entries = [
        # 0..3: nonCoherent (rho = 1)
        [[1], [0], [0], [0]],
        [[0], [1], [0], [0]],
        [[0], [0], [1], [0]],
        [[0], [0], [0], [1]],
        # 4..11: partialAndNonCoherent (rho = 2)
        [[1], [0], [1], [0]],
        [[1], [0], [-1], [0]],
        [[1], [0], [1j], [0]],
        [[1], [0], [-1j], [0]],
        [[0], [1], [0], [1]],
        [[0], [1], [0], [-1]],
        [[0], [1], [0], [1j]],
        [[0], [1], [0], [-1j]],
        # 12..27: fullyAndPartialAndNonCoherent (rho = 4)
        [[1], [1], [1], [1]],
        [[1], [1], [1j], [1j]],
        [[1], [1], [-1], [-1]],
        [[1], [1], [-1j], [-1j]],
        [[1], [1j], [1], [1j]],
        [[1], [1j], [1j], [-1]],
        [[1], [1j], [-1], [-1j]],
        [[1], [1j], [-1j], [1]],
        [[1], [-1], [1], [-1]],
        [[1], [-1], [1j], [-1j]],
        [[1], [-1], [-1], [1]],
        [[1], [-1], [-1j], [1j]],
        [[1], [-1j], [1], [-1j]],
        [[1], [-1j], [1j], [1]],
        [[1], [-1j], [-1], [1j]],
        [[1], [-1j], [-1j], [-1]],
    ]
    w1 = torch.tensor(r1_entries, dtype=torch.complex128) * 0.5

    # Table 6.3.1.5-5: 4 antenna ports, 2 layers (22 TPMIs).
    r2_half = [
        # 0..5: nonCoherent (rho = 2, prefactor 1/2)
        [[1, 0], [0, 1], [0, 0], [0, 0]],
        [[1, 0], [0, 0], [0, 1], [0, 0]],
        [[1, 0], [0, 0], [0, 0], [0, 1]],
        [[0, 0], [1, 0], [0, 1], [0, 0]],
        [[0, 0], [1, 0], [0, 0], [0, 1]],
        [[0, 0], [0, 0], [1, 0], [0, 1]],
        # 6..13: partialAndNonCoherent (rho = 4, prefactor 1/2)
        [[1, 0], [0, 1], [1, 0], [0, -1j]],
        [[1, 0], [0, 1], [1, 0], [0, 1j]],
        [[1, 0], [0, 1], [-1j, 0], [0, 1]],
        [[1, 0], [0, 1], [-1j, 0], [0, -1]],
        [[1, 0], [0, 1], [-1, 0], [0, -1j]],
        [[1, 0], [0, 1], [-1, 0], [0, 1j]],
        [[1, 0], [0, 1], [1j, 0], [0, 1]],
        [[1, 0], [0, 1], [1j, 0], [0, -1]],
    ]
    r2_full = [
        # 14..21: fullyAndPartialAndNonCoherent (rho = 4, prefactor 1/(2*sqrt(2)))
        [[1, 1], [1, 1], [1, -1], [1, -1]],
        [[1, 1], [1, 1], [1j, -1j], [1j, -1j]],
        [[1, 1], [1j, 1j], [1, -1], [1j, -1j]],
        [[1, 1], [1j, 1j], [1j, -1j], [-1, 1]],
        [[1, 1], [-1, -1], [1, -1], [-1, 1]],
        [[1, 1], [-1, -1], [1j, -1j], [-1j, 1j]],
        [[1, 1], [-1j, -1j], [1, -1], [-1j, 1j]],
        [[1, 1], [-1j, -1j], [1j, -1j], [1, -1]],
    ]
    w2 = torch.cat(
        (
            torch.tensor(r2_half, dtype=torch.complex128) * 0.5,
            torch.tensor(r2_full, dtype=torch.complex128) / (2.0 * s2),
        ),
        dim=0,
    )

    # Table 6.3.1.5-6: 4 antenna ports, 3 layers (7 TPMIs).
    r3_half = [
        # 0: nonCoherent (rho = 3, prefactor 1/2)
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]],
        # 1..2: partialAndNonCoherent (rho = 4, prefactor 1/2)
        [[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]],
        [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, 0, 1]],
    ]
    r3_full = [
        # 3..6: fullyAndPartialAndNonCoherent (rho = 4, prefactor 1/(2*sqrt(3)))
        [[1, 1, 1], [1, -1, 1], [1, 1, -1], [1, -1, -1]],
        [[1, 1, 1], [1, -1, 1], [1j, 1j, -1j], [1j, -1j, -1j]],
        [[1, 1, 1], [-1, 1, -1], [1, 1, -1], [-1, 1, 1]],
        [[1, 1, 1], [-1, 1, -1], [1j, 1j, -1j], [-1j, 1j, 1j]],
    ]
    w3 = torch.cat(
        (
            torch.tensor(r3_half, dtype=torch.complex128) * 0.5,
            torch.tensor(r3_full, dtype=torch.complex128) / (2.0 * s3),
        ),
        dim=0,
    )

    # Table 6.3.1.5-7: 4 antenna ports, 4 layers (5 TPMIs).
    r4_non = [
        # 0: nonCoherent (rho = 4, prefactor 1/2)
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    ]
    r4_partial = [
        # 1..2: partialAndNonCoherent (rho = 4, prefactor 1/(2*sqrt(2)))
        [[1, 1, 0, 0], [0, 0, 1, 1], [1, -1, 0, 0], [0, 0, 1, -1]],
        [[1, 1, 0, 0], [0, 0, 1, 1], [1j, -1j, 0, 0], [0, 0, 1j, -1j]],
    ]
    r4_full = [
        # 3..4: fullyAndPartialAndNonCoherent (rho = 4, prefactor 1/4)
        [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
        [[1, 1, 1, 1], [1, -1, 1, -1], [1j, 1j, -1j, -1j], [1j, -1j, -1j, 1j]],
    ]
    w4 = torch.cat(
        (
            torch.tensor(r4_non, dtype=torch.complex128) * 0.5,
            torch.tensor(r4_partial, dtype=torch.complex128) / (2.0 * s2),
            torch.tensor(r4_full, dtype=torch.complex128) * 0.25,
        ),
        dim=0,
    )

    return {1: w1, 2: w2, 3: w3, 4: w4}


_RAW_TABLES = _build_raw_tables()
_ACTIVE_PORTS = {
    rank: (table.abs().square().sum(dim=-1) > 0.0).sum(dim=-1).to(torch.int64)
    for rank, table in _RAW_TABLES.items()
}


def _validate_rank(rank):
    if isinstance(rank, bool) or not isinstance(rank, numbers.Integral):
        raise ValueError(f"rank must be an integer in 1..4, got {rank!r}")
    rank_int = int(rank)
    if rank_int not in (1, 2, 3, 4):
        raise ValueError(f"rank must be an integer in 1..4, got {rank!r}")
    return rank_int


def _validate_subset(subset):
    if subset not in _SUBSET_COUNTS:
        raise ValueError(f"subset must be one of {CODEBOOK_SUBSETS}, got {subset!r}")


def _validate_power_mode(full_power_mode):
    if full_power_mode not in FULL_POWER_MODES:
        raise ValueError(f"full_power_mode must be one of {FULL_POWER_MODES}, got {full_power_mode!r}")


def active_ports(rank, subset="fullyAndPartialAndNonCoherent", *, device="cpu"):
    """Return number of non-zero antenna ports ``rho`` (shape ``[N_tpmi]``, int64)."""
    rank = _validate_rank(rank)
    _validate_subset(subset)
    count = _SUBSET_COUNTS[subset][rank]
    return _ACTIVE_PORTS[rank][:count].to(device=device, copy=True)


def raw_codebook_matrices(rank, *, subset="fullyAndPartialAndNonCoherent",
                          device="cpu", dtype=torch.complex128):
    """Return verbatim 3GPP TS 38.211 §6.3.1.5 precoders ``W_raw`` (``[N_tpmi, 4, rank]``)."""
    rank = _validate_rank(rank)
    _validate_subset(subset)
    count = _SUBSET_COUNTS[subset][rank]
    return _RAW_TABLES[rank][:count].to(device=device, dtype=dtype, copy=True)


@lru_cache(maxsize=None)
def _cached_scaled_codebook(rank, subset, full_power_mode, device_str, dtype):
    """Cached internal read-only codebook tensor in the pipeline's ``W`` convention."""
    count = _SUBSET_COUNTS[subset][rank]
    raw = _RAW_TABLES[rank][:count]
    scale = math.sqrt(float(rank))
    if full_power_mode == "mode1":
        scaled = raw * scale
    else:
        rho = _ACTIVE_PORTS[rank][:count].to(torch.float64)
        scaled = raw * (scale * torch.sqrt(4.0 / rho))[:, None, None]
    return scaled.to(device=torch.device(device_str), dtype=dtype)


def codebook_matrices(rank, *, subset="fullyAndPartialAndNonCoherent",
                      full_power_mode="full", device="cpu", dtype=torch.complex64):
    """Return 4-port UL codebook matrices ``[N_tpmi, 4, rank]`` scaled for the simulator.

    The simulator multiplies ``W`` by ``sqrt(prb_w / (rank * noise_w))`` so the
    effective precoder applied to unit-energy layer symbols is ``W / sqrt(rank)``:
    - ``full_power_mode="mode1"``: ``W = sqrt(rank) * W_38211``, giving exact
      TS 38.213 §7.1.1 baseline per-PA power ``P_PUSCH / 4`` per active port and
      total radiated power ``(rho / 4) * P_PUSCH``.
    - ``full_power_mode="full"``: ``W = sqrt(4 * rank / rho) * W_38211``, giving
      full total radiated power ``P_PUSCH`` across the ``rho`` active ports.
    """
    rank = _validate_rank(rank)
    _validate_subset(subset)
    _validate_power_mode(full_power_mode)
    dev = torch.device(device)
    return _cached_scaled_codebook(rank, subset, full_power_mode, str(dev), dtype).clone()


def select_tpmi(gram, weights, prb_w_over_noise, *,
                subset="fullyAndPartialAndNonCoherent", full_power_mode="full"):
    """Select the wideband capacity-maximizing TPMI for each UE and rank 1..4.

    Parameters
    ----------
    gram : torch.Tensor, shape ``[N, 2, 4, 4]``
        Per-UE, per-subband uplink channel Gram matrices ``H^H H`` (complex128).
    weights : torch.Tensor, shape ``[N, 2]``
        Subband averaging weights (non-negative, typically summing to 1).
    prb_w_over_noise : torch.Tensor, shape ``[N]``
        Linear PRB transmit power divided by thermal noise power per PRB.
    subset : str
        TS 38.331 ``codebookSubset`` (``"nonCoherent"``,
        ``"partialAndNonCoherent"``, or ``"fullyAndPartialAndNonCoherent"``).
    full_power_mode : str
        TS 38.213 §7.1.1 power mode (``"full"`` or ``"mode1"``).

    Returns
    -------
    rank_beams : torch.Tensor, shape ``[N, 4, 4, 4]``, ``torch.complex64``
        Selected TPMI precoder per ``(ue, rank - 1)``, zero-padded in columns ``>= rank``.
    tpmi_indices : torch.Tensor, shape ``[N, 4]``, ``torch.int64``
        Selected TPMI index per ``(ue, rank - 1)``.
    scores : torch.Tensor, shape ``[N, 4]``, ``torch.float64``
        Maximized wideband weighted post-MMSE capacity (bits/s/Hz) per ``(ue, rank - 1)``.
    pred : torch.Tensor, shape ``[N, 4, 2, 4]``, ``torch.float32``
        Predicted post-MMSE layer SINR per ``(ue, rank - 1, subband, layer)``,
        zero-padded in layers ``>= rank`` to match ``Receiver.pred``.
    """
    _validate_subset(subset)
    _validate_power_mode(full_power_mode)
    if not torch.is_tensor(gram):
        gram = torch.as_tensor(gram)
    if gram.ndim != 4 or gram.shape[1:] != (2, 4, 4):
        raise ValueError(f"gram must have shape [N, 2, 4, 4], got {tuple(gram.shape)}")
    n_ue = gram.shape[0]
    device = gram.device
    device_str = str(device)

    gram_c = gram.to(dtype=torch.complex128)
    w_sub = torch.as_tensor(weights, dtype=torch.float64, device=device)
    snr_prb = torch.as_tensor(prb_w_over_noise, dtype=torch.float64, device=device)
    if w_sub.shape != (n_ue, 2):
        raise ValueError(f"weights must have shape [{n_ue}, 2], got {tuple(w_sub.shape)}")
    if snr_prb.shape != (n_ue,):
        raise ValueError(f"prb_w_over_noise must have shape [{n_ue}], got {tuple(snr_prb.shape)}")
    if (w_sub < 0).any():
        raise ValueError("weights must be non-negative")
    if (snr_prb < 0).any():
        raise ValueError("prb_w_over_noise must be non-negative")

    rank_beams = torch.zeros((n_ue, 4, 4, 4), dtype=torch.complex64, device=device)
    tpmi_indices = torch.zeros((n_ue, 4), dtype=torch.int64, device=device)
    scores = torch.zeros((n_ue, 4), dtype=torch.float64, device=device)
    pred = torch.zeros((n_ue, 4, 2, 4), dtype=torch.float32, device=device)

    if n_ue == 0:
        return rank_beams, tpmi_indices, scores, pred

    ue_idx = torch.arange(n_ue, device=device)
    inv_ln2 = 1.0 / math.log(2.0)

    for r in (1, 2, 3, 4):
        cb = _cached_scaled_codebook(r, subset, full_power_mode, device_str, torch.complex128)
        scaled_gram = gram_c * (snr_prb / float(r))[:, None, None, None]
        # [N, M, 2, r, r] effective post-precoder Gram matrix scaled by P_PRB / (r * N_0).
        gram_r = cb.mH[None, :, None] @ scaled_gram[:, None] @ cb[None, :, None]
        eye = torch.eye(r, dtype=torch.complex128, device=device)
        block = gram_r + eye
        # Exact same post-MMSE layer SINR formula as sls/r19_receiver.py:310-319.
        inverse = torch.linalg.inv(block)
        response = (gram_r @ inverse).diagonal(dim1=-2, dim2=-1).real.clamp_min(0.0)
        sinr = response / inverse.diagonal(dim1=-2, dim2=-1).real
        cap = ((torch.log1p(sinr) * inv_ln2).sum(dim=-1) * w_sub[:, None, :]).sum(dim=-1)

        best_score, best_idx = cap.max(dim=1)
        rank_beams[:, r - 1, :, :r] = cb[best_idx].to(torch.complex64)
        tpmi_indices[:, r - 1] = best_idx
        scores[:, r - 1] = best_score
        pred[:, r - 1, :, :r] = sinr[ue_idx, best_idx].to(torch.float32)

    return rank_beams, tpmi_indices, scores, pred


__all__ = [
    "CODEBOOK_SUBSETS",
    "FULL_POWER_MODES",
    "active_ports",
    "raw_codebook_matrices",
    "codebook_matrices",
    "select_tpmi",
]
