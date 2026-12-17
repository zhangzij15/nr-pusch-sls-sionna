"""3GPP TS 38.211 §6.3.1.5 4-port UL codebook (TPMI) & TS 38.213 §7.1.1 power scaling.

Verbatim 4-antenna-port uplink precoding matrices without transform precoding
from 3GPP TS 38.211 V19.2.0 §6.3.1.5:
- Table 6.3.1.5-3: 1 layer, 28 TPMIs (0..27)
- Table 6.3.1.5-5: 2 layers, 22 TPMIs (0..21)
- Table 6.3.1.5-6: 3 layers, 7 TPMIs (0..6)
- Table 6.3.1.5-7: 4 layers, 5 TPMIs (0..4)

Codebook candidate membership follows 3GPP TS 38.214 §6.1.1.1 / TS 38.212
Table 7.3.1.1.2-2 & Table 7.3.1.1.2-2B (``codebookSubset`` x power mode):
- ``full_power_mode="full"``:
  - ``"nonCoherent"``: 0..3 / 0..5 / {0} / {0} (4 / 6 / 1 / 1 = 12 total)
  - ``"partialAndNonCoherent"``: 0..11 / 0..13 / 0..2 / 0..2 (12 / 14 / 3 / 3 = 32 total)
  - ``"fullyAndPartialAndNonCoherent"``: 0..27 / 0..21 / 0..6 / 0..4 (28 / 22 / 7 / 5 = 62 total)
- ``full_power_mode="mode1"`` (TS 38.212 Table 7.3.1.1.2-2B ``fullpowerMode1``):
  - ``"nonCoherent"``: {0, 1, 2, 3, 13} / 0..6 / {0, 1} / {0} (5 / 7 / 2 / 1 = 15 total)
  - ``"partialAndNonCoherent"``: 0..15 / 0..13 / 0..2 / 0..2 (16 / 14 / 3 / 3 = 36 total)
  - ``"fullyAndPartialAndNonCoherent"``: not configured with ``fullpowerMode1`` per
    TS 38.214 §6.1.1.1 (rejected with ``ValueError``).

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

import numpy as np
import torch


CODEBOOK_SUBSETS = (
    "nonCoherent",
    "partialAndNonCoherent",
    "fullyAndPartialAndNonCoherent",
)

FULL_POWER_MODES = ("full", "mode1")

# Physical 3GPP TPMI IDs per (full_power_mode, subset) and rank (TS 38.212
# Tables 7.3.1.1.2-2 & 7.3.1.1.2-2B; TS 38.214 §6.1.1.1).
_CANDIDATE_TPMIS = {
    ("full", "nonCoherent"): {
        1: (0, 1, 2, 3),
        2: (0, 1, 2, 3, 4, 5),
        3: (0,),
        4: (0,),
    },
    ("full", "partialAndNonCoherent"): {
        1: tuple(range(12)),
        2: tuple(range(14)),
        3: (0, 1, 2),
        4: (0, 1, 2),
    },
    ("full", "fullyAndPartialAndNonCoherent"): {
        1: tuple(range(28)),
        2: tuple(range(22)),
        3: tuple(range(7)),
        4: tuple(range(5)),
    },
    ("mode1", "nonCoherent"): {
        1: (0, 1, 2, 3, 13),
        2: tuple(range(7)),
        3: (0, 1),
        4: (0,),
    },
    ("mode1", "partialAndNonCoherent"): {
        1: tuple(range(16)),
        2: tuple(range(14)),
        3: (0, 1, 2),
        4: (0, 1, 2),
    },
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
_CANDIDATE_IDX_CPU = {
    key: {
        rank: torch.tensor(ids, dtype=torch.int64)
        for rank, ids in by_rank.items()
    }
    for key, by_rank in _CANDIDATE_TPMIS.items()
}

# Read-only CPU lookup tables indexed by (rank - 1, physical_tpmi) for zero-sync
# emitted power & headroom accounting in Receiver.
_MAX_TPMI_COUNT = max(table.shape[0] for table in _RAW_TABLES.values())
_PHYSICAL_RHO_TABLE = np.zeros((4, _MAX_TPMI_COUNT), dtype=np.int64)
_MODE1_DELTA_DB_TABLE = np.full((4, _MAX_TPMI_COUNT), np.nan, dtype=np.float64)
for _rank, _ports in _ACTIVE_PORTS.items():
    _ports_np = _ports.numpy()
    _n_tpmi = len(_ports_np)
    _PHYSICAL_RHO_TABLE[_rank - 1, :_n_tpmi] = _ports_np
    _MODE1_DELTA_DB_TABLE[_rank - 1, :_n_tpmi] = np.where(
        _ports_np == 4,
        0.0,
        10.0 * np.log10(_ports_np.astype(np.float64) / 4.0),
    )
_PHYSICAL_RHO_TABLE.setflags(write=False)
_MODE1_DELTA_DB_TABLE.setflags(write=False)


def _validate_rank(rank):
    if isinstance(rank, bool) or not isinstance(rank, numbers.Integral):
        raise ValueError(f"rank must be an integer in 1..4, got {rank!r}")
    rank_int = int(rank)
    if rank_int not in (1, 2, 3, 4):
        raise ValueError(f"rank must be an integer in 1..4, got {rank!r}")
    return rank_int


def _validate_subset(subset):
    if subset not in CODEBOOK_SUBSETS:
        raise ValueError(f"subset must be one of {CODEBOOK_SUBSETS}, got {subset!r}")


def _validate_power_mode(full_power_mode):
    if full_power_mode not in FULL_POWER_MODES:
        raise ValueError(f"full_power_mode must be one of {FULL_POWER_MODES}, got {full_power_mode!r}")


def validate_codebook_config(subset, full_power_mode):
    """Validate ``(codebookSubset, full_power_mode)`` per 3GPP TS 38.214 §6.1.1.1."""
    _validate_subset(subset)
    _validate_power_mode(full_power_mode)
    if (full_power_mode, subset) not in _CANDIDATE_TPMIS:
        raise ValueError(
            "full_power_mode='mode1' is not defined in 3GPP TS 38.212 / TS 38.214 for "
            "codebook_subset='fullyAndPartialAndNonCoherent'; use 'partialAndNonCoherent' or 'nonCoherent'"
        )


@lru_cache(maxsize=None)
def _cached_candidate_tpmis(rank, subset, full_power_mode, device_str):
    return _CANDIDATE_IDX_CPU[(full_power_mode, subset)][rank].to(device=torch.device(device_str))


def candidate_tpmis(rank, subset="fullyAndPartialAndNonCoherent", *,
                    full_power_mode="full", device="cpu"):
    """Return physical 3GPP TPMI IDs (shape ``[N_tpmi]``, ``int64``) for ``(rank, subset, full_power_mode)``."""
    rank = _validate_rank(rank)
    validate_codebook_config(subset, full_power_mode)
    dev = torch.device(device)
    return _cached_candidate_tpmis(rank, subset, full_power_mode, str(dev)).clone()


def active_ports(rank, subset="fullyAndPartialAndNonCoherent", *,
                 full_power_mode="full", device="cpu"):
    """Return number of non-zero antenna ports ``rho`` (shape ``[N_tpmi]``, int64)."""
    rank = _validate_rank(rank)
    validate_codebook_config(subset, full_power_mode)
    cand_idx = _CANDIDATE_IDX_CPU[(full_power_mode, subset)][rank]
    return _ACTIVE_PORTS[rank][cand_idx].to(device=device, copy=True)


def raw_codebook_matrices(rank, *, subset="fullyAndPartialAndNonCoherent",
                          full_power_mode="full", device="cpu", dtype=torch.complex128):
    """Return verbatim 3GPP TS 38.211 §6.3.1.5 precoders ``W_raw`` (``[N_tpmi, 4, rank]``)."""
    rank = _validate_rank(rank)
    validate_codebook_config(subset, full_power_mode)
    cand_idx = _CANDIDATE_IDX_CPU[(full_power_mode, subset)][rank]
    return _RAW_TABLES[rank][cand_idx].to(device=device, dtype=dtype, copy=True)


@lru_cache(maxsize=None)
def _cached_scaled_codebook(rank, subset, full_power_mode, device_str, dtype):
    """Cached internal read-only codebook tensor in the pipeline's ``W`` convention."""
    cand_idx = _CANDIDATE_IDX_CPU[(full_power_mode, subset)][rank]
    raw = _RAW_TABLES[rank][cand_idx]
    scale = math.sqrt(float(rank))
    if full_power_mode == "mode1":
        scaled = raw * scale
    else:
        rho = _ACTIVE_PORTS[rank][cand_idx].to(torch.float64)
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
    validate_codebook_config(subset, full_power_mode)
    dev = torch.device(device)
    return _cached_scaled_codebook(rank, subset, full_power_mode, str(dev), dtype).clone()


def _mmse_sinr_from_gram(gram_r):
    """Post-MMSE per-layer SINR from Hermitian PSD gram_r = H^H H, with SPD eigh fallback."""
    r = gram_r.shape[-1]
    out_dtype = gram_r.real.dtype
    work_dtype = torch.complex128 if gram_r.is_complex() else torch.float64
    g = gram_r.to(work_dtype)
    eye = torch.eye(r, dtype=work_dtype, device=g.device)
    block = g + eye
    inverse, info = torch.linalg.inv_ex(block)
    diag_inv = inverse.diagonal(dim1=-2, dim2=-1).real
    trace = g.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1)
    finite_g = torch.isfinite(g.real).all(dim=(-2, -1))
    if g.is_complex():
        finite_g = finite_g & torch.isfinite(g.imag).all(dim=(-2, -1))
    bad = (
        (~finite_g)
        | (info != 0)
        | (~torch.isfinite(diag_inv).all(dim=-1))
        | (diag_inv <= 0).any(dim=-1)
        | (trace > 1e13)
    )
    if not bad.any():
        response = (g @ inverse).diagonal(dim1=-2, dim2=-1).real.clamp_min(0.0)
        return (response / diag_inv).to(out_dtype)
    response = (g @ inverse).diagonal(dim1=-2, dim2=-1).real.clamp_min(0.0)
    sinr = response / diag_inv.clamp_min(torch.finfo(torch.float64).tiny)
    finite_bad = bad & finite_g
    if finite_bad.any():
        g_bad = g[finite_bad]
        herm = 0.5 * g_bad + 0.5 * g_bad.mH
        if herm.is_complex():
            scale = torch.maximum(herm.real.abs(), herm.imag.abs()).amax(dim=(-2, -1)).clamp_min(1.0)
        else:
            scale = herm.abs().amax(dim=(-2, -1)).clamp_min(1.0)
        eigvals_s, eigvecs = torch.linalg.eigh(herm / scale[..., None, None])
        eps64 = torch.finfo(torch.float64).eps
        lam_max_s = eigvals_s[..., -1:].clamp_min(0.0)
        eigvals_s = torch.where(eigvals_s > 64.0 * eps64 * lam_max_s, eigvals_s, torch.zeros_like(eigvals_s))
        eigvals = eigvals_s * scale[..., None]
        inv_eig = 1.0 / (1.0 + eigvals)
        gain_eig = torch.where(eigvals > 1e100, torch.ones_like(eigvals), eigvals * inv_eig)
        weights = eigvecs.abs().square()
        resp_bad = (weights * gain_eig.unsqueeze(-2)).sum(dim=-1)
        mse_bad = (weights * inv_eig.unsqueeze(-2)).sum(dim=-1).clamp_min(torch.finfo(torch.float64).tiny)
        sinr[finite_bad] = resp_bad / mse_bad
    nonfinite_bad = bad & ~finite_g
    if nonfinite_bad.any():
        sinr[nonfinite_bad] = float("nan")
    return sinr.to(out_dtype)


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
        Selected physical 3GPP TPMI ID per ``(ue, rank - 1)``.
    scores : torch.Tensor, shape ``[N, 4]``, ``torch.float64``
        Maximized wideband weighted post-MMSE capacity (bits/s/Hz) per ``(ue, rank - 1)``.
    pred : torch.Tensor, shape ``[N, 4, 2, 4]``, ``torch.float32``
        Predicted post-MMSE layer SINR per ``(ue, rank - 1, subband, layer)``,
        zero-padded in layers ``>= rank`` to match ``Receiver.pred``.
    """
    validate_codebook_config(subset, full_power_mode)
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
    if not (torch.isfinite(gram_c.real).all() and torch.isfinite(gram_c.imag).all()):
        raise ValueError("gram must be finite")
    if not torch.isfinite(w_sub).all() or (w_sub < 0).any():
        raise ValueError("weights must be finite and non-negative")
    if not torch.isfinite(snr_prb).all() or (snr_prb < 0).any():
        raise ValueError("prb_w_over_noise must be finite and non-negative")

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
        cand_ids = _cached_candidate_tpmis(r, subset, full_power_mode, device_str)
        scaled_gram = gram_c * (snr_prb / float(r))[:, None, None, None]
        # [N, M, 2, r, r] effective post-precoder Gram matrix scaled by P_PRB / (r * N_0).
        gram_r = cb.mH[None, :, None] @ scaled_gram[:, None] @ cb[None, :, None]
        # Exact same post-MMSE layer SINR formula as sls/r19_receiver.py, with SPD eigh fallback.
        sinr = _mmse_sinr_from_gram(gram_r)
        cap = ((torch.log1p(sinr) * inv_ln2).sum(dim=-1) * w_sub[:, None, :]).sum(dim=-1)

        best_score, best_pos = cap.max(dim=1)
        rank_beams[:, r - 1, :, :r] = cb[best_pos].to(torch.complex64)
        tpmi_indices[:, r - 1] = cand_ids[best_pos]
        scores[:, r - 1] = best_score
        pred[:, r - 1, :, :r] = sinr[ue_idx, best_pos].to(torch.float32)

    return rank_beams, tpmi_indices, scores, pred


__all__ = [
    "CODEBOOK_SUBSETS",
    "FULL_POWER_MODES",
    "validate_codebook_config",
    "candidate_tpmis",
    "active_ports",
    "raw_codebook_matrices",
    "codebook_matrices",
    "select_tpmi",
]
