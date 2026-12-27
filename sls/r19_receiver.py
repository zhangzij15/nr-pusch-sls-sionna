"""Wideband-hopping SRS, RI selection, and joint multi-cell uplink MMSE-IRC."""
from contextlib import contextmanager
import hashlib
import itertools
import math
import numbers
import threading
import weakref

import numpy as np
import torch

from .r19_array import channel_rx_ant, rx_panel


_SRS_CACHE_TLS = threading.local()
_SRS_CACHE_LOCK = threading.RLock()
_CHANNEL_TOKEN_SEQ = itertools.count(1)
_CHANNEL_TOKENS = {}


def _freeze_cache_value(value):
    """Recursively convert nested containers, ndarrays, and tensors into hashable values."""
    if value is None or isinstance(value, (bool, int, float, str, bytes, complex)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _freeze_cache_value(value.item())
        return _freeze_cache_value(value.tolist())
    if torch.is_tensor(value):
        arr = value.detach().cpu().numpy()
        return _freeze_cache_value(arr)
    if isinstance(value, dict):
        items = [(_freeze_cache_value(k), _freeze_cache_value(v)) for k, v in value.items()]
        items.sort(key=lambda kv: (type(kv[0]).__qualname__, repr(kv[0])))
        return tuple(items)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_cache_value(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_cache_value(v) for v in value)
    return value


def _channel_cache_key(channel, users, cells, serving, pathloss):
    """Build a GC-safe, zero-GPU-sync cache key for a channel instance."""
    cid = id(channel)
    with _SRS_CACHE_LOCK:
        rec = _CHANNEL_TOKENS.get(cid)
        if rec is not None and rec[0]() is channel:
            token = rec[1]
        else:
            token = next(_CHANNEL_TOKEN_SEQ)
            try:
                def _cleanup(_ref, _cid=cid, _tok=token):
                    with _SRS_CACHE_LOCK:
                        cur = _CHANNEL_TOKENS.get(_cid)
                        if cur is not None and cur[1] == _tok:
                            _CHANNEL_TOKENS.pop(_cid, None)
                ref = weakref.ref(channel, _cleanup)
                _CHANNEL_TOKENS[cid] = (ref, token)
            except TypeError:
                return None
    meta = getattr(channel, "meta", None)
    if isinstance(meta, dict):
        meta_key = tuple(
            _freeze_cache_value(meta.get(field))
            for field in (
                "outdoor_only",
                "outdoor_mixed_speeds",
                "users_per_sector",
                "indoor",
                "outdoor",
                "high_loss",
                "carrier_ghz",
                "rx_panel",
                "subband_prbs",
                "doppler_diffuse_groups",
            )
        )
    else:
        meta_key = None
    digest = hashlib.sha256(
        np.ascontiguousarray(serving, dtype=np.int64).tobytes()
        + np.ascontiguousarray(pathloss, dtype=np.float64).tobytes()
    ).hexdigest()
    key = (
        token,
        type(channel).__module__,
        type(channel).__qualname__,
        _freeze_cache_value(getattr(channel, "seed", None)),
        int(users),
        int(cells),
        meta_key,
        digest,
    )
    try:
        hash(key)
    except TypeError:
        return None
    return key


def _finite_real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a finite real number")
    return val


@contextmanager
def srs_report_cache(cache):
    """Share read-only SRS report outputs across capacity-policy Receivers in this thread."""
    prev = getattr(_SRS_CACHE_TLS, "cache", None)
    _SRS_CACHE_TLS.cache = cache
    try:
        yield cache
    finally:
        _SRS_CACHE_TLS.cache = prev


def _tensor(x, device, dtype=None):
    return torch.as_tensor(x, dtype=dtype, device=device)


def _validate_int_sequence(seq, name):
    for item in seq:
        if isinstance(item, (list, tuple)):
            _validate_int_sequence(item, name)
        elif isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            raise ValueError(f"{name} must contain integers")


def _as_int_index_array(x, name):
    """Convert index inputs to CPU int64 ndarray while rejecting bool, float, or complex."""
    if isinstance(x, np.ndarray):
        if x.dtype.kind not in "iu":
            raise ValueError(f"{name} must contain integers, got dtype {x.dtype}")
        return x if x.dtype == np.int64 else x.astype(np.int64, copy=False)
    if torch.is_tensor(x):
        if x.dtype == torch.bool or x.is_floating_point() or x.is_complex():
            raise ValueError(f"{name} must contain integers, got dtype {x.dtype}")
        arr = x.detach().cpu().numpy()
        return arr if arr.dtype == np.int64 else arr.astype(np.int64, copy=False)
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must contain integers")
    if isinstance(x, (int, np.integer)):
        return np.asarray(int(x), dtype=np.int64)
    if isinstance(x, (list, tuple)):
        _validate_int_sequence(x, name)
        return np.asarray(x, dtype=np.int64)
    raise ValueError(f"{name} must contain integers")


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


def _svd_stream_weights(streams, desired):
    """Exact SVD fallback for H (I + H^H H)^{-1} and MSE on extreme-SNR/rank-deficient streams."""
    work_dtype = torch.complex128 if streams.is_complex() else torch.float64
    precise = streams.to(work_dtype)
    m_rows, k = precise.shape[-2], precise.shape[-1]
    finite_h = torch.isfinite(precise.real).all(dim=(-2, -1))
    if precise.is_complex():
        finite_h = finite_h & torch.isfinite(precise.imag).all(dim=(-2, -1))
    if not finite_h.all():
        weights = torch.full((*precise.shape[:-2], m_rows, desired), float("nan"),
                             dtype=work_dtype, device=precise.device)
        mse = torch.full((*precise.shape[:-2], desired), float("nan"),
                         dtype=torch.float64, device=precise.device)
        if finite_h.any():
            w_ok, m_ok = _svd_stream_weights(precise[finite_h], desired)
            weights[finite_h] = w_ok
            mse[finite_h] = m_ok
        return weights, mse
    eps64 = torch.finfo(torch.float64).eps
    if precise.is_complex():
        h_scale = torch.maximum(precise.real.abs(), precise.imag.abs()).amax(dim=(-2, -1)).clamp_min(1.0)
    else:
        h_scale = precise.abs().amax(dim=(-2, -1)).clamp_min(1.0)
    u, s_s, vh = torch.linalg.svd(precise / h_scale[..., None, None], full_matrices=True)
    s_max = s_s[..., :1]
    s_s = torch.where(s_s > 64.0 * eps64 * s_max, s_s, torch.zeros_like(s_s))
    s = s_s * h_scale[..., None]
    m = s.shape[-1]
    big = s > 1.0
    inv_s = torch.where(big, 1.0 / s.clamp_min(1.0), s)
    s_over = torch.where(big, inv_s / (1.0 + inv_s * inv_s), s / (1.0 + s * s))
    inv_eig_m = torch.where(big, (inv_s * inv_s) / (1.0 + inv_s * inv_s), 1.0 / (1.0 + s * s))
    inv_eig = torch.ones((*precise.shape[:-2], k), dtype=torch.float64, device=precise.device)
    inv_eig[..., :m] = inv_eig_m
    vh_d = vh[..., -desired:]
    weights = u[..., :m] @ (s_over.unsqueeze(-1) * vh_d[..., :m, :])
    mse = (vh_d.abs().square() * inv_eig.unsqueeze(-1)).sum(dim=-2).clamp_min(torch.finfo(torch.float64).tiny)
    return weights, mse


def _svd_stream_cholesky(streams):
    """Exact SVD-based lower Cholesky factor of I + H^H H without squaring H."""
    work_dtype = torch.complex128 if streams.is_complex() else torch.float64
    precise = streams.to(work_dtype)
    k = precise.shape[-1]
    finite_h = torch.isfinite(precise.real).all(dim=(-2, -1))
    if precise.is_complex():
        finite_h = finite_h & torch.isfinite(precise.imag).all(dim=(-2, -1))
    if not finite_h.all():
        out = torch.full((*precise.shape[:-2], k, k), float("nan"), dtype=work_dtype, device=precise.device)
        if finite_h.any():
            out[finite_h] = _svd_stream_cholesky(precise[finite_h])
        return out
    eps64 = torch.finfo(torch.float64).eps
    if precise.is_complex():
        h_scale = torch.maximum(precise.real.abs(), precise.imag.abs()).amax(dim=(-2, -1)).clamp_min(1.0)
    else:
        h_scale = precise.abs().amax(dim=(-2, -1)).clamp_min(1.0)
    _, s_s, vh = torch.linalg.svd(precise / h_scale[..., None, None], full_matrices=True)
    s_max = s_s[..., :1]
    s_s = torch.where(s_s > 64.0 * eps64 * s_max, s_s, torch.zeros_like(s_s))
    s = s_s * h_scale[..., None]
    m = s.shape[-1]
    root = torch.ones((*precise.shape[:-2], k), dtype=torch.float64, device=precise.device)
    root[..., :m] = torch.hypot(torch.ones_like(s), s)
    _, r_mat = torch.linalg.qr(root.unsqueeze(-1) * vh)
    diag = r_mat.diagonal(dim1=-2, dim2=-1)
    sign = torch.where(diag.abs() > 0, diag / diag.abs().clamp_min(1e-300), torch.ones_like(diag))
    return (r_mat * sign.conj().unsqueeze(-1)).mH


def _stream_cholesky(streams):
    """Factor I + H^H H, preserving unit noise when a strong stream dominates."""
    gram = streams.mH @ streams
    gram.diagonal(dim1=-2, dim2=-1).add_(1.)
    chol, info = torch.linalg.cholesky_ex(gram)
    bound = gram.diagonal(dim1=-2, dim2=-1).real.sum(-1)
    if streams.dtype in (torch.complex64, torch.float32):
        # A positive Cholesky pivot does not ensure an accurate weak mode.
        # ||H||_F² bounds the largest signal eigenvalue. Recompute only
        # where a float32 rounding error can consume 0.1% of unit noise.
        bad = (info != 0) | (~torch.isfinite(bound)) | (bound * torch.finfo(torch.float32).eps > .001)
        if bad.any():
            work_dtype = torch.complex128 if streams.is_complex() else torch.float64
            precise = streams[bad].to(work_dtype)
            retry = precise.mH @ precise
            retry.diagonal(dim1=-2, dim2=-1).add_(1.)
            chol = chol.to(work_dtype)
            chol_retry, info_retry = torch.linalg.cholesky_ex(retry)
            retry_bound = retry.diagonal(dim1=-2, dim2=-1).real.sum(-1)
            failed = (info_retry != 0) | (~torch.isfinite(retry_bound)) | (retry_bound > 1e13)
            if failed.any():
                chol_retry[failed] = _svd_stream_cholesky(precise[failed])
            chol[bad] = chol_retry
        return chol
    failed = (info != 0) | (~torch.isfinite(bound)) | (bound > 1e13)
    if failed.any():
        chol = chol.to(torch.complex128 if streams.is_complex() else torch.float64)
        chol[failed] = _svd_stream_cholesky(streams[failed])
    return chol


def _stream_weights(streams, desired):
    """Solve for the desired columns of H (I + HᴴH)⁻¹ and their MMSEs."""
    gram = streams.mH @ streams
    gram.diagonal(dim1=-2, dim2=-1).add_(1.)
    chol, info = torch.linalg.cholesky_ex(gram)
    bound = gram.diagonal(dim1=-2, dim2=-1).real.sum(-1)
    work_dtype = torch.complex128 if streams.is_complex() else torch.float64
    if streams.dtype in (torch.complex64, torch.float32):
        bad = (info != 0) | (~torch.isfinite(bound)) | (bound * torch.finfo(torch.float32).eps > .001)
        extreme = torch.zeros_like(bad)
    else:
        bad = torch.zeros_like(info, dtype=torch.bool)
        extreme = (info != 0) | (~torch.isfinite(bound)) | (bound > 1e13)
    if bad.any():
        precise = streams[bad].to(work_dtype)
        retry = precise.mH @ precise
        retry.diagonal(dim1=-2, dim2=-1).add_(1.)
        chol = chol.to(precise.dtype)
        chol_retry, info_retry = torch.linalg.cholesky_ex(retry)
        retry_bound = retry.diagonal(dim1=-2, dim2=-1).real.sum(-1)
        retry_ext = (info_retry != 0) | (~torch.isfinite(retry_bound)) | (retry_bound > 1e13)
        if retry_ext.any():
            extreme = torch.zeros_like(bad)
            extreme[bad] = retry_ext
            eye_k = torch.eye(retry.size(-1), dtype=retry.dtype, device=retry.device)
            chol_retry[retry_ext] = eye_k
        chol[bad] = chol_retry
    elif extreme.any():
        chol = chol.to(work_dtype)
        eye_k = torch.eye(gram.size(-1), dtype=chol.dtype, device=chol.device)
        chol[extreme] = eye_k
    select = torch.zeros((streams.size(-1), desired), dtype=chol.dtype, device=streams.device)
    select[-desired:].diagonal().fill_(1)
    columns = torch.cholesky_solve(select.expand(*chol.shape[:-2], -1, -1), chol)
    mse = columns[..., -desired:, :].diagonal(dim1=-2, dim2=-1).real
    weights = streams.to(chol.dtype) @ columns
    if extreme.any():
        weights = weights.to(work_dtype)
        mse = mse.to(torch.float64)
        w_ext, mse_ext = _svd_stream_weights(streams[extreme], desired)
        weights[extreme] = w_ext
        mse[extreme] = mse_ext
    return weights, mse


def _irc(streams, desired):
    """Unit-noise MMSE-IRC for the last desired columns, including padding."""
    weights, mse = _stream_weights(streams, desired)
    # hᴴw equals 1 - mse, but remains resolvable when mse rounds to one.
    gain = (streams[..., -desired:].conj() * weights).sum(-2).real.clamp_min(0.)
    return (gain / mse).to(streams.real.dtype)


def _estimated_irc(streams, desired_estimate, modulation_order=2):
    """Form MMSE weights from estimated served layers; score them on actual data."""
    desired = desired_estimate.shape[-1]
    estimated = torch.cat((streams[..., :-desired], desired_estimate), dim=-1)
    weights, _ = _stream_weights(estimated, desired)
    from .r19_mu_irc import data_sinr
    return data_sinr(weights.to(streams.dtype), streams[..., -desired:], streams[..., :-desired],
                     desired_estimate, modulation_order)


def _denoise_gram(gram, noise_variance_ratio):
    """Subtract the expected white SRS error covariance and project to PSD."""
    if not noise_variance_ratio:
        return gram
    vals, vecs = torch.linalg.eigh(gram)
    # trace(Hhat^H Hhat)/ports estimates Nr * (signal+error) per entry.
    bias = vals.mean(-1, keepdim=True) * (noise_variance_ratio / (1. + noise_variance_ratio))
    return (vecs * (vals - bias).clamp_min(0).unsqueeze(-2)) @ vecs.mH


class Receiver:
    """One radio drop and an optional traffic-specific rank predictor.

    Each scheduled UE owns a single band, uses
    the latest measured wideband eigenvectors and divides its power over PRBs
    and active layers. The legacy capacity policy uses sum log2(1+SINR).
    Goodput and headroom use the transport block's EESM, MCS and CBLER
    curves and the residual interference measured in preceding UL slots.
    """
    def __init__(self, channel, device='cuda:0', seed=42, band_prbs=(65,65,65,65,13),
                 points_per_band=2, srs_period_slots=160, first_srs_slot=None,
                 report_delay_slots=None, nmse_db=-15., p0_dbm=-90., alpha=.8,
                 max_dbm=17., noise_figure_db=5., fixed_power=False,
                 rank_policy="capacity", link=None, srs_csi="rce", dmrs_csi="ice",
                 dmrs_pilot_re=6, dmrs_model="nr_ls", mu_irc=False, srs_model=None, matched_mu=False,
                 dmrs_symbols=1, precoding="svd", codebook_subset="fullyAndPartialAndNonCoherent",
                 full_power_mode="full", ruu_mode="flat", srs_cache=None):
        p0_dbm = _finite_real(p0_dbm, "p0_dbm")
        alpha = _finite_real(alpha, "alpha")
        max_dbm = _finite_real(max_dbm, "max_dbm")
        noise_figure_db = _finite_real(noise_figure_db, "noise_figure_db")
        if nmse_db is not None:
            nmse_db = _finite_real(nmse_db, "nmse_db")
        self.channel = channel
        self.num_rx_ant = channel_rx_ant(channel)
        self.rx_rows, self.rx_cols, _ = rx_panel(self.num_rx_ant)
        self.num_directions = self.num_rx_ant // 2
        self.device = torch.device(device)
        self.band_prbs = _as_int_index_array(band_prbs, "band_prbs")
        if self.band_prbs.ndim != 1 or self.band_prbs.size == 0 or (self.band_prbs < 2).any():
            raise ValueError("band_prbs must be a non-empty 1-D sequence of integers >= 2")
        if (isinstance(points_per_band, (bool, np.bool_))
                or not isinstance(points_per_band, (int, np.integer))
                or int(points_per_band) != 2):
            raise ValueError("expected two sampled frequency points per scheduling band")
        self.band_count = len(self.band_prbs)
        self.subwidth = np.stack((self.band_prbs//2, self.band_prbs-self.band_prbs//2), axis=-1)
        self.serving = _tensor(channel.serving, 'cpu', torch.long).numpy()
        self.users = len(self.serving)
        default_cells = int(self.serving.max()) + 1 if self.users else 0
        meta = getattr(channel, "meta", None) or {}
        if not isinstance(meta, dict):
            meta = {}
        self.cells = meta.get("sectors", default_cells)
        if (isinstance(srs_period_slots, (bool, np.bool_))
                or not isinstance(srs_period_slots, (int, np.integer))
                or int(srs_period_slots) <= 0):
            raise ValueError("srs_period_slots must be a positive integer")
        self.period = int(srs_period_slots)
        if srs_model is None:
            srs_model = "pilot_ls" if mu_irc and hasattr(channel, "srs_projected_links") else "fixed_nmse"
        if srs_model not in ("pilot_ls", "fixed_nmse"):
            raise ValueError("unknown SRS observation model")
        self.srs_model = srs_model
        if first_srs_slot is not None and (isinstance(first_srs_slot, (bool, np.bool_))
                                           or not isinstance(first_srs_slot, (int, np.integer))):
            raise ValueError("first_srs_slot must be an integer")
        if report_delay_slots is not None and (isinstance(report_delay_slots, (bool, np.bool_))
                                               or not isinstance(report_delay_slots, (int, np.integer))):
            raise ValueError("report_delay_slots must be an integer")
        self.next_sound = (3 if srs_model == "pilot_ls" else 4) if first_srs_slot is None else int(first_srs_slot)
        # The last S symbol cannot schedule the immediately following U slot.
        # In DDDSU the next D control occasion is slot S+2 and the first
        # subsequent U is S+6. An explicit delay can request a later release.
        self.delay = (6 if srs_model == "pilot_ls" else 1) if report_delay_slots is None else int(report_delay_slots)
        if srs_model == "pilot_ls" and (self.delay < 6 or self.next_sound % 5 != 3 or self.period % 5):
            raise ValueError("physical SRS needs recurring DDDSU special slots and at least six slots to PUSCH")
        self.hop_round = self.srs_reports = 0
        if self.period <= 0 or self.delay < 0:
            raise ValueError("SRS period must be positive and report delay nonnegative")
        self.offset = np.arange(self.users) % self.band_count
        self.last_report = np.full((self.users, self.band_count), -1, dtype=np.int64)
        self.available = self.last_report >= 0
        self.rates = np.zeros(self.available.shape)
        self.rank = np.ones(self.available.shape,dtype=np.int64)
        self.noise_w = 360000 * 10**((-174 + noise_figure_db - 30)/10)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        if srs_csi not in ("ice", "rce") or dmrs_csi not in ("ice", "rce"):
            raise ValueError("srs_csi and dmrs_csi must be 'ice' or 'rce'")
        if isinstance(dmrs_pilot_re, bool) or not isinstance(dmrs_pilot_re, (int, np.integer)) or dmrs_pilot_re < 1:
            raise ValueError("dmrs_pilot_re must be a positive integer")
        self.srs_csi, self.dmrs_csi = srs_csi, dmrs_csi
        if dmrs_model not in ("nr_ls", "legacy_ls"):
            raise ValueError("unknown DMRS estimator model")
        if dmrs_model == "nr_ls" and dmrs_pilot_re != 6:
            raise ValueError("type 1 DMRS has six pilot REs per port per PRB")
        from .r19_dmrs import slot_data_layout
        slot_data_layout(dmrs_symbols)
        if dmrs_symbols == 2 and (not mu_irc or dmrs_model != "nr_ls"
                                  or not callable(getattr(channel, "beamspace_dmrs", None))):
            raise ValueError("two-symbol Type 1 DMRS requires native exact-channel MU reception")
        from .r19_ul_codebook import CODEBOOK_SUBSETS, FULL_POWER_MODES, validate_codebook_config
        if precoding not in ("svd", "codebook"):
            raise ValueError("precoding must be 'svd' or 'codebook'")
        if codebook_subset not in CODEBOOK_SUBSETS:
            raise ValueError(f"codebook_subset must be one of {CODEBOOK_SUBSETS}")
        if full_power_mode not in FULL_POWER_MODES:
            raise ValueError(f"full_power_mode must be one of {FULL_POWER_MODES}")
        if ruu_mode not in ("flat", "linear"):
            raise ValueError("ruu_mode must be 'flat' or 'linear'")
        if ruu_mode == "linear" and not mu_irc:
            raise ValueError("ruu_mode='linear' requires mu_irc=True")
        if precoding != "codebook" and (
                codebook_subset != "fullyAndPartialAndNonCoherent" or full_power_mode != "full"):
            raise ValueError("non-default codebook_subset or full_power_mode requires precoding='codebook'")
        if precoding == "codebook":
            validate_codebook_config(codebook_subset, full_power_mode)
        self.precoding = precoding
        self.codebook_subset = codebook_subset
        self.full_power_mode = full_power_mode
        self.ruu_mode = ruu_mode
        self.dmrs_model = dmrs_model
        self.dmrs_symbols = int(dmrs_symbols)
        self.dmrs_pilot_re = int(dmrs_pilot_re)
        self.error_scale = 0. if srs_csi == "ice" or nmse_db is None else 10**(nmse_db/20)
        self._dmrs_seed = int(seed) ^ 0x444D5253
        self._dmrs_rng = torch.Generator(device=self.device) if dmrs_csi == "rce" else None
        self.port_count = 4
        self.mu_irc = mu_irc
        self.su_rx_directions = None
        self._sounding_symbol_offset = 0.
        self.mu_seed = int(seed)
        self.mu_covariance = self.mu_prediction = None
        if matched_mu:
            if not mu_irc or srs_model != "pilot_ls":
                raise ValueError("matched MU prediction requires joint reception and physical SRS reports")
            from .r19_causal_covariance import CausalMuCovariance
            from .r19_mu_prediction import MatchedPrediction
            self.mu_covariance = CausalMuCovariance(self.cells, self.band_count, self.device,
                                                    num_rx_ant=self.num_rx_ant)
            speeds = getattr(channel, "speed_kmh", None)
            if torch.is_tensor(speeds):
                speeds = speeds.detach().cpu().numpy()
            options = {} if dmrs_symbols == 1 else dict(dmrs_symbols=dmrs_symbols)
            self.mu_prediction = MatchedPrediction(self.serving, self.band_prbs, self.device, dmrs_csi=dmrs_csi,
                                                  num_rx_ant=self.num_rx_ant, speed_kmh=speeds,
                                                  carrier_hz=meta.get("carrier_ghz", 6.7)*1e9,
                                                  **options)
        if mu_irc:
            if dmrs_model != "nr_ls" or rank_policy != "capacity":
                raise ValueError("joint MU receiver expects type-1 pilots and capacity rank selection")
            self.spatial_srs = np.zeros((self.users, self.band_count, self.num_directions), dtype=np.float32)
        if rank_policy not in ("capacity", "goodput", "headroom"):
            raise ValueError("rank_policy must be capacity, goodput or headroom")
        self.rank_policy = rank_policy
        if rank_policy != "capacity" and link is None:
            from .r19_link import BandLink
            link = BandLink(self.band_prbs, dmrs_symbols=self.dmrs_symbols)
        self.link = link
        self._loss_db = np.zeros((self.cells, self.band_count, 2))
        self._loss_slot = np.full((self.cells, self.band_count), -1, dtype=int)
        self.sounding = None
        self.clear_interference_stats()
        dims = (self.users,self.band_count,4,4)
        self.beam = torch.zeros(dims,dtype=torch.complex64,device=self.device)
        if self.precoding == "codebook":
            self.rank_beam = torch.zeros((self.users, self.band_count, 4, 4, 4),
                                         dtype=torch.complex64, device=self.device)
            self.tpmi = np.zeros((self.users, self.band_count, 4), dtype=np.int64)
        else:
            self.rank_beam = None
            self.tpmi = None
        self.pred = np.zeros((self.users,self.band_count,4,2,4),dtype=np.float32)
        pathloss = _tensor(channel.pathloss_db, 'cpu').numpy()
        if (pathloss.ndim != 1 or len(pathloss) != self.users
                or pathloss.dtype.kind not in "iuf" or not np.isfinite(pathloss).all()):
            raise ValueError("channel.pathloss_db must be a finite real 1-D array with one entry per UE")
        # TS 38.213 PUSCH power. At 30 kHz, mu=1.
        requested = p0_dbm + 10*np.log10(2*self.band_prbs)[None,:] + alpha*pathloss[:,None]
        self.headroom_db = max_dbm - requested
        total = np.minimum(max_dbm, requested)
        if fixed_power:
            total.fill(max_dbm)
        self.power_dbm = total
        self.prb_w = 10.**((total-30)/10)/self.band_prbs
        self.serv_t = _tensor(self.serving,self.device)
        self.uid = torch.arange(self.users,device=self.device)
        self.point = torch.arange(2,device=self.device)
        self._last_slot = -1
        self._sounding_group = 0
        self.sounding_groups = [np.arange(self.users)]
        self.sounding_phases = np.array([0])
        if srs_model == "pilot_ls":
            from .r19_srs import PilotSounding, SRS_SYMBOL_CENTER
            self.error_scale = 0.
            self._sounding_symbol_offset = SRS_SYMBOL_CENTER
            self.sounding = PilotSounding(self, p0_dbm, alpha, max_dbm, fixed_power)
            if len(self.sounding.groups):
                self.sounding_groups = self.sounding.groups
                self.sounding_phases = self.sounding.phases
                self.next_sound += 5 * int(self.sounding_phases[0])
        active_cache = srs_cache if srs_cache is not None else getattr(_SRS_CACHE_TLS, "cache", None)
        self._srs_cache = active_cache if (active_cache is not None and self.rank_policy == "capacity") else None
        self._deferred_rng_state = None
        if self._srs_cache is not None:
            chan_key = _channel_cache_key(channel, self.users, self.cells, self.serving, pathloss)
            if chan_key is None:
                self._srs_cache = None
                self._srs_cache_prefix = None
            else:
                self._srs_cache_prefix = (
                    chan_key,
                    self.num_rx_ant,
                    str(self.device),
                    int(seed),
                    tuple(self.band_prbs.tolist()),
                    int(points_per_band),
                    int(self.period),
                    int(self.next_sound),
                    int(self.delay),
                    self.srs_model,
                    self.srs_csi,
                    float(self.error_scale),
                    float(p0_dbm),
                    float(alpha),
                    float(max_dbm),
                    float(noise_figure_db),
                    bool(fixed_power),
                    bool(self.mu_irc),
                    self.precoding,
                    self.codebook_subset,
                    self.full_power_mode,
                )
        else:
            self._srs_cache_prefix = None

    def clear_interference_stats(self):
        """Start a new diagnostics window while retaining the predictor history."""
        self._layer_samples = self._shared_samples = 0
        self._summed_loss_db = 0.
        self._multilayer_samples = 0
        self._summed_intralayer_loss_db = 0.
        self.ruu_matrix_count = 0
        self.mu_reference = []
        self.mu_oracle = []
        if self.sounding is not None:
            self.sounding.reset()

    def precoder_for(self, users, bands, ranks=None):
        """Return the transmit precoder [..., 4, 4] for the given (user, band, rank)."""
        if self.rank_beam is None:
            return self.beam[users, bands]
        if ranks is None:
            raise ValueError("codebook precoding requires active ranks to select per-rank TPMI")
        if torch.is_tensor(ranks):
            if ranks.dtype == torch.bool or ranks.is_floating_point() or ranks.is_complex():
                raise ValueError("rank for codebook precoder must be an integer in 1..4")
            if ranks.device.type == "cpu":
                if ((ranks < 1) | (ranks > 4)).any():
                    raise ValueError("rank for codebook precoder must lie in 1..4")
                rank_idx = ranks.to(device=self.device, dtype=torch.long) - 1
            else:
                rank_idx = ranks.to(device=self.device, dtype=torch.long) - 1
                if ((rank_idx < 0) | (rank_idx >= 4)).any():
                    raise ValueError("rank for codebook precoder must lie in 1..4")
        elif isinstance(ranks, np.ndarray):
            if ranks.dtype.kind not in "iu":
                raise ValueError("rank for codebook precoder must be an integer in 1..4")
            if ((ranks < 1) | (ranks > 4)).any():
                raise ValueError("rank for codebook precoder must lie in 1..4")
            rank_idx = torch.as_tensor(ranks, device=self.device, dtype=torch.long) - 1
        elif isinstance(ranks, (bool, np.bool_)):
            raise ValueError("rank for codebook precoder must be an integer in 1..4")
        elif isinstance(ranks, (int, np.integer)):
            rank_idx = int(ranks) - 1
            if not 0 <= rank_idx < 4:
                raise ValueError("rank for codebook precoder must lie in 1..4")
        elif isinstance(ranks, (list, tuple)):
            def _validate_int_seq(seq):
                for item in seq:
                    if isinstance(item, (list, tuple)):
                        _validate_int_seq(item)
                    elif isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                        raise ValueError("rank for codebook precoder must be an integer in 1..4")
            _validate_int_seq(ranks)
            arr = np.asarray(ranks, dtype=np.int64)
            if ((arr < 1) | (arr > 4)).any():
                raise ValueError("rank for codebook precoder must lie in 1..4")
            rank_idx = torch.as_tensor(arr, device=self.device, dtype=torch.long) - 1
        else:
            raise ValueError("rank for codebook precoder must be an integer in 1..4")
        return self.rank_beam[users, bands, rank_idx]

    def emitted_power_dbm(self, users, bands, ranks):
        """Return actual total radiated UE power (dBm, float64) for aligned (users, bands, ranks).

        For ideal SVD precoding or ``full_power_mode="full"``, total radiated power
        equals the open-loop/capped target ``self.power_dbm[users, bands]``.
        For ``precoding="codebook"`` with ``full_power_mode="mode1"`` (3GPP TS 38.213
        §7.1.1), each active antenna port radiates ``P_PUSCH / 4``, so total radiated
        power is ``self.power_dbm[users, bands] + 10 * log10(rho / 4)`` where ``rho``
        is the active port count of the selected physical 3GPP TPMI ``self.tpmi[u, b, r - 1]``.
        """
        u = _as_int_index_array(users, "users")
        b = _as_int_index_array(bands, "bands")
        r = _as_int_index_array(ranks, "ranks")
        if u.shape != b.shape or u.shape != r.shape:
            raise ValueError(
                f"users, bands, and ranks must have identical aligned shapes, got "
                f"{u.shape}, {b.shape}, {r.shape}"
            )
        if u.size == 0:
            return np.empty(u.shape, dtype=np.float64)
        if ((u < 0) | (u >= self.users)).any():
            raise ValueError(f"users index out of range 0..{self.users - 1}")
        if ((b < 0) | (b >= self.band_count)).any():
            raise ValueError(f"bands index out of range 0..{self.band_count - 1}")
        if ((r < 1) | (r > 4)).any():
            raise ValueError("ranks must lie in 1..4")
        target = np.array(self.power_dbm[u, b], dtype=np.float64, copy=True)
        if self.precoding != "codebook" or self.full_power_mode != "mode1":
            return target
        from .r19_ul_codebook import _MODE1_DELTA_DB_TABLE
        tpmi = self.tpmi[u, b, r - 1]
        if ((tpmi < 0) | (tpmi >= _MODE1_DELTA_DB_TABLE.shape[1])).any():
            raise ValueError("selected TPMI index out of 3GPP table bounds")
        delta = _MODE1_DELTA_DB_TABLE[r - 1, tpmi]
        if not np.isfinite(delta).all():
            raise ValueError("selected TPMI index is invalid for the given rank")
        return target + delta

    def has_rank_headroom(self, rank, users=None, bands=None):
        """Return whether open-loop headroom covers the per-layer power split from rank 1 to ``rank``."""
        if isinstance(rank, (bool, np.bool_)) or not isinstance(rank, (int, np.integer)):
            raise ValueError(f"rank must be an integer in 1..4, got {rank!r}")
        r = int(rank)
        if not 1 <= r <= 4:
            raise ValueError(f"rank must lie in 1..4, got {rank!r}")
        if (users is None) != (bands is None):
            raise ValueError("users and bands must either both be provided or both be None")
        if users is None:
            headroom = self.headroom_db
            if r == 1:
                return np.ones(headroom.shape, dtype=bool)
            if self.precoding != "codebook" or self.full_power_mode != "mode1":
                return headroom >= 10.0 * np.log10(float(r))
            tpmi_1 = self.tpmi[:, :, 0]
            tpmi_r = self.tpmi[:, :, r - 1]
        else:
            u = _as_int_index_array(users, "users")
            b = _as_int_index_array(bands, "bands")
            if u.shape != b.shape:
                raise ValueError(f"users and bands must have identical shapes, got {u.shape}, {b.shape}")
            if u.size == 0:
                return np.empty(u.shape, dtype=bool)
            if ((u < 0) | (u >= self.users)).any():
                raise ValueError(f"users index out of range 0..{self.users - 1}")
            if ((b < 0) | (b >= self.band_count)).any():
                raise ValueError(f"bands index out of range 0..{self.band_count - 1}")
            headroom = self.headroom_db[u, b]
            if r == 1:
                return np.ones(headroom.shape, dtype=bool)
            if self.precoding != "codebook" or self.full_power_mode != "mode1":
                return headroom >= 10.0 * np.log10(float(r))
            tpmi_1 = self.tpmi[u, b, 0]
            tpmi_r = self.tpmi[u, b, r - 1]
        from .r19_ul_codebook import _PHYSICAL_RHO_TABLE
        max_tpmi = _PHYSICAL_RHO_TABLE.shape[1]
        if ((tpmi_1 < 0) | (tpmi_1 >= max_tpmi) | (tpmi_r < 0) | (tpmi_r >= max_tpmi)).any():
            raise ValueError("selected TPMI index out of 3GPP table bounds")
        rho_1 = _PHYSICAL_RHO_TABLE[0, tpmi_1]
        rho_r = _PHYSICAL_RHO_TABLE[r - 1, tpmi_r]
        if ((rho_1 <= 0) | (rho_r <= 0)).any():
            raise ValueError("selected TPMI index is invalid for the given rank")
        # Per-layer radiated power in mode1 is ||W_raw[:, k]||_2^2 * P_PUSCH.
        # For 60 of 62 TPMIs every active layer radiates (rho / (4 * r)) * P_PUSCH;
        # for TS 38.211 Table 6.3.1.5-6 Rank-3 TPMIs 1 and 2 (rho = 4), column
        # powers are [1/2, 1/4, 1/4], so the weakest layer radiates 1/4 = 3/(4*3)
        # of P_PUSCH rather than the mean 1/3. Using effective rho = 3 for those
        # two TPMIs budgets headroom against the weakest active layer.
        eff_rho_r = np.where((tpmi_r == 1) | (tpmi_r == 2), 3, rho_r) if r == 3 else rho_r
        lhs = r * rho_1
        need_split = lhs > eff_rho_r
        ratio = np.where(need_split, lhs / eff_rho_r, 1.0)
        return (~need_split) | (headroom >= 10.0 * np.log10(ratio))

    def interference_stats(self):
        """Physical intersector loss over all streams and interlayer loss on rank > 1."""
        srs = ({"srs_estimation": self.sounding.stats()}
               if self.sounding is not None and self.srs_csi == "rce" else {})
        if self.mu_irc:
            matched_stats = (dict(mu_oracle=self.mu_oracle, prediction_covariance=self.mu_covariance.stats())
                             if self.mu_covariance is not None else {})
            dof_per_matrix = (12 if self.ruu_mode == "linear" else 24) * self.dmrs_symbols
            return dict(**srs, **matched_stats, ruu_matrix_count=self.ruu_matrix_count,
                        ruu_snapshot_columns=36*self.dmrs_symbols*self.ruu_matrix_count,
                        ruu_residual_dof_total=dof_per_matrix*self.ruu_matrix_count,
                        mu_reference=self.mu_reference)
        return {**srs, "layer_frequency_samples": self._layer_samples,
                "cochannel_intersector_samples": self._shared_samples,
                "sum_post_irc_loss_db": self._summed_loss_db,
                "mean_post_irc_loss_db": self._summed_loss_db / self._layer_samples
                if self._layer_samples else None,
                "multilayer_frequency_samples": self._multilayer_samples,
                "sum_intra_ue_layer_loss_db": self._summed_intralayer_loss_db,
                "mean_intra_ue_layer_loss_db": self._summed_intralayer_loss_db / self._multilayer_samples
                if self._multilayer_samples else None}

    def _rank_goodput(self, predictions, bands, users=None):
        """Expected delivered information bits/RE for one codeword of each rank."""
        bands_arr = np.asarray(bands, dtype=np.int64)
        re_per_prb = float(getattr(self.link, "re_per_prb", 12 * (14 - self.dmrs_symbols)))
        ids = None
        if self.rank_policy == "headroom":
            ids = np.arange(len(bands_arr), dtype=np.int64) if users is None else np.asarray(users, dtype=np.int64)
        scores = []
        for r in range(1, 5):
            ranks = np.full(len(bands_arr), r, dtype=int)
            grid = predictions[:, r-1]
            mcs = self.link.select(grid, bands_arr, ranks)
            p, bits = self.link.probability(grid, bands_arr, ranks, mcs)
            score = bits * (1. - p) / (re_per_prb * self.band_prbs[bands_arr])
            if self.rank_policy == "headroom" and r > 1:
                # Engineering policy: require headroom equal to the per-layer
                # emitted-power split relative to rank 1. The NR transmit power
                # equation itself is unchanged.
                score = np.where(self.has_rank_headroom(r, ids, bands_arr),
                                 score, -np.inf)
            scores.append(score)
        return np.stack(scores, axis=1)

    @torch.inference_mode()
    def update_srs(self, calendar_slot):
        """Release reports after their configured delay; advance the absolute 80 ms clock."""
        if isinstance(calendar_slot, (bool, np.bool_)) or not isinstance(calendar_slot, (int, np.integer)):
            raise ValueError("calendar_slot must be a non-negative integer")
        calendar_slot = int(calendar_slot)
        if calendar_slot < 0 or calendar_slot < self._last_slot:
            raise ValueError("SRS time must be a non-negative, nondecreasing integer")
        self._last_slot = calendar_slot
        if self.users == 0:
            while self.next_sound + self.delay <= calendar_slot:
                self.hop_round += 1
                self.next_sound += self.period
            if self.mu_prediction is not None:
                self.mu_prediction.advance(calendar_slot)
            return
        while self.next_sound + self.delay <= calendar_slot:
            slot = self.next_sound
            ids = self.sounding_groups[self._sounding_group]
            b = (self.offset[ids] + self.hop_round) % self.band_count
            band = _tensor(b,self.device)
            uid = _tensor(ids,self.device)
            use_cache = self._srs_cache is not None and self.rank_policy == "capacity"
            cache_key = ((self._srs_cache_prefix, int(slot), int(self._sounding_group), int(self.hop_round))
                         if use_cache else None)
            cached = None
            if use_cache:
                with _SRS_CACHE_LOCK:
                    cached = self._srs_cache.get(cache_key)
            if cached is not None:
                if self.sounding is not None and self.srs_csi == "rce":
                    self.sounding.energy[ids] += cached["energy_delta"]
                    self.sounding.count[ids] += 1
                    self.sounding.cross_links += cached["cross_links_delta"]
                    self.sounding.cap_count += cached["cap_count_delta"]
                    self.sounding.last_variance = cached["last_variance"].to(self.device)
                if self.mu_irc:
                    self.spatial_srs[ids, b] = cached["spatial_srs"]
                elif cached["su_rx_directions"] is not None:
                    if self.su_rx_directions is None:
                        self.su_rx_directions = torch.zeros((self.users, self.band_count, 8), dtype=torch.long,
                                                             device=self.device)
                    self.su_rx_directions[uid, band] = cached["su_rx_directions"].to(self.device)
                self.beam[uid, band] = cached["beam"].to(self.device)
                if self.precoding == "codebook":
                    self.rank_beam[uid, band] = cached["rank_beam"].to(self.device)
                    self.tpmi[ids, b] = cached["tpmi"]
                self.pred[ids, b] = cached["pred"]
                self.rank[ids, b] = cached["rank"]
                self.rates[ids, b] = cached["rates"]
                if self.mu_prediction is not None:
                    pub_kw = {"rank_beams": cached["rank_beam"]} if self.precoding == "codebook" else {}
                    self.mu_prediction.publish(ids, b, cached["h_cpu"], cached["beam"], self.spatial_srs[ids, b],
                                               self.prb_w[ids, b] / self.noise_w, slot,
                                               covariance=self.mu_covariance.snapshot(calendar_slot), **pub_kw)
                self._deferred_rng_state = cached["rng_state"]
            else:
                if self._deferred_rng_state is not None:
                    self.generator.set_state(self._deferred_rng_state)
                    self._deferred_rng_state = None
                track_sounding = use_cache and self.sounding is not None and self.srs_csi == "rce"
                if track_sounding:
                    prev_energy = self.sounding.energy[ids].copy()
                    prev_cross = self.sounding.cross_links
                    prev_cap = self.sounding.cap_count
                sound_time = slot + self._sounding_symbol_offset
                h = self.channel.links(self.serv_t[uid,None], uid[:,None],
                                       2*band[:,None]+self.point, sound_time)
                if self.sounding is not None and self.srs_csi == "rce":
                    h = self.sounding.observe(self, ids, b, slot, h)
                elif self.error_scale:
                    rms = h.abs().square().mean((-1,-2),keepdim=True).sqrt()
                    error = torch.randn(h.shape,device=self.device,dtype=h.dtype,generator=self.generator)
                    h = h + rms * self.error_scale * error
                h_raw = h if use_cache else None
                # A two-frequency wideband precoder; repeated rank changes at a
                # given band use the same reported eigenbasis until the next visit.
                if self.mu_irc or h.shape[-2] == self.num_rx_ant:
                    from .r19_mu_radio import sounding_beam_energy
                    energy = sounding_beam_energy(h)
                    if self.mu_irc:
                        self.spatial_srs[ids, b] = energy.cpu().numpy()
                    else:
                        if self.su_rx_directions is None:
                            self.su_rx_directions = torch.zeros((self.users, self.band_count, 8), dtype=torch.long,
                                                                 device=self.device)
                        self.su_rx_directions[uid, band] = energy.argsort(dim=-1, descending=True, stable=True)[:, :8]
                h = h.to(torch.complex128)
                gram = h.mH @ h
                if self.rank_policy != "capacity":
                    gram = _denoise_gram(gram, self.error_scale**2)
                weights = _tensor(self.subwidth[b] / self.band_prbs[b,None],self.device)
                if self.precoding == "codebook":
                    from .r19_ul_codebook import select_tpmi
                    gram_eff = gram
                    if self.rank_policy != "capacity":
                        cells = self.serving[ids]
                        age = (calendar_slot - self._loss_slot[cells,b]).clip(0)
                        observed = (self._loss_slot[cells,b] >= 0) & (self._loss_slot[cells,b] < calendar_slot)
                        correction = self._loss_db[cells,b] * (np.exp(-age/40.) * observed)[:,None]
                        gram_eff = gram / _tensor(10**(correction/10),self.device)[:,:,None,None]
                    prb_ratio = _tensor(self.prb_w[ids,b] / self.noise_w, self.device)
                    rank_beams, tpmi_indices, scores, pred = select_tpmi(
                        gram_eff, weights, prb_ratio,
                        subset=self.codebook_subset, full_power_mode=self.full_power_mode,
                    )
                    self.rank_beam[uid, band] = rank_beams
                    self.tpmi[ids, b] = tpmi_indices.cpu().numpy()
                    self.beam[uid, band] = rank_beams[:, 3]
                    self.pred[ids, b] = pred.cpu().numpy()
                    if self.mu_prediction is not None:
                        self.mu_prediction.publish(ids, b, h, self.beam[uid, band], self.spatial_srs[ids, b],
                                                   self.prb_w[ids, b] / self.noise_w, slot,
                                                   covariance=self.mu_covariance.snapshot(calendar_slot),
                                                   rank_beams=rank_beams)
                    if self.rank_policy == "capacity":
                        value, rank = scores.max(1)
                        self.rank[ids,b] = rank.cpu().numpy()+1
                        self.rates[ids,b] = value.cpu().numpy()
                    else:
                        feasible = self._rank_goodput(self.pred[ids,b], b, ids)
                        best = feasible.argmax(1)
                        self.rank[ids,b] = best + 1
                        self.rates[ids,b] = feasible[np.arange(len(b)),best]
                else:
                    _, vectors = torch.linalg.eigh((gram*weights[:,:,None,None]).sum(1))
                    vectors = vectors.flip(-1)
                    self.beam[uid,band] = vectors.to(self.beam.dtype)
                    if self.mu_prediction is not None:
                        self.mu_prediction.publish(ids, b, h, self.beam[uid, band], self.spatial_srs[ids, b],
                                                   self.prb_w[ids, b] / self.noise_w, slot,
                                                   covariance=self.mu_covariance.snapshot(calendar_slot))
                    gain = vectors.mH[:,None] @ gram @ vectors[:,None]
                    gain *= _tensor(self.prb_w[ids,b]/self.noise_w,self.device)[:,None,None,None]
                    if self.rank_policy != "capacity":
                        # A report can use physical residuals observed strictly before its
                        # release slot. The driver publishes feedback and plans the next
                        # grant before observing its PUSCH. Decay stale dB loss over 8 UL slots.
                        cells = self.serving[ids]
                        age = (calendar_slot - self._loss_slot[cells,b]).clip(0)
                        observed = (self._loss_slot[cells,b] >= 0) & (self._loss_slot[cells,b] < calendar_slot)
                        correction = self._loss_db[cells,b] * (np.exp(-age/40.) * observed)[:,None]
                        gain /= _tensor(10**(correction/10),self.device)[:,:,None,None]
                    scores = []
                    for r in range(1,5):
                        gram_r = gain[..., :r, :r] / r
                        # Predicted post-MMSE SINR on the measured serving link, allowing
                        # interlayer leakage at either sampled frequency. Cross-cell
                        # loading is unknown at SRS time and absent from this forecast.
                        sinr = _mmse_sinr_from_gram(gram_r)
                        scores.append(((torch.log1p(sinr) / np.log(2.)).sum(-1)*weights).sum(-1))
                        self.pred[ids,b,r-1,:,:r] = sinr.float().cpu().numpy()
                    if self.rank_policy == "capacity":
                        scores = torch.stack(scores,dim=1)
                        value, rank = scores.max(1)
                        self.rank[ids,b] = rank.cpu().numpy()+1
                        self.rates[ids,b] = value.cpu().numpy()
                    else:
                        feasible = self._rank_goodput(self.pred[ids,b], b, ids)
                        best = feasible.argmax(1)
                        self.rank[ids,b] = best + 1
                        self.rates[ids,b] = feasible[np.arange(len(b)),best]
                if use_cache:
                    entry = dict(
                        h_cpu=h_raw.detach().cpu(),
                        spatial_srs=self.spatial_srs[ids, b].copy() if self.mu_irc else None,
                        su_rx_directions=(self.su_rx_directions[uid, band].detach().cpu()
                                          if (not self.mu_irc and self.su_rx_directions is not None) else None),
                        beam=self.beam[uid, band].detach().cpu(),
                        rank_beam=(self.rank_beam[uid, band].detach().cpu()
                                   if self.precoding == "codebook" else None),
                        tpmi=self.tpmi[ids, b].copy() if self.precoding == "codebook" else None,
                        pred=self.pred[ids, b].copy(),
                        rank=self.rank[ids, b].copy(),
                        rates=self.rates[ids, b].copy(),
                        rng_state=self.generator.get_state().cpu(),
                    )
                    if track_sounding:
                        entry.update(
                            energy_delta=(self.sounding.energy[ids] - prev_energy).copy(),
                            cross_links_delta=int(self.sounding.cross_links - prev_cross),
                            cap_count_delta=int(self.sounding.cap_count - prev_cap),
                            last_variance=self.sounding.last_variance.detach().cpu(),
                        )
                    with _SRS_CACHE_LOCK:
                        self._srs_cache[cache_key] = entry
            self.available[ids,b] = True
            self.last_report[ids,b] = slot
            self.srs_reports += len(ids)
            self._sounding_group += 1
            if self._sounding_group == len(self.sounding_groups):
                self._sounding_group = 0
                self.hop_round += 1
                self.next_sound += self.period - 5*(self.sounding_phases[-1] - self.sounding_phases[0])
            else:
                self.next_sound += 5*(self.sounding_phases[self._sounding_group] - self.sounding_phases[self._sounding_group-1])
        if self.mu_prediction is not None:
            self.mu_prediction.advance(calendar_slot)

    def estimate(self, band_by_ue, rank_override=None):
        bands = _as_int_index_array(band_by_ue, "band_by_ue")
        if bands.shape != (self.users,) or ((bands < -1) | (bands >= self.band_count)).any():
            raise ValueError("provide a valid band per UE; -1 for idle")
        active = np.where(bands>=0)[0]
        b = bands[active]
        if not self.available[active,b].all():
            raise ValueError("an allocated band has no released SRS report")
        rank = np.zeros(self.users,dtype=np.int64)
        rank[active] = self.rank[active,b]
        if rank_override is not None:
            original = _as_int_index_array(rank_override, "rank_override")
            if original.shape != rank.shape or ((original < 0) | (original > 4)).any():
                raise ValueError("HARQ rank override must contain 0..4 per UE")
            rank[active] = np.where(original[active]>0,original[active],rank[active])
        pred = np.zeros((self.users,2,4),dtype=np.float32)
        pred[active] = self.pred[active,b,rank[active]-1]
        return pred,rank

    def _dmrs_noise(self, template, slot, bands, cells, beam_directions):
        # Bind noise to absolute slot, band and sector/port identities so
        # repeated calls, skipped grants and SRS RNG use cannot shift it.
        rng = self._dmrs_rng.manual_seed((self._dmrs_seed + int(slot) * 0x9E3779B97F4A7C15) % (1 << 63))
        size = (self.band_count, self.cells, template.size(-3))
        noise_ports = self.num_rx_ant if beam_directions is not None else template.size(-2)
        thermal = torch.randn((*size, noise_ports, 4), dtype=template.dtype, device=self.device,
                              generator=rng)[bands, cells]
        if beam_directions is not None:
            ports = torch.cat((beam_directions, beam_directions + self.num_directions), dim=-1)
            thermal = thermal.gather(-2, ports[:, None, :, None].expand(-1, template.size(-3), -1, 4))
        return thermal

    def _dmrs_estimate(self, streams, slot, bands, cells, foreign_ports, layer_mask, *, external_timing_s=None,
                       beam_directions=None):
        """Local-PRB pilot approximation for channels exposing only center frequencies."""
        thermal = self._dmrs_noise(streams, slot, bands, cells, beam_directions)
        if foreign_ports.shape[1]:
            ports = _tensor(foreign_ports, self.device)[:, None, :, None].expand(-1, streams.size(-3), -1, 4)
        if self.dmrs_model == "nr_ls":
            from .r19_dmrs import DMRS_NOISE_VARIANCE, dmrs_ls_projections, dmrs_pilot_symbols
            error = thermal * DMRS_NOISE_VARIANCE**.5
            if foreign_ports.shape[1]:
                if external_timing_s is None:
                    mixing = dmrs_ls_projections(tuple(self.band_prbs), self.cells, int(slot) % 20,
                                                 self.device)[bands, cells].gather(-2, ports)
                else:
                    grid = dmrs_pilot_symbols(tuple(self.band_prbs), self.cells, int(slot)%20, self.device)[bands]
                    tx = grid.gather(-2, ports[..., :1].expand(-1,-1,-1,12))
                    owned = 4*cells[:,None,None,None] + torch.arange(4,device=self.device)[None,None,:,None]
                    home = grid.gather(-2, owned.expand(-1,2,-1,12))
                    hz = 30000. * (torch.arange(12,device=self.device) - 5.5)
                    angle = -2*torch.pi * external_timing_s[:,None,:,None] * hz
                    mixing = ((tx*torch.polar(torch.ones_like(angle), angle)) @ home.mH) * DMRS_NOISE_VARIANCE
                error += streams[..., :-4] @ mixing.to(streams.dtype)
        else:
            if foreign_ports.shape[1]:
                mixing = torch.randn((self.band_count, self.cells, streams.size(-3), self.cells * 4, 4),
                                     dtype=streams.dtype, device=self.device, generator=self._dmrs_rng)[bands, cells]
                thermal += streams[..., :-4] @ mixing.gather(-2, ports)
            error = thermal * self.dmrs_pilot_re**-.5
        return (streams[..., -4:] + error) * layer_mask.unsqueeze(-2)

    def _post_su(self, streams, desired_estimate, orders):
        if desired_estimate is None:
            return _irc(streams, 4)
        return _estimated_irc(streams, desired_estimate, orders)

    @torch.inference_mode()
    def physical(self, slot, band_by_ue, ranks, airtime_mask=None, dmrs_port_start=None, *,
                 modulation_order=2, sample_symbols=None, whole_slot=False):
        if isinstance(slot, (bool, np.bool_)) or not isinstance(slot, (int, np.integer)) or int(slot) < 0:
            raise ValueError("slot must be a non-negative integer")
        slot = int(slot)
        bands = _as_int_index_array(band_by_ue, "band_by_ue")
        ranks = _as_int_index_array(ranks, "ranks")
        if bands.shape != (self.users,) or ranks.shape != bands.shape:
            raise ValueError("Provide one band and rank per UE")
        if ((bands < -1) | (bands >= self.band_count)).any() or ((ranks < 0) | (ranks > 4)).any():
            raise ValueError("Expected a valid band (-1 for idle) and rank 0 through 4")
        scheduled = (bands >= 0) & (ranks > 0)
        if airtime_mask is not None:
            if isinstance(airtime_mask, torch.Tensor):
                if airtime_mask.dtype != torch.bool or airtime_mask.shape != (self.users,):
                    raise ValueError("airtime_mask must be a per-UE boolean mask")
                mask_np = airtime_mask.detach().cpu().numpy()
            else:
                if isinstance(airtime_mask, (list, tuple)) and not all(
                    isinstance(x, (bool, np.bool_)) for x in airtime_mask
                ):
                    raise ValueError("airtime_mask must be a per-UE boolean mask")
                mask_np = np.asarray(airtime_mask)
                if mask_np.dtype.kind != "b" or mask_np.shape != (self.users,):
                    raise ValueError("airtime_mask must be a per-UE boolean mask")
            scheduled &= mask_np
        act = np.where(scheduled)[0]
        if self.mu_irc:
            from .r19_mu_radio import receive_mu
            if dmrs_port_start is None:
                raise ValueError("joint MU reception requires the scheduled DMRS port allocation")
            return receive_mu(self, slot, bands, ranks, _as_int_index_array(dmrs_port_start, "dmrs_port_start"), act,
                              modulation_order=modulation_order, sample_symbols=sample_symbols, whole_slot=whole_slot)
        from .r19_dmrs import SLOT_DATA_SYMBOLS, SLOT_DATA_WEIGHTS
        from .r19_mu_radio import symbols_for_grants
        if whole_slot and sample_symbols is not None:
            raise ValueError("whole-slot reception fixes the representative OFDM symbols for all grants")
        shape = (self.users, 2, 4)
        answer = np.zeros((*shape, len(SLOT_DATA_SYMBOLS)) if whole_slot else shape, dtype=np.float32)
        if not act.size:
            return answer
        if self.dmrs_csi == "rce" and not self.available[act, bands[act]].all():
            raise ValueError("Single-user RCE requires a released SRS report for each transmitting UE and band")
        # For each victim pack its cochannel transmitters once. The final four
        # columns contain own streams, padded to four for a uniform batch.
        order = np.lexsort((self.serving[act],bands[act]))
        act = act[order]
        b = bands[act]
        groups = np.bincount(b,minlength=self.band_count)
        offsets = groups.cumsum()-groups
        max_tx = int(groups.max())
        pos = np.arange(len(act))-offsets[b]
        if len(np.unique(b*self.cells+self.serving[act])) != len(act):
            raise ValueError("at most one UE per sector and scheduling band")
        owners = np.zeros((self.band_count,max_tx),dtype=np.int64)
        owners[b,pos] = act
        tx = owners[b]
        mask = np.arange(max_tx)[None,:] < groups[b,None]
        active_stream = mask[:,:,None] & (np.arange(4) < ranks[tx,None])
        other = active_stream & (np.arange(max_tx)[None,:,None] != pos[:,None,None])
        other = other.reshape(len(act),-1)
        k = int(other.sum(1).max())
        indices = np.argsort(~other,axis=1,kind='stable')[:,:k]
        used = np.take_along_axis(other,indices,axis=1)
        desired = pos[:,None]*4+np.arange(4)
        indices = np.concatenate((indices,desired),axis=1)
        used = np.concatenate((used,np.arange(4)<ranks[act,None]),axis=1)
        d = self.device
        srx = _tensor(self.serving[act],d)
        stex = _tensor(tx,d)
        sb = _tensor(b,d)
        sranks = _tensor(np.maximum(1, ranks[tx]), d)
        beam = self.precoder_for(stex, sb[:, None], sranks)
        power = self.prb_w[tx,b[:,None]] / (np.maximum(1,ranks[tx]) * self.noise_w)
        amplitude = _tensor(np.sqrt(power),d,torch.float32)[:,:,None,None,None]
        idx, valid = _tensor(indices,d)[:,None,None,:], _tensor(used,d)[:,None,None,:]
        # Select receive directions from previously released SRS only. Applying
        # LS in this semi-unitary subspace reduces white pilot noise from the full array of
        # ports to 16 before the estimated channel can bias its own combiner.
        directions = None
        if self.dmrs_csi == "rce" and self.su_rx_directions is not None:
            directions = self.su_rx_directions[_tensor(act, d), sb]
        symbol_time = self.dmrs_model == "nr_ls"
        native = directions is not None and symbol_time and hasattr(self.channel, "beamspace_links")
        cochannel = _tensor(mask, d)

        def transmitted_streams(symbol, row=slice(None)):
            if native:
                cell, band, tx = srx[row], sb[row], stex[row]
                live_row, live_tx = torch.where(cochannel[row])
                h = self.channel.beamspace_links(cell[live_row], tx[live_row, live_tx], band[live_row],
                                                 directions[row][live_row], slot, data_symbol=symbol, data_only=True)
                packed = h.new_zeros((*tx.shape, 2, 16, 4))
                packed[live_row, live_tx] = h[:, :, 0]
                h = packed
            else:
                time = slot if symbol is None else slot + (symbol + .5) / 14
                h = self.channel.links(srx[row,None,None],stex[row,:,None],(sb[row]*2)[:,None,None]+self.point,time)
                if directions is not None:
                    spectrum = torch.fft.fft2(h.unflatten(-2, (2, self.rx_cols, self.rx_rows)), dim=(-3, -2), norm="ortho").flatten(-3,-2)
                    indices = directions[row][:, None, None, None, :, None]
                    h = spectrum.gather(-2, indices.expand(*spectrum.shape[:-2], 8, spectrum.size(-1))).flatten(-3,-2)
            eff = (h @ beam[row,:,None]) * amplitude[row]
            eff = eff.permute(0,2,3,1,4).flatten(-2)
            return torch.gather(eff,-1,idx[row].expand(-1,2,eff.shape[2],-1)) * valid[row]

        legacy_streams = None if symbol_time else transmitted_streams(None)

        def scheduled_streams():
            if whole_slot and symbol_time:
                for symbol in SLOT_DATA_SYMBOLS:
                    yield transmitted_streams(symbol)
                return
            if not symbol_time:
                yield legacy_streams
                return
            symbols = symbols_for_grants(slot, sample_symbols, self.users, act)
            if (symbols == symbols[0]).all():
                yield transmitted_streams(int(symbols[0]))
                return
            streams = None
            for symbol in np.unique(symbols):
                row = _tensor(np.flatnonzero(symbols == symbol), d)
                observations = transmitted_streams(int(symbol), row)
                if streams is None:
                    streams = observations.new_empty((len(act), *observations.shape[1:]))
                streams[row] = observations
            yield streams

        layer_mask = _tensor(np.arange(4)<ranks[act,None],d)[:,None,:]
        orders = _tensor(np.broadcast_to(modulation_order, (self.users,))[act], d)[:, None, None]
        desired_estimate = None
        if native and hasattr(self.channel, "beamspace_dmrs"):
            from .r19_dmrs import DMRS_NOISE_VARIANCE, dmrs_pilot_symbols
            from .r19_mu_radio import receive_dmrs
            observed = receive_dmrs(self, slot, bands, ranks, np.zeros_like(ranks), act, self.serving[act], b,
                                    directions, center_only=True)
            pilots = dmrs_pilot_symbols(tuple(self.band_prbs), self.cells, int(slot) % 20, d)
            own = pilots.unflatten(-2, (self.cells, 4))[sb, :, srx]
            ls = (observed[:, :, 0] @ own.mH) * DMRS_NOISE_VARIANCE
            noise = self._dmrs_noise(ls, slot, sb, srx, directions)
            desired_estimate = (ls + noise * DMRS_NOISE_VARIANCE**.5) * layer_mask.unsqueeze(-2)
        elif self.dmrs_csi == "rce":
            external = indices[:, :k]
            tx_ids = np.take_along_axis(tx, external // 4, axis=1)
            foreign_ports = 4 * self.serving[tx_ids] + external % 4
            pilots = transmitted_streams(2) if symbol_time else legacy_streams
            timing = None
            if hasattr(self.channel, "timing_offset_s") and self.dmrs_model == "nr_ls":
                timing = self.channel.timing_offset_s[srx[:,None], _tensor(tx_ids,d)]
            desired_estimate = self._dmrs_estimate(pilots, slot, sb, srx, foreign_ports, layer_mask,
                                                   external_timing_s=timing, beam_directions=directions)

        samples = []
        for sample, streams in enumerate(scheduled_streams()):
            post = self._post_su(streams, desired_estimate, orders) * layer_mask
            samples.append(post.float().cpu().numpy())
            if self.rank_policy == "capacity":
                continue
            solo = self._post_su(streams[..., -4:], desired_estimate, orders)
            loss = (10 * torch.log10(solo.clamp_min(1.e-7) / post.clamp_min(1.e-7))).clamp_min(0)
            weight = SLOT_DATA_WEIGHTS[sample] if whole_slot and symbol_time else 1.
            loss = torch.where(layer_mask, loss, 0.) * weight
            intra = self._intra_su_loss(streams, desired_estimate, solo, orders) * weight
            if sample == 0:
                loss_db, intra_db = loss, intra
            else:
                loss_db += loss
                intra_db += intra
        if self.rank_policy != "capacity":
            mean_layer_loss = loss_db.sum(-1).cpu().numpy() / ranks[act,None]
            cells = self.serving[act]
            old = self._loss_slot[cells,b]
            memory = np.where(old < 0, 0., .75*np.exp(-(slot-old).clip(0)/40.))
            self._loss_db[cells,b] = (memory[:,None] * self._loss_db[cells,b]
                                     + (1.-memory[:,None]) * mean_layer_loss)
            self._loss_slot[cells,b] = slot
            self._summed_loss_db += float(loss_db.sum())
            self._layer_samples += int(ranks[act].sum()) * 2
            self._shared_samples += int(ranks[act][groups[b] > 1].sum()) * 2
            multi = _tensor(ranks[act] > 1, d)[:, None, None] & layer_mask
            self._summed_intralayer_loss_db += float(torch.where(multi, intra_db, 0.).sum())
            self._multilayer_samples += 2 * int(ranks[act][ranks[act] > 1].sum())
        if whole_slot:
            answer[act] = np.stack(samples, axis=-1)  # Slot-constant legacy samples broadcast to all strata.
        else:
            answer[act] = samples[0]
        return answer

    @staticmethod
    def _intra_su_loss(streams, desired_estimate, solo, orders):
        """Compare against each single layer at its original transmit power."""
        own = streams[..., -4:]
        if desired_estimate is None:
            mrc = own.abs().square().sum(-2)
        else:
            from .r19_mu_irc import data_sinr
            individual = own.transpose(-1, -2).unsqueeze(-1)
            estimate = desired_estimate.transpose(-1, -2).unsqueeze(-1)
            mrc = data_sinr(estimate, individual, individual[..., :0], estimate, orders[..., None]).squeeze(-1)
        return (10 * torch.log10(mrc.clamp_min(1.e-7) / solo.clamp_min(1.e-7))).clamp_min(0)

    def receive(self, calendar_slot, band_by_ue, rank_override=None, airtime_mask=None):
        pred,rank = self.estimate(band_by_ue,rank_override)
        return pred,self.physical(calendar_slot,band_by_ue,rank,airtime_mask),rank
