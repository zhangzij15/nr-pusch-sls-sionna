"""Grant SINR predictions from released SRS and an earlier DMRS covariance snapshot."""
import numpy as np
import torch
from scipy.special import j0

from .r19_array import rx_panel
from .r19_srs import SRS_SYMBOL_CENTER


_OLDER_4 = np.array([[(state >> j) & 1 != 0 for j in range(4)] for state in range(16)], dtype=bool)


# A group's alternative rank choices can reuse its SRS samples. Each distinct
# (owner, rank, layer) must retain its own response, also for rank 3 + rank 1.
_SLOT_TABLE = (10 * np.arange(4)[:, None, None] + np.array([0, 1, 3, 6])[None, :, None]
               + np.arange(4)[None, None, :])

# Precomputed index & scale tables for evaluate() SVD / codebook pair modes
_PAIR_STATE_IDX_8 = torch.tensor(
    [[0, 1, 2, 3], [4, 5, 2, 3], [0, 1, 6, 7], [4, 5, 6, 7]], dtype=torch.long)
_IDX_11 = torch.tensor([0, 2], dtype=torch.long)
_IDX_12 = torch.tensor([0, 2, 3], dtype=torch.long)
_IDX_21 = torch.tensor([0, 1, 2], dtype=torch.long)
_S12 = torch.tensor([1.0, 2.0 ** -0.5, 2.0 ** -0.5], dtype=torch.float64)
_S21 = torch.tensor([2.0 ** -0.5, 2.0 ** -0.5, 1.0], dtype=torch.float64)
_NORM_12 = _S12[:, None] * _S12[None, :]
_NORM_21 = _S21[:, None] * _S21[None, :]

# Precomputed index tables for codebook pair 12-column packed Gram:
# cols: u_c=(0,1,2), v_c=(3,4,5), u_p=(6,7,8), v_p=(9,10,11)
_CB_PAIR_11 = torch.tensor([[0, 3], [6, 3], [0, 9], [6, 9]], dtype=torch.long)
_CB_PAIR_12 = torch.tensor([[0, 4, 5], [6, 4, 5], [0, 10, 11], [6, 10, 11]], dtype=torch.long)
_CB_PAIR_21 = torch.tensor([[1, 2, 3], [7, 8, 3], [1, 2, 9], [7, 8, 9]], dtype=torch.long)
_CB_PAIR_22 = torch.tensor([[1, 2, 4, 5], [7, 8, 4, 5], [1, 2, 10, 11], [7, 8, 10, 11]], dtype=torch.long)


def select_directions(first, second=None, paired=None):
    """Return the eight production DFT directions for each proposed solo/pair grant."""
    first = np.asarray(first)
    if first.ndim != 2 or first.shape[1] < 8:
        raise ValueError("expected at least 8 DFT-direction powers per user")
    # Float64 and a stable ordering preserve the operations and tie breaks of
    # the physical receiver. Shared top-four directions get the bonus once.
    score = first.astype(np.float64)
    preferred = np.zeros(score.shape, dtype=bool)
    best_first = np.argsort(-first, axis=-1, kind="stable")[:, :4]
    np.put_along_axis(preferred, best_first, True, axis=1)
    if second is not None:
        second = np.asarray(second)
        if second.shape != first.shape:
            raise ValueError("both users need a direction profile for every candidate")
        mask = np.ones(len(score), dtype=bool) if paired is None else np.asarray(paired, dtype=bool)
        if mask.shape != (len(score),):
            raise ValueError("provide one pairing flag per candidate")
        score[mask] += second[mask]
        best_second = np.argsort(-second[mask], axis=-1, kind="stable")[:, :4]
        preferred[np.flatnonzero(mask)[:, None], best_second] = True
    score += 3. * preferred
    return np.argsort(-score, axis=1, kind="stable")[:, :8]


def group_directions(powers, inverse, n_groups):
    """Pack occupied cell-band groups for the identical physical direction rule."""
    powers = np.asarray(powers)
    if powers.ndim != 2 or powers.shape[1] < 8:
        raise ValueError("expected at least 8 DFT-direction powers per user")
    inverse = np.asarray(inverse)
    count = np.bincount(inverse, minlength=n_groups)
    if len(count) != n_groups or np.any((count < 1) | (count > 4)):
        raise ValueError("each occupied group must contain one to four users")
    order = np.argsort(inverse, kind="stable")
    end = np.cumsum(count)
    if np.any(count > 2):
        position = end[:, None] - count[:, None] + np.arange(4)
        valid = position < end[:, None]
        return _select_group_directions(powers[order[np.minimum(position, len(order) - 1)]], valid)
    first = order[end - count]
    second = order[end - 1]
    return select_directions(powers[first], powers[second], paired=count == 2)


def _select_group_directions(profiles, present):
    """Combine normalized beam powers and give each UE's best directions a bonus."""
    score = (profiles.astype(np.float64) * present[..., None]).sum(1)
    top = np.argsort(-profiles, axis=-1, kind="stable")[..., :4]
    groups, users = np.nonzero(present)
    preferred = np.zeros_like(score, dtype=bool)
    preferred[groups[:, None], top[groups, users]] = True
    return np.argsort(-(score + 3. * preferred), axis=-1, kind="stable")[:, :8]


def _inv_hermitian_3x3(g):
    """Exact vectorized 3x3 inverse of Hermitian PD A = I_3 + G via Cholesky L^{-1}."""
    a00 = g[..., 0, 0].real + 1.0
    a11 = g[..., 1, 1].real + 1.0
    a22 = g[..., 2, 2].real + 1.0
    a10 = g[..., 1, 0]
    a20 = g[..., 2, 0]
    a21 = g[..., 2, 1]

    l00 = a00.clamp_min(1e-30).sqrt()
    il00 = 1.0 / l00
    l10 = a10 * il00
    l20 = a20 * il00
    d1 = a11 - (l10.real.square() + l10.imag.square())
    l11 = d1.clamp_min(1e-30).sqrt()
    il11 = 1.0 / l11
    l21 = (a21 - l20 * l10.conj()) * il11
    d2 = (a22 - (l20.real.square() + l20.imag.square())
          - (l21.real.square() + l21.imag.square()))
    l22 = d2.clamp_min(1e-30).sqrt()
    il22 = 1.0 / l22
    bad = (a00 < 0.5) | (d1 < 0.5) | (d2 < 0.5) | (d1 <= 1e-12 * a11) | (d2 <= 1e-12 * a22)

    k00 = il00
    k11 = il11
    k22 = il22
    k10 = -l10 * (il11 * il00)
    k21 = -l21 * (il22 * il11)
    k20 = -(l20 * k00 + l21 * k10) * il22

    i00 = k00.square() + (k10.real.square() + k10.imag.square()) + (k20.real.square() + k20.imag.square())
    i11 = k11.square() + (k21.real.square() + k21.imag.square())
    i22 = k22.square()
    i01 = k10.conj() * k11 + k20.conj() * k21
    i02 = k20.conj() * k22
    i12 = k21.conj() * k22

    inv = torch.empty_like(g)
    inv[..., 0, 0] = i00
    inv[..., 1, 1] = i11
    inv[..., 2, 2] = i22
    inv[..., 0, 1] = i01
    inv[..., 1, 0] = i01.conj()
    inv[..., 0, 2] = i02
    inv[..., 2, 0] = i02.conj()
    inv[..., 1, 2] = i12
    inv[..., 2, 1] = i12.conj()
    mse = torch.stack((i00, i11, i22), dim=-1)
    return inv, mse, bad


def _inv_hermitian_4x4(g):
    """Exact vectorized 4x4 inverse of Hermitian PD A = I_4 + G via Cholesky L^{-1}."""
    a00 = g[..., 0, 0].real + 1.0
    a11 = g[..., 1, 1].real + 1.0
    a22 = g[..., 2, 2].real + 1.0
    a33 = g[..., 3, 3].real + 1.0
    a10 = g[..., 1, 0]
    a20 = g[..., 2, 0]
    a30 = g[..., 3, 0]
    a21 = g[..., 2, 1]
    a31 = g[..., 3, 1]
    a32 = g[..., 3, 2]

    l00 = a00.clamp_min(1e-30).sqrt()
    il00 = 1.0 / l00
    l10 = a10 * il00
    l20 = a20 * il00
    l30 = a30 * il00
    d1 = a11 - (l10.real.square() + l10.imag.square())
    l11 = d1.clamp_min(1e-30).sqrt()
    il11 = 1.0 / l11
    l21 = (a21 - l20 * l10.conj()) * il11
    l31 = (a31 - l30 * l10.conj()) * il11
    d2 = (a22 - (l20.real.square() + l20.imag.square())
          - (l21.real.square() + l21.imag.square()))
    l22 = d2.clamp_min(1e-30).sqrt()
    il22 = 1.0 / l22
    l32 = (a32 - l30 * l20.conj() - l31 * l21.conj()) * il22
    d3 = (a33 - (l30.real.square() + l30.imag.square())
          - (l31.real.square() + l31.imag.square())
          - (l32.real.square() + l32.imag.square()))
    l33 = d3.clamp_min(1e-30).sqrt()
    il33 = 1.0 / l33
    bad = ((a00 < 0.5) | (d1 < 0.5) | (d2 < 0.5) | (d3 < 0.5)
           | (d1 <= 1e-12 * a11) | (d2 <= 1e-12 * a22) | (d3 <= 1e-12 * a33))

    k00 = il00
    k11 = il11
    k22 = il22
    k33 = il33
    k10 = -l10 * (il11 * il00)
    k21 = -l21 * (il22 * il11)
    k32 = -l32 * (il33 * il22)
    k20 = -(l20 * k00 + l21 * k10) * il22
    k31 = -(l31 * k11 + l32 * k21) * il33
    k30 = -(l30 * k00 + l31 * k10 + l32 * k20) * il33

    i00 = (k00.square() + (k10.real.square() + k10.imag.square())
           + (k20.real.square() + k20.imag.square()) + (k30.real.square() + k30.imag.square()))
    i11 = k11.square() + (k21.real.square() + k21.imag.square()) + (k31.real.square() + k31.imag.square())
    i22 = k22.square() + (k32.real.square() + k32.imag.square())
    i33 = k33.square()
    i01 = k10.conj() * k11 + k20.conj() * k21 + k30.conj() * k31
    i02 = k20.conj() * k22 + k30.conj() * k32
    i03 = k30.conj() * k33
    i12 = k21.conj() * k22 + k31.conj() * k32
    i13 = k31.conj() * k33
    i23 = k32.conj() * k33

    inv = torch.empty_like(g)
    inv[..., 0, 0] = i00
    inv[..., 1, 1] = i11
    inv[..., 2, 2] = i22
    inv[..., 3, 3] = i33
    inv[..., 0, 1] = i01
    inv[..., 1, 0] = i01.conj()
    inv[..., 0, 2] = i02
    inv[..., 2, 0] = i02.conj()
    inv[..., 0, 3] = i03
    inv[..., 3, 0] = i03.conj()
    inv[..., 1, 2] = i12
    inv[..., 2, 1] = i12.conj()
    inv[..., 1, 3] = i13
    inv[..., 3, 1] = i13.conj()
    inv[..., 2, 3] = i23
    inv[..., 3, 2] = i23.conj()
    mse = torch.stack((i00, i11, i22, i33), dim=-1)
    return inv, mse, bad


def _strict_int_slot(slot, name: str = "slot") -> int:
    if isinstance(slot, (bool, np.bool_)) or not isinstance(slot, (int, np.integer)) or int(slot) < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(slot)


def _strict_index_1d(values, upper: int, name: str) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        if values.dtype == torch.bool or values.is_floating_point() or values.is_complex():
            raise ValueError(f"{name} must contain integer indices")
        raw = values.detach().cpu().numpy()
    else:
        if isinstance(values, (bool, np.bool_)):
            raise ValueError(f"{name} must contain integer indices")
        if isinstance(values, (list, tuple)) and any(isinstance(x, (bool, np.bool_)) for x in values):
            raise ValueError(f"{name} must contain integer indices")
        raw = np.asarray(values)
        if raw.size > 0 and raw.dtype.kind not in "iu":
            raise ValueError(f"{name} must contain integer indices")
        if raw.size == 0 and raw.dtype.kind == "b":
            raise ValueError(f"{name} must contain integer indices")
    arr = raw.astype(np.int64, copy=False)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D integer array")
    if arr.size and ((arr < 0) | (arr >= upper)).any():
        raise ValueError(f"{name} index out of range 0..{upper - 1}")
    return arr


class MatchedPrediction:
    """Hold the latest reported channel per UE/band for pre-grant joint MMSE scoring.

    evaluate never queries propagation or the current grant's DMRS. Reports
    can have different ages within a pair. The disturbance snapshot is frozen
    at publication so the scheduler can cache scores until epoch changes.
    """
    def __init__(self, serving, band_prbs, device, *, dmrs_csi="ice", speed_kmh=None, carrier_hz=6.7e9,
                 dmrs_symbols=1, num_rx_ant=256):
        rows, cols, _ = rx_panel(num_rx_ant)
        self.num_rx_ant = int(num_rx_ant)
        self.num_directions = rows * cols
        self.panel_rows = rows
        self.panel_cols = cols
        self._dft_shape = (2, cols, rows)
        if isinstance(serving, torch.Tensor):
            if serving.dtype == torch.bool or serving.is_complex():
                raise ValueError("serving must contain non-negative integer sector indices")
            serv_raw = serving.detach().cpu().numpy()
        else:
            if isinstance(serving, (list, tuple)) and any(isinstance(x, (bool, np.bool_)) for x in serving):
                raise ValueError("serving must contain non-negative integer sector indices")
            serv_raw = np.asarray(serving)
            if serv_raw.dtype.kind == "b" or (serv_raw.size and serv_raw.dtype.kind not in "iuf"):
                raise ValueError("serving must contain non-negative integer sector indices")
        if (serv_raw.ndim != 1
                or (serv_raw.size and (
                    not np.isfinite(serv_raw).all()
                    or (np.floor(serv_raw) != serv_raw).any()
                    or (serv_raw < 0).any()
                ))):
            raise ValueError("serving must be a 1-D sequence of non-negative integer sector indices")
        self.serving = serv_raw.astype(int, copy=True)
        bands_raw = np.asarray(band_prbs)
        if (isinstance(band_prbs, (bool, np.bool_))
                or (isinstance(band_prbs, (list, tuple)) and any(isinstance(x, (bool, np.bool_)) for x in band_prbs))
                or bands_raw.ndim != 1 or bands_raw.size == 0
                or bands_raw.dtype.kind not in "iu" or (bands_raw < 1).any()):
            raise ValueError("band_prbs must be a non-empty 1-D sequence of positive integers")
        self.device = torch.device(device)
        shape = (len(self.serving), len(bands_raw))
        self.last_report = np.full(shape, -1, dtype=np.int64)
        self.user_epoch = np.zeros(shape, dtype=np.int64)
        self.power = np.zeros((*shape, self.num_directions), dtype=np.float32)
        self.top4 = np.zeros((*shape, 4), dtype=np.intp)
        self.solo_dirs = np.zeros((*shape, 8), dtype=np.intp)
        self._dirs_valid = np.zeros(shape, dtype=bool)
        # Keep response banks and FP64 MMSE solves on CPU (AVX-512 FP64 + zero GPU VRAM).
        # Direction is indexed before frequency and polarization to gather
        # just the eight required bins per candidate.
        self.response = torch.empty((*shape, self.num_directions, 2, 2, 4), dtype=torch.complex64)
        self._eye4 = torch.eye(4, dtype=torch.complex128)
        self._eye16 = torch.eye(16, dtype=torch.complex128)
        self._older_4_t = torch.as_tensor(_OLDER_4)
        self.rank_response = None
        self.alternate_rank_response = None
        self._rank_mode = None
        if speed_kmh is not None:
            raw_speed = speed_kmh.detach().cpu().numpy() if isinstance(speed_kmh, torch.Tensor) else np.asarray(speed_kmh)
            if raw_speed.dtype.kind == "b" or (
                isinstance(speed_kmh, (list, tuple)) and any(isinstance(x, (bool, np.bool_)) for x in speed_kmh)
            ):
                raise ValueError("A finite nonnegative UE speed and positive carrier are required")
            speed = np.broadcast_to(np.asarray(raw_speed, dtype=float), (len(self.serving),))
        else:
            speed = np.zeros(len(self.serving))
        if (isinstance(carrier_hz, (bool, np.bool_))
                or not isinstance(carrier_hz, (int, float, np.number))
                or not np.isfinite(speed).all() or (speed < 0).any()
                or not np.isfinite(float(carrier_hz)) or float(carrier_hz) <= 0):
            raise ValueError("A finite nonnegative UE speed and positive carrier are required")
        carrier_hz = float(carrier_hz)
        self.doppler_hz = speed * (carrier_hz / (3.6 * 299792458.))
        self.use_aging = bool(np.any(self.doppler_hz > 0))
        self.coherence = np.ones(shape, dtype=np.float32)
        self.age_epoch = 0
        if self.use_aging:
            self.last_cfr = torch.empty((*shape, 2, self.num_rx_ant, 4), dtype=torch.complex64)
            self.prior_cfr = torch.empty_like(self.last_cfr)
            self.alternate_response = torch.empty_like(self.response)
        self.epoch = 0
        self.covariance = None
        if dmrs_csi not in ("ice", "rce"):
            raise ValueError("DMRS CSI must be ice or rce")
        if (isinstance(dmrs_symbols, (bool, np.bool_))
                or not isinstance(dmrs_symbols, (int, np.integer))
                or int(dmrs_symbols) not in (1, 2)):
            raise ValueError("DMRS must use one or two symbols")
        dmrs_symbols = int(dmrs_symbols)
        from .r19_dmrs import DMRS_NOISE_VARIANCE
        # The adaptive receiver can use just its central PRB (six pilots,
        # twice data EPRE). Use that conservative variance before seeing this grant. The
        # independent-pilot approximation uses historical data Ruu; coherent
        # pilot reuse and age are not forecast from current-slot observations.
        self.dmrs_symbols = dmrs_symbols
        self.dmrs_variance = DMRS_NOISE_VARIANCE / dmrs_symbols if dmrs_csi == "rce" else 0.
        solo_ranks = np.arange(1, 5)[:, None]
        solo_scales = (np.arange(4)[None, :] < solo_ranks) / np.sqrt(solo_ranks)
        pair_ranks = np.array([[1, 1], [1, 2], [2, 1], [2, 2]])[:, :, None]
        pair_scales = (np.arange(2)[None, None, :] < pair_ranks) / np.sqrt(pair_ranks)
        self.scales = [torch.as_tensor(s, dtype=torch.float64)
                       for s in (solo_scales, pair_scales.reshape(4, 4))]

    @torch.inference_mode()
    def publish(self, ids, bands, h, beams, beam_energy, prb_w_over_noise, slot, *, covariance, rank_beams=None):
        """Publish local estimated H, actual TX eigenbasis (or per-rank TPMI beams) and PUSCH PRB/thermal ratio.

        h is [UE,2,num_rx_ant,4]; beams is [UE,4,4]; optional rank_beams is [UE,4,4,4].
        covariance.lookup(cells,bands,directions) returns [candidates,2,16,16]
        in thermal-noise units, with polarization 0's eight directions preceding
        polarization 1's.
        """
        slot = _strict_int_slot(slot, "slot")
        n_users, n_bands = self.last_report.shape
        ids = _strict_index_1d(ids, n_users, "ids")
        bands = _strict_index_1d(bands, n_bands, "bands")
        if ids.shape != bands.shape or h.shape != (len(ids), 2, self.num_rx_ant, 4):
            raise ValueError(f"provide two local {self.num_rx_ant}-by-4 channel estimates for every report")
        p = (beam_energy.detach().to(device="cpu", dtype=torch.float32).numpy()
             if isinstance(beam_energy, torch.Tensor)
             else np.asarray(beam_energy, dtype=np.float32))
        if p.shape != (len(ids), self.num_directions):
            raise ValueError(f"expected {self.num_directions} DFT-direction powers for every report")
        if covariance is None:
            raise ValueError("publishing a forecast requires a frozen pre-grant covariance")
        cov_rx = getattr(covariance, "num_rx_ant", None)
        if cov_rx is not None and int(cov_rx) != self.num_rx_ant:
            raise ValueError(
                f"covariance num_rx_ant ({cov_rx}) does not match predictor num_rx_ant ({self.num_rx_ant})"
            )
        if np.any(self.last_report[ids, bands] > slot):
            raise ValueError("cannot overwrite a released SRS with an older one")
        uses_rank_beams = rank_beams is not None
        if self._rank_mode is not None and self._rank_mode != uses_rank_beams:
            raise ValueError("MatchedPrediction cannot mix rank-independent beams and per-rank rank_beams")
        rb = None
        if uses_rank_beams:
            rb = (rank_beams.detach().to(device="cpu", dtype=torch.complex64)
                  if isinstance(rank_beams, torch.Tensor)
                  else torch.as_tensor(rank_beams, dtype=torch.complex64))
            if rb.shape != (len(ids), 4, 4, 4):
                raise ValueError(f"rank_beams must have shape [{len(ids)}, 4, 4, 4], got {tuple(rb.shape)}")
            if self.rank_response is None:
                shape = self.last_report.shape
                self.rank_response = torch.empty((*shape, 4, self.num_directions, 2, 2, 4), dtype=torch.complex64)
                if self.use_aging:
                    self.alternate_rank_response = torch.empty_like(self.rank_response)
        self._rank_mode = uses_rank_beams
        if len(ids) == 0:
            self.covariance = covariance
            self.epoch += 1
            return
        ratio = torch.as_tensor(prb_w_over_noise, dtype=torch.float32, device="cpu")
        idx = torch.from_numpy(np.ascontiguousarray(ids, dtype=np.int64))
        band = torch.from_numpy(np.ascontiguousarray(bands, dtype=np.int64))
        h = (h.detach().to(device="cpu", dtype=torch.complex64)
             if isinstance(h, torch.Tensor) else torch.as_tensor(h, dtype=torch.complex64))
        if uses_rank_beams:
            def precoded_rank_response(cfr):
                scaled = cfr * ratio.sqrt()[:, None, None, None]
                transformed = torch.fft.fft2(scaled.unflatten(-2, self._dft_shape), dim=(-3, -2), norm="ortho")
                basis = transformed.flatten(-3, -2).permute(0, 3, 1, 2, 4).reshape(
                    len(cfr), 1, self.num_directions * 4, 4
                )
                return (basis @ rb).reshape(len(cfr), 4, self.num_directions, 2, 2, 4)

            if self.use_aging:
                previous_slot = self.last_report[ids, bands]
                update = previous_slot != slot
                if update.all():
                    seen = torch.from_numpy(previous_slot >= 0)
                    earlier = h.flip(1)
                    earlier[seen] = self.last_cfr[idx[seen], band[seen]]
                    self.prior_cfr[idx, band] = earlier
                else:
                    earlier = self.prior_cfr[idx, band]
                    if update.any():
                        upd = torch.from_numpy(update)
                        idx_u, band_u, h_u = idx[upd], band[upd], h[upd]
                        seen = torch.from_numpy(previous_slot[update] >= 0)
                        earlier_u = h_u.flip(1)
                        earlier_u[seen] = self.last_cfr[idx_u[seen], band_u[seen]]
                        self.prior_cfr[idx_u, band_u] = earlier_u
                        earlier[upd] = earlier_u
                self.alternate_rank_response[idx, band] = precoded_rank_response(earlier)
                self.last_cfr[idx, band] = h
            rank_resp = precoded_rank_response(h)
            self.rank_response[idx, band] = rank_resp
            self.response[idx, band] = rank_resp[:, 3]
        else:
            b_cpu = (beams.detach().to(device="cpu", dtype=torch.complex64)
                     if isinstance(beams, torch.Tensor) else torch.as_tensor(beams, dtype=torch.complex64))

            def precoded_response(cfr):
                response = (cfr @ b_cpu[:, None]) * ratio.sqrt()[:, None, None, None]
                transformed = torch.fft.fft2(response.unflatten(-2, self._dft_shape), dim=(-3, -2), norm="ortho")
                return transformed.flatten(-3, -2).permute(0, 3, 1, 2, 4)

            if self.use_aging:
                # Re-evaluate a past observation under the *current* precoder.
                # The other measured frequency supplies a cold-start sample.
                previous_slot = self.last_report[ids, bands]
                update = previous_slot != slot
                if update.all():
                    seen = torch.from_numpy(previous_slot >= 0)
                    earlier = h.flip(1)
                    earlier[seen] = self.last_cfr[idx[seen], band[seen]]
                    self.prior_cfr[idx, band] = earlier
                else:
                    earlier = self.prior_cfr[idx, band]
                    if update.any():
                        upd = torch.from_numpy(update)
                        idx_u, band_u, h_u = idx[upd], band[upd], h[upd]
                        seen = torch.from_numpy(previous_slot[update] >= 0)
                        earlier_u = h_u.flip(1)
                        earlier_u[seen] = self.last_cfr[idx_u[seen], band_u[seen]]
                        self.prior_cfr[idx_u, band_u] = earlier_u
                        earlier[upd] = earlier_u
                self.alternate_response[idx, band] = precoded_response(earlier)
                self.last_cfr[idx, band] = h
            self.response[idx, band] = precoded_response(h)
        self.power[ids, bands] = p
        if len(ids):
            top4 = np.argsort(-p, axis=-1, kind="stable")[:, :4]
            self.top4[ids, bands] = top4
            score = p.astype(np.float64)
            score[np.arange(len(p))[:, None], top4] += 3.
            self.solo_dirs[ids, bands] = np.argsort(-score, axis=-1, kind="stable")[:, :8]
            self._dirs_valid[ids, bands] = True
            self.user_epoch[ids, bands] += 1
        self.last_report[ids, bands] = slot
        self.covariance = covariance
        self.epoch += 1

    def advance(self, slot):
        """Isotropic-scattering power correlation at mean grant symbol time.

        Quantization changes the admission cache only when the correlation
        changes by a meaningful amount. Neither report nor RF state is read
        from the current physical PUSCH.
        """
        slot = _strict_int_slot(slot, "slot")
        if not self.use_aging:
            return
        elapsed = np.maximum(0., slot + .5 - self.last_report - SRS_SYMBOL_CENTER) * .0005
        correlation = j0(2 * np.pi * self.doppler_hz[:, None] * elapsed) ** 2
        updated = np.where(self.last_report >= 0, np.rint(16 * correlation) / 16, 1.).astype(np.float32)
        if not np.array_equal(updated, self.coherence):
            self.coherence = updated
            self.age_epoch += 1

    def _get_whiten_cpu(self, cells, bands, directions):
        """Return (whiten_cpu L^{-1} [N, 2, 16, 16] complex128, basis_dirs [N, 8] int64).

        When backed by FrozenMuCovariance, queries the canonical sorted-direction
        cached L^{-1}; since C(s)^H M(s)^{-1} C(s) is permutation-invariant,
        columns gathered in sorted-direction order yield the exact same Gram.
        """
        whiten_fn = getattr(self.covariance, "_lookup_whiten_cpu", None)
        if whiten_fn is not None:
            s_dirs = np.sort(directions, axis=-1)
            return whiten_fn(cells, bands, s_dirs), s_dirs
        cov_lookup = getattr(self.covariance, "_lookup_unchecked", self.covariance.lookup)
        cov = cov_lookup(cells, bands, directions)
        chol, _ = torch.linalg.cholesky_ex(cov.detach().to(device="cpu", dtype=torch.complex128))
        whiten = torch.linalg.solve_triangular(chol, self._eye16.expand_as(chol), upper=False)
        return whiten, directions

    def _sinr_from_gram_eigh(self, g, rank_count):
        """Relative-tolerance SPD eigendecomposition fallback for near-singular/extreme-SNR Grams."""
        herm = 0.5 * (g + g.mH)
        vals, vecs = torch.linalg.eigh(herm)
        abs2 = vecs.real.square() + vecs.imag.square()
        diag_pos = herm.diagonal(dim1=-2, dim2=-1).real.clamp_min(0.0)
        eig_scale = (abs2 * diag_pos.unsqueeze(-1)).sum(-2)
        lam = torch.where(vals > 1e-13 * eig_scale, vals, torch.zeros_like(vals))
        inv_1p = 1.0 / (1.0 + lam)
        mse = (abs2 * inv_1p.unsqueeze(-2)).sum(-1)
        desired = (abs2 * (lam * inv_1p).unsqueeze(-2)).sum(-1)
        if self.dmrs_variance:
            power = (abs2 * (lam * inv_1p.square()).unsqueeze(-2)).sum(-1)
            variance = desired * mse + (self.dmrs_variance * rank_count) * power
            return desired.square() / torch.where(variance > 0.0, variance, 1.0)
        return desired / mse

    def _sinr_from_gram_L(self, g, rank_count):
        """Exact closed-form (L=1,2) and unrolled Cholesky (L=3,4) MMSE SINR on CPU."""
        if rank_count == 1:
            g00 = g[..., 0, 0].real.clamp_min(0.0)
            if self.dmrs_variance:
                g00 = g00 * (1.0 / (1.0 + self.dmrs_variance))
            return g00.unsqueeze(-1)
        if rank_count == 2:
            g00 = g[..., 0, 0].real.clamp_min(0.0)
            g11 = g[..., 1, 1].real.clamp_min(0.0)
            g01 = g[..., 0, 1]
            prod = g00 * g11
            det_g = (prod - (g01.real.square() + g01.imag.square())).clamp_min(0.0)
            bad = (prod > 1e24) & (det_g <= 1e-12 * prod)
            des0 = g00 + det_g
            des1 = g11 + det_g
            if self.dmrs_variance:
                v2 = 2.0 * self.dmrs_variance
                var0 = des0 * (1.0 + g11) + v2 * (g00 + (2.0 + g11) * det_g)
                var1 = des1 * (1.0 + g00) + v2 * (g11 + (2.0 + g00) * det_g)
                s0 = des0.square() / torch.where(var0 > 0.0, var0, 1.0)
                s1 = des1.square() / torch.where(var1 > 0.0, var1, 1.0)
            else:
                s0 = des0 / (1.0 + g11)
                s1 = des1 / (1.0 + g00)
            out = torch.stack((s0, s1), dim=-1)
            if bad.any():
                out[bad] = self._sinr_from_gram_eigh(g[bad], 2)
            return out
        if rank_count == 3:
            inv, mse, bad = _inv_hermitian_3x3(g)
        else:
            inv, mse, bad = _inv_hermitian_4x4(g)
        if self.dmrs_variance:
            transfer = g @ inv
            desired = transfer.diagonal(dim1=-2, dim2=-1).real.clamp_min(0.0)
            power = (inv.real * transfer.real + inv.imag * transfer.imag).sum(-2).clamp_min(0.0)
            variance = desired * mse + (self.dmrs_variance * rank_count) * power
            out = desired.square() / torch.where(variance > 0.0, variance, 1.0)
        else:
            desired = (g.real * inv.real + g.imag * inv.imag).sum(-1).clamp_min(0.0)
            out = desired / mse
        if bad.any():
            out[bad] = self._sinr_from_gram_eigh(g[bad], rank_count)
        return out

    def _sinr_from_gram(self, r, count):
        """General 4x4 fallback preserving direct caller compatibility."""
        eye = self._eye4 if r.device.type == "cpu" else self._eye4.to(r.device)
        inverse, _ = torch.linalg.inv_ex(r + eye, check_errors=False)
        mse = inverse.diagonal(dim1=-2, dim2=-1).real
        if self.dmrs_variance:
            transfer = r @ inverse
            desired = transfer.diagonal(dim1=-2, dim2=-1).real.clamp_min(0.0)
            power = (inverse.real * transfer.real + inverse.imag * transfer.imag).sum(-2).clamp_min(0.0)
            variance = desired * mse + self.dmrs_variance * count * power
            return desired.square() / torch.where(variance > 0.0, variance, 1.0)
        desired = (r.real * inverse.real + r.imag * inverse.imag).sum(-1).clamp_min(0.0)
        return desired / mse

    def _select_group_directions_cached(self, group_users, group_bands):
        present = group_users >= 0
        safe_u = group_users.clip(min=0)
        if not np.all(~present | self._dirs_valid[safe_u, group_bands[:, None]]):
            return _select_group_directions(self.power[safe_u, group_bands[:, None]], present)
        directions = np.empty((len(group_bands), 8), dtype=np.intp)
        solo = group_users[:, 1] < 0
        if solo.any():
            directions[solo] = self.solo_dirs[group_users[solo, 0], group_bands[solo]]
        if not solo.all():
            m_idx = np.flatnonzero(~solo)
            u_m = group_users[m_idx]
            b_m = group_bands[m_idx]
            score = self.power[u_m[:, 0], b_m].astype(np.float64)
            score += self.power[u_m[:, 1], b_m]
            preferred = np.zeros_like(score, dtype=bool)
            r_m = np.arange(len(m_idx))[:, None]
            preferred[r_m, self.top4[u_m[:, 0], b_m]] = True
            preferred[r_m, self.top4[u_m[:, 1], b_m]] = True
            has2 = u_m[:, 2] >= 0
            if has2.any():
                i2 = np.flatnonzero(has2)
                score[i2] += self.power[u_m[i2, 2], b_m[i2]]
                preferred[i2[:, None], self.top4[u_m[i2, 2], b_m[i2]]] = True
                has3 = u_m[:, 3] >= 0
                if has3.any():
                    i3 = np.flatnonzero(has3)
                    score[i3] += self.power[u_m[i3, 3], b_m[i3]]
                    preferred[i3[:, None], self.top4[u_m[i3, 3], b_m[i3]]] = True
            score += 3. * preferred
            directions[m_idx] = np.argsort(-score, axis=-1, kind="stable")[:, :8]
        return directions

    def _prepare_group_queries(self, users, ranks, bands):
        users, ranks, bands = (np.asarray(a, dtype=int) for a in (users, ranks, bands))
        shape = (len(bands), 4)
        if users.shape != shape or ranks.shape != shape or bands.ndim != 1:
            raise ValueError("provide four candidate positions and one band per group")
        present = users >= 0
        counts = present.sum(1)
        layers = ranks.sum(1)
        n, b = self.last_report.shape
        if (np.any((users < -1) | (users >= n)) or np.any((bands < 0) | (bands >= b))
                or np.any((ranks > 0) != present) or np.any(ranks < 0)
                or np.any((counts < 1) | (layers > 4)) or (self.dmrs_symbols == 1 and np.any((counts > 1) & (ranks.max(1) > 2)))
                or np.any(~present[:, :1]) or np.any(np.diff(present.astype(int), axis=1) > 0)):
            raise ValueError("a group needs one to four distinct users and at most four layers")
        safe = users.clip(min=0)
        if (np.any(present & (self.serving[safe] != self.serving[users[:, :1]]))
                or np.any(present & (self.last_report[safe, bands[:, None]] < 0))
                or np.any((np.diff(users, axis=1) <= 0) & present[:, 1:])):
            raise ValueError("candidate users must be ordered, distinct, served by the same cell, and have released SRS")
        if not len(bands):
            return users, ranks, bands, safe, None, None, None, None
        if n + 1 <= 4096 and b <= 32768:
            u_off = (users + 1).astype(np.int64)
            keys = (((((u_off[:, 0] << 12) | u_off[:, 1]) << 12) | u_off[:, 2]) << 12
                    | u_off[:, 3]) << 15 | bands.astype(np.int64)
            _, unique_idx, inverse = np.unique(keys, return_index=True, return_inverse=True)
            group_users, group_bands = users[unique_idx], bands[unique_idx]
        else:
            unique, inverse = np.unique(np.column_stack((users, bands)), axis=0, return_inverse=True)
            group_users, group_bands = unique[:, :4], unique[:, 4]
        directions = self._select_group_directions_cached(group_users, group_bands)
        return users, ranks, bands, safe, group_users, group_bands, directions, inverse

    def _whiten_group_batch(self, users, ranks, bands, group_users, group_bands, group_directions, inv, chol_unique,
                            *, need_previous):
        rows, owners, layer = np.nonzero(np.arange(4) < ranks[..., None])
        start_stream = ranks.cumsum(1) - ranks
        stream = start_stream[rows, owners] + layer
        m = len(bands)
        u_count = len(group_bands)
        use_rank = self.rank_response is not None
        cur_bank = self.rank_response if use_rank else self.response
        prev_bank = (self.alternate_rank_response if use_rank else self.alternate_response) if need_previous else None

        raw_slot = _SLOT_TABLE[owners, ranks[rows, owners] - 1, layer]
        used_slots = np.unique(raw_slot)
        k = len(used_slots)
        if k > 0 and (u_count * k) < (m * 4):
            remap = np.empty(40, dtype=np.int64)
            remap[used_slots] = np.arange(k, dtype=np.int64)
            compact = remap[raw_slot]
            g_stream = inv[rows]
            u_users = np.broadcast_to(group_users[:, :1].clip(min=0), (u_count, k)).copy()
            u_layers = np.zeros((u_count, k), dtype=np.int64)
            u_rank_idx = np.zeros((u_count, k), dtype=np.int64)
            u_scales = np.zeros((u_count, k), dtype=np.float64)
            u_users[g_stream, compact] = users[rows, owners]
            u_layers[g_stream, compact] = layer
            u_rank_idx[g_stream, compact] = ranks[rows, owners] - 1
            u_scales[g_stream, compact] = ranks[rows, owners].astype(np.float64) ** -0.5
            stream_slot = np.full((m, 4), k, dtype=np.int64)
            stream_slot[rows, stream] = compact

            u_users_t = torch.from_numpy(u_users[:, :, None])
            g_bands_t = torch.from_numpy(np.ascontiguousarray(group_bands, dtype=np.int64))[:, None, None]
            g_dirs_t = torch.from_numpy(np.ascontiguousarray(group_directions, dtype=np.int64))[:, None]
            u_layers_t = torch.from_numpy(u_layers[:, :, None, None, None, None])
            u_scales_t = torch.from_numpy(u_scales[:, None, None])
            u_rank_t = torch.from_numpy(u_rank_idx[:, :, None]) if use_rank else None
            inv_t = torch.from_numpy(np.ascontiguousarray(inv, dtype=np.int64))
            slot_t = torch.from_numpy(stream_slot)

            def build_cols(bank):
                if use_rank:
                    cfr = bank[u_users_t, g_bands_t, u_rank_t, g_dirs_t]
                else:
                    cfr = bank[u_users_t, g_bands_t, g_dirs_t]
                cfr = torch.take_along_dim(cfr, u_layers_t, dim=-1).squeeze(-1)
                return cfr.permute(0, 3, 4, 2, 1).flatten(2, 3).to(torch.complex128) * u_scales_t

            if need_previous:
                cols_both = torch.cat((build_cols(cur_bank), build_cols(prev_bank)), dim=-1)
                w_both = chol_unique @ cols_both
                zero_col = w_both.new_zeros((u_count, 2, 16, 1))
                w_cur_pad = torch.cat((w_both[..., :k], zero_col), dim=-1).permute(0, 3, 1, 2)
                w_prev_pad = torch.cat((w_both[..., k:], zero_col), dim=-1).permute(0, 3, 1, 2)
                current = w_cur_pad[inv_t[:, None], slot_t].permute(0, 2, 3, 1).contiguous()
                previous = w_prev_pad[inv_t[:, None], slot_t].permute(0, 2, 3, 1).contiguous()
            else:
                w_cur = chol_unique @ build_cols(cur_bank)
                zero_col = w_cur.new_zeros((u_count, 2, 16, 1))
                w_cur_pad = torch.cat((w_cur, zero_col), dim=-1).permute(0, 3, 1, 2)
                current = w_cur_pad[inv_t[:, None], slot_t].permute(0, 2, 3, 1).contiguous()
                previous = None
            return current, previous, rows, owners, stream, layer

        stream_users = np.broadcast_to(users[:, :1], users.shape).copy()
        stream_users[rows, stream] = users[rows, owners]
        stream_layers = np.zeros_like(users, dtype=np.int64)
        stream_layers[rows, stream] = layer
        stream_rank_idx = np.zeros_like(users, dtype=np.int64)
        stream_rank_idx[rows, stream] = ranks[rows, owners] - 1
        scales = np.zeros(ranks.shape, dtype=np.float64)
        scales[rows, stream] = ranks[rows, owners].astype(np.float64) ** -0.5

        su_t = torch.from_numpy(np.ascontiguousarray(stream_users, dtype=np.int64))[:, :, None]
        b_t = torch.from_numpy(np.ascontiguousarray(bands, dtype=np.int64))[:, None, None]
        d_t = torch.from_numpy(np.ascontiguousarray(group_directions[inv], dtype=np.int64))[:, None]
        sl_t = torch.from_numpy(stream_layers[:, :, None, None, None, None])
        sc_t = torch.from_numpy(scales[:, None, None])
        sr_t = torch.from_numpy(stream_rank_idx[:, :, None]) if use_rank else None
        if u_count == m and np.array_equal(inv, np.arange(m)):
            chol = chol_unique
        else:
            chol = chol_unique[torch.from_numpy(np.ascontiguousarray(inv, dtype=np.int64))]

        def build_direct(bank):
            if use_rank:
                cfr = bank[su_t, b_t, sr_t, d_t]
            else:
                cfr = bank[su_t, b_t, d_t]
            cfr = torch.take_along_dim(cfr, sl_t, dim=-1).squeeze(-1)
            return cfr.permute(0, 3, 4, 2, 1).flatten(2, 3).to(torch.complex128) * sc_t

        if need_previous:
            cols_both = torch.cat((build_direct(cur_bank), build_direct(prev_bank)), dim=-1)
            w_both = chol @ cols_both
            current, previous = w_both[..., :4].contiguous(), w_both[..., 4:].contiguous()
        else:
            current = chol @ build_direct(cur_bank)
            previous = None
        return current, previous, rows, owners, stream, layer

    def _eval_states_3block(self, current, previous, sec_ranks, rows, owners, stream, *, state_weights=None):
        """Vectorized 3-block Gram assembly + batched closed-form/unrolled L=1..4 solves.

        When state_weights is None, returns [m, max_states, 2, 4] float64 log1p(sinr).
        When state_weights is [max_states, m] float64, returns [m, 2, 4] float64 mixed rate.
        """
        m = current.shape[0]
        layers_row = sec_ranks.sum(1)
        if not self.use_aging:
            out = torch.zeros((m, 2, 4), dtype=torch.float64)
            for l_cnt in (1, 2, 3, 4):
                idx_l = np.flatnonzero(layers_row == l_cnt)
                if not idx_l.size:
                    continue
                idx_t = torch.from_numpy(idx_l)
                cur_l = current[idx_t, :, :, :l_cnt]
                g_l = cur_l.mH @ cur_l
                sinr_l = self._sinr_from_gram_L(g_l, l_cnt)
                out[idx_t, :, :l_cnt] = sinr_l
            if state_weights is None:
                return torch.log1p(out)[:, None]
            return out

        stream_owner = np.zeros((m, 4), dtype=np.int64)
        stream_owner[rows, stream] = owners
        n_states_row = 1 << (sec_ranks > 0).sum(1)
        max_states = int(n_states_row.max())

        if state_weights is None:
            buf = torch.zeros((m, max_states, 2, 4), dtype=torch.float64)
        else:
            rate = torch.zeros((m, 2, 4), dtype=torch.float64)

        for l_cnt in (1, 2, 3, 4):
            idx_l = np.flatnonzero(layers_row == l_cnt)
            if not idx_l.size:
                continue
            k = len(idx_l)
            idx_t = torch.from_numpy(idx_l)
            cur_l = current[idx_t, :, :, :l_cnt]
            prv_l = previous[idx_t, :, :, :l_cnt]

            if l_cnt == 1:
                # 1-layer groups always have K=1 user and 2 states (0=cur, 1=prev).
                g_cc = (cur_l.real.square() + cur_l.imag.square()).sum(dim=2).squeeze(-1)  # [k, 2]
                g_pp = (prv_l.real.square() + prv_l.imag.square()).sum(dim=2).squeeze(-1)  # [k, 2]
                if self.dmrs_variance:
                    inv_scale = 1.0 / (1.0 + self.dmrs_variance)
                    g_cc = g_cc * inv_scale
                    g_pp = g_pp * inv_scale
                if state_weights is None:
                    buf[idx_t, 0, :, 0] = torch.log1p(g_cc)
                    buf[idx_t, 1, :, 0] = torch.log1p(g_pp)
                else:
                    w0 = torch.from_numpy(state_weights[0, idx_l])[:, None]
                    w1 = torch.from_numpy(state_weights[1, idx_l])[:, None]
                    rate[idx_t, :, 0] = w0 * torch.log1p(g_cc) + w1 * torch.log1p(g_pp)
                continue

            g_cc = cur_l.mH @ cur_l  # [k, 2, L, L]
            g_pp = prv_l.mH @ prv_l  # [k, 2, L, L]
            g_cp = cur_l.mH @ prv_l  # [k, 2, L, L]
            g_pc = g_cp.mH

            n_st_l = n_states_row[idx_l]
            if state_weights is None:
                r_rep = np.repeat(np.arange(k, dtype=np.int64), n_st_l)
                # Build 0..n_st_i-1 per row without Python loop
                offsets = np.cumsum(n_st_l) - n_st_l
                s_rep = np.arange(len(r_rep), dtype=np.int64) - np.repeat(offsets, n_st_l)
            else:
                # Only evaluate states with strictly positive mixing weight!
                w_sub = state_weights[:max_states, idx_l]  # [max_states, k]
                s_idx, r_idx = np.nonzero(w_sub > 0.0)
                if not len(r_idx):
                    continue
                r_rep = r_idx.astype(np.int64, copy=False)
                s_rep = s_idx.astype(np.int64, copy=False)

            owners_l = stream_owner[idx_l, :l_cnt]  # [k, L]
            old_stream = _OLDER_4[s_rep[:, None], owners_l[r_rep]]  # [S, L] bool
            r_t = torch.from_numpy(r_rep)
            old_t = torch.from_numpy(old_stream)
            ro = old_t[:, None, :, None]
            co = old_t[:, None, None, :]
            g_all = torch.where(
                ro,
                torch.where(co, g_pp[r_t], g_pc[r_t]),
                torch.where(co, g_cp[r_t], g_cc[r_t]),
            )
            sinr_all = self._sinr_from_gram_L(g_all, l_cnt)  # [S, 2, L]
            log_all = torch.log1p(sinr_all)

            if state_weights is None:
                buf[idx_t[r_t], torch.from_numpy(s_rep), :, :l_cnt] = log_all
            else:
                w_act = torch.from_numpy(state_weights[s_rep, idx_l[r_rep]])[:, None, None]
                r_acc = torch.zeros((k, 2, l_cnt), dtype=torch.float64)
                r_acc.index_add_(0, r_t, w_act * log_all)
                rate[idx_t, :, :l_cnt] = r_acc

        return buf if state_weights is None else rate

    @torch.inference_mode()
    def evaluate_groups(self, users, ranks, bands):
        """Forecast up to four streams, using -1/0 for unused user/rank slots."""
        users, ranks, bands, safe, group_users, group_bands, directions, inverse = self._prepare_group_queries(
            users, ranks, bands)
        result = np.zeros((*users.shape, 2, 4), dtype=np.float32)
        if not len(bands):
            return result
        for start in range(0, len(bands), 512):
            end = min(start + 512, len(bands))
            section = slice(start, end)
            ids, inv = np.unique(inverse[section], return_inverse=True)
            chol_unique, used_dirs = self._get_whiten_cpu(
                self.serving[group_users[ids, 0]], group_bands[ids], directions[ids])
            values, rows, owners, stream, layer = self._forecast_group_batch(
                safe[section], ranks[section], bands[section],
                group_users[ids], group_bands[ids], used_dirs, inv, chol_unique)
            result[rows + start, owners, :, layer] = values[rows, :, stream]
        return result

    def _forecast_group_batch(self, users, ranks, bands, group_users, group_bands, group_directions, inv, chol_unique):
        current, previous, rows, owners, stream, layer = self._whiten_group_batch(
            users, ranks, bands, group_users, group_bands, group_directions, inv, chol_unique,
            need_previous=self.use_aging)
        if not self.use_aging:
            values = self._eval_states_3block(current, None, ranks, rows, owners, stream, state_weights=True)
        else:
            weights = np.where(ranks > 0, self.coherence[users, bands[:, None]], 1.)
            states = 1 << int((ranks > 0).sum(1).max())
            state_weights = np.where(
                _OLDER_4[:states, None, :], 1. - weights[None, :, :], weights[None, :, :]).prod(axis=2)
            rate = self._eval_states_3block(
                current, previous, ranks, rows, owners, stream, state_weights=state_weights)
            values = torch.expm1(rate)
        return values.float().numpy(), rows, owners, stream, layer

    @torch.inference_mode()
    def evaluate_group_states(self, users, ranks, bands):
        """Return per-group float64 log1p(sinr) arrays of shape [2^K, 2, 4] (stream layout)."""
        users, ranks, bands, safe, group_users, group_bands, directions, inverse = self._prepare_group_queries(
            users, ranks, bands)
        if not len(bands):
            return []
        out = []
        for start in range(0, len(bands), 512):
            end = min(start + 512, len(bands))
            section = slice(start, end)
            ids, inv = np.unique(inverse[section], return_inverse=True)
            chol_unique, used_dirs = self._get_whiten_cpu(
                self.serving[group_users[ids, 0]], group_bands[ids], directions[ids])
            sec_users = safe[section]
            sec_ranks = ranks[section]
            sec_bands = bands[section]
            current, previous, rows, owners, stream, _ = self._whiten_group_batch(
                sec_users, sec_ranks, sec_bands,
                group_users[ids], group_bands[ids], used_dirs, inv, chol_unique,
                need_previous=self.use_aging)
            buf = self._eval_states_3block(
                current, previous, sec_ranks, rows, owners, stream, state_weights=None).numpy()
            if not self.use_aging:
                for i in range(len(sec_bands)):
                    out.append(buf[i, :1].copy())
            else:
                n_states_row = 1 << (sec_ranks > 0).sum(1)
                for i in range(len(sec_bands)):
                    out.append(buf[i, :int(n_states_row[i])].copy())
        return out

    @torch.inference_mode()
    def mix_group_rates(self, rates):
        """Convert float64 mixed log1p-SINR rates to float32 linear SINR on CPU."""
        return np.expm1(np.asarray(rates, dtype=np.float64)).astype(np.float32)

    def _evaluate_chunk_svd(self, u, v, b, use_pair, used_dirs, chol):
        """Evaluate all modes & aging states for a rank-independent (SVD) chunk on CPU."""
        u_t = torch.from_numpy(np.ascontiguousarray(u, dtype=np.int64))[:, None]
        b_t = torch.from_numpy(np.ascontiguousarray(b, dtype=np.int64))[:, None]
        d_t = torch.from_numpy(np.ascontiguousarray(used_dirs, dtype=np.int64))
        k = len(u)

        if not use_pair:
            cur = self.response[u_t, b_t, d_t].permute(0, 2, 3, 1, 4).flatten(2, 3).to(torch.complex128)
            if self.use_aging:
                prv = self.alternate_response[u_t, b_t, d_t].permute(0, 2, 3, 1, 4).flatten(2, 3).to(torch.complex128)
                w_both = chol @ torch.cat((cur, prv), dim=-1)
                wc, wp = w_both[..., :4], w_both[..., 4:]
                g_base = torch.stack((wc.mH @ wc, wp.mH @ wp), dim=1)  # [k, 2, 2, 4, 4]
                n_st = 2
            else:
                wc = chol @ cur
                g_base = (wc.mH @ wc)[:, None]  # [k, 1, 2, 4, 4]
                n_st = 1
            out = np.zeros((k, n_st, 4, 2, 4), dtype=np.float32)
            out[:, :, 0, :, :1] = self._sinr_from_gram_L(g_base[..., :1, :1], 1).float().numpy()
            out[:, :, 1, :, :2] = self._sinr_from_gram_L(g_base[..., :2, :2] * 0.5, 2).float().numpy()
            out[:, :, 2, :, :3] = self._sinr_from_gram_L(g_base[..., :3, :3] * (1.0 / 3.0), 3).float().numpy()
            out[:, :, 3, :, :4] = self._sinr_from_gram_L(g_base * 0.25, 4).float().numpy()
            return out

        v_t = torch.from_numpy(np.ascontiguousarray(v, dtype=np.int64))[:, None]
        uc = self.response[u_t, b_t, d_t][..., :2].permute(0, 2, 3, 1, 4).flatten(2, 3).to(torch.complex128)
        vc = self.response[v_t, b_t, d_t][..., :2].permute(0, 2, 3, 1, 4).flatten(2, 3).to(torch.complex128)
        if self.use_aging:
            up = self.alternate_response[u_t, b_t, d_t][..., :2].permute(
                0, 2, 3, 1, 4).flatten(2, 3).to(torch.complex128)
            vp = self.alternate_response[v_t, b_t, d_t][..., :2].permute(
                0, 2, 3, 1, 4).flatten(2, 3).to(torch.complex128)
            w8 = chol @ torch.cat((uc, vc, up, vp), dim=-1)
            g8 = w8.mH @ w8  # [k, 2, 8, 8]
            g_st = g8[:, :, _PAIR_STATE_IDX_8[:, :, None], _PAIR_STATE_IDX_8[:, None, :]].permute(0, 2, 1, 3, 4)
            n_st = 4
        else:
            w4 = chol @ torch.cat((uc, vc), dim=-1)
            g_st = (w4.mH @ w4)[:, None]  # [k, 1, 2, 4, 4]
            n_st = 1
        out = np.zeros((k, n_st, 4, 2, 2, 4), dtype=np.float32)
        s11 = self._sinr_from_gram_L(g_st[..., _IDX_11[:, None], _IDX_11[None, :]], 2).float().numpy()
        out[:, :, 0, 0, :, 0] = s11[..., 0]
        out[:, :, 0, 1, :, 0] = s11[..., 1]
        s12 = self._sinr_from_gram_L(g_st[..., _IDX_12[:, None], _IDX_12[None, :]] * _NORM_12, 3).float().numpy()
        out[:, :, 1, 0, :, 0] = s12[..., 0]
        out[:, :, 1, 1, :, :2] = s12[..., 1:3]
        s21 = self._sinr_from_gram_L(g_st[..., _IDX_21[:, None], _IDX_21[None, :]] * _NORM_21, 3).float().numpy()
        out[:, :, 2, 0, :, :2] = s21[..., 0:2]
        out[:, :, 2, 1, :, 0] = s21[..., 2]
        s22 = self._sinr_from_gram_L(g_st * 0.5, 4).float().numpy()
        out[:, :, 3, 0, :, :2] = s22[..., 0:2]
        out[:, :, 3, 1, :, :2] = s22[..., 2:4]
        return out

    def _evaluate_chunk_rank(self, u, v, b, use_pair, used_dirs, chol):
        """Evaluate all modes & aging states for a per-rank codebook chunk on CPU."""
        u_t = torch.from_numpy(np.ascontiguousarray(u, dtype=np.int64))[:, None]
        b_t = torch.from_numpy(np.ascontiguousarray(b, dtype=np.int64))[:, None]
        d_t = torch.from_numpy(np.ascontiguousarray(used_dirs, dtype=np.int64))
        k = len(u)

        if not use_pair:
            def pack_solo(bank):
                # bank[u, b, r, d]: gather r=0..3 -> [k, 4, 8, 2, 2, 4]
                raw = bank[u_t[:, :, None], b_t[:, :, None],
                           torch.arange(4)[None, :, None], d_t[:, None]]
                # [k, 4_r, 2_f, 16_p, 4_l]
                cols = raw.permute(0, 1, 3, 4, 2, 5).flatten(3, 4).to(torch.complex128)
                return torch.cat((cols[:, 0, :, :, :1], cols[:, 1, :, :, :2],
                                  cols[:, 2, :, :, :3], cols[:, 3, :, :, :4]), dim=-1)  # [k, 2, 16, 10]

            cur = pack_solo(self.rank_response)
            if self.use_aging:
                prv = pack_solo(self.alternate_rank_response)
                w_both = chol @ torch.cat((cur, prv), dim=-1)
                wc, wp = w_both[..., :10], w_both[..., 10:]
                n_st = 2
                w_st = torch.stack((wc, wp), dim=1)  # [k, 2_st, 2_f, 16, 10]
            else:
                w_st = (chol @ cur)[:, None]
                n_st = 1
            out = np.zeros((k, n_st, 4, 2, 4), dtype=np.float32)
            w1 = w_st[..., 0:1]
            out[:, :, 0, :, :1] = self._sinr_from_gram_L(w1.mH @ w1, 1).float().numpy()
            w2 = w_st[..., 1:3]
            out[:, :, 1, :, :2] = self._sinr_from_gram_L((w2.mH @ w2) * 0.5, 2).float().numpy()
            w3 = w_st[..., 3:6]
            out[:, :, 2, :, :3] = self._sinr_from_gram_L((w3.mH @ w3) * (1.0 / 3.0), 3).float().numpy()
            w4 = w_st[..., 6:10]
            out[:, :, 3, :, :4] = self._sinr_from_gram_L((w4.mH @ w4) * 0.25, 4).float().numpy()
            return out

        v_t = torch.from_numpy(np.ascontiguousarray(v, dtype=np.int64))[:, None]
        r01 = torch.tensor([0, 1], dtype=torch.long)[None, :, None]

        def pack_ue(bank, ue_t):
            raw = bank[ue_t[:, :, None], b_t[:, :, None], r01, d_t[:, None]]
            cols = raw.permute(0, 1, 3, 4, 2, 5).flatten(3, 4).to(torch.complex128)  # [k, 2_r, 2_f, 16, 4]
            return torch.cat((cols[:, 0, :, :, :1], cols[:, 1, :, :, :2]), dim=-1)  # [k, 2_f, 16, 3]

        uc = pack_ue(self.rank_response, u_t)
        vc = pack_ue(self.rank_response, v_t)
        if self.use_aging:
            up = pack_ue(self.alternate_rank_response, u_t)
            vp = pack_ue(self.alternate_rank_response, v_t)
            w12 = chol @ torch.cat((uc, vc, up, vp), dim=-1)
            g_all = w12.mH @ w12  # [k, 2_f, 12, 12]
            n_st = 4
            s_slice = slice(None)
        else:
            w6 = chol @ torch.cat((uc, vc), dim=-1)
            g_all = w6.mH @ w6  # [k, 2_f, 6, 6]
            n_st = 1
            s_slice = slice(0, 1)

        out = np.zeros((k, n_st, 4, 2, 2, 4), dtype=np.float32)
        i11 = _CB_PAIR_11[s_slice]
        g11 = g_all[:, :, i11[:, :, None], i11[:, None, :]].permute(0, 2, 1, 3, 4)
        s11 = self._sinr_from_gram_L(g11, 2).float().numpy()
        out[:, :, 0, 0, :, 0] = s11[..., 0]
        out[:, :, 0, 1, :, 0] = s11[..., 1]

        i12 = _CB_PAIR_12[s_slice]
        g12 = g_all[:, :, i12[:, :, None], i12[:, None, :]].permute(0, 2, 1, 3, 4) * _NORM_12
        s12 = self._sinr_from_gram_L(g12, 3).float().numpy()
        out[:, :, 1, 0, :, 0] = s12[..., 0]
        out[:, :, 1, 1, :, :2] = s12[..., 1:3]

        i21 = _CB_PAIR_21[s_slice]
        g21 = g_all[:, :, i21[:, :, None], i21[:, None, :]].permute(0, 2, 1, 3, 4) * _NORM_21
        s21 = self._sinr_from_gram_L(g21, 3).float().numpy()
        out[:, :, 2, 0, :, :2] = s21[..., 0:2]
        out[:, :, 2, 1, :, 0] = s21[..., 2]

        i22 = _CB_PAIR_22[s_slice]
        g22 = g_all[:, :, i22[:, :, None], i22[:, None, :]].permute(0, 2, 1, 3, 4) * 0.5
        s22 = self._sinr_from_gram_L(g22, 4).float().numpy()
        out[:, :, 3, 0, :, :2] = s22[..., 0:2]
        out[:, :, 3, 1, :, :2] = s22[..., 2:4]
        return out

    @torch.inference_mode()
    def evaluate(self, users, partners, bands, *, return_states=False):
        """Return linear SINR [group,4 rank modes,2 users,2 frequencies,4 layers].

        partner=-1 indicates a solo grant with modes rank 1,2,3,4. Pair modes
        are (1,1), (1,2), (2,1), (2,2) in that order. Padding is exactly zero.
        """
        users, partners, bands = (np.asarray(a, dtype=int) for a in (users, partners, bands))
        if users.ndim != 1 or users.shape != partners.shape or users.shape != bands.shape:
            raise ValueError("candidate user, partner and band vectors must match")
        n, b = self.last_report.shape
        paired = partners >= 0
        if (np.any((users < 0) | (users >= n) | (partners < -1) | (partners >= n))
                or np.any((bands < 0) | (bands >= b))):
            raise ValueError("invalid candidate identity or band")
        if (np.any(users == partners) or np.any(self.serving[users[paired]] != self.serving[partners[paired]])
                or np.any(self.last_report[users, bands] < 0) or np.any(self.last_report[partners[paired], bands[paired]] < 0)):
            raise ValueError("candidate requires released SRS reports and distinct same-sector users")
        states = 4 if self.use_aging else 1
        result = np.zeros((len(users), states, 4, 2, 2, 4), dtype=np.float32)
        if len(users):
            use_rank = self.rank_response is not None
            chunk_fn = self._evaluate_chunk_rank if use_rank else self._evaluate_chunk_svd
            for use_pair in (False, True):
                indices = np.flatnonzero(paired == use_pair)
                n_st = states if use_pair else min(states, 2)
                for start in range(0, len(indices), 512):
                    idx = indices[start:start + 512]
                    u, v, bb = users[idx], partners[idx], bands[idx]
                    if not use_pair and self._dirs_valid[u, bb].all():
                        directions = self.solo_dirs[u, bb]
                    elif use_pair and self._dirs_valid[u, bb].all() and self._dirs_valid[v, bb].all():
                        score = self.power[u, bb].astype(np.float64)
                        score += self.power[v, bb]
                        preferred = np.zeros_like(score, dtype=bool)
                        r_p = np.arange(len(u))[:, None]
                        preferred[r_p, self.top4[u, bb]] = True
                        preferred[r_p, self.top4[v, bb]] = True
                        score += 3. * preferred
                        directions = np.argsort(-score, axis=-1, kind="stable")[:, :8]
                    else:
                        directions = select_directions(self.power[u, bb], self.power[v, bb] if use_pair else None)
                    chol, used_dirs = self._get_whiten_cpu(self.serving[u], bb, directions)
                    vals = chunk_fn(u, v, bb, use_pair, used_dirs, chol)
                    if use_pair:
                        result[idx, :n_st] = vals
                    else:
                        result[idx, :n_st, :, 0] = vals
        if not self.use_aging:
            return result[:, 0]
        log_rates = np.log1p(result)
        return log_rates if return_states else self.mix(log_rates, users, partners, bands)

    def mix(self, log_rates, users, partners, bands):
        """Interpolate per-layer spectral efficiency, preserving joint MMSE reception.

        Each UE's current observation has power correlation rho². The
        complementary weight goes to a proxy for a decorrelated response in
        the same transmit basis. A pair uses separate weights for its UEs.
        """
        tail = (slice(None),) + (None,) * 4
        a = (1. - self.coherence[users, bands])[tail]
        b = np.where(partners >= 0, 1. - self.coherence[partners.clip(min=0), bands], 0.)[tail]
        fresh_peer = (1. - a) * log_rates[:, 0] + a * log_rates[:, 1]
        old_peer = (1. - a) * log_rates[:, 2] + a * log_rates[:, 3]
        return np.expm1((1. - b) * fresh_peer + b * old_peer)
