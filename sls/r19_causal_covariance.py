"""Predict PUSCH interference from completed, beam-resolved PUSCH DM-RS observations."""
import atexit
from concurrent.futures import ThreadPoolExecutor
import itertools
import math
import sys
import threading
import weakref

import numpy as np
import torch

from .r19_array import rx_panel


_DIRECTIONS = 128
_PORTS = 2 * _DIRECTIONS
_DIR_SHIFTS = np.arange(8, dtype=np.int64) * 7
_OFFDIAG_MASK = ~torch.eye(16, dtype=torch.bool)
_COV_VERSION_COUNTER = itertools.count(1)
_COV_SOURCE_COUNTER = itertools.count(1)
_EIGH_POOLS = {}
_EIGH_POOL_LOCK = threading.Lock()


def _next_cov_version():
    return next(_COV_VERSION_COUNTER)


def _get_eigh_pool(workers):
    with _EIGH_POOL_LOCK:
        pool = _EIGH_POOLS.get(workers)
        if pool is None:
            pool = ThreadPoolExecutor(max_workers=workers)
            _EIGH_POOLS[workers] = pool
        return pool


def _shutdown_eigh_pool():
    with _EIGH_POOL_LOCK:
        pools = list(_EIGH_POOLS.values())
        _EIGH_POOLS.clear()
    for pool in pools:
        pool.shutdown(wait=False)


atexit.register(_shutdown_eigh_pool)


def _eigh_cpu_parallel(hermitian):
    """Run batched 16x16 complex128 eigh on CPU across torch.get_num_threads() workers."""
    m = hermitian.shape[0]
    nt = max(1, int(torch.get_num_threads()))
    if nt <= 1 or m < 32:
        return torch.linalg.eigh(hermitian)
    n_workers = min(nt, m // 16)
    if n_workers <= 1:
        return torch.linalg.eigh(hermitian)
    pool = _get_eigh_pool(nt)
    chunks = torch.chunk(hermitian, n_workers, dim=0)
    results = list(pool.map(torch.linalg.eigh, chunks))
    values = torch.cat([r[0] for r in results], dim=0)
    vectors = torch.cat([r[1] for r in results], dim=0)
    return values, vectors


def _make_whiten_chunk(blocks):
    chol, _ = torch.linalg.cholesky_ex(blocks)
    eye = torch.eye(16, dtype=torch.complex128).expand_as(chol)
    return torch.linalg.solve_triangular(chol, eye, upper=False)


def _whiten_cpu_parallel(blocks):
    """Compute batched 16x16 complex128 L^{-1} on CPU across torch.get_num_threads() workers."""
    m = blocks.shape[0]
    nt = max(1, int(torch.get_num_threads()))
    if nt <= 1 or m < 32:
        return _make_whiten_chunk(blocks)
    n_workers = min(nt, m // 16)
    if n_workers <= 1:
        return _make_whiten_chunk(blocks)
    pool = _get_eigh_pool(nt)
    chunks = torch.chunk(blocks, n_workers, dim=0)
    return torch.cat(list(pool.map(_make_whiten_chunk, chunks)), dim=0)


def _as_int64_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().to(device="cpu", dtype=torch.long).numpy()
    return np.asarray(x, dtype=np.int64)


def _port_indices(directions, num_directions=_DIRECTIONS):
    # The production receiver returns all eight selected DFT directions for
    # polarization zero, followed by the same directions for polarization one.
    return torch.cat((directions, directions + num_directions), dim=-1)


def _matrix_indices(group, ports, num_ports=_PORTS):
    return ((group[:, None, None] * num_ports + ports[:, :, None]) * num_ports
            + ports[:, None, :])


class FrozenMuCovariance:
    def __init__(self, cells, bands, excess, exposure, prior_power, device, *, cb_version=None, source_id=None,
                 num_rx_ant=256):
        rows, cols, _ = rx_panel(num_rx_ant)
        self.cells = cells
        self.bands = bands
        self.num_rx_ant = int(num_rx_ant)
        self.num_directions = rows * cols
        self.excess = excess
        self.exposure = exposure
        self.prior_power = prior_power
        self.device = torch.device(device)
        self._thermal_cpu = torch.eye(16, dtype=torch.complex128)
        self._thermal_dev = None
        self.cb_version = (None if cb_version is None
                           else np.asarray(cb_version, dtype=np.int64).copy())
        self.source_id = source_id
        self._cache = {}
        self._cache_buf = None
        self._chol_buf = None
        self._chol_valid = None
        self._whiten_buf = None
        self._whiten_valid = None
        self._cache_size = 0
        self._pack_single_int = (cells * bands) <= 128 and self.num_directions <= 128

    @property
    def thermal(self):
        if self.device.type == "cpu":
            return self._thermal_cpu
        if self._thermal_dev is None:
            self._thermal_dev = torch.eye(16, device=self.device, dtype=torch.complex128)
        return self._thermal_dev

    def _compute_blocks_cpu(self, group_np, dirs_np):
        group = torch.from_numpy(np.ascontiguousarray(group_np, dtype=np.int64))
        dirs = torch.from_numpy(np.ascontiguousarray(dirs_np, dtype=np.int64))
        ports = _port_indices(dirs, self.num_directions)
        idx = _matrix_indices(group, ports, self.num_rx_ant)
        matrix = self.excess[idx].permute(0, 3, 1, 2)
        mass = self.exposure[idx]
        matrix = matrix / (1.0 + mass[:, None])
        diagonal = matrix.diagonal(dim1=-2, dim2=-1)
        diagonal_mass = mass.diagonal(dim1=-2, dim2=-1)[:, None]
        power = (diagonal.real + self.prior_power[group, :, None] / (1.0 + diagonal_mass)).clamp_min(0.0)
        diagonal.copy_(power)

        # Pairwise exposure can make a partially observed covariance indefinite.
        # Project the excess once at forecast time, preserving fitted diagonal powers.
        # Blocks with zero off-diagonal exposure are already nonnegative diagonal.
        has_offdiag = (mass[:, _OFFDIAG_MASK] > 0.0).any(dim=-1)
        n = len(group_np)
        out = self._thermal_cpu.expand(n, 2, 16, 16).clone()
        if not has_offdiag.all():
            diag_idx = torch.nonzero(~has_offdiag, as_tuple=False).squeeze(-1)
            out.diagonal(dim1=-2, dim2=-1)[diag_idx] += power[diag_idx].to(torch.float64)
        if has_offdiag.any():
            if has_offdiag.all():
                host = matrix.to(dtype=torch.complex128)
                p64 = power.to(torch.float64)
                herm = ((host + host.mH) * 0.5).reshape(-1, 16, 16)
                values, vectors = _eigh_cpu_parallel(herm)
                psd = ((vectors * values.clamp_min(0.0).unsqueeze(-2)) @ vectors.mH).reshape(n, 2, 16, 16)
                scale = (p64 / psd.diagonal(dim1=-2, dim2=-1).real.clamp_min(1e-20)).sqrt()
                out = self._thermal_cpu + psd * (scale.unsqueeze(-1) * scale.unsqueeze(-2))
            else:
                act_idx = torch.nonzero(has_offdiag, as_tuple=False).squeeze(-1)
                host = matrix[act_idx].to(dtype=torch.complex128)
                p64 = power[act_idx].to(torch.float64)
                k = len(act_idx)
                herm = ((host + host.mH) * 0.5).reshape(-1, 16, 16)
                values, vectors = _eigh_cpu_parallel(herm)
                psd = ((vectors * values.clamp_min(0.0).unsqueeze(-2)) @ vectors.mH).reshape(k, 2, 16, 16)
                scale = (p64 / psd.diagonal(dim1=-2, dim2=-1).real.clamp_min(1e-20)).sqrt()
                out[act_idx] = self._thermal_cpu + psd * (scale.unsqueeze(-1) * scale.unsqueeze(-2))
        return out

    def _ensure_canon_slots(self, group_np, sorted_dirs_np):
        """Populate canonical (sorted-direction) cache on CPU and return int64 slot array."""
        n = len(group_np)
        if self.num_directions <= 128:
            dir_key = (sorted_dirs_np << _DIR_SHIFTS).sum(axis=1)
            if self._pack_single_int:
                keys = ((group_np << 56) | dir_key).tolist()
            else:
                keys = list(zip(group_np.tolist(), dir_key.tolist()))
        else:
            keys = list(zip(group_np.tolist(), map(tuple, sorted_dirs_np.tolist())))

        cache = self._cache
        slots = np.empty(n, dtype=np.int64)
        miss_pos = []
        miss_keys = []
        miss_seen = {}
        for i, key in enumerate(keys):
            slot = cache.get(key)
            if slot is not None:
                slots[i] = slot
            else:
                local = miss_seen.get(key)
                if local is None:
                    local = len(miss_pos)
                    miss_seen[key] = local
                    miss_pos.append(i)
                    miss_keys.append(key)
                slots[i] = -1 - local

        n_miss = len(miss_pos)
        if n_miss:
            pos_arr = np.asarray(miss_pos, dtype=np.int64)
            # Keep snapshot cache buffers in normal mode so mixed callers
            # (inside and outside torch.inference_mode) share one snapshot safely.
            with torch.inference_mode(False), torch.no_grad():
                computed = self._compute_blocks_cpu(group_np[pos_arr], sorted_dirs_np[pos_arr])
                start = self._cache_size
                end = start + n_miss
                if self._cache_buf is None or end > self._cache_buf.shape[0]:
                    new_cap = max(64, end) if self._cache_buf is None else max(end, self._cache_buf.shape[0] * 2)
                    new_buf = torch.empty((new_cap, 2, 16, 16), dtype=torch.complex128)
                    if start:
                        new_buf[:start].copy_(self._cache_buf[:start])
                    self._cache_buf = new_buf
                    if self._chol_buf is not None:
                        new_chol = torch.empty((new_cap, 2, 16, 16), dtype=torch.complex128)
                        new_valid = np.zeros(new_cap, dtype=bool)
                        if start:
                            new_chol[:start].copy_(self._chol_buf[:start])
                            new_valid[:start] = self._chol_valid[:start]
                        self._chol_buf = new_chol
                        self._chol_valid = new_valid
                    if self._whiten_buf is not None:
                        new_wh = torch.empty((new_cap, 2, 16, 16), dtype=torch.complex128)
                        new_wv = np.zeros(new_cap, dtype=bool)
                        if start:
                            new_wh[:start].copy_(self._whiten_buf[:start])
                            new_wv[:start] = self._whiten_valid[:start]
                        self._whiten_buf = new_wh
                        self._whiten_valid = new_wv
                self._cache_buf[start:end].copy_(computed)
                if self._chol_valid is not None:
                    self._chol_valid[start:end] = False
                if self._whiten_valid is not None:
                    self._whiten_valid[start:end] = False
                self._cache_size = end
            for local, key in enumerate(miss_keys):
                cache[key] = start + local
            neg = slots < 0
            slots[neg] = start + (-1 - slots[neg])
        return slots

    def _lookup_cholesky_cpu(self, cells, bands, sorted_dirs):
        """Return CPU complex128 Cholesky factor L [n, 2, 16, 16] for pre-sorted directions."""
        cells_np = _as_int64_cpu(cells)
        bands_np = _as_int64_cpu(bands)
        dirs_np = _as_int64_cpu(sorted_dirs)
        n = len(cells_np)
        if self.excess is None:
            return self._thermal_cpu.expand(n, 2, 16, 16)
        if n == 0:
            return torch.empty((0, 2, 16, 16), dtype=torch.complex128)
        group_np = cells_np * self.bands + bands_np
        slots = self._ensure_canon_slots(group_np, dirs_np)
        if self._chol_buf is None:
            cap = self._cache_buf.shape[0]
            with torch.inference_mode(False), torch.no_grad():
                self._chol_buf = torch.empty((cap, 2, 16, 16), dtype=torch.complex128)
            self._chol_valid = np.zeros(cap, dtype=bool)
        need = ~self._chol_valid[slots]
        if need.any():
            u_slots = np.unique(slots[need])
            with torch.inference_mode(False), torch.no_grad():
                u_t = torch.from_numpy(u_slots)
                chol, _ = torch.linalg.cholesky_ex(self._cache_buf[u_t])
                self._chol_buf[u_t] = chol
            self._chol_valid[u_slots] = True
        return self._chol_buf[torch.from_numpy(slots)]

    def _lookup_whiten_cpu(self, cells, bands, sorted_dirs):
        """Return CPU complex128 whitening matrix L^{-1} [n, 2, 16, 16] for pre-sorted directions."""
        cells_np = _as_int64_cpu(cells)
        bands_np = _as_int64_cpu(bands)
        dirs_np = _as_int64_cpu(sorted_dirs)
        n = len(cells_np)
        if self.excess is None:
            return self._thermal_cpu.expand(n, 2, 16, 16)
        if n == 0:
            return torch.empty((0, 2, 16, 16), dtype=torch.complex128)
        group_np = cells_np * self.bands + bands_np
        slots = self._ensure_canon_slots(group_np, dirs_np)
        if self._whiten_buf is None:
            cap = self._cache_buf.shape[0]
            with torch.inference_mode(False), torch.no_grad():
                self._whiten_buf = torch.empty((cap, 2, 16, 16), dtype=torch.complex128)
            self._whiten_valid = np.zeros(cap, dtype=bool)
        need = ~self._whiten_valid[slots]
        if need.any():
            u_slots = np.unique(slots[need])
            with torch.inference_mode(False), torch.no_grad():
                u_t = torch.from_numpy(u_slots)
                blocks = self._cache_buf[u_t].reshape(-1, 16, 16)
                w_inv = _whiten_cpu_parallel(blocks).reshape(len(u_slots), 2, 16, 16)
                self._whiten_buf[u_t] = w_inv
            self._whiten_valid[u_slots] = True
        return self._whiten_buf[torch.from_numpy(slots)]

    def _lookup_unchecked(self, cells, bands, directions):
        """Return [group, frequency, 16, 16] on self.device for pre-validated arrays."""
        cells_np = _as_int64_cpu(cells)
        bands_np = _as_int64_cpu(bands)
        dirs_np = _as_int64_cpu(directions)
        n = len(cells_np)
        if self.excess is None:
            return self.thermal.expand(n, 2, 16, 16)
        if n == 0:
            return torch.empty((0, 2, 16, 16), device=self.device, dtype=torch.complex128)
        group_np = cells_np * self.bands + bands_np
        already_sorted = bool(np.all(dirs_np[:, :-1] < dirs_np[:, 1:]))
        if already_sorted:
            slots = self._ensure_canon_slots(group_np, dirs_np)
            out = self._cache_buf[torch.from_numpy(slots)]
        else:
            order = np.argsort(dirs_np, axis=-1)
            s_dirs = np.take_along_axis(dirs_np, order, axis=-1)
            slots = self._ensure_canon_slots(group_np, s_dirs)
            canon = self._cache_buf[torch.from_numpy(slots)]
            inv_order = np.argsort(order, axis=-1)
            p_idx = np.concatenate((inv_order, inv_order + 8), axis=-1)
            p_t = torch.from_numpy(p_idx)
            row_t = torch.arange(n)[:, None, None, None]
            freq_t = torch.arange(2)[None, :, None, None]
            out = canon[row_t, freq_t, p_t[:, None, :, None], p_t[:, None, None, :]]
        return out.to(self.device) if self.device.type != "cpu" else out

    def lookup(self, cells, bands, directions, *, validate=True):
        """Return [group, frequency, 16, 16] in each candidate's ordered DFT basis."""
        cells_np = _as_int64_cpu(cells)
        bands_np = _as_int64_cpu(bands)
        dirs_np = _as_int64_cpu(directions)
        if validate:
            if cells_np.ndim != 1 or bands_np.shape != cells_np.shape or dirs_np.shape != (len(cells_np), 8):
                raise ValueError("Pass one cell, band and eight receive directions per candidate")
            if (np.any((cells_np < 0) | (cells_np >= self.cells))
                    or np.any((bands_np < 0) | (bands_np >= self.bands))
                    or np.any((dirs_np < 0) | (dirs_np >= self.num_directions))
                    or np.any(np.diff(np.sort(dirs_np, axis=-1), axis=-1) == 0)):
                raise ValueError("Expected valid cell and band indices and distinct receive directions")
        return self._lookup_unchecked(cells_np, bands_np, dirs_np)


def _strict_int_value(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _strict_int_array(values, name: str) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        if values.dtype == torch.bool or values.is_floating_point() or values.is_complex():
            raise ValueError(f"{name} must contain integers")
        return values.detach().cpu().numpy().astype(np.int64, copy=False)
    if isinstance(values, (bool, np.bool_)):
        raise ValueError(f"{name} must contain integers")
    raw = np.asarray(values)
    if raw.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integers")
    return raw.astype(np.int64, copy=False)


class CausalMuCovariance:
    """Combine partial measured covariance matrices in common DFT coordinates.

    Each observation uses the actual receiver's 24 residual degrees of freedom
    after removing pilots of all four local ports. It is already normalized to
    PUSCH data-RE noise units. There is no SRS-to-data power or loading conversion.
    Beam pairs seen together retain their complex covariance on each frequency.
    Each entry uses the exposure of that pair. Direction powers shrink toward
    the mean observed excess power of the same sector, band and frequency.
    """
    def __init__(self, cells, bands, device, *, half_life_slots=160, num_rx_ant=256):
        cells = _strict_int_value(cells, "cells")
        bands = _strict_int_value(bands, "bands")
        rows, cols, _ = rx_panel(num_rx_ant)
        if (isinstance(half_life_slots, (bool, np.bool_))
                or not isinstance(half_life_slots, (int, float, np.number))
                or not math.isfinite(float(half_life_slots))
                or float(half_life_slots) <= 0):
            raise ValueError("A positive number of cells, bands and a positive covariance half-life are required")
        if cells < 1 or bands < 1:
            raise ValueError("A positive number of cells, bands and a positive covariance half-life are required")
        self.cells, self.bands, self.device = cells, bands, torch.device(device)
        self.num_rx_ant = int(num_rx_ant)
        self.num_directions = rows * cols
        self.half_life_slots = float(half_life_slots)
        self._epoch = self._last_slot = self._forecast_slot = -1
        n_groups = self.cells * self.bands
        ports = self.num_rx_ant
        # Keep covariance history on CPU (AVX-512 FP64 solves + zero GPU VRAM).
        self._mass = torch.zeros(n_groups * ports * ports, dtype=torch.float32)
        self._sum = torch.zeros((n_groups * ports * ports, 2), dtype=torch.complex64)
        self._diag_mass = torch.zeros((n_groups, ports), dtype=torch.float32)
        self._diag_energy = torch.zeros((n_groups, ports, 2), dtype=torch.float32)
        self._eye16 = torch.eye(16, dtype=torch.complex64)
        self._seen = np.zeros(n_groups, dtype=bool)
        self._obs_version = np.zeros((self.cells, self.bands), dtype=np.int64)
        self._snap_cb_version = np.zeros((self.cells, self.bands), dtype=np.int64)
        self._last_snap_slot = -1
        self._last_snap_obs = np.zeros((self.cells, self.bands), dtype=np.int64)
        self._snap_pool = []
        self._source_id = next(_COV_SOURCE_COUNTER)
        self.observed_cell_bands = 0

    def _weight(self, slot):
        # Keeping recent samples at order-one scale avoids full-array decay at each U slot.
        elapsed = (slot - self._epoch) / self.half_life_slots
        if self._epoch < 0 or elapsed >= 1.:
            if self._epoch >= 0:
                decay = 2. ** (-elapsed)
                self._mass.mul_(decay)
                self._sum.mul_(decay)
                self._diag_mass.mul_(decay)
                self._diag_energy.mul_(decay)
            self._epoch = slot
            return 1.
        return 2. ** elapsed

    @torch.inference_mode()
    def observe(self, slot, cells, bands, directions, covariance):
        """Insert each completed cell/band once, including if physical reception is replayed."""
        slot = _strict_int_value(slot, "slot")
        if slot < 0 or slot < self._last_slot or slot < self._forecast_slot:
            raise ValueError("PUSCH covariance observations must follow the radio calendar")
        cells, bands, directions = (
            _strict_int_array(cells, "cells"),
            _strict_int_array(bands, "bands"),
            _strict_int_array(directions, "directions"),
        )
        if (cells.ndim != 1 or bands.shape != cells.shape or directions.shape != (len(cells), 8)
                or covariance.shape != (len(cells), 2, 16, 16)):
            raise ValueError("Expected one dual-frequency 16-dimensional estimate per occupied cell/band")
        group = cells * self.bands + bands
        if (np.any(bands < 0) or np.any(bands >= self.bands)
                or np.any(cells < 0) or np.any(cells >= self.cells)
                or np.any(group < 0) or np.any(group >= self._seen.size)
                or np.any(directions < 0) or np.any(directions >= self.num_directions)
                or np.any(np.diff(np.sort(directions, axis=-1), axis=-1) == 0)
                or len(np.unique(group)) != len(group)):
            raise ValueError("An observation requires distinct valid directions and unique cell/band indices")
        new = (~self._seen[group] if slot == self._last_slot else np.ones(len(group), dtype=bool))
        if not new.any():
            return
        if not new.all():
            if isinstance(covariance, torch.Tensor):
                cov = covariance[torch.as_tensor(new, device=covariance.device)].detach().to(
                    device="cpu", dtype=torch.complex64)
            else:
                cov = torch.as_tensor(np.asarray(covariance)[new], dtype=torch.complex64)
            cells, bands, group, directions = cells[new], bands[new], group[new], directions[new]
        else:
            if isinstance(covariance, torch.Tensor):
                cov = covariance.detach().to(device="cpu", dtype=torch.complex64)
            else:
                cov = torch.as_tensor(covariance, dtype=torch.complex64)
        if not torch.isfinite(cov).all():
            raise ValueError("PUSCH covariance observations must be finite")
        group_ids = torch.from_numpy(np.ascontiguousarray(group, dtype=np.int64))
        dirs = torch.from_numpy(np.ascontiguousarray(directions, dtype=np.int64))
        ports = _port_indices(dirs, self.num_directions)
        scatter = cov - self._eye16
        weight = self._weight(slot)
        idx = _matrix_indices(group_ids, ports, self.num_rx_ant)
        self._sum[idx] += weight * scatter.permute(0, 2, 3, 1)
        self._mass[idx] += weight
        self._diag_mass[group_ids[:, None], ports] += weight
        self._diag_energy[group_ids[:, None], ports] += weight * scatter.diagonal(dim1=-2, dim2=-1).real.transpose(1, 2)
        if slot != self._last_slot:
            self._seen.fill(False)
        self._last_slot = slot
        self._seen[group] = True
        self._obs_version[cells, bands] += 1
        self.observed_cell_bands += len(group)

    def _acquire_snapshot_buffers(self):
        # Reuse a prior snapshot's CPU buffer only when its FrozenMuCovariance
        # has been garbage-collected and no external reference to either tensor remains.
        for i, (ref, sum_buf, mass_buf) in enumerate(self._snap_pool):
            if ref() is None and sys.getrefcount(sum_buf) <= 3 and sys.getrefcount(mass_buf) <= 3:
                return i, sum_buf, mass_buf
        sum_buf = torch.empty_like(self._sum)
        mass_buf = torch.empty_like(self._mass)
        return -1, sum_buf, mass_buf

    @torch.inference_mode()
    def snapshot(self, slot):
        """Freeze causal history for a table refresh; the current grant cannot train itself."""
        slot = _strict_int_value(slot, "slot")
        if slot <= self._last_slot or slot < self._forecast_slot:
            raise ValueError("Use only PUSCH measurements strictly earlier than the prediction time")
        self._forecast_slot = slot
        if not self.observed_cell_bands:
            return FrozenMuCovariance(
                self.cells, self.bands, None, None, None, self.device,
                cb_version=self._snap_cb_version, source_id=self._source_id,
                num_rx_ant=self.num_rx_ant,
            )
        # One equivalent thermal-only matrix regularizes the pooled prior.
        prior = self._weight(slot)
        # Average before clipping so finite-sample thermal fluctuations cancel.
        prior_power = (self._diag_energy.sum(1) / (self._diag_mass.sum(1) + 16.0 * prior)[:, None]).clamp_min(0.)
        changed = (self._obs_version > 0) & (
            (slot != self._last_snap_slot) | (self._obs_version != self._last_snap_obs)
        )
        if changed.any():
            self._snap_cb_version[changed] = _next_cov_version()
        self._last_snap_slot = slot
        self._last_snap_obs[:] = self._obs_version
        with torch.inference_mode(False), torch.no_grad():
            pool_idx, sum_buf, mass_buf = self._acquire_snapshot_buffers()
            torch.div(self._sum, prior, out=sum_buf)
            torch.div(self._mass, prior, out=mass_buf)
        frozen = FrozenMuCovariance(
            self.cells, self.bands, sum_buf, mass_buf, prior_power, self.device,
            cb_version=self._snap_cb_version, source_id=self._source_id,
            num_rx_ant=self.num_rx_ant,
        )
        ref = weakref.ref(frozen)
        if pool_idx >= 0:
            self._snap_pool[pool_idx] = (ref, sum_buf, mass_buf)
        elif len(self._snap_pool) < 2:
            self._snap_pool.append((ref, sum_buf, mass_buf))
        return frozen

    def stats(self):
        return dict(observed_cell_bands=self.observed_cell_bands, last_slot=self._last_slot,
                    half_life_slots=self.half_life_slots, thermal_prior_observations=1)
