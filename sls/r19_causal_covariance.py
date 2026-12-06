"""Predict PUSCH interference from completed, beam-resolved PUSCH DM-RS observations."""
import math

import numpy as np
import torch


_DIRECTIONS = 128
_PORTS = 2 * _DIRECTIONS


def _port_indices(directions):
    # The production receiver returns all eight selected DFT directions for
    # polarization zero, followed by the same directions for polarization one.
    return torch.cat((directions, directions + _DIRECTIONS), dim=-1)


def _matrix_indices(group, ports):
    return ((group[:, None, None] * _PORTS + ports[:, :, None]) * _PORTS
            + ports[:, None, :])


class FrozenMuCovariance:
    def __init__(self, cells, bands, excess, exposure, prior_power, device):
        self.cells = cells
        self.bands = bands
        self.excess = excess
        self.exposure = exposure
        self.prior_power = prior_power
        self.device = device
        self.thermal = torch.eye(16, device=device, dtype=torch.complex128)

    def lookup(self, cells, bands, directions):
        """Return [group, frequency, 16, 16] in each candidate's ordered DFT basis."""
        cells, bands, dirs = (torch.as_tensor(x, dtype=torch.long) for x in (cells, bands, directions))
        if cells.ndim != 1 or bands.shape != cells.shape or dirs.shape != (len(cells), 8):
            raise ValueError("Pass one cell, band and eight receive directions per candidate")
        if (torch.any((cells < 0) | (cells >= self.cells)) or torch.any((bands < 0) | (bands >= self.bands))
                or torch.any((dirs < 0) | (dirs >= _DIRECTIONS))
                or torch.any(dirs.sort(dim=-1).values.diff(dim=-1) == 0)):
            raise ValueError("Expected valid cell and band indices and distinct receive directions")
        if self.excess is None:
            return self.thermal.expand(len(cells), 2, 16, 16)
        cells, bands, dirs = (x.to(self.device) for x in (cells, bands, dirs))
        group = cells*self.bands + bands
        ports = _port_indices(dirs)
        idx = _matrix_indices(group, ports)
        matrix = self.excess[idx].permute(0, 3, 1, 2)
        mass = self.exposure[idx]
        matrix = matrix / (1 + mass[:, None])
        diagonal = matrix.diagonal(dim1=-2, dim2=-1)
        diagonal_mass = mass.diagonal(dim1=-2, dim2=-1)[:, None]
        power = (diagonal.real + self.prior_power[group, :, None] / (1 + diagonal_mass)).clamp_min(0)
        diagonal.copy_(power)
        # Pairwise exposure can make a partially observed covariance indefinite.
        # Project the excess once at forecast time, preserving fitted diagonal powers.
        # Batched CUDA eigensolves on repeated eigenvalues can return
        # eigenvectors with large residuals, even in double precision. Only
        # the selected 16x16 blocks cross to LAPACK at report release.
        host = matrix.to(device="cpu", dtype=torch.complex128)
        values, vectors = torch.linalg.eigh((host + host.mH) * .5)
        psd = ((vectors * values.clamp_min(0).unsqueeze(-2)) @ vectors.mH).to(self.device)
        scale = (power / psd.diagonal(dim1=-2, dim2=-1).real.clamp_min(1e-20)).sqrt()
        # Keep the projected matrix in solve precision through thermal loading.
        # A single-precision cast here can erase the noise floor of the nullspace.
        return self.thermal + psd * (scale.unsqueeze(-1) * scale.unsqueeze(-2))


class CausalMuCovariance:
    """Combine partial measured covariance matrices in common DFT coordinates.

    Each observation uses the actual receiver's 24 residual degrees of freedom
    after removing pilots of all four local ports. It is already normalized to
    PUSCH data-RE noise units. There is no SRS-to-data power or loading conversion.
    Beam pairs seen together retain their complex covariance on each frequency.
    Each entry uses the exposure of that pair. Direction powers shrink toward
    the mean observed excess power of the same sector, band and frequency.
    """
    def __init__(self, cells, bands, device, *, half_life_slots=160):
        if cells < 1 or bands < 1 or not math.isfinite(half_life_slots) or half_life_slots <= 0:
            raise ValueError("A positive number of cells, bands and a positive covariance half-life are required")
        self.cells, self.bands, self.device = int(cells), int(bands), torch.device(device)
        self.half_life_slots = float(half_life_slots)
        self._epoch = self._last_slot = self._forecast_slot = -1
        self._mass = torch.zeros(cells*bands*_PORTS*_PORTS, dtype=torch.float32, device=self.device)
        self._sum = torch.zeros((cells*bands*_PORTS*_PORTS, 2), dtype=torch.complex64, device=self.device)
        self._seen = np.zeros(cells*bands, dtype=bool)
        self.observed_cell_bands = 0

    def _weight(self, slot):
        # Keeping recent samples at order-one scale avoids full-array decay at each U slot.
        elapsed = (slot-self._epoch)/self.half_life_slots
        if self._epoch < 0 or elapsed >= 1.:
            if self._epoch >= 0:
                decay = 2.**(-elapsed)
                self._mass.mul_(decay)
                self._sum.mul_(decay)
            self._epoch = slot
            return 1.
        return 2.**elapsed

    @torch.inference_mode()
    def observe(self, slot, cells, bands, directions, covariance):
        """Insert each completed cell/band once, including if physical reception is replayed."""
        if slot < self._last_slot or slot < self._forecast_slot:
            raise ValueError("PUSCH covariance observations must follow the radio calendar")
        cells, bands, directions = (np.asarray(x, dtype=np.int64) for x in (cells, bands, directions))
        if (cells.ndim != 1 or bands.shape != cells.shape or directions.shape != (len(cells), 8)
                or covariance.shape != (len(cells), 2, 16, 16)):
            raise ValueError("Expected one dual-frequency 16-dimensional estimate per occupied cell/band")
        group = cells*self.bands + bands
        if (np.any(bands < 0) or np.any(bands >= self.bands)
                or np.any(group < 0) or np.any(group >= self._seen.size)
                or np.any(directions < 0) or np.any(directions >= _DIRECTIONS)
                or np.any(np.diff(np.sort(directions, axis=-1), axis=-1) == 0)
                or len(np.unique(group)) != len(group)):
            raise ValueError("An observation requires distinct valid directions and unique cell/band indices")
        new = (~self._seen[group] if slot == self._last_slot else np.ones(len(group), dtype=bool))
        if not new.any():
            return
        cov = torch.as_tensor(covariance, dtype=torch.complex64, device=self.device)
        if not new.all():
            cov = cov[torch.as_tensor(new, device=self.device)]
            group, directions = group[new], directions[new]
        group_ids = torch.as_tensor(group, device=self.device)
        dirs = torch.as_tensor(directions, device=self.device)
        ports = _port_indices(dirs)
        scatter = cov - torch.eye(16, dtype=cov.dtype, device=cov.device)
        weight = self._weight(slot)
        idx = _matrix_indices(group_ids, ports)
        self._sum[idx] += weight * scatter.permute(0, 2, 3, 1)
        self._mass[idx] += weight
        if slot != self._last_slot:
            self._seen.fill(False)
        self._last_slot = slot
        self._seen[group] = True
        self.observed_cell_bands += len(group)

    @torch.inference_mode()
    def snapshot(self, slot):
        """Freeze causal history for a table refresh; the current grant cannot train itself."""
        if slot <= self._last_slot or slot < self._forecast_slot:
            raise ValueError("Use only PUSCH measurements strictly earlier than the prediction time")
        self._forecast_slot = slot
        if not self.observed_cell_bands:
            return FrozenMuCovariance(self.cells, self.bands, None, None, None, self.device)
        # One equivalent thermal-only matrix regularizes the pooled prior.
        prior = self._weight(slot)
        mass = self._mass.view(-1, _PORTS, _PORTS).diagonal(dim1=1, dim2=2)
        energy = self._sum.view(-1, _PORTS, _PORTS, 2).diagonal(dim1=1, dim2=2).real
        # Average before clipping so finite-sample thermal fluctuations cancel.
        prior_power = (energy.sum(-1) / (mass.sum(-1) + 16 * prior)[:, None]).clamp_min(0.)
        return FrozenMuCovariance(self.cells, self.bands, self._sum / prior, self._mass / prior, prior_power, self.device)

    def stats(self):
        return dict(observed_cell_bands=self.observed_cell_bands, last_slot=self._last_slot,
                    half_life_slots=self.half_life_slots, thermal_prior_observations=1)
