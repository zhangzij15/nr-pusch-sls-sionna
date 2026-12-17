"""Four-port SRS resources and linear projection filters for the 6.7-GHz study.

TS 38.211 v19.2.0 sections 5.2.2 and 6.4.1.4. One symbol, comb 2,
base cyclic shift 0, sequence ID = cell ID, no sequence/group/shift
hopping. The sounding occasion selects the frequency resource externally.
The full NR sequence starts at the lowest PRB of the selected resource.
Both combs use the same sequence. Four ports share the chosen comb; a
second UE in that cell and band sounds on the other comb. Pilots have
unit modulus, so the caller applies the transmitted per-port pilot EPRE.
The receiver uses full_hop_filters. The three-PRB matrices support local
sequence, resource-grid and historical estimator comparisons.
"""
from functools import lru_cache
from math import isqrt

import numpy as np
import torch

from .r19_dmrs import representative_prbs


# Distinct m_SRS,0 values (B_SRS=0) from Table 6.4.1.4.3-1, excluding
# 4 PRBs: two disjoint three-PRB observation windows need at least 6.
_WIDTHS = (8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 52, 56, 60, 64, 72, 76,
           80, 88, 96, 104, 112, 120, 128, 132, 136, 144, 152, 160, 168,
           176, 184, 192, 208, 216, 224, 240, 256, 264, 272)


def _is_strict_int(value):
    return not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, np.integer))


def _has_bool(value):
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, (list, tuple)):
        return any(_has_bool(item) for item in value)
    return False


def srs_hop_resources(band_prbs):
    """Absolute CRB starts and NR widths of the SRS resources for a sweep.

    The 273-PRB study uses C_SRS = 17,17,17,17,5 (B_SRS=0).
    The final 20-PRB resource overlaps its predecessor by three PRBs.
    Smaller standalone experiments keep a resource within each data band.
    """
    if _has_bool(band_prbs):
        raise ValueError("Provide scheduling band widths of 8..275 integer PRBs")
    if torch.is_tensor(band_prbs):
        if band_prbs.dtype == torch.bool or band_prbs.is_floating_point() or band_prbs.is_complex():
            raise ValueError("Provide scheduling band widths of 8..275 integer PRBs")
        widths = band_prbs.detach().cpu().numpy()
    else:
        widths = np.asarray(band_prbs)
    if (widths.ndim != 1 or widths.size == 0 or widths.dtype.kind not in "iu"
            or (widths < 8).any() or (widths > 275).any()):
        raise ValueError("Provide scheduling band widths of 8..275 integer PRBs")
    if tuple(widths) == (65, 65, 65, 65, 13):
        return (0, 64, 128, 192, 253), (64, 64, 64, 64, 20)
    band_starts = widths.cumsum() - widths
    srs_widths = tuple(_WIDTHS[int(i)] for i in np.searchsorted(_WIDTHS, widths, side="right") - 1)
    # For 10- and 11-PRB bands (m_SRS,0 = 8), the two 3-PRB representative windows
    # span local PRBs [1..3] and [6..8]; starting the 8-PRB resource at +1 PRB keeps
    # it inside the band while covering both windows cleanly.
    starts = tuple(int(s) + (1 if int(w) in (10, 11) else 0) for s, w in zip(band_starts, widths))
    return starts, srs_widths


def srs_bandwidth_prbs(band_prbs):
    return srs_hop_resources(band_prbs)[1]


@lru_cache(maxsize=64)
def _zc_prime(length):
    return next(n for n in range(length - 1, 2, -1)
                if all(n % divisor for divisor in range(2, isqrt(n) + 1)))


def _base_sequence(n, width, cell):
    prime = _zc_prime(6 * width)
    q = int(np.floor(prime * (int(cell) % 30 + 1) / 31 + .5))
    m = n % prime
    return np.exp(-1j * np.pi * ((q * m * (m + 1)) % (2*prime)) / prime)


def srs_pilot_grid(band_prbs, cell, comb, *, hop=0):
    """Return [frequency point, local PRB, port, 12 RE] for one UE and hop.

    Absolute frequency points follow the PUSCH band. Sequence indices are
    measured from the actual SRS resource origin, which can differ from
    the PUSCH band origin.
    """
    if (not _is_strict_int(cell) or not 0 <= int(cell) <= 1007
            or not _is_strict_int(comb) or int(comb) not in (0, 1)):
        raise ValueError("Expected a physical cell ID and comb offset 0 or 1")
    if isinstance(band_prbs, (bool, np.bool_)):
        raise ValueError("Provide scheduling band widths of 8..275 integer PRBs")
    bands = (band_prbs,) if np.isscalar(band_prbs) else band_prbs
    starts, widths = srs_hop_resources(bands)
    if not _is_strict_int(hop) or not 0 <= int(hop) < len(widths):
        raise ValueError("Invalid sounding hop index")
    cell, comb, hop = int(cell), int(comb), int(hop)
    width = widths[hop]
    centers = representative_prbs(bands).reshape(-1, 2)[hop]
    prbs = centers[:, None] + np.array([-1, 0, 1]) - starts[hop]
    if prbs.min() < 0 or prbs.max() >= width:
        raise ValueError("Three-PRB sounding windows exceed the allocated resource")

    n = prbs[:, :, None] * 6 + np.arange(6)
    base = _base_sequence(n, width, cell)
    # Comb 2 gives eight cyclic shifts. Base n_cs=0 and N_ap=4
    # select shifts {0,2,4,6}, with no port-specific comb change.
    shifts = np.arange(4)[:, None] * np.pi / 2
    symbols = base[:, :, None, :] * np.exp(1j * shifts * (n[:, :, None, :] % 4))
    grid = np.zeros((2, 3, 4, 12), dtype=np.complex128)
    grid[..., comb::2] = symbols
    return grid


_DELTA_HZ = 60_000.  # comb 2, 30 kHz SCS
# Each of the four cyclic-shift mixtures samples tones 240 kHz apart.
# Fit delayed energy in the CFR model over 3/4 of the 4.167 us ambiguity
# interval, leaving delay modes for disturbance probes even on the edge hop.
_DELAY_SUPPORT_SECONDS = .75 / (4 * _DELTA_HZ)
_NORMAL_CP_SECONDS = 2.34375e-6


def _delay_kernel(difference, width):
    # On shorter hops the wider fit fills the near-null delay subspace.
    support = _DELAY_SUPPORT_SECONDS if width >= 20 else _NORMAL_CP_SECONDS
    t = difference * _DELTA_HZ * support
    return np.sinc(t) * np.exp(-1j * np.pi * t)


@lru_cache(maxsize=32)
def _frequency_basis(width):
    # On each set n mod 4 the four code-division phase factors are constant.
    tones = np.arange(0, 6 * width, 4)
    values, vectors = np.linalg.eigh(_delay_kernel(tones[:, None] - tones, width))
    used = values > 1e-4 * values[-1]
    # At most twelve projected samples characterize unmodelled disturbance.
    quiet = min(3, np.count_nonzero(values < values[-1] * 1e-8))
    return tones, values[used], vectors[:, used], vectors[:, :quiet]


@lru_cache(maxsize=32)
def _full_hop_filters_cached(band_prbs, hop, comb, cells, device):
    starts, widths = srs_hop_resources(band_prbs)
    width = widths[hop]
    n = np.arange(6 * width)
    unshifted = np.stack([_base_sequence(n, width, i) for i in range(cells)])
    cyclic = np.exp(1j * np.pi / 2 * (n[:, None] % 4) * np.arange(4))
    pilots = unshifted[:, :, None] * cyclic
    reps = representative_prbs(band_prbs)[2*hop:2*hop+2]
    target = (reps - starts[hop]) * 6 + (5.5 - comb) / 2
    tones, lam, basis, null = _frequency_basis(width)
    nprobe = null.shape[1]
    weights = np.zeros((len(n), 8 + 4*nprobe), dtype=np.complex128)
    for group in range(4):
        # Interpolate the four mixtures onto the identical physical frequency
        # before inverting the unitary four-port code. Fractional tone
        # offsets include the 30 kHz separation between the two combs.
        cross = _delay_kernel(target[:, None] - (tones + group), width)
        interpolate = ((cross @ basis) / lam) @ basis.conj().T
        demix = cyclic[group].conj() / 4.
        weights[group::4, :8] = (interpolate.T[:, :, None] * demix).reshape(-1, 8)
        weights[group::4, 8+group*nprobe:8+(group+1)*nprobe] = null.conj()
    projections = unshifted.conj()[:, :, None] * weights
    covariance = weights.conj().T @ weights
    noise_root = np.linalg.cholesky(covariance).conj().T
    variance = np.real(np.diag(covariance)[:8]).reshape(2, 4).mean(1)
    return (_device_array(pilots, device), _device_array(projections, device),
            _device_array(noise_root, device), torch.tensor(variance, device=device, dtype=torch.float32))


def full_hop_filters(band_prbs, hop, comb, cells, device):
    """Physical pilots, full-hop LS/probe filters, noise root, and LS variance.

    Projection columns 0..7 are two representative PRBs times four ports.
    The remaining columns measure disturbance in near-null delay modes. Cell
    ID affects only the unit-magnitude base sequence. All covariance and
    interpolation weights are fixed before channel draws.
    """
    _, widths = srs_hop_resources(band_prbs)
    if not _is_strict_int(hop) or not 0 <= int(hop) < len(widths):
        raise ValueError("Invalid sounding hop index")
    if not _is_strict_int(comb) or int(comb) not in (0, 1):
        raise ValueError("Expected comb offset 0 or 1")
    if not _is_strict_int(cells) or not 1 <= int(cells) <= 1008:
        raise ValueError("Expected a positive number of sectors with physical cell IDs starting at zero")
    band_key = tuple(int(w) for w in band_prbs)
    return _full_hop_filters_cached(band_key, int(hop), int(comb), int(cells), torch.device(device))


full_hop_filters.cache_clear = _full_hop_filters_cached.cache_clear
full_hop_filters.cache_info = _full_hop_filters_cached.cache_info


@lru_cache(maxsize=16)
def _overlapping_noise_roots_cached(band_prbs, first, second, comb, cells, device):
    starts, widths = srs_hop_resources(band_prbs)
    lo = max(starts[first], starts[second])
    hi = min(starts[first]+widths[first], starts[second]+widths[second])
    if hi <= lo:
        raise ValueError("Expected SRS resources sharing physical pilot REs")
    filters = [full_hop_filters(band_prbs, hop, comb, cells, "cpu") for hop in (first, second)]
    left, right = [f[1][:, 6*(lo-starts[hop]):6*(hi-starts[hop])].numpy().astype(np.complex128)
                   for hop, f in zip((first, second), filters)]
    r0, r1 = [f[2].numpy().astype(np.complex128) for f in filters]
    # Independent row white noise Z0, Z1 first yields Z0 R0. To give
    # the peer the correct cross covariance C, its shared factor A must
    # satisfy R0^H A=C, with the remaining covariance drawn independently.
    cross = left.conj().swapaxes(-1, -2) @ right
    shared = np.linalg.solve(r0.conj().T, cross)
    remainder = r1.conj().T @ r1 - shared.conj().swapaxes(-1, -2) @ shared
    independent = np.linalg.cholesky(remainder).conj().swapaxes(-1, -2)
    return _device_array(shared, device), _device_array(independent, device)


def overlapping_noise_roots(band_prbs, first, second, comb, cells, device):
    """Project one panel's common thermal REs into two overlapping SRS resources."""
    _, widths = srs_hop_resources(band_prbs)
    if (not _is_strict_int(first) or not 0 <= int(first) < len(widths)
            or not _is_strict_int(second) or not 0 <= int(second) < len(widths)):
        raise ValueError("Invalid sounding hop index")
    if not _is_strict_int(comb) or int(comb) not in (0, 1):
        raise ValueError("Expected comb offset 0 or 1")
    if not _is_strict_int(cells) or not 1 <= int(cells) <= 1008:
        raise ValueError("Expected a positive number of sectors with physical cell IDs starting at zero")
    band_key = tuple(int(w) for w in band_prbs)
    return _overlapping_noise_roots_cached(
        band_key, int(first), int(second), int(comb), int(cells), torch.device(device),
    )


overlapping_noise_roots.cache_clear = _overlapping_noise_roots_cached.cache_clear
overlapping_noise_roots.cache_info = _overlapping_noise_roots_cached.cache_info


@lru_cache(maxsize=8)
def _host_matrices_cached(band_prbs, cells):
    tables = []
    for hop in range(len(band_prbs)):
        grids = np.stack([srs_pilot_grid(band_prbs, cell, 0, hop=hop)[..., ::2] for cell in range(cells)])
        tables.append(grids.transpose(1, 0, 3, 2, 4).reshape(2, cells, 4, 18))
    x = np.stack(tables)
    # Eighteen consecutive tones comprise 4.5 cyclic-shift periods.
    # A matched filter divided by 18 leaves inter-port leakage. Use the
    # four-column joint LS inverse for the complete local observation.
    gram = x @ x.conj().swapaxes(-1, -2)
    decoder = np.linalg.solve(gram, x).conj().swapaxes(-1, -2)
    return x, decoder


def _host_matrices(band_prbs, cells):
    srs_hop_resources(band_prbs)
    if not _is_strict_int(cells) or not 1 <= int(cells) <= 1008:
        raise ValueError("Expected a positive number of sectors with physical cell IDs starting at zero")
    return _host_matrices_cached(tuple(int(w) for w in band_prbs), int(cells))


def _device_array(values, device):
    return torch.as_tensor(np.ascontiguousarray(values, dtype=np.complex64), device=device)


@lru_cache(maxsize=8)
def _srs_pilot_matrices_cached(band_prbs, cells, device):
    pilots, decoder = _host_matrices_cached(band_prbs, cells)
    return _device_array(pilots, device), _device_array(decoder, device)


def srs_pilot_matrices(band_prbs, cells, device):
    """Return X[B,2,C,4,18] and its right inverse D[B,2,C,18,4].

    Y=H X+N on a given comb. Y D is the joint LS estimate. Columns of X
    cover the three PRBs low to high, with six occupied tones per PRB.
    The receiver can estimate a residual from Y - (Y D) X.
    """
    srs_hop_resources(band_prbs)
    if not _is_strict_int(cells) or not 1 <= int(cells) <= 1008:
        raise ValueError("Expected a positive number of sectors with physical cell IDs starting at zero")
    return _srs_pilot_matrices_cached(tuple(int(w) for w in band_prbs), int(cells), torch.device(device))


srs_pilot_matrices.cache_clear = _srs_pilot_matrices_cached.cache_clear
srs_pilot_matrices.cache_info = _srs_pilot_matrices_cached.cache_info


@lru_cache(maxsize=4)
def _srs_ls_projections_cached(band_prbs, cells, device):
    x, decoder = _host_matrices_cached(band_prbs, cells)
    tx = x.reshape(*x.shape[:-1], 3, 6).swapaxes(-3, -2)
    d = decoder.reshape(*decoder.shape[:-2], 3, 6, 4)
    mix = tx[:, :, None] @ d[:, :, :, None]
    covariance = decoder.conj().swapaxes(-1, -2) @ decoder
    root = np.linalg.cholesky(covariance).conj().swapaxes(-1, -2)
    return _device_array(mix, device), _device_array(root, device)


def srs_ls_projections(band_prbs, cells, device):
    """Same-comb sufficient statistics for PRB-flat unprecoded channels.

    mix[b,f,serving_cell,tx_cell,prb,tx_port,estimated_port] multiplies
    each source's three true channel matrices. Opposite combs have zero
    overlap. For white unit-variance noise Z on the four estimated ports,
    Z @ root[b,f,serving_cell] has the same covariance as RE noise @ D.
    """
    srs_hop_resources(band_prbs)
    if not _is_strict_int(cells) or not 1 <= int(cells) <= 1008:
        raise ValueError("Expected a positive number of sectors with physical cell IDs starting at zero")
    return _srs_ls_projections_cached(tuple(int(w) for w in band_prbs), int(cells), torch.device(device))


srs_ls_projections.cache_clear = _srs_ls_projections_cached.cache_clear
srs_ls_projections.cache_info = _srs_ls_projections_cached.cache_info
