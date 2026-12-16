"""Type-1 PUSCH DM-RS pilot projections for the paired 30-kHz UMa experiment.

CP-OFDM, normal CP, type A starting on symbol 2, two CDM groups
without data, ports 0..rank-1 and n_SCID=0. Each sector uses its PCI as
scrambling identity. Frequencies are indexed from common resource block 0.
"""
from functools import lru_cache

import numpy as np
import torch
from sionna.phy.mapping import qam
from sionna.phy.nr import PUSCHConfig
from sionna.phy.nr.utils import generate_prng_seq


DMRS_PILOT_RE = 6
DMRS_POWER_RATIO = 2.0  # TS 38.214 table 6.2.2-1, DMRS EPRE / data EPRE
DMRS_NOISE_VARIANCE = 1 / (DMRS_PILOT_RE * DMRS_POWER_RATIO)
# Representative data symbols in {0,1,3,4,5}, {6,7,8,9}, {10,11,12,13}.
SLOT_DATA_SYMBOLS = (3, 7, 11)
SLOT_DATA_WEIGHTS = np.array([5., 4., 4.]) / 13.
DOUBLE_SLOT_DATA_SYMBOLS = (4, 7, 11)
DOUBLE_SLOT_DATA_WEIGHTS = np.full(3, 1. / 3.)


# Two front-loaded symbols and two CDM groups without data, TS 38.212
# tables 7.3.1.1.2-12..15. Tags 8 and 9 distinguish layouts with the same first port.
DOUBLE_GRANT_PORTS = {
    1: {p: (p,) for p in range(8)},
    2: {0: (0, 1), 2: (2, 3), 4: (4, 5), 6: (6, 7), 8: (0, 4), 9: (2, 6)},
    3: {0: (0, 1, 4), 2: (2, 3, 6)},
    4: {0: (0, 1, 4, 5), 2: (2, 3, 6, 7), 8: (0, 2, 4, 6)},
}
DOUBLE_GRANT_MASK = {r: {k: sum(1 << p for p in ports) for k, ports in layouts.items()}
                     for r, layouts in DOUBLE_GRANT_PORTS.items()}
_DOUBLE_PORT_ROWS = np.full((5, 10, 4), -1, dtype=int)
for _rank, _layouts in DOUBLE_GRANT_PORTS.items():
    for _tag, _ports in _layouts.items():
        _DOUBLE_PORT_ROWS[_rank, _tag, :_rank] = _ports


def _has_bool_item(value):
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, (list, tuple)):
        return any(_has_bool_item(item) for item in value)
    return False


def double_grant_ports(ranks, tags):
    """Physical pilot row per layer, with padding after the last active layer."""
    if _has_bool_item(ranks) or _has_bool_item(tags):
        raise ValueError("invalid double-symbol Type 1 DMRS grant")
    ranks_arr = np.asarray(ranks)
    tags_arr = np.asarray(tags)
    if (ranks_arr.ndim == 0 or tags_arr.ndim == 0
            or ranks_arr.dtype.kind not in "iu" or tags_arr.dtype.kind not in "iu"
            or np.any((tags_arr < 0) | (tags_arr >= 10)) or np.any((ranks_arr < 1) | (ranks_arr > 4))):
        raise ValueError("invalid double-symbol Type 1 DMRS grant")
    rows = _DOUBLE_PORT_ROWS[ranks_arr, tags_arr]
    if np.any(rows[..., 0] < 0):
        raise ValueError("invalid double-symbol Type 1 DMRS port set")
    return rows.clip(min=0)


def slot_data_layout(dmrs_symbols):
    """Representative data symbols and their shares of the data REs."""
    if isinstance(dmrs_symbols, (bool, np.bool_)) or not isinstance(dmrs_symbols, (int, np.integer)):
        raise ValueError("DMRS length must be one or two symbols")
    if dmrs_symbols == 1:
        return SLOT_DATA_SYMBOLS, SLOT_DATA_WEIGHTS
    if dmrs_symbols == 2:
        return DOUBLE_SLOT_DATA_SYMBOLS, DOUBLE_SLOT_DATA_WEIGHTS
    raise ValueError("DMRS length must be one or two symbols")


def representative_prbs(band_prbs):
    """Central common PRB of each frequency sample (lower of two central PRBs)."""
    if _has_bool_item(band_prbs):
        raise ValueError("Each scheduling band must contain at least two PRBs")
    widths = np.asarray(band_prbs)
    if widths.ndim != 1 or not widths.size or widths.dtype.kind not in "iu" or (widths < 2).any():
        raise ValueError("Each scheduling band must contain at least two PRBs")
    widths = widths.astype(int, copy=False)
    halves = np.stack((widths // 2, widths - widths // 2), axis=1).ravel()
    return np.cumsum(halves) - halves + (halves - 1) // 2


def type1_pilot_grids(prbs, cells, slot_in_frame, dmrs_symbols=1):
    """Sionna Type-1 pilot ports with observations packed by symbol then RE."""
    if (isinstance(slot_in_frame, (bool, np.bool_)) or not isinstance(slot_in_frame, (int, np.integer))
            or isinstance(cells, (bool, np.bool_)) or not isinstance(cells, (int, np.integer))
            or not 0 <= int(slot_in_frame) < 20 or not 1 <= int(cells) <= 1008):
        raise ValueError("Expected a 30-kHz slot within one frame and PCIs starting at zero")
    slot_in_frame = int(slot_in_frame)
    cells = int(cells)
    slot_data_layout(dmrs_symbols)
    dmrs_symbols = int(dmrs_symbols)
    if _has_bool_item(prbs):
        raise ValueError("PRB indices must be non-negative integers")
    if isinstance(prbs, np.ndarray) and prbs.dtype.kind not in "iu":
        raise ValueError("PRB indices must be non-negative integers")
    prbs_arr = np.asarray(prbs)
    if prbs_arr.ndim != 1:
        raise ValueError("PRB indices must be a 1-D sequence of non-negative integers")
    if prbs_arr.size == 0:
        return np.zeros((0, cells, 4 * dmrs_symbols, dmrs_symbols * 12), dtype=np.complex64)
    if prbs_arr.dtype.kind not in "iu" or (prbs_arr < 0).any():
        raise ValueError("PRB indices must be non-negative integers")
    prbs = prbs_arr.astype(int, copy=False)
    gold_indices = DMRS_PILOT_RE * prbs[:, None] + np.arange(DMRS_PILOT_RE)
    # Use native DM-RS configuration while materializing only the requested PRBs.
    config = PUSCHConfig()
    config.carrier.subcarrier_spacing = 30
    config.carrier.slot_number = int(slot_in_frame)
    config.mapping_type = "A"
    config.dmrs.config_type = 1
    config.dmrs.type_a_position = 2
    config.dmrs.length = dmrs_symbols
    config.dmrs.additional_position = 0
    config.dmrs.num_cdm_groups_without_data = 2
    config.dmrs.dmrs_port_set = list(config.dmrs.allowed_dmrs_ports)
    n_ports = len(config.dmrs.dmrs_port_set)
    pilot = np.zeros((len(prbs), cells, n_ports, dmrs_symbols, 12), dtype=np.complex64)
    deltas = config.dmrs.deltas
    weights = np.tile(config.dmrs.w_f.T, (1, DMRS_PILOT_RE // 2))
    time_weights = config.dmrs.w_t
    symbols_by_label = qam(2, normalize=False, precision="single") * (config.dmrs.beta / np.sqrt(2.))
    sequence_length = 2 * int(gold_indices.max() + 1)
    for pci in range(cells):
        config.carrier.n_cell_id = pci
        for time in config.l_prime:
            bits = generate_prng_seq(sequence_length, config.c_init(config.l_0 + time))
            symbols = symbols_by_label[(2 * bits[::2] + bits[1::2]).astype(int)[gold_indices]]
            for port, (delta, occ) in enumerate(zip(deltas, weights)):
                pilot[:, pci, port, time, delta::2] = symbols * occ * time_weights[time, port]
    return pilot.reshape(len(prbs), cells, n_ports, dmrs_symbols * 12)


@lru_cache(maxsize=32)
def dmrs_pilot_symbols(band_prbs, cells, slot_in_frame, device):
    grid = type1_pilot_grids(representative_prbs(band_prbs), cells, slot_in_frame)
    return torch.as_tensor(grid.reshape(len(band_prbs),2,4*cells,12), device=device)


@lru_cache(maxsize=32)
def dmrs_ls_projections(band_prbs, cells, slot_in_frame, device):
    """Return coefficients [band, served cell, freq, foreign cell/port, served port].

    For a receive model Y = G X + N in data-RE noise units, the LS
    estimate is Y X_served^H / 12. Each table entry is X_tx X_served^H / 12.
    The separate projected thermal noise has complex variance 1/12. Padded
    layers must have zero effective channels before applying the table.
    """
    prbs = representative_prbs(band_prbs)
    pilot = type1_pilot_grids(prbs, cells, slot_in_frame)
    flat = pilot.reshape(len(prbs), 4 * cells, 12)
    product = (flat @ flat.conj().swapaxes(-2, -1)) * DMRS_NOISE_VARIANCE
    table = product.reshape(len(band_prbs), 2, 4 * cells, cells, 4).transpose(0, 3, 1, 2, 4)
    return torch.as_tensor(table.copy(), device=device)
