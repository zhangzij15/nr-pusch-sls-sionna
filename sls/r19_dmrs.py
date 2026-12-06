"""Type-1 PUSCH DM-RS pilot projections for the paired 30-kHz UMa experiment.

CP-OFDM, normal CP, type A symbol 2, one DM-RS symbol, two CDM groups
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


def representative_prbs(band_prbs):
    """Central common PRB of each frequency sample (lower of two central PRBs)."""
    widths = np.asarray(band_prbs, dtype=int)
    if widths.ndim != 1 or not widths.size or (widths < 2).any():
        raise ValueError("Each scheduling band must contain at least two PRBs")
    halves = np.stack((widths // 2, widths - widths // 2), axis=1).ravel()
    return np.cumsum(halves) - halves + (halves - 1) // 2


def type1_pilot_grids(prbs, cells, slot_in_frame):
    """Transmit symbols [PRB, cell, port, RE] including the two-CDM boost."""
    if not 0 <= slot_in_frame < 20 or not 1 <= cells <= 1008:
        raise ValueError("Expected a 30-kHz slot within one frame and PCIs starting at zero")
    prbs = np.asarray(prbs, dtype=int)
    gold_indices = DMRS_PILOT_RE * prbs[:, None] + np.arange(DMRS_PILOT_RE)
    pilot = np.zeros((len(prbs), cells, 4, 12), dtype=np.complex64)
    # Use native DM-RS configuration while materializing only the requested PRBs.
    config = PUSCHConfig()
    config.carrier.subcarrier_spacing = 30
    config.carrier.slot_number = int(slot_in_frame)
    config.dmrs.config_type = 1
    config.dmrs.num_cdm_groups_without_data = 2
    config.dmrs.dmrs_port_set = [0, 1, 2, 3]
    deltas = config.dmrs.deltas
    weights = np.tile(config.dmrs.w_f.T, (1, DMRS_PILOT_RE // 2))
    symbols_by_label = qam(2, normalize=False, precision="single") * (config.dmrs.beta / np.sqrt(2.))
    sequence_length = 2 * int(gold_indices.max() + 1)
    for pci in range(cells):
        config.carrier.n_cell_id = pci
        bits = generate_prng_seq(sequence_length, config.c_init(2))
        symbols = symbols_by_label[(2 * bits[::2] + bits[1::2]).astype(int)[gold_indices]]
        for port, (delta, occ) in enumerate(zip(deltas, weights)):
            pilot[:, pci, port, delta::2] = symbols * occ
    return pilot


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
