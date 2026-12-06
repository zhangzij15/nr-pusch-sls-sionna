"""Compare pilot mixing and LS despreading against native Sionna RE waveforms."""
import unittest

import numpy as np
from sionna.phy.nr import PUSCHConfig

from sls.r19_dmrs import DMRS_NOISE_VARIANCE, dmrs_ls_projections, representative_prbs


def native_pilots(pci, slot, widths, common_prb):
    cfg = PUSCHConfig()
    cfg.carrier.subcarrier_spacing = 30
    cfg.carrier.n_cell_id = pci
    cfg.carrier.slot_number = slot
    cfg.carrier.n_size_grid = sum(widths)
    cfg.num_antenna_ports = cfg.num_layers = 4
    cfg.dmrs.dmrs_port_set = [0, 1, 2, 3]
    cfg.dmrs.num_cdm_groups_without_data = 2
    grid = cfg.dmrs_grid
    return grid[:, 12 * common_prb:12 * (common_prb + 1), 2]


class DmrsPilotTest(unittest.TestCase):
    def test_native_waveform_ls_and_cross_cell_phases(self):
        widths = (6, 5)
        # Lower central PRB of [0..2],[3..5],[6..7],[8..10].
        self.assertEqual(representative_prbs(widths).tolist(), [1, 4, 6, 9])
        rng = np.random.default_rng(311)
        channels = rng.normal(size=(3, 11, 4)) + 1j * rng.normal(size=(3, 11, 4))
        for slot in (4, 19):
            table = dmrs_ls_projections(widths, 3, slot, "cpu").numpy()
            for sample, prb in enumerate((1, 4, 6, 9)):
                pilots = np.stack([native_pilots(pci, slot, widths, prb) for pci in range(3)])
                band, point = divmod(sample, 2)
                for victim in range(3):
                    p = pilots[victim]
                    native_ls = p.conj().T @ np.linalg.inv(p @ p.conj().T)
                    np.testing.assert_allclose(native_ls.conj().T @ native_ls,
                                               np.eye(4) * DMRS_NOISE_VARIANCE, atol=1e-12)
                    for tx in range(3):
                        block = table[band, victim, point, 4 * tx:4 * tx + 4]
                        np.testing.assert_allclose(block, pilots[tx] @ native_ls, atol=1e-7)
                        np.testing.assert_equal(block[:2, 2:], 0.)
                        np.testing.assert_equal(block[2:, :2], 0.)
                    # Simulate the twelve received RE; inactive external layers
                    # and nontrivial complex channels catch alignment and conjugation errors.
                    g = channels.copy()
                    g[0, :, 1:] = 0
                    g[2, :, 3] = 0
                    y = (g @ pilots).sum(axis=0)
                    flat_g = g.transpose(1, 0, 2).reshape(11, 12)
                    model = flat_g @ table[band, victim, point]
                    np.testing.assert_allclose(model, y @ native_ls, atol=6e-7)

    def test_frame_and_allocation_inputs(self):
        with self.assertRaises(ValueError):
            dmrs_ls_projections((5,), 2, 20, "cpu")
        with self.assertRaises(ValueError):
            representative_prbs((1,))


if __name__ == "__main__":
    unittest.main()
