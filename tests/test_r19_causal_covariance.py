"""Causal PUSCH residual measurements in changing two-polarization DFT bases."""
import unittest

import numpy as np
import torch

from sls.r19_causal_covariance import (
    CausalMuCovariance,
    FrozenMuCovariance,
    _eigh_cpu_parallel,
    _whiten_cpu_parallel,
)
from sls.r19_mu_irc import mu_pusch_sinr


class CausalCovarianceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_stale_beam_converges_to_the_unseen_direction_prior(self):
        history = CausalMuCovariance(1, 1, "cpu", half_life_slots=160)
        covariance = (51. * torch.eye(16)).expand(1, 2, 16, 16)
        history.observe(4, [0], [0], np.arange(8)[None], covariance)
        history.observe(1604, [0], [0], np.arange(8, 16)[None], covariance)
        directions = [[0, 8, 20, 21, 22, 23, 24, 25]]
        diagonal = history.snapshot(1605).lookup([0], [0], directions).diagonal(dim1=-2, dim2=-1).real
        self.assertTrue((diagonal[..., 2] > 20.).all())
        torch.testing.assert_close(diagonal[..., 0], diagonal[..., 2], atol=.04, rtol=0.)

    def test_invalid_indices_do_not_alias_another_covariance_block(self):
        history = CausalMuCovariance(2, 2, "cpu")
        valid = np.arange(8)[None]
        cold = history.snapshot(4)
        covariance = torch.eye(16).expand(1, 2, 16, 16)
        history.observe(4, [0], [0], valid, covariance)
        warm = history.snapshot(5)
        for snapshot in (cold, warm):
            for args in (([0], [-1], valid), ([-1], [0], valid),
                         ([0], [0], valid + 128), ([0], [0], np.zeros_like(valid))):
                with self.subTest(args=args), self.assertRaises(ValueError):
                    snapshot.lookup(*args)

    def test_measured_beams_permuted_and_unobserved_beams_use_local_prior(self):
        history = CausalMuCovariance(2, 2, "cpu")
        directions = np.arange(8)[None, :]
        eye = torch.eye(16, dtype=torch.complex128)
        wave = torch.zeros((2, 16), dtype=eye.dtype)
        wave[:, 0], wave[:, 1], wave[:, 8] = 1, .5j, -2j
        wave[1] *= 2
        excess = wave[:, :, None] @ wave[:, None, :].conj()
        initial = history.snapshot(8)
        history.observe(8, [1], [0], directions, (eye+excess)[None])
        history.observe(8, [1], [0], directions, (eye+excess)[None])
        self.assertEqual(history.stats()["observed_cell_bands"], 1)
        with self.assertRaises(ValueError):
            history.snapshot(8)
        frozen = history.snapshot(9)
        scale = 1/(1+2**(1/160))
        prior = scale * wave.abs().square().mean(-1)
        measured = eye + scale*excess + ((1 - scale) * prior)[:, None, None] * eye
        torch.testing.assert_close(frozen.lookup([1], [0], directions)[0], measured)
        torch.testing.assert_close(initial.lookup([1], [0], directions)[0], eye.expand(2, -1, -1))
        torch.testing.assert_close(frozen.lookup([0, 1], [0, 1], np.tile(directions, (2, 1))),
                                   eye.expand(2, 2, -1, -1))
        new = np.array([[1, 10, 11, 12, 13, 14, 15, 0]])
        rotated = torch.zeros_like(wave)
        rotated[:, 0], rotated[:, 7], rotated[:, 15] = wave[:, 1], wave[:, 0], wave[:, 8]
        target = eye + scale * rotated[:, :, None] @ rotated[:, None, :].conj()
        absent = torch.tensor([1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14])
        target += ((1 - scale) * prior)[:, None, None] * eye
        target[:, absent, absent] += (scale * prior)[:, None]
        torch.testing.assert_close(frozen.lookup([1], [0], new)[0], target)
        history.observe(169, [1], [0], directions, eye.expand(1, 2, -1, -1))
        torch.testing.assert_close(frozen.lookup([1], [0], directions)[0], measured)
        self.assertTrue((history.snapshot(170).lookup([1], [0], directions).diagonal(dim1=-2,dim2=-1)
                         .real[..., 0] < frozen.lookup([1], [0], directions).diagonal(dim1=-2,dim2=-1)
                         .real[..., 0]).all())

    def test_partial_overlapping_updates_are_positive_and_keep_distinct_frequencies(self):
        history = CausalMuCovariance(1, 1, "cpu")
        rng = torch.Generator().manual_seed(36)
        for i in range(6):
            dirs = (np.arange(8) + i)[None, :]
            h = torch.randn((1, 2, 16, 6), generator=rng, dtype=torch.complex64)
            history.observe(4+5*i, [0], [0], dirs, h@h.mH/3)
        out = history.snapshot(34).lookup([0, 0], [0, 0], np.array([np.arange(0, 16, 2), np.arange(8)]))
        torch.testing.assert_close(out, out.mH)
        self.assertTrue((torch.linalg.eigvalsh(out) >= 1-2e-6).all())
        self.assertFalse(torch.equal(out[:, 0], out[:, 1]))

    def test_strong_rank_one_interferer_preserves_thermal_nullspace(self):
        history = CausalMuCovariance(1, 1, "cpu")
        dirs = np.arange(8)[None]
        v = torch.randn(16, 1, dtype=torch.complex64, generator=torch.Generator().manual_seed(38))
        v = v / v.norm()
        raw = torch.eye(16) + 1e9 * (v @ v.mH)
        history.observe(4, [0], [0], dirs, raw.expand(1, 2, 16, 16))
        covariance = history.snapshot(9).lookup([0], [0], dirs)
        self.assertGreaterEqual(torch.linalg.eigvalsh(covariance).min().item(), 1. - 2e-7)
        torch.linalg.cholesky(covariance)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() > 0, "CUDA covariance replay")
    def test_partial_beam_covariance_cuda_matches_cpu_in_repeated_batches(self):
        directions = np.arange(8)[None]
        # Overlapping beam sets produce equal powers on unseen directions,
        # alongside correlated observed directions. Both frequency blocks
        # must preserve their own eigenspaces when looked up in a batch.
        generator = torch.Generator().manual_seed(42)
        measurements = []
        for i in range(3):
            h = torch.randn(1, 2, 16, 3, dtype=torch.complex64, generator=generator)
            measurements.append(h @ h.mH + torch.eye(16))
        selectors = np.tile([0, 1, 12, 3, 16, 22, 19, 7], (16, 1))
        cells = bands = np.zeros(len(selectors), dtype=int)
        frozen = []
        for device in ("cpu", "cuda"):
            history = CausalMuCovariance(1, 1, device)
            for i, cov in enumerate(measurements):
                history.observe(4+5*i, [0], [0], directions+i, cov.to(device))
            frozen.append(history.snapshot(19))
        expected = frozen[0].lookup(cells, bands, selectors)
        for _ in range(4):
            actual = frozen[1].lookup(cells, bands, selectors).cpu()
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)

    def test_pusch_delivers_estimated_covariance_with_identical_dmrs_ice_and_rce(self):
        g = torch.Generator().manual_seed(49)
        local = torch.randn(1, 2, 16, 4, generator=g, dtype=torch.complex64)
        foreign = torch.randn(1, 2, 16, 8, generator=g, dtype=torch.complex64)
        foreign[..., :4] = 0
        observed = []
        for mode in ("ice", "rce"):
            options = dict(band_prbs=(9,), slot=4, seed=77, num_cells=2, dmrs_csi=mode)
            args = (local, foreign, [[1, 1, 1, 1]], [0], [0])
            base = mu_pusch_sinr(*args, **options)
            audited = mu_pusch_sinr(*args, covariance_observer=observed.append, **options)
            torch.testing.assert_close(audited, base, atol=0., rtol=0.)
        self.assertEqual(len(observed), 2)
        torch.testing.assert_close(observed[0], observed[1], atol=0., rtol=0.)
        oracle = foreign@foreign.mH+torch.eye(16)
        self.assertFalse(torch.allclose(observed[0], oracle))

    def test_observe_rejects_negative_slot(self):
        history = CausalMuCovariance(1, 1, "cpu")
        dirs = np.arange(8)[None]
        cov = torch.eye(16).expand(1, 2, 16, 16)
        for bad_slot in (-1, -10, float("nan"), float("inf"), 1.5, True, False):
            with self.subTest(bad_slot=bad_slot), self.assertRaises(ValueError):
                history.observe(bad_slot, [0], [0], dirs, cov)
        for bad_snap_slot in (float("nan"), float("inf"), 1.5, True, False, -1):
            with self.subTest(bad_snap_slot=bad_snap_slot), self.assertRaises(ValueError):
                history.snapshot(bad_snap_slot)
        for bad_ctor in (
            (True, 1, "cpu", 160),
            (1, True, "cpu", 160),
            (1.5, 1, "cpu", 160),
            (1, 1, "cpu", True),
            (1, 1, "cpu", float("nan")),
        ):
            with self.subTest(bad_ctor=bad_ctor), self.assertRaises(ValueError):
                CausalMuCovariance(bad_ctor[0], bad_ctor[1], bad_ctor[2], half_life_slots=bad_ctor[3])
        nan_cov = torch.full((1, 2, 16, 16), float("nan"), dtype=torch.complex64)
        with self.assertRaises(ValueError):
            history.observe(0, [0], [0], dirs, nan_cov)
        self.assertEqual(history.stats()["observed_cell_bands"], 0)
        history.observe(0, [0], [0], dirs, cov)
        self.assertEqual(history.stats()["observed_cell_bands"], 1)

    def test_direct_frozen_covariance_defaults_cb_version_to_none_while_snapshot_tracks_versions(self):
        direct = FrozenMuCovariance(2, 2, None, None, None, "cpu")
        self.assertIsNone(direct.cb_version)
        self.assertIsNone(direct.source_id)
        hist_a = CausalMuCovariance(2, 2, "cpu")
        hist_b = CausalMuCovariance(2, 2, "cpu")
        cold_snap = hist_a.snapshot(4)
        self.assertIsNotNone(cold_snap.cb_version)
        np.testing.assert_array_equal(cold_snap.cb_version, np.zeros((2, 2), dtype=np.int64))
        self.assertIsNotNone(cold_snap.source_id)
        hist_a.observe(4, [0], [0], np.arange(8)[None], torch.eye(16).expand(1, 2, 16, 16))
        warm_snap = hist_a.snapshot(5)
        self.assertEqual(warm_snap.source_id, cold_snap.source_id)
        other_snap = hist_b.snapshot(4)
        self.assertIsNotNone(other_snap.source_id)
        self.assertNotEqual(other_snap.source_id, cold_snap.source_id)

    def test_parallel_eigh_and_whiten_thread_safe_under_num_threads_changes(self):
        import threading

        gen = torch.Generator().manual_seed(123)
        a = torch.randn((64, 16, 16), dtype=torch.complex128, generator=gen)
        herm = a @ a.mH + torch.eye(16, dtype=torch.complex128)
        ref_vals, _ = torch.linalg.eigh(herm)
        chol, _ = torch.linalg.cholesky_ex(herm)
        ref_w = torch.linalg.solve_triangular(chol, torch.eye(16, dtype=torch.complex128).expand_as(chol), upper=False)

        orig_threads = torch.get_num_threads()
        errors = []
        barrier = threading.Barrier(4)

        def worker(tid):
            try:
                barrier.wait(timeout=5.0)
                for step in range(25):
                    if tid == 0:
                        torch.set_num_threads(2 if step % 2 == 0 else 4)
                    vals, vecs = _eigh_cpu_parallel(herm)
                    w = _whiten_cpu_parallel(herm)
                    if step == 0:
                        torch.testing.assert_close(vals, ref_vals, atol=1e-10, rtol=1e-10)
                        torch.testing.assert_close(vecs @ torch.diag_embed(vals.to(torch.complex128)) @ vecs.mH,
                                                   herm, atol=1e-10, rtol=1e-10)
                        torch.testing.assert_close(w, ref_w, atol=1e-10, rtol=1e-10)
            except BaseException as exc:  # pragma: no cover - test assertion captures all failures
                errors.append(exc)

        try:
            threads = [threading.Thread(target=worker, args=(tid,)) for tid in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=30.0)
                self.assertFalse(th.is_alive())
            self.assertEqual(errors, [])
        finally:
            torch.set_num_threads(orig_threads)


if __name__ == "__main__":
    unittest.main()
