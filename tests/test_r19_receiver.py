"""Regression for the 4T receive kernel, sounding clock and spatial power split."""

import unittest

import numpy as np
import torch

from sls.r19_receiver import Receiver, _irc


class Channel:
    def __init__(self, device="cpu"):
        self.device = device
        self.serving = torch.tensor([0,1,0], device=device)
        self.pathloss_db = torch.full((3,),110.,device=device)
        r = torch.Generator(device=device).manual_seed(51)
        self.h = torch.randn((2,3,10,12,4),dtype=torch.complex64,device=device,generator=r)*1e-5

    def links(self,sectors,users,bands,slot):
        # A pure scalar temporal phase has no effect on these test receivers.
        return self.h[sectors,users,bands]


class ReceiverTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_srs_hops_age_rank_and_band_power(self):
        radio = Channel()
        rx = Receiver(radio,device="cpu",seed=12,first_srs_slot=4,report_delay_slots=1,nmse_db=None)
        rx.update_srs(4)
        self.assertFalse(rx.available.any())
        rx.update_srs(5)
        np.testing.assert_array_equal(rx.available.sum(1), [1,1,1])
        np.testing.assert_array_equal(rx.last_report[np.arange(3),[0,1,2]],[4,4,4])
        rx.update_srs(644)
        np.testing.assert_array_equal(rx.available.sum(1), [4,4,4])
        rx.update_srs(645)
        self.assertTrue(rx.available.all())
        np.testing.assert_array_equal(np.sort(rx.last_report,axis=1),
                                      np.tile([4,164,324,484,644],(3,1)))
        pred, rank = rx.estimate([0,1,2], rank_override=[4,1,3])
        self.assertEqual(rank.tolist(), [4,1,3])
        self.assertTrue((pred[1,:,1:] == 0).all())
        expected = np.minimum(17., -90.+10*np.log10(2*np.array([65,65,65,65,13]))+.8*110.)
        np.testing.assert_allclose(rx.power_dbm,np.tile(expected,(3,1)))
        fixed = Receiver(radio,device="cpu",fixed_power=True)
        np.testing.assert_allclose(fixed.prb_w * fixed.band_prbs[None,:],10**(-1.3))
        self.assertLessEqual(rx.subwidth.sum(1).max(),65)

    def test_joint_irc_against_direct_receive_space_covariance(self):
        rng = torch.Generator().manual_seed(79)
        vectors = torch.randn((7,2,16,8),dtype=torch.complex128,generator=rng)
        estimates = _irc(vectors,4)
        for k in range(4):
            idx = 4+k
            other = vectors[..., [i for i in range(8) if i != idx]]
            wanted = vectors[...,idx]
            cov = torch.eye(16,dtype=other.dtype) + other @ other.mH
            direct = (wanted.conj()*torch.linalg.solve(cov,wanted)).sum(-1).real
            torch.testing.assert_close(estimates[...,k],direct)

    def test_physical_rejects_a_rank_exceeding_the_four_transmit_ports(self):
        rx = Receiver(Channel(), device="cpu")
        rx.update_srs(809)
        with self.assertRaisesRegex(ValueError, "rank 0 through 4"):
            rx.physical(809, [0, 1, 2], [1, 1, 5])

    def test_each_active_ue_power_layer_and_suppressed_transmitters(self):
        radio = Channel()
        rx = Receiver(radio,device="cpu",nmse_db=None)
        rx.update_srs(1000)
        b = np.array([2,2,-1])
        pred, rank = rx.estimate(b,[2,4,0])
        act = rx.physical(1010,b,rank)
        alone = rx.physical(1010,b,rank,airtime_mask=[True,False,False])
        self.assertTrue((alone[0,:,:2]+1e-4 >= act[0,:,:2]).all())
        self.assertTrue((alone[1:] == 0).all())
        np.testing.assert_allclose(alone[0,:,:2],pred[0,:,:2],rtol=2e-5)
        self.assertTrue((act[2]==0).all())
        for u in (0,1):
            for f in range(2):
                wanted = radio.h[u,u,4+f].to(torch.complex128) @ rx.beam[u,2,:,:rank[u]].to(torch.complex128)
                wanted *= np.sqrt(rx.prb_w[u,2]/rx.noise_w/rank[u])
                other = radio.h[u,1-u,4+f].to(torch.complex128) @ rx.beam[1-u,2,:,:rank[1-u]].to(torch.complex128)
                other *= np.sqrt(rx.prb_w[1-u,2]/rx.noise_w/rank[1-u])
                for layer in range(rank[u]):
                    peers = torch.cat((other,wanted[:,np.arange(rank[u])!=layer]),dim=-1)
                    cov = torch.eye(12,dtype=wanted.dtype)+peers@peers.mH
                    expected = (wanted[:,layer].conj() * torch.linalg.solve(cov,wanted[:,layer])).sum().real
                    np.testing.assert_allclose(act[u,f,layer],float(expected),rtol=2e-4)
        with self.assertRaisesRegex(ValueError,"one UE per sector"):
            rx.physical(1010,[2,2,2],[1,2,1])

    def test_codebook_precoder_for_accepts_sequences_and_rejects_bool_or_float(self):
        rx = Receiver(Channel(), device="cpu", precoding="codebook")
        rx.update_srs(809)
        expected = rx.precoder_for([0, 1, 2], [0, 1, 2], torch.tensor([1, 2, 3]))
        torch.testing.assert_close(rx.precoder_for([0, 1, 2], [0, 1, 2], [1, 2, 3]), expected)
        torch.testing.assert_close(rx.precoder_for([0, 1, 2], [0, 1, 2], (1, 2, 3)), expected)
        torch.testing.assert_close(rx.precoder_for([0, 1, 2], [0, 1, 2], np.array([1, 2, 3])), expected)
        torch.testing.assert_close(rx.precoder_for(0, 0, np.int64(2)), rx.precoder_for(0, 0, 2))
        for bad in (True, False, np.bool_(True), 1.0, 2.5, "1", 0, 5, [True, 2], [1.0, 2],
                    (0, 2), torch.tensor([True, False]), torch.tensor([1.0, 2.0]),
                    np.array([True, False]), np.array([1.0, 2.0])):
            with self.subTest(bad=bad), self.assertRaises((ValueError, TypeError)):
                rx.precoder_for(0, 0, bad)

    def test_irc_and_svd_srs_handle_extreme_rank_deficient_channels(self):
        # Collinear 1e8 streams in both complex64 and complex128 (2D and 3D).
        for dtype in (torch.complex64, torch.complex128):
            h = torch.zeros((2, 16, 4), dtype=dtype)
            h[:, :, 0] = 1e8
            h[:, :, 1] = 1e8
            h[1, 0, 2] = 10.0
            sinr = _irc(h, 4)
            self.assertTrue(torch.isfinite(sinr).all())
            torch.testing.assert_close(
                sinr[0].double(), torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64), rtol=1e-4, atol=1e-4
            )
            torch.testing.assert_close(
                sinr[1].double(), torch.tensor([1.0, 1.0, 93.75, 0.0], dtype=torch.float64), rtol=1e-4, atol=1e-4
            )
            sinr2d = _irc(h[1], 4)
            torch.testing.assert_close(sinr2d, sinr[1])

        # Non-orthogonal frequency-selective rank-1 channel with extreme gain in SVD update_srs.
        class NonOrthFreqSelRank1:
            def __init__(self):
                self.serving = torch.tensor([0])
                self.pathloss_db = torch.tensor([10.0])
                self.h = torch.zeros((1, 1, 10, 12, 4), dtype=torch.complex64)
                self.h[0, 0, 0::2, 0, 0] = 1e4
                self.h[0, 0, 1::2, 0, 0] = 1e4
                self.h[0, 0, 1::2, 0, 1] = 1e4

            def links(self, sectors, users, bands, slot):
                return self.h[sectors, users, bands]

        rx = Receiver(NonOrthFreqSelRank1(), device="cpu", precoding="svd", nmse_db=None)
        rx.update_srs(5)
        self.assertTrue(np.isfinite(rx.pred).all())
        self.assertTrue(np.isfinite(rx.rates).all())

    def test_srs_report_cache_isolated_across_gc_address_reuse(self):
        import gc
        from sls.r19_receiver import srs_report_cache

        class SizedChannel:
            def __init__(self, n_users, seed):
                self.seed = seed
                self.serving = torch.zeros(n_users, dtype=torch.long)
                self.pathloss_db = torch.full((n_users,), 110.0)
                g = torch.Generator().manual_seed(seed)
                self.h = torch.randn((1, n_users, 10, 12, 4), dtype=torch.complex64, generator=g) * 1e-5

            def links(self, sectors, users, bands, slot):
                return self.h[sectors, users, bands]

        cache = {}
        # Same channel object must hit the cache identically.
        ch0 = SizedChannel(3, seed=7)
        with srs_report_cache(cache):
            rx_a = Receiver(ch0, device="cpu", seed=12, nmse_db=None)
            rx_a.update_srs(5)
            keys_after_a = len(cache)
            rx_b = Receiver(ch0, device="cpu", seed=12, nmse_db=None)
            rx_b.update_srs(5)
            self.assertEqual(len(cache), keys_after_a)
            np.testing.assert_array_equal(rx_a.pred, rx_b.pred)
        del rx_a, rx_b, ch0
        gc.collect()

        # Reusing the same cache dict across newly allocated channels (even if GC reuses id())
        # must never poison or crash due to shape mismatch.
        for n_u in (5, 3, 7, 3):
            ch = SizedChannel(n_u, seed=7)
            with srs_report_cache(cache):
                rx = Receiver(ch, device="cpu", seed=12, nmse_db=None)
                rx.update_srs(5)
                self.assertEqual(rx.pred.shape[0], n_u)
            del rx, ch
            gc.collect()

    def test_interference_loss_decay_uses_calendar_slot(self):
        class SoundingChannel:
            def __init__(self):
                self.serving = torch.tensor([0, 1])
                self.pathloss_db = torch.full((2,), 110.0)
                self.users = 2
                self.subband_prbs = (32, 33)
                self.h = torch.zeros((2, 2, 2, 12, 4), dtype=torch.complex64)
                for k, gain in enumerate((1.0, 0.5, 0.15, 0.04)):
                    self.h[:, :, :, k, k] = gain * 1e-5

            def links(self, sectors, users, bands, slot):
                return self.h[sectors, users, bands]

            def srs_projected_links(self, cells, users, frequencies, pilots, projection, slot):
                return self.h[cells, users, 0] @ (pilots.transpose(-1, -2) @ projection)

        for precoding in ("svd", "codebook"):
            preds = []
            for loss_slot in (3, 4, 8):
                rx = Receiver(SoundingChannel(), device="cpu", rank_policy="headroom",
                              band_prbs=(65,), srs_period_slots=10, srs_model="pilot_ls",
                              srs_csi="ice", precoding=precoding)
                rx._loss_db[:] = 10.0
                rx._loss_slot[:] = loss_slot
                rx.update_srs(9)  # releases sounding slot 3 at calendar_slot 9
                preds.append(float(rx.pred[0, 0, 0, 0, 0]))
            # More recent loss_slot (smaller age = calendar_slot - loss_slot) applies larger loss -> smaller pred.
            self.assertGreater(preds[0], preds[1])
            self.assertGreater(preds[1], preds[2])

    def test_receiver_validates_finite_params_zero_users_and_int_indices(self):
        from sls.r19_srs import estimate_sounding

        radio = Channel()
        for kw in (
            dict(p0_dbm=float("nan")),
            dict(p0_dbm=float("inf")),
            dict(p0_dbm=True),
            dict(alpha=float("nan")),
            dict(max_dbm=float("-inf")),
            dict(noise_figure_db=float("nan")),
            dict(nmse_db=float("inf")),
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                Receiver(radio, device="cpu", **kw)

        # Zero-user mock channel without meta['sectors'] works cleanly.
        class EmptyChannel:
            def __init__(self):
                self.serving = torch.empty(0, dtype=torch.long)
                self.pathloss_db = torch.empty(0, dtype=torch.float32)

            def links(self, sectors, users, bands, slot):
                return torch.empty((*sectors.shape, 12, 4), dtype=torch.complex64)

        rx0 = Receiver(EmptyChannel(), device="cpu", nmse_db=None)
        self.assertEqual((rx0.users, rx0.cells), (0, 0))
        rx0.update_srs(10)
        pred0, rank0 = rx0.estimate([])
        self.assertEqual(pred0.shape, (0, 2, 4))
        self.assertEqual(rank0.shape, (0,))
        phys0 = rx0.physical(10, [], [])
        self.assertEqual(phys0.shape, (0, 2, 4))

        rx0_ls = Receiver(EmptyChannel(), device="cpu", srs_model="pilot_ls", srs_csi="ice")
        rx0_ls.update_srs(20)
        self.assertEqual(rx0_ls.physical(20, [], []).shape, (0, 2, 4))

        # estimate() and physical() reject float and bool truncation.
        rx = Receiver(radio, device="cpu", nmse_db=None)
        rx.update_srs(809)
        for bad in ([0.9, -1.0, 0.0], [True, False, False], np.array([0.0, 1.0, 2.0]), torch.tensor([True, False, True])):
            with self.subTest(bad_band=bad), self.assertRaises(ValueError):
                rx.estimate(bad)
            with self.subTest(bad_phys_band=bad), self.assertRaises(ValueError):
                rx.physical(809, bad, [1, 1, 1])
        for bad_r in ([1.5, 0.0, 0.0], [True, False, False], np.array([1.0, 1.0, 1.0])):
            with self.subTest(bad_override=bad_r), self.assertRaises(ValueError):
                rx.estimate([0, 1, 2], rank_override=bad_r)
            with self.subTest(bad_phys_rank=bad_r), self.assertRaises(ValueError):
                rx.physical(809, [0, 1, 2], bad_r)

        # estimate_sounding empty batch (n = 0) works on CPU (and CUDA if available).
        for dev in (["cpu", "cuda:0"] if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else ["cpu"]):
            h_empty, u_empty = estimate_sounding(
                torch.zeros((0, 256, 20), dtype=torch.complex64, device=dev),
                torch.ones((0, 2), dtype=torch.float32, device=dev),
            )
            self.assertEqual(h_empty.shape, (0, 2, 256, 4))
            self.assertEqual(h_empty.dtype, torch.complex64)
            self.assertEqual(u_empty.shape, (0, 2, 128))
            self.assertEqual(u_empty.dtype, torch.float32)

    def test_mmse_gram_stream_cholesky_and_irc_extreme_rank_deficient_cpu_and_cuda(self):
        from sls.r19_receiver import _mmse_sinr_from_gram, _stream_cholesky

        devices = ["cpu", "cuda:0"] if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else ["cpu"]
        for dev in devices:
            # 1) _mmse_sinr_from_gram: c64 +I retention, 1e308 sym, NaN/Inf guard, rank-1 non-pow2.
            g_c64 = torch.full((1, 2, 2), 1e8, dtype=torch.complex64, device=dev)
            torch.testing.assert_close(
                _mmse_sinr_from_gram(g_c64), torch.ones((1, 2), dtype=torch.float32, device=dev), rtol=1e-4, atol=1e-4
            )
            g_308 = torch.full((1, 4, 4), 1e308, dtype=torch.complex128, device=dev)
            torch.testing.assert_close(
                _mmse_sinr_from_gram(g_308),
                torch.full((1, 4), 1.0 / 3.0, dtype=torch.float64, device=dev),
                rtol=1e-6, atol=1e-6,
            )
            g_nan = torch.eye(2, dtype=torch.complex128, device=dev).unsqueeze(0)
            g_nan[0, 0, 0] = complex(float("nan"), 0.0)
            self.assertTrue(torch.isnan(_mmse_sinr_from_gram(g_nan)).all())

            v = torch.tensor([0.3, 0.5, 0.7, 0.4], dtype=torch.complex128, device=dev)
            v2 = v.abs().square()
            expected_sinr = v2 / (v2.sum() - v2)
            expected_mse = (v2.sum() - v2) / v2.sum()
            for scale in (1e18, 1e20):
                g_v = torch.outer(v, v.conj()).unsqueeze(0) * scale
                torch.testing.assert_close(_mmse_sinr_from_gram(g_v)[0], expected_sinr, rtol=1e-6, atol=1e-6)

            # 2) _stream_cholesky and _irc use SVD without squaring H across scale=1e20..1e100.
            u = torch.tensor([0.3, 0.5, 0.7, 0.4, 0.1, 0.2, 0.6, 0.8], dtype=torch.complex128, device=dev)
            u = u / u.norm()
            eye4 = torch.eye(4, dtype=torch.complex128, device=dev)
            for scale in (1e20, 1e50, 1e100):
                h = torch.outer(u, v).unsqueeze(0) * scale
                chol = _stream_cholesky(h)[0]
                self.assertTrue(torch.isfinite(chol.real).all() and torch.isfinite(chol.imag).all())
                self.assertTrue((chol.diagonal().real > 0).all())
                self.assertTrue(torch.equal(chol, torch.tril(chol)))
                inv = torch.cholesky_solve(eye4, chol)
                torch.testing.assert_close(inv.diagonal().real, expected_mse, rtol=1e-5, atol=1e-5)
                sinr = _irc(h, 4)[0]
                self.assertTrue(torch.isfinite(sinr).all())
                torch.testing.assert_close(sinr, expected_sinr, rtol=1e-5, atol=1e-5)

    def test_channel_cache_key_unhashable_meta_and_receiver_init_guards(self):
        from sls.r19_receiver import _channel_cache_key, srs_report_cache

        class MetaChannel(Channel):
            def __init__(self, meta):
                super().__init__()
                self.meta = meta

        # Unhashable np.ndarray / nested dict / list values in meta stay cache-safe.
        ch_arr = MetaChannel({
            "subband_prbs": np.array([32, 33, 32, 33, 32, 33, 32, 33, 6, 7]),
            "indoor": {"mask": np.array([True, False]), "ids": [0, 1]},
        })
        key = _channel_cache_key(ch_arr, 3, 2, np.array([0, 1, 0]), np.full(3, 110.0))
        self.assertIsNotNone(key)
        self.assertIsInstance(hash(key), int)
        cache = {}
        with srs_report_cache(cache):
            rx1 = Receiver(ch_arr, device="cpu", seed=12, nmse_db=None)
            rx1.update_srs(5)
            n_keys = len(cache)
            rx2 = Receiver(ch_arr, device="cpu", seed=12, nmse_db=None)
            rx2.update_srs(5)
            self.assertEqual(len(cache), n_keys)
            np.testing.assert_array_equal(rx1.pred, rx2.pred)

        # meta = None works safely (including matched_mu carrier_ghz lookup).
        ch_none = MetaChannel(None)
        rx_none = Receiver(ch_none, device="cpu", nmse_db=None)
        self.assertEqual(rx_none.cells, 2)
        ch_none.srs_projected_links = lambda *a, **kw: None
        rx_matched = Receiver(ch_none, device="cpu", srs_model="pilot_ls", srs_csi="ice",
                              mu_irc=True, matched_mu=True)
        self.assertEqual(rx_matched.cells, 2)

        # Invalid band_prbs, srs_period_slots, and non-finite pathloss_db raise ValueError.
        radio = Channel()
        for bad_bands in ((), [], [1], [True, True], [10.5, 10.5], [[65, 65]]):
            with self.subTest(bad_bands=bad_bands), self.assertRaises(ValueError):
                Receiver(radio, device="cpu", band_prbs=bad_bands)
        for bad_period in (True, False, 0, -5, 160.0, "160"):
            with self.subTest(bad_period=bad_period), self.assertRaises(ValueError):
                Receiver(radio, device="cpu", srs_period_slots=bad_period)
        for bad_pl in (float("nan"), float("inf"), float("-inf")):
            bad_radio = Channel()
            bad_radio.pathloss_db = torch.tensor([110.0, bad_pl, 110.0])
            with self.subTest(bad_pl=bad_pl), self.assertRaises(ValueError):
                Receiver(bad_radio, device="cpu")

        # update_srs and physical reject NaN/bool/negative slots and non-bool/wrong-shape airtime_mask,
        # while accepting CPU/CUDA boolean torch.Tensor airtime_mask.
        rx_guard = Receiver(radio, device="cpu")
        for bad_slot in (float("nan"), float("inf"), True, False, -1, 1.5):
            with self.subTest(update_srs_slot=bad_slot), self.assertRaises(ValueError):
                rx_guard.update_srs(bad_slot)
        rx_guard.update_srs(10)
        idle_bands = np.full(rx_guard.users, -1, dtype=int)
        zero_ranks = np.zeros(rx_guard.users, dtype=int)
        for bad_phys_slot in (float("nan"), True, False, -5, 2.5):
            with self.subTest(phys_slot=bad_phys_slot), self.assertRaises(ValueError):
                rx_guard.physical(bad_phys_slot, idle_bands, zero_ranks)
        for bad_mask in (
            np.ones((rx_guard.users, 1), dtype=bool),
            np.ones(rx_guard.users, dtype=float),
            [1, 0, 1][:rx_guard.users],
            torch.ones(rx_guard.users, dtype=torch.int64),
        ):
            with self.subTest(bad_mask=str(type(bad_mask))), self.assertRaises(ValueError):
                rx_guard.physical(10, idle_bands, zero_ranks, airtime_mask=bad_mask)
        cpu_mask = torch.ones(rx_guard.users, dtype=torch.bool)
        self.assertEqual(rx_guard.physical(10, idle_bands, zero_ranks, airtime_mask=cpu_mask).shape, (rx_guard.users, 2, 4))
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            gpu_mask = torch.ones(rx_guard.users, dtype=torch.bool, device="cuda:0")
            self.assertEqual(rx_guard.physical(10, idle_bands, zero_ranks, airtime_mask=gpu_mask).shape, (rx_guard.users, 2, 4))


if __name__ == "__main__":
    unittest.main()
