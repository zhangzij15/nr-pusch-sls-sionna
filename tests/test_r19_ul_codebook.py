"""Unit tests for 3GPP TS 38.211 §6.3.1.5 4-port UL codebook & TS 38.213 §7.1.1 scaling."""
import itertools
import math

import numpy as np
import pytest
import torch

from sls.r19_ul_codebook import (
    CODEBOOK_SUBSETS,
    FULL_POWER_MODES,
    active_ports,
    candidate_tpmis,
    codebook_matrices,
    raw_codebook_matrices,
    select_tpmi,
)


EXPECTED_COUNTS = {
    "nonCoherent": {1: 4, 2: 6, 3: 1, 4: 1},
    "partialAndNonCoherent": {1: 12, 2: 14, 3: 3, 4: 3},
    "fullyAndPartialAndNonCoherent": {1: 28, 2: 22, 3: 7, 4: 5},
}

EXPECTED_RHO = {
    1: [1] * 4 + [2] * 8 + [4] * 16,
    2: [2] * 6 + [4] * 16,
    3: [3] * 1 + [4] * 6,
    4: [4] * 5,
}


def _svd_scores_and_pred(gram, weights, prb_w_over_noise):
    """Reference wideband SVD capacity matching sls/r19_receiver.py:290-319."""
    n_ue = gram.shape[0]
    gram_c = gram.to(torch.complex128)
    w_sub = weights.to(torch.float64)
    snr = prb_w_over_noise.to(torch.float64)
    _, vectors = torch.linalg.eigh((gram_c * w_sub[:, :, None, None]).sum(dim=1))
    vectors = vectors.flip(-1)
    gain = vectors.mH[:, None] @ gram_c @ vectors[:, None]
    gain = gain * snr[:, None, None, None]

    scores = torch.zeros((n_ue, 4), dtype=torch.float64)
    pred = torch.zeros((n_ue, 4, 2, 4), dtype=torch.float32)
    for r in (1, 2, 3, 4):
        gram_r = gain[..., :r, :r] / float(r)
        block = gram_r + torch.eye(r, dtype=torch.complex128)
        inverse = torch.linalg.inv(block)
        response = (gram_r @ inverse).diagonal(dim1=-2, dim2=-1).real.clamp_min(0.0)
        sinr = response / inverse.diagonal(dim1=-2, dim2=-1).real
        scores[:, r - 1] = ((torch.log1p(sinr) / math.log(2.0)).sum(dim=-1) * w_sub).sum(dim=-1)
        pred[:, r - 1, :, :r] = sinr.to(torch.float32)
    return scores, pred


def test_counts_subset_nesting_and_immutability():
    assert CODEBOOK_SUBSETS == (
        "nonCoherent",
        "partialAndNonCoherent",
        "fullyAndPartialAndNonCoherent",
    )
    assert FULL_POWER_MODES == ("full", "mode1")
    assert sum(EXPECTED_COUNTS["fullyAndPartialAndNonCoherent"].values()) == 62
    assert sum(EXPECTED_COUNTS["partialAndNonCoherent"].values()) == 32
    assert sum(EXPECTED_COUNTS["nonCoherent"].values()) == 12

    for rank in (1, 2, 3, 4):
        full_cb = codebook_matrices(
            rank, subset="fullyAndPartialAndNonCoherent",
            full_power_mode="full", dtype=torch.complex128,
        )
        part_cb = codebook_matrices(
            rank, subset="partialAndNonCoherent",
            full_power_mode="full", dtype=torch.complex128,
        )
        non_cb = codebook_matrices(
            rank, subset="nonCoherent",
            full_power_mode="full", dtype=torch.complex128,
        )
        assert full_cb.shape == (EXPECTED_COUNTS["fullyAndPartialAndNonCoherent"][rank], 4, rank)
        assert part_cb.shape == (EXPECTED_COUNTS["partialAndNonCoherent"][rank], 4, rank)
        assert non_cb.shape == (EXPECTED_COUNTS["nonCoherent"][rank], 4, rank)
        assert torch.equal(non_cb, part_cb[: non_cb.shape[0]])
        assert torch.equal(part_cb, full_cb[: part_cb.shape[0]])

        # Returned tensors must be isolated copies (caller mutation cannot corrupt cache).
        snapshot = full_cb.clone()
        full_cb.zero_()
        fresh = codebook_matrices(
            rank, subset="fullyAndPartialAndNonCoherent",
            full_power_mode="full", dtype=torch.complex128,
        )
        assert torch.equal(fresh, snapshot)

        # numpy integer rank is accepted cleanly.
        assert codebook_matrices(np.int64(rank)).shape == (
            EXPECTED_COUNTS["fullyAndPartialAndNonCoherent"][rank], 4, rank
        )


def test_mode1_signalled_tpmis_and_scaling():
    subsets = {
        "partialAndNonCoherent": [range(16), range(14), range(3), range(3)],
        "nonCoherent": [(0, 1, 2, 3, 13), range(7), (0, 1), (0,)],
    }
    for subset, ranks in subsets.items():
        for rank, ids in enumerate(ranks, 1):
            ids = list(ids)
            assert candidate_tpmis(rank, subset, full_power_mode="mode1").tolist() == ids
            actual = codebook_matrices(rank, subset=subset, full_power_mode="mode1", dtype=torch.complex128)
            torch.testing.assert_close(actual, math.sqrt(rank) * raw_codebook_matrices(rank)[ids])
    with pytest.raises(ValueError):
        codebook_matrices(1, subset="fullyAndPartialAndNonCoherent", full_power_mode="mode1")


def test_mode1_restores_four_port_beams_and_reports_radiated_power():
    from sls.r19_receiver import Receiver

    weights = torch.full((1, 2), 0.5, dtype=torch.float64)
    for subset, expected, channel in (
        ("partialAndNonCoherent", 12, [1, 1, 1, 1]),
        ("nonCoherent", 13, [1, 1, -1j, -1j]),
    ):
        h = torch.tensor(channel, dtype=torch.complex128).view(1, 1, 1, 4)
        gram = (h.mH @ h).expand(1, 2, 4, 4)
        _, ids, _, sinr = select_tpmi(gram, weights, torch.ones(1), subset=subset, full_power_mode="mode1")
        assert ids[0, 0].item() == expected
        torch.testing.assert_close(sinr[0, 0, :, 0], torch.full((2,), 4.0))

    rx = Receiver.__new__(Receiver)
    rx.users, rx.band_count = 3, 1
    rx.precoding, rx.full_power_mode = "codebook", "mode1"
    rx.power_dbm = np.full((3, 1), 17.0)
    rx.tpmi = np.zeros((3, 1, 4), dtype=int)
    rx.tpmi[:, 0, 0] = [0, 4, 12]
    actual = rx.emitted_power_dbm([0, 1, 2], [0, 0, 0], [1, 1, 1])
    np.testing.assert_allclose(actual, 17.0 + 10 * np.log10([0.25, 0.5, 1.0]), atol=1e-12)


def test_has_rank_headroom_bounds_and_rank3_weakest_layer():
    from sls.r19_receiver import Receiver

    rx = Receiver.__new__(Receiver)
    rx.users, rx.band_count = 4, 2
    rx.precoding, rx.full_power_mode = "codebook", "mode1"
    # Rank-1 TPMIs: 0 (rho=1, p=1/4), 4 (rho=2, p=1/2), 12 (rho=4, p=1), 13 (rho=4, p=1)
    # Rank-3 TPMIs: 0 (rho=3, layers [1/4,1/4,1/4]), 1 & 2 (rho=4, layers [1/2,1/4,1/4]),
    #               3 (rho=4, layers [1/3,1/3,1/3])
    rx.tpmi = np.zeros((4, 2, 4), dtype=np.int64)
    rx.tpmi[:, 0, 0] = [0, 4, 12, 13]
    rx.tpmi[:, 0, 2] = [1, 1, 2, 3]
    rx.tpmi[:, 1, 0] = [12, 4, 0, 13]
    rx.tpmi[:, 1, 2] = [1, 2, 0, 3]

    # Required dB for rank 3 relative to rank 1:
    # UE 0 band 0: p1=1/4, p3_min=1/4 (TPMI 1) -> 0 dB (even negative headroom passes)
    # UE 1 band 0: p1=1/2, p3_min=1/4 (TPMI 1) -> 3.0103 dB (NOT mean 1.76 dB!)
    # UE 2 band 0: p1=1.0, p3_min=1/4 (TPMI 2) -> 6.0206 dB (NOT mean 4.77 dB!)
    # UE 3 band 0: p1=1.0, p3_min=1/3 (TPMI 3) -> 4.7712 dB
    rx.headroom_db = np.array([
        [-5.0, 5.5],   # band 0: 0 dB needed -> True; band 1: 6.02 dB needed -> False
        [2.5, 3.1],    # band 0: 3.01 dB needed -> False (mean would wrongly pass!); band 1: 3.01 dB -> True
        [5.5, -1.0],   # band 0: 6.02 dB needed -> False (mean 4.77 would wrongly pass!); band 1: 0 dB -> True
        [5.0, 4.5],    # band 0: 4.77 dB needed -> True; band 1: 4.77 dB needed -> False
    ], dtype=np.float64)
    expected = np.array([
        [True, False],
        [False, True],
        [False, True],
        [True, False],
    ], dtype=bool)
    np.testing.assert_array_equal(rx.has_rank_headroom(3), expected)
    np.testing.assert_array_equal(rx.has_rank_headroom(3, [0, 1, 2, 3], [0, 0, 0, 0]), expected[:, 0])
    np.testing.assert_array_equal(rx.has_rank_headroom(3, [0, 1, 2, 3], [1, 1, 1, 1]), expected[:, 1])

    # Exact threshold crossing at 6.0206 dB for Rank-3 TPMI 1/2 from 4-port Rank-1.
    rx.headroom_db[2, 0] = 10.0 * math.log10(4.0) + 1e-9
    assert bool(rx.has_rank_headroom(3, [2], [0])[0]) is True
    rx.headroom_db[2, 0] = 10.0 * math.log10(4.0) - 1e-9
    assert bool(rx.has_rank_headroom(3, [2], [0])[0]) is False

    # Bounds checks match emitted_power_dbm: reject negative and out-of-range indices.
    for bad_u, bad_b in (([-1], [0]), ([4], [0]), ([0], [-1]), ([0], [2])):
        with pytest.raises(ValueError):
            rx.has_rank_headroom(2, bad_u, bad_b)
        with pytest.raises(ValueError):
            rx.has_rank_headroom(1, bad_u, bad_b)


def test_invalid_arguments_raise():
    for bad_rank in (0, 5, -1, 1.5, True, "1"):
        with pytest.raises(ValueError):
            codebook_matrices(bad_rank)
        with pytest.raises(ValueError):
            active_ports(bad_rank)
        with pytest.raises(ValueError):
            raw_codebook_matrices(bad_rank)

    with pytest.raises(ValueError):
        codebook_matrices(1, subset="invalidSubset")
    with pytest.raises(ValueError):
        codebook_matrices(1, full_power_mode="mode2")

    gram = torch.eye(4, dtype=torch.complex128).expand(3, 2, 4, 4).clone()
    weights = torch.full((3, 2), 0.5, dtype=torch.float64)
    snr = torch.ones(3, dtype=torch.float64)

    with pytest.raises(ValueError):
        select_tpmi(gram[:, :1], weights, snr)
    with pytest.raises(ValueError):
        select_tpmi(gram, weights[:, :1], snr)
    with pytest.raises(ValueError):
        select_tpmi(gram, weights, snr[:2])
    with pytest.raises(ValueError):
        select_tpmi(gram, -weights, snr)
    with pytest.raises(ValueError):
        select_tpmi(gram, weights, -snr)


def test_verbatim_match_sionna_ts38211():
    """Cross-check all 62 raw matrices and the signalled mode1 matrices verbatim against Sionna TS 38.211 tables."""
    sionna_nr = pytest.importorskip("sionna.phy.nr")
    PUSCHConfig = sionna_nr.PUSCHConfig

    checked = 0
    for rank in (1, 2, 3, 4):
        raw = raw_codebook_matrices(rank, dtype=torch.complex128).numpy()
        mode1 = codebook_matrices(
            rank, subset="partialAndNonCoherent", full_power_mode="mode1", dtype=torch.complex128
        ).numpy()
        n_tpmi = EXPECTED_COUNTS["fullyAndPartialAndNonCoherent"][rank]
        assert raw.shape == (n_tpmi, 4, rank)

        cfg = PUSCHConfig()
        cfg.num_antenna_ports = 4
        cfg.precoding = "codebook"
        cfg.num_layers = rank

        for tpmi in range(n_tpmi):
            cfg.tpmi = tpmi
            ref = np.asarray(cfg.precoding_matrix, dtype=np.complex128)
            assert ref.shape == (4, rank)
            assert np.max(np.abs(raw[tpmi] - ref)) < 1e-15, (
                f"raw mismatch at rank={rank}, tpmi={tpmi}"
            )
            if tpmi < len(mode1):
                assert np.max(np.abs(mode1[tpmi] / math.sqrt(rank) - ref)) < 1e-15, (
                    f"mode1/sqrt(r) mismatch at rank={rank}, tpmi={tpmi}"
                )
            checked += 1

    assert checked == 62


def test_orthogonality_gram_structure_and_per_pa_power():
    """Verify strict column orthogonality, exact per-PA row power, and Frobenius norms."""
    for rank in (1, 2, 3, 4):
        raw = raw_codebook_matrices(rank, dtype=torch.complex128)
        w_mode1 = math.sqrt(rank) * raw
        w_full = codebook_matrices(rank, full_power_mode="full", dtype=torch.complex128)
        rho = active_ports(rank)
        eye = torch.eye(rank, dtype=torch.complex128)
        off_mask = ~torch.eye(rank, dtype=torch.bool)

        for tpmi in range(raw.shape[0]):
            r_val = float(rank)
            rho_val = float(rho[tpmi].item())

            # 1) Verbatim TS 38.211 raw per-port power invariant: active rows == 1/4, inactive == 0.
            raw_row_pow = raw[tpmi].abs().square().sum(dim=-1)
            active_mask = raw_row_pow > 0.0
            assert int(active_mask.sum().item()) == int(rho_val)
            assert torch.allclose(
                raw_row_pow[active_mask],
                torch.full((int(rho_val),), 0.25, dtype=torch.float64),
                atol=1e-15,
                rtol=0.0,
            )
            assert torch.all(raw_row_pow[~active_mask] == 0.0)

            # 2) mode1 == sqrt(r) * W_raw; per-active-port radiated power == 1/4; total == rho/4.
            assert (w_mode1[tpmi] - math.sqrt(r_val) * raw[tpmi]).abs().max().item() < 1e-15
            m1_row_pow = w_mode1[tpmi].abs().square().sum(dim=-1) / r_val
            assert torch.allclose(
                m1_row_pow[active_mask],
                torch.full((int(rho_val),), 0.25, dtype=torch.float64),
                atol=1e-15,
                rtol=0.0,
            )
            assert abs(w_mode1[tpmi].abs().square().sum().item() / r_val - rho_val / 4.0) < 1e-14

            # 3) full == sqrt(4/rho) * mode1; per-active-port radiated power == 1/rho; total == 1.0.
            assert (
                w_full[tpmi] - math.sqrt(4.0 / rho_val) * w_mode1[tpmi]
            ).abs().max().item() < 1e-15
            full_row_pow = w_full[tpmi].abs().square().sum(dim=-1) / r_val
            assert torch.allclose(
                full_row_pow[active_mask],
                torch.full((int(rho_val),), 1.0 / rho_val, dtype=torch.float64),
                atol=1e-15,
                rtol=0.0,
            )
            assert abs(w_full[tpmi].abs().square().sum().item() / r_val - 1.0) < 1e-14

            # 4) Strict mutual column orthogonality across all 62 matrices in both modes.
            gram_m1 = w_mode1[tpmi].mH @ w_mode1[tpmi]
            gram_full = w_full[tpmi].mH @ w_full[tpmi]
            if rank > 1:
                assert gram_m1[off_mask].abs().max().item() < 1e-14
                assert gram_full[off_mask].abs().max().item() < 1e-14

            # 5) Column Gram exact diagonal values.
            if rank == 3 and tpmi in (1, 2):
                # Table 6.3.1.5-6 partial-coherent Rank-3 TPMIs 1, 2 (rho=4):
                # all 4 PAs radiate P_PUSCH/4, giving W^H W = diag(3/2, 3/4, 3/4).
                expected_diag = torch.diag(
                    torch.tensor([1.5, 0.75, 0.75], dtype=torch.complex128)
                )
                assert (gram_m1 - expected_diag).abs().max().item() < 1e-14
                assert (gram_full - expected_diag).abs().max().item() < 1e-14
            else:
                assert (gram_m1 - (rho_val / 4.0) * eye).abs().max().item() < 1e-14
                assert (gram_full - eye).abs().max().item() < 1e-14


def test_active_ports_and_mode1_db_backoff():
    """Verify exact active port counts and TS 38.213 §7.1.1 mode1 vs full dB backoff."""
    expected_db = {
        1: 10.0 * math.log10(0.25),   # -6.020599913279624 dB
        2: 10.0 * math.log10(0.50),   # -3.010299956639812 dB
        3: 10.0 * math.log10(0.75),   # -1.2493873660829995 dB
        4: 0.0,
    }
    for rank in (1, 2, 3, 4):
        rho = active_ports(rank)
        assert rho.dtype == torch.int64
        assert rho.tolist() == EXPECTED_RHO[rank]
        for subset in CODEBOOK_SUBSETS:
            rho_sub = active_ports(rank, subset=subset)
            n_sub = EXPECTED_COUNTS[subset][rank]
            assert rho_sub.tolist() == EXPECTED_RHO[rank][:n_sub]

        w_m1 = codebook_matrices(rank, subset="partialAndNonCoherent", full_power_mode="mode1", dtype=torch.complex128)
        w_full = codebook_matrices(rank, full_power_mode="full", dtype=torch.complex128)
        p_m1 = w_m1.abs().square().sum(dim=(-2, -1)) / float(rank)
        p_full = w_full[:len(w_m1)].abs().square().sum(dim=(-2, -1)) / float(rank)
        db_diff = 10.0 * torch.log10(p_m1 / p_full)
        for tpmi, rho_i in enumerate(EXPECTED_RHO[rank][:len(w_m1)]):
            assert abs(db_diff[tpmi].item() - expected_db[rho_i]) < 1e-12

    # End-to-end post-MMSE SINR check on identity channel H = I_4 (Gram = I_4).
    gram_eye = torch.eye(4, dtype=torch.complex128).expand(1, 2, 4, 4).clone()
    weights = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    snr = torch.tensor([100.0], dtype=torch.float64)
    for mode in FULL_POWER_MODES:
        beams, _, _, pred = select_tpmi(gram_eye, weights, snr, subset="nonCoherent", full_power_mode=mode)
        for rank in range(1, 5):
            w = beams[0, rank - 1, :, :rank].to(torch.complex128)
            expected = snr[0] * (w.mH @ w).diagonal().real / rank
            torch.testing.assert_close(pred[0, rank - 1, 0, :rank].double(), expected, rtol=1e-6, atol=1e-8)


def test_pairwise_distinctness_up_to_permutation_and_phase():
    """All TPMIs within each rank are pairwise distinct up to column permutation & phase."""
    for rank in (1, 2, 3, 4):
        w = codebook_matrices(rank, full_power_mode="full", dtype=torch.complex128)
        # Unit-normalize every column so comparison checks exact beamforming directions.
        u = w / w.abs().square().sum(dim=-2, keepdim=True).sqrt()
        perms = list(itertools.permutations(range(rank)))
        n_tpmi = u.shape[0]
        min_pair_dist = float("inf")
        for i in range(n_tpmi):
            for j in range(i + 1, n_tpmi):
                # Overlap matrix |u_i^H u_j| has entries in [0, 1]; equal iff some perm has all 1s.
                overlap = (u[i].mH @ u[j]).abs()
                best_perm_mismatch = min(
                    max(1.0 - overlap[col, perm[col]].item() for col in range(rank))
                    for perm in perms
                )
                min_pair_dist = min(min_pair_dist, best_perm_mismatch)
                assert best_perm_mismatch > 0.1, (
                    f"Duplicate/equivalent TPMIs at rank={rank}: ({i}, {j}) "
                    f"mismatch={best_perm_mismatch}"
                )
        assert min_pair_dist > 0.1


def test_select_tpmi_matches_bruteforce():
    """Vectorized select_tpmi matches explicit scalar/loop reference across all configs."""
    gen = torch.Generator().manual_seed(2026)
    n_ue = 10
    h_re = torch.randn((n_ue, 2, 16, 4), dtype=torch.float64, generator=gen)
    h_im = torch.randn((n_ue, 2, 16, 4), dtype=torch.float64, generator=gen)
    h = torch.complex(h_re, h_im) / math.sqrt(2.0)
    gram = h.mH @ h

    w0 = torch.linspace(0.25, 0.75, n_ue, dtype=torch.float64)
    weights = torch.stack((w0, 1.0 - w0), dim=-1)
    snr_db = torch.linspace(-5.0, 25.0, n_ue, dtype=torch.float64)
    snr_lin = 10.0 ** (snr_db / 10.0)

    for subset in CODEBOOK_SUBSETS:
        for mode in FULL_POWER_MODES:
            if mode == "mode1" and subset == "fullyAndPartialAndNonCoherent":
                continue
            rank_beams, tpmi_idx, scores, pred = select_tpmi(
                gram, weights, snr_lin, subset=subset, full_power_mode=mode
            )
            assert rank_beams.shape == (n_ue, 4, 4, 4)
            assert rank_beams.dtype == torch.complex64
            assert tpmi_idx.shape == (n_ue, 4)
            assert tpmi_idx.dtype == torch.int64
            assert scores.shape == (n_ue, 4)
            assert scores.dtype == torch.float64
            assert pred.shape == (n_ue, 4, 2, 4)
            assert pred.dtype == torch.float32

            for rank in (1, 2, 3, 4):
                cb = codebook_matrices(
                    rank, subset=subset, full_power_mode=mode, dtype=torch.complex128
                )
                # Zero padding beyond active rank columns/layers.
                if rank < 4:
                    assert torch.all(rank_beams[:, rank - 1, :, rank:] == 0)
                    assert torch.all(pred[:, rank - 1, :, rank:] == 0)

                for u_i in range(n_ue):
                    best_cap = -1.0
                    best_m = -1
                    best_sinr = None
                    for m in range(cb.shape[0]):
                        w_m = cb[m]
                        sinr_f = []
                        cap_m = 0.0
                        for f in (0, 1):
                            h_eff = h[u_i, f] @ w_m * math.sqrt(snr_lin[u_i].item() / float(rank))
                            g_eff = h_eff.mH @ h_eff
                            inv_block = torch.linalg.inv(
                                g_eff + torch.eye(rank, dtype=torch.complex128)
                            )
                            resp = (g_eff @ inv_block).diagonal().real.clamp_min(0.0)
                            s_f = resp / inv_block.diagonal().real
                            sinr_f.append(s_f)
                            cap_m += weights[u_i, f].item() * (
                                torch.log1p(s_f).sum().item() / math.log(2.0)
                            )
                        if cap_m > best_cap:
                            best_cap = cap_m
                            best_m = m
                            best_sinr = torch.stack(sinr_f, dim=0)

                    assert tpmi_idx[u_i, rank - 1].item() == candidate_tpmis(rank, subset, full_power_mode=mode)[best_m].item()
                    assert math.isclose(
                        scores[u_i, rank - 1].item(), best_cap, rel_tol=1e-12, abs_tol=1e-12
                    )
                    assert torch.allclose(
                        rank_beams[u_i, rank - 1, :, :rank],
                        cb[best_m].to(torch.complex64),
                        atol=1e-6,
                        rtol=0.0,
                    )
                    assert torch.allclose(
                        pred[u_i, rank - 1, :, :rank],
                        best_sinr.to(torch.float32),
                        rtol=1e-6,
                        atol=1e-6,
                    )


def test_select_tpmi_edge_cases():
    """Empty batch, zero SNR, and single-port aligned channel behave cleanly."""
    # Empty batch (N = 0).
    empty_g = torch.zeros((0, 2, 4, 4), dtype=torch.complex128)
    empty_w = torch.zeros((0, 2), dtype=torch.float64)
    empty_snr = torch.zeros((0,), dtype=torch.float64)
    beams, idx, scores, pred = select_tpmi(empty_g, empty_w, empty_snr)
    assert beams.shape == (0, 4, 4, 4) and beams.dtype == torch.complex64
    assert idx.shape == (0, 4) and idx.dtype == torch.int64
    assert scores.shape == (0, 4) and scores.dtype == torch.float64
    assert pred.shape == (0, 4, 2, 4) and pred.dtype == torch.float32

    # Zero SNR produces finite zeros without NaN.
    g = torch.eye(4, dtype=torch.complex128).expand(2, 2, 4, 4).clone()
    w = torch.full((2, 2), 0.5, dtype=torch.float64)
    zero_snr = torch.zeros(2, dtype=torch.float64)
    beams, idx, scores, pred = select_tpmi(g, w, zero_snr)
    assert torch.isfinite(scores).all() and torch.all(scores == 0.0)
    assert torch.isfinite(pred).all() and torch.all(pred == 0.0)

    # Single dominant antenna port p=2 must select Rank-1 nonCoherent TPMI 2.
    g_port2 = torch.zeros((1, 2, 4, 4), dtype=torch.complex128)
    g_port2[:, :, 2, 2] = 5.0
    for mode in FULL_POWER_MODES:
        _, idx_p2, _, _ = select_tpmi(
            g_port2,
            torch.tensor([[0.5, 0.5]], dtype=torch.float64),
            torch.tensor([10.0], dtype=torch.float64),
            subset="nonCoherent",
            full_power_mode=mode,
        )
        assert idx_p2[0, 0].item() == 2


def test_capacity_monotonicity():
    """Verify subset monotonicity (nonCoherent <= partial <= full <= SVD) across power modes."""
    gen = torch.Generator().manual_seed(777)
    n_ue = 64

    # 1) Frequency-flat channels (G_0 == G_1) where equal-power SVD is exact upper bound
    #    for every semi-unitary precoder (W^H W = I_r).
    h_flat = torch.complex(
        torch.randn((n_ue, 1, 16, 4), dtype=torch.float64, generator=gen),
        torch.randn((n_ue, 1, 16, 4), dtype=torch.float64, generator=gen),
    ) / math.sqrt(2.0)
    gram_flat = (h_flat.mH @ h_flat).expand(n_ue, 2, 4, 4).contiguous()

    # 2) Frequency-selective channels (independent G_0, G_1).
    h_sel = torch.complex(
        torch.randn((n_ue, 2, 16, 4), dtype=torch.float64, generator=gen),
        torch.randn((n_ue, 2, 16, 4), dtype=torch.float64, generator=gen),
    ) / math.sqrt(2.0)
    gram_sel = h_sel.mH @ h_sel

    weights = torch.full((n_ue, 2), 0.5, dtype=torch.float64)
    snr = 10.0 ** (torch.linspace(-3.0, 20.0, n_ue, dtype=torch.float64) / 10.0)

    for label, gram in (("flat", gram_flat), ("selective", gram_sel)):
        res = {}
        for mode in FULL_POWER_MODES:
            for subset in CODEBOOK_SUBSETS:
                if mode == "mode1" and subset == "fullyAndPartialAndNonCoherent":
                    continue
                _, _, sc, _ = select_tpmi(
                    gram, weights, snr, subset=subset, full_power_mode=mode
                )
                res[(mode, subset)] = sc

        # Exact per-UE, per-rank subset nesting monotonicity in both power modes.
        for mode in FULL_POWER_MODES:
            sc_non = res[(mode, "nonCoherent")]
            sc_part = res[(mode, "partialAndNonCoherent")]
            sc_full = res[("full", "fullyAndPartialAndNonCoherent")]
            assert torch.all(sc_non <= sc_part + 1e-12), f"{label}/{mode}: non <= part failed"
            assert torch.all(sc_part <= sc_full + 1e-12), f"{label}/{mode}: part <= full failed"
            # Best-rank capacity must also be monotone across subsets.
            assert torch.all(sc_non.max(dim=1).values <= sc_part.max(dim=1).values + 1e-12)
            assert torch.all(sc_part.max(dim=1).values <= sc_full.max(dim=1).values + 1e-12)

        # Compare against wideband SVD (sls/r19_receiver.py formula).
        svd_sc, _ = _svd_scores_and_pred(gram, weights, snr)
        if label == "flat":
            # For Ranks 1, 2, 4 every "full" TPMI satisfies W^H W = I_r, so SVD is a strict
            # per-UE mathematical upper bound on frequency-flat channels.
            for r_idx in (0, 1, 3):
                assert torch.all(
                    res[("full", "fullyAndPartialAndNonCoherent")][:, r_idx]
                    <= svd_sc[:, r_idx] + 1e-12
                )
            # For Rank 3 nonCoherent (TPMI 0, W^H W = I_3), SVD is also a strict per-UE upper bound.
            assert torch.all(res[("full", "nonCoherent")][:, 2] <= svd_sc[:, 2] + 1e-12)

        # Mean capacity across UEs strictly follows nonCoherent <= partial <= full <= SVD
        # at every rank and at best-rank selection (for both flat and frequency-selective channels).
        for r_idx in range(4):
            m_non = res[("full", "nonCoherent")][:, r_idx].mean().item()
            m_part = res[("full", "partialAndNonCoherent")][:, r_idx].mean().item()
            m_full = res[("full", "fullyAndPartialAndNonCoherent")][:, r_idx].mean().item()
            m_svd = svd_sc[:, r_idx].mean().item()
            assert m_non <= m_part <= m_full <= m_svd + 1e-12

        assert (
            res[("full", "nonCoherent")].max(dim=1).values.mean().item()
            <= res[("full", "partialAndNonCoherent")].max(dim=1).values.mean().item()
            <= res[("full", "fullyAndPartialAndNonCoherent")].max(dim=1).values.mean().item()
            <= svd_sc.max(dim=1).values.mean().item() + 1e-12
        )


def test_select_tpmi_finite_validation_and_rank_deficient_high_snr_fallback():
    gram_id = torch.eye(4, dtype=torch.complex128).expand(2, 2, 4, 4).clone()
    w = torch.full((2, 2), 0.5, dtype=torch.float64)
    snr = torch.ones(2, dtype=torch.float64)

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_snr = snr.clone()
        bad_snr[0] = bad_val
        with pytest.raises(ValueError):
            select_tpmi(gram_id, w, bad_snr)
        bad_w = w.clone()
        bad_w[0, 0] = bad_val
        with pytest.raises(ValueError):
            select_tpmi(gram_id, bad_w, snr)
        bad_g = gram_id.clone()
        bad_g[0, 0, 0, 0] = complex(bad_val, 0.0)
        with pytest.raises(ValueError):
            select_tpmi(bad_g, w, snr)

    from sls.r19_ul_codebook import _mmse_sinr_from_gram

    devices = ["cpu", "cuda:0"] if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else ["cpu"]
    for dev in devices:
        v_all = torch.full((4,), 0.5, dtype=torch.complex128, device=dev)
        g_all = torch.outer(v_all, v_all.conj()).expand(2, 2, 4, 4).contiguous()
        v_pair = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.complex128, device=dev) / math.sqrt(2.0)
        g_pair = torch.outer(v_pair, v_pair.conj()).expand(2, 2, 4, 4).contiguous()
        weights = torch.full((2, 2), 0.5, dtype=torch.float64, device=dev)

        # Direct SPD eigh fallback (trace > 1e13) preserves well-conditioned diagonal and avoids LinAlgError at 1e20.
        g_diag_hi = torch.diag(torch.tensor([2e13, 10.0], dtype=torch.complex128, device=dev)).unsqueeze(0)
        torch.testing.assert_close(
            _mmse_sinr_from_gram(g_diag_hi), torch.tensor([[2e13, 10.0]], dtype=torch.float64, device=dev),
            rtol=1e-6, atol=1e-6,
        )
        g_exact_r1 = torch.full((1, 2, 2), 0.5e20, dtype=torch.complex128, device=dev)
        sinr_r1 = _mmse_sinr_from_gram(g_exact_r1)
        assert torch.isfinite(sinr_r1).all() and (sinr_r1 >= 0).all()

        # Within float64 dynamic range (1e12), every rank-2 nonCoherent TPMI on g_all gives [1, 1].
        _, _, _, pred_12 = select_tpmi(
            g_all, weights, torch.full((2,), 1e12, dtype=torch.float64, device=dev),
            subset="nonCoherent", full_power_mode="full",
        )
        torch.testing.assert_close(
            pred_12[0, 1, :, :2], torch.ones((2, 2), dtype=torch.float32, device=dev), rtol=1e-4, atol=1e-4
        )

        # At 1e18..1e20 (where unguarded linalg.inv raises LinAlgError), fallback stays finite & non-negative.
        for scale in (1e18, 1e20):
            snr_hi = torch.full((2,), scale, dtype=torch.float64, device=dev)
            _, _, scores_all, pred_all = select_tpmi(
                g_all, weights, snr_hi, subset="nonCoherent", full_power_mode="full"
            )
            assert torch.isfinite(scores_all).all()
            assert torch.isfinite(pred_all).all()
            assert (pred_all >= 0).all()
            _, idx_pair, scores_pair, pred_pair = select_tpmi(
                g_pair, weights, snr_hi, subset="nonCoherent", full_power_mode="full"
            )
            assert torch.isfinite(scores_pair).all()
            assert torch.isfinite(pred_pair).all()
            assert (pred_pair >= 0).all()
            # TPMI 1 (ports 0 & 2) avoids mutual interference on [1,1,0,0]/sqrt(2): layer 0 gets scale/4, layer 1 gets 0.
            assert idx_pair[0, 1].item() == 1
            torch.testing.assert_close(
                pred_pair[0, 1, :, :2],
                torch.tensor([[scale * 0.25, 0.0], [scale * 0.25, 0.0]], dtype=torch.float32, device=dev),
                rtol=1e-4, atol=1e-4,
            )


def test_mmse_sinr_from_gram_c64_overflow_nonfinite_and_rank1_non_pow2():
    from sls.r19_ul_codebook import _mmse_sinr_from_gram

    devices = ["cpu", "cuda:0"] if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else ["cpu"]
    for dev in devices:
        # 1) complex64 with trace ~ 1e8 preserves +I accuracy instead of becoming singular.
        g_c64 = torch.full((1, 2, 2), 1e8, dtype=torch.complex64, device=dev)
        sinr_c64 = _mmse_sinr_from_gram(g_c64)
        assert sinr_c64.dtype == torch.float32
        torch.testing.assert_close(sinr_c64, torch.ones((1, 2), dtype=torch.float32, device=dev), rtol=1e-4, atol=1e-4)

        g_diag_c64 = torch.diag(torch.tensor([1e8, 10.0], dtype=torch.complex64, device=dev)).unsqueeze(0)
        torch.testing.assert_close(
            _mmse_sinr_from_gram(g_diag_c64),
            torch.tensor([[1e8, 10.0]], dtype=torch.float32, device=dev),
            rtol=1e-5, atol=1e-5,
        )

        # 2) Overflow-safe symmetrization 0.5*g + 0.5*g.mH handles 1e308 without inf/NaN.
        g_308 = torch.full((1, 4, 4), 1e308, dtype=torch.complex128, device=dev)
        sinr_308 = _mmse_sinr_from_gram(g_308)
        assert torch.isfinite(sinr_308).all()
        torch.testing.assert_close(
            sinr_308, torch.full((1, 4), 1.0 / 3.0, dtype=torch.float64, device=dev), rtol=1e-6, atol=1e-6
        )

        # 3) Non-finite entries return NaN cleanly without crashing CUDA eigh.
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            g_bad = torch.eye(2, dtype=torch.complex128, device=dev).unsqueeze(0)
            g_bad[0, 0, 0] = complex(bad_val, 0.0)
            out_bad = _mmse_sinr_from_gram(g_bad)
            assert torch.isnan(out_bad).all()

        # 4) Non-power-of-2 rank-1 Gram at 1e18..1e20 matches exact Sherman-Morrison (no +60 dB phantom SINR).
        v = torch.tensor([0.3, 0.5, 0.7, 0.4], dtype=torch.complex128, device=dev)
        v2 = v.abs().square()
        expected = v2 / (v2.sum() - v2)
        for scale in (1e18, 1e20):
            g_r1 = torch.outer(v, v.conj()).unsqueeze(0) * scale
            got = _mmse_sinr_from_gram(g_r1)[0]
            assert torch.isfinite(got).all()
            torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-6)
