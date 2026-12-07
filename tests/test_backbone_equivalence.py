"""Exact numerical equivalence check against sibling SLS_sionna reference repository."""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
import torch

from sls.api import resolve_device
from sls.engine import BANDS, NETWORK, draw_channel, drop_fingerprint, simulate
from sls.r19_link import BandLink


SIBLING_REPO = Path(__file__).resolve().parents[2] / "SLS_sionna"


@unittest.skipUnless(
    (SIBLING_REPO / "run_r19_ue_cdf.py").is_file(),
    "Sibling SLS_sionna reference repository not present",
)
class BackboneEquivalenceTest(unittest.TestCase):
    def test_engine_matches_reference_sls_sionna_bit_for_bit(self):
        device = resolve_device("auto")
        seed = 42
        warm, slots = 5, 10
        users_per_sector = 2
        cfg = replace(NETWORK, users_per_sector=users_per_sector, p0_dbm=-96.0, alpha=0.8, min_mcs=0)

        # Run this repository's standalone engine in-process.
        torch.set_num_threads(min(3, os.cpu_count() or 1))
        link = BandLink(band_prbs=BANDS, min_mcs=0, target=cfg.bler_target)
        channel = draw_channel(seed, device, "exact", cfg, True, True)
        fp_local = drop_fingerprint(channel)
        row_local = simulate(
            seed,
            warm,
            slots,
            device,
            link,
            "exact",
            cfg,
            rank_policy="capacity",
            only_full=True,
            probe_slots=None,
            trace_slots=0,
            pf_admission=True,
            outdoor_only=True,
            outdoor_mixed_speeds=True,
            srs_csi="rce",
            dmrs_csi="rce",
            channel=channel,
            dmrs_model="nr_ls",
            rank1_rescue=True,
            mu_irc=True,
            srs_model="pilot_ls",
            mu_prediction="receiver",
        )

        # Run sibling SLS_sionna/run_r19_ue_cdf.py in an isolated subprocess to avoid module aliasing.
        ref_script = (
            "import json, os, torch; "
            "from dataclasses import replace; "
            "import run_r19_ue_cdf as ref; "
            "from sls.r19_link import BandLink; "
            f"torch.set_num_threads(min(3, os.cpu_count() or 1)); "
            f"cfg = replace(ref.NETWORK, users_per_sector={users_per_sector}, p0_dbm=-96.0, alpha=0.8, min_mcs=0); "
            f"link = BandLink(band_prbs=ref.BANDS, min_mcs=0, target=cfg.bler_target); "
            f"ch = ref.draw_channel({seed}, {device!r}, 'exact', cfg, True, True); "
            f"fp = ref.drop_fingerprint(ch); "
            f"row = ref.simulate({seed}, {warm}, {slots}, {device!r}, link, 'exact', cfg, "
            "rank_policy='capacity', only_full=True, probe_slots=None, trace_slots=0, "
            "pf_admission=True, outdoor_only=True, outdoor_mixed_speeds=True, "
            "srs_csi='rce', dmrs_csi='rce', channel=ch, dmrs_model='nr_ls', "
            "rank1_rescue=True, mu_irc=True, srs_model='pilot_ls', mu_prediction='receiver'); "
            "row.pop('runtime_seconds', None); "
            "print(json.dumps({'fp': fp, 'row': row}, allow_nan=False))"
        )
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run(
            [sys.executable, "-B", "-c", ref_script],
            cwd=SIBLING_REPO,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        ref_payload = json.loads(proc.stdout.strip().splitlines()[-1])
        fp_ref = ref_payload["fp"]
        row_ref = ref_payload["row"]
        local_clean = json.loads(json.dumps({k: v for k, v in row_local.items() if k != "runtime_seconds"}, allow_nan=False))

        self.assertEqual(fp_local, fp_ref)
        self.assertEqual(local_clean["ue_metadata"], row_ref["ue_metadata"])
        fb_local = local_clean["cases"]["full_buffer"]
        fb_ref = row_ref["cases"]["full_buffer"]
        for key in (
            "ue_bits",
            "radio_counts",
            "measurement_counts",
            "ue_initial_rank_counts",
            "ue_attempt_rank_counts",
            "harq_cohort",
            "harq_rounds",
            "ue_initial_capped_count",
            "ue_initial_mcs_sum",
        ):
            self.assertEqual(fb_local[key], fb_ref[key], msg=f"Mismatch in full_buffer.{key}")
        np.testing.assert_allclose(fb_local["ue_offset_end_db"], fb_ref["ue_offset_end_db"], rtol=0.0, atol=0.0)
        np.testing.assert_allclose(
            fb_local["ue_olla_by_context_db"], fb_ref["ue_olla_by_context_db"], rtol=0.0, atol=0.0
        )
        self.assertEqual(fb_local["interference"], fb_ref["interference"])
        self.assertEqual(local_clean, row_ref)

    def test_high_fidelity_engine_matches_reference_sls_sionna_bit_for_bit(self):
        device = resolve_device("auto")
        seed = 42
        warm, slots = 5, 10
        users_per_sector = 2
        cfg = replace(
            NETWORK,
            users_per_sector=users_per_sector,
            p0_dbm=-96.0,
            alpha=0.8,
            min_mcs=0,
            re_per_prb=144,
        )
        torch.set_num_threads(min(3, os.cpu_count() or 1))
        link = BandLink(band_prbs=BANDS, min_mcs=0, target=cfg.bler_target, dmrs_symbols=2)
        channel = draw_channel(seed, device, "exact", cfg, True, True)
        row_local = simulate(
            seed,
            warm,
            slots,
            device,
            link,
            "exact",
            cfg,
            rank_policy="capacity",
            only_full=True,
            probe_slots=None,
            trace_slots=0,
            pf_admission=True,
            outdoor_only=True,
            outdoor_mixed_speeds=True,
            srs_csi="rce",
            dmrs_csi="rce",
            channel=channel,
            dmrs_model="nr_ls",
            rank1_rescue=True,
            mu_irc=True,
            srs_model="pilot_ls",
            mu_prediction="receiver",
            dmrs_symbols=2,
            precoding="codebook",
            codebook_subset="partialAndNonCoherent",
            full_power_mode="mode1",
            ruu_mode="linear",
        )
        ref_script = (
            "import json, os, torch; "
            "from dataclasses import replace; "
            "import run_r19_ue_cdf as ref; "
            "from sls.r19_link import BandLink; "
            "torch.set_num_threads(min(3, os.cpu_count() or 1)); "
            f"cfg = replace(ref.NETWORK, users_per_sector={users_per_sector}, p0_dbm=-96.0, alpha=0.8, min_mcs=0, re_per_prb=144); "
            "link = BandLink(band_prbs=ref.BANDS, min_mcs=0, target=cfg.bler_target, dmrs_symbols=2); "
            f"ch = ref.draw_channel({seed}, {device!r}, 'exact', cfg, True, True); "
            f"row = ref.simulate({seed}, {warm}, {slots}, {device!r}, link, 'exact', cfg, "
            "rank_policy='capacity', only_full=True, probe_slots=None, trace_slots=0, "
            "pf_admission=True, outdoor_only=True, outdoor_mixed_speeds=True, "
            "srs_csi='rce', dmrs_csi='rce', channel=ch, dmrs_model='nr_ls', "
            "rank1_rescue=True, mu_irc=True, srs_model='pilot_ls', mu_prediction='receiver', "
            "dmrs_symbols=2, precoding='codebook', codebook_subset='partialAndNonCoherent', "
            "full_power_mode='mode1', ruu_mode='linear'); "
            "row.pop('runtime_seconds', None); "
            "print(json.dumps(row, allow_nan=False))"
        )
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run(
            [sys.executable, "-B", "-c", ref_script],
            cwd=SIBLING_REPO,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        row_ref = json.loads(proc.stdout.strip().splitlines()[-1])
        local_clean = json.loads(
            json.dumps({k: v for k, v in row_local.items() if k != "runtime_seconds"}, allow_nan=False)
        )
        self.assertEqual(local_clean, row_ref)


if __name__ == "__main__":
    unittest.main()
