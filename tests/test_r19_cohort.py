import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sls.engine import BANDS, NETWORK, TrafficCase, draw_channel, simulate


class Radio:
    rates = np.ones((3, 5))
    available = np.ones((3, 5), dtype=bool)
    power_dbm = np.full((3, 5), 17.)
    last_report = np.zeros((3, 5), dtype=int)

    def estimate(self, bands, rank_override):
        return np.ones((3, 2, 4)), (bands >= 0).astype(int)

    def physical(self, slot, bands, ranks, airtime_mask, **kwargs):
        return np.ones((3, 2, 4))


class FixedLink:
    widths = BANDS
    target = .1
    modulation_order = np.full(29, 2)
    def select(self, prediction, bands, ranks, offset):
        return np.where(bands >= 0, 3, -1).astype(np.int32)

    def probability(self, sinr, bands, ranks, mcs):
        return np.where(mcs >= 0, self.failure, -1.), np.where(mcs >= 0, 48, 0)


class MeasurementCohortTest(unittest.TestCase):
    def test_radiated_power_is_distinct_from_capped_target(self):
        class CodebookRadio(Radio):
            precoding = "codebook"

            def emitted_power_dbm(self, users, bands, ranks):
                active_ports = np.array([1, 2, 4])[users]
                return self.power_dbm[users, bands] + 10 * np.log10(active_ports / 4)

        cfg = replace(NETWORK, num_rings=0, users_per_sector=1)
        case = TrafficCase("full_buffer", 42, np.arange(3), 0, 5, network=cfg)
        link = FixedLink()
        link.failure = 0.
        case.transmit(4, 0, CodebookRadio(), link)
        result = case.result()
        self.assertEqual(result["measurement_counts"]["power_capped_attempts"], 1)
        self.assertEqual(result["measurement_counts"]["power_target_capped_attempts"], 3)
        np.testing.assert_array_equal(result["ue_initial_capped_count"], [0, 0, 1])
        np.testing.assert_array_equal(result["ue_initial_target_capped_count"], [1, 1, 1])
        np.testing.assert_allclose(result["ue_initial_power_dbm_sum"], 17 + 10 * np.log10([.25, .5, 1]))
        np.testing.assert_allclose(result["ue_initial_target_dbm_sum"], [17.] * 3)

    def test_simulation_rejects_configurations_conflicting_with_fixed_calendar_and_link(self):
        for change in (dict(tdd_pattern="DDU"), dict(scs_hz=15000), dict(num_prbs=256),
                       dict(re_per_prb=144), dict(scheduler="rr"), dict(link_adaptation="illa"),
                       dict(bler_target=.2)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                simulate(42, 0, 1, "cpu", FixedLink(), "exact", replace(NETWORK, **change), channel=object())
        with patch("sls.r19_exact.R19ExactChannel", return_value=object()), self.assertRaises(ValueError):
            draw_channel(42, "cpu", "exact", replace(NETWORK, carrier_hz=3.5e9), True, False)

    def test_measurement_without_uplink_does_not_include_warmup_interference(self):
        class CountingRadio(Radio):
            def __init__(self, *_args, **_kwargs):
                self.received = 0

            def update_srs(self, slot):
                pass

            def clear_interference_stats(self):
                self.received = 0

            def interference_stats(self):
                return {"slots": self.received}

            def physical(self, slot, bands, ranks, airtime_mask, **kwargs):
                self.received += 1
                return super().physical(slot, bands, ranks, airtime_mask, **kwargs)

        cfg = replace(NETWORK, num_rings=0, users_per_sector=1)
        channel = SimpleNamespace(serving=np.arange(3), indoor=np.zeros(3, bool), high_loss=np.zeros(3, bool),
                                  speed_kmh=np.full(3, 3), meta={})
        link = FixedLink()
        link.mcs = [3]
        link.failure = 0.
        with patch("sls.r19_receiver.Receiver", CountingRadio):
            row = simulate(42, 10, 1, "cpu", link, "exact", cfg, only_full=True, channel=channel)
        case = row["cases"]["full_buffer"]
        self.assertEqual(case["whole_run_harq"]["first_attempts"], 6)
        self.assertEqual(case["radio_counts"], [])
        self.assertEqual(case["interference"]["slots"], 0)

    def test_pf_update_uses_configured_beta_at_feedback_time(self):
        cfg = replace(NETWORK, num_rings=0, users_per_sector=1, pf_beta=.5, harq_rtt_ul_slots=2)
        state = TrafficCase("full_buffer", 42, np.arange(3), 0, 15, cfg)
        link = FixedLink()
        link.failure = 0.
        state.transmit(4, 0, Radio(), link)
        state.transmit(9, 1, Radio(), link)
        np.testing.assert_array_equal(state.history, np.ones(3))
        state.transmit(14, 2, Radio(), link)
        np.testing.assert_array_equal(state.history, np.full(3, 24.5))

    def test_zero_dbm_peak_is_retained_after_a_lower_power_slot(self):
        cfg = replace(NETWORK, num_rings=0, users_per_sector=1, max_power_dbm=0.)
        state = TrafficCase("full_buffer", 42, np.arange(3), 0, 10, cfg)
        radio, link = Radio(), FixedLink()
        link.failure = 0.
        radio.power_dbm = np.zeros((3, 5))
        state.transmit(4, 0, radio, link)
        radio.power_dbm.fill(-2.)
        state.transmit(9, 1, radio, link)
        result = state.result()
        self.assertEqual(result["maximum_emitted_dbm"], 0.)
        self.assertEqual(result["mean_attempt_dbm"], -1.)
        self.assertEqual(result["measurement_counts"]["power_capped_attempts"], 3)

    def test_chase_keeps_same_re_in_a_periodic_two_ray_channel(self):
        class TwoRayRadio(Radio):
            @staticmethod
            def signal(slot, symbol):
                time = ((slot - 4) + (symbol + .5)/14) * .0005
                return 400 * np.sin(2*np.pi*100*time)**2

            def physical(self, slot, bands, ranks, airtime_mask, *, sample_symbols, modulation_order, whole_slot=False):
                if whole_slot:
                    self.assert_no_symbol(sample_symbols)
                    power = self.signal(slot, np.array([3, 7, 11]))
                    return np.broadcast_to(power, (len(bands), 2, 4, 3))
                power = self.signal(slot, sample_symbols)
                return np.broadcast_to(power[:, None, None], (len(bands), 2, 4))

            @staticmethod
            def assert_no_symbol(symbols):
                if symbols is not None:
                    raise AssertionError("stratified reception must not lock a single symbol")

        class CaptureLink(FixedLink):
            def probability(self, sinr, bands, ranks, mcs):
                self.last_combined = sinr.copy()
                return super().probability(sinr, bands, ranks, mcs)

        cfg = replace(NETWORK, num_rings=0, users_per_sector=1, harq_processes=1, harq_rtt_ul_slots=2)
        state = TrafficCase("full_buffer", 42, np.arange(3), 0, 25, cfg)
        rx, link = TwoRayRadio(), CaptureLink()
        link.failure = 1.
        for i in range(3):
            state.transmit(4+5*i, i, rx, link)
        combined = link.last_combined[0, 0, 0]
        expected = 800 * np.sin(np.pi * (np.array([3, 7, 11]) + .5) / 140)**2
        np.testing.assert_allclose(combined, expected, rtol=2e-6)
        mixed = rx.signal(4, 0) + rx.signal(14, 3)
        self.assertAlmostEqual(10*np.log10(mixed), 4.00, places=2)

    def test_successful_floor_probe_recovers_at_feedback_and_failed_probe_backs_off(self):
        class Floor(FixedLink):
            def select(self, prediction, bands, ranks, offset, *, floor_probe, return_floor):
                self.allowed.append(floor_probe.copy())
                return np.where(floor_probe, 0, -1), floor_probe.copy()

        cfg = replace(NETWORK, num_rings=0, users_per_sector=1, harq_processes=1, harq_rtt_ul_slots=2)
        state = TrafficCase("full_buffer", 42, np.arange(3), 0, 60, cfg, probe_slots=800)
        link = Floor()
        link.allowed = []
        for k in range(5):
            link.failure = 0. if k == 0 else 1.
            state.transmit(4+5*k, k, Radio(), link)
        np.testing.assert_array_equal(np.array(link.allowed)[:, 0], [True, False, True, False, False])

    def test_rank_one_recovery_reaches_radio_and_harq_retains_original_rank(self):
        class CaptureRadio(Radio):
            def estimate(self, bands, rank_override):
                return np.ones((3, 2, 4)), np.where(rank_override, rank_override, 3)

            def physical(self, slot, bands, ranks, airtime_mask, **kwargs):
                self.sent.append(ranks.copy())
                return super().physical(slot, bands, ranks, airtime_mask)

        class Admission:
            rank1_pf_rates = np.ones((3, 5))
            rank1_mask = np.zeros((3, 5), dtype=bool)

            def mask(self, rx, offset, probe):
                return rx.available

        cfg = replace(NETWORK, num_rings=0, users_per_sector=1, harq_processes=1, harq_rtt_ul_slots=1)
        state = TrafficCase("full_buffer", 42, np.arange(3), 0, 50, cfg, pf_admission=True, rank1_rescue=True)
        rx, link = CaptureRadio(), FixedLink()
        rx.sent = []
        state.admission_cache = Admission()
        link.failure = 1
        state.transmit(4, 0, rx, link)
        state.admission_cache.rank1_mask.fill(True)
        link.failure = 0
        state.transmit(9, 1, rx, link)
        state.transmit(14, 2, rx, link)
        np.testing.assert_array_equal(rx.sent, [[3]*3, [3]*3, [1]*3])
        self.assertEqual(state.counts["rank1_recovery_first"], 3)

    def test_warmup_exhaustion_and_unresolved_end_of_window(self):
        cfg = replace(NETWORK, num_rings=0, users_per_sector=1, harq_processes=1, harq_rtt_ul_slots=1)
        state = TrafficCase("full_buffer", 42, np.arange(3), 9, 50, cfg)
        link = FixedLink()
        for k in range(10):
            # Blocks first sent at k=0 and k=4 exhaust; k=8 succeeds;
            # k=9 remains pending. The k=0 cohort started in warm-up.
            link.failure = float(k != 8)
            state.transmit(4 + 5*k, k, Radio(), link)
        row = state.result()
        self.assertEqual(row["harq_cohort"], dict(initial=9, resolved_ack=3, exhausted=3, pending=3))
        self.assertEqual(sum(r["tbs_count"] for r in row["harq_rounds"]), 27)
        self.assertEqual(sum(r["nacks"] for r in row["harq_rounds"]), 24)
        self.assertEqual(row["ue_attempt_rank_counts"], [[9,0,0,0]]*3)
        self.assertEqual(row["ue_initial_rank_counts"], [[3,0,0,0]]*3)

    def test_simulation_hash_tracks_pf_admission_when_mu_irc_enabled(self):
        from pathlib import Path
        from sls.engine import simulation_hash

        orig_read = Path.read_bytes

        def mutate_pf_admission(path_self):
            data = orig_read(path_self)
            return data + b"\n# probe" if path_self.name == "r19_pf_admission.py" else data

        h_mu = simulation_hash(False, True, "fixed_nmse", "single_user", 0)
        h_su = simulation_hash(False, False, "fixed_nmse", "single_user", 0)
        with patch.object(Path, "read_bytes", mutate_pf_admission):
            self.assertNotEqual(simulation_hash(False, True, "fixed_nmse", "single_user", 0), h_mu)
            self.assertEqual(simulation_hash(False, False, "fixed_nmse", "single_user", 0), h_su)

    def test_traffic_case_rejects_matched_mu_without_pf_admission(self):
        cfg = replace(NETWORK, num_rings=0, users_per_sector=1)
        with self.assertRaisesRegex(ValueError, "PF admission"):
            TrafficCase("full_buffer", 42, np.arange(3), 0, 20, cfg,
                        pf_admission=False, mu_irc=True, matched_mu=True)
        with self.assertRaisesRegex(ValueError, "MU-IRC"):
            TrafficCase("full_buffer", 42, np.arange(3), 0, 20, cfg,
                        pf_admission=True, mu_irc=False, matched_mu=True)

    def test_resumable_seed_rejects_bool_poisoned_fields_and_ue_bits(self):
        import copy
        from pathlib import Path
        import tempfile
        from sls.engine import resumable_seed, save_json
        from sls.reporting import seed_payload_sha256

        sig = ["h" * 64, 0, 2000, "cpu", "exact", 1, -90.0, 0.8, "capacity", True, "nr_ls", "power=17,nf=5",
               "srs-ice", "dmrs-ice"]
        base_row = {
            "seed": 1,
            "signature": copy.deepcopy(sig),
            "srs_csi": "ice",
            "dmrs_csi": "ice",
            "srs_model": "pilot_ls",
            "dmrs_symbols": 1,
            "warmup_seconds": 0.0,
            "measurement_seconds": 1.0,
            "device": "cpu",
            "runtime_seconds": 0.5,
            "drop_fingerprint_sha256": "a" * 64,
            "channel": {"seed": 1, "users": 2},
            "ue_metadata": {"speed_kmh": [3, 30]},
            "cases": {
                "full_buffer": {
                    "ue_bits": [100, 200],
                    "radio_counts": [],
                    "ue_attempt_rank_counts": [[0, 0, 0, 0], [0, 0, 0, 0]],
                },
            },
        }
        base_row["payload_sha256"] = seed_payload_sha256(base_row)

        def check(row, *, only_full=True, signature=sig, num_users=2):
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "seed.json"
                save_json(p, row)
                return resumable_seed(
                    p, 1, signature, "ice", "ice", "pilot_ls",
                    only_full=only_full, num_users=num_users, dmrs_symbols=1,
                )

        self.assertIsNotNone(check(base_row))

        poison_cases = [
            ("seed_bool", lambda r: r.__setitem__("seed", True)),
            ("channel_seed_bool", lambda r: r["channel"].__setitem__("seed", True)),
            ("dmrs_symbols_bool", lambda r: r.__setitem__("dmrs_symbols", True)),
            ("warmup_seconds_bool", lambda r: r.__setitem__("warmup_seconds", False)),
            ("measurement_seconds_bool", lambda r: r.__setitem__("measurement_seconds", True)),
            ("runtime_seconds_bool", lambda r: r.__setitem__("runtime_seconds", True)),
            ("sig_int_as_bool", lambda r: r["signature"].__setitem__(5, True)),
            ("sig_bool_as_int", lambda r: r["signature"].__setitem__(9, 1)),
            ("ue_bits_mixed_bool", lambda r: r["cases"]["full_buffer"].__setitem__("ue_bits", [True, 200])),
            ("ue_bits_all_bool", lambda r: r["cases"]["full_buffer"].__setitem__("ue_bits", [False, True])),
        ]
        for label, mutate in poison_cases:
            with self.subTest(case=label):
                bad = copy.deepcopy(base_row)
                mutate(bad)
                bad["payload_sha256"] = seed_payload_sha256(bad)
                self.assertIsNone(check(bad))

        # Dual-traffic ftp3 bool poisoning in ue_bits and ue_arrived_bits must also miss cache.
        sig_dual = copy.deepcopy(sig)
        sig_dual[9] = False
        dual = copy.deepcopy(base_row)
        dual["signature"] = copy.deepcopy(sig_dual)
        dual["cases"]["ftp3"] = {
            "ue_bits": [50, 100],
            "ue_arrived_bits": [100, 200],
            "radio_counts": [],
        }
        dual["payload_sha256"] = seed_payload_sha256(dual)
        self.assertIsNotNone(check(dual, only_full=False, signature=sig_dual))
        for field in ("ue_bits", "ue_arrived_bits"):
            with self.subTest(ftp3_field=field):
                bad = copy.deepcopy(dual)
                bad["cases"]["ftp3"][field] = [True, 100]
                bad["payload_sha256"] = seed_payload_sha256(bad)
                self.assertIsNone(check(bad, only_full=False, signature=sig_dual))

    def test_simulation_rejects_link_min_mcs_mismatch(self):
        for link_min, net_min in ((3, 0), (0, 3)):
            with self.subTest(link_min=link_min, net_min=net_min), self.assertRaises(ValueError):
                link = FixedLink()
                link.min_mcs = link_min
                simulate(42, 0, 1, "cpu", link, "exact", replace(NETWORK, min_mcs=net_min), channel=object())

    def test_simulation_hash_normalizes_crlf_line_endings(self):
        from pathlib import Path
        from sls.engine import simulation_hash

        orig_read = Path.read_bytes

        def as_lf(path_self):
            return orig_read(path_self).replace(b"\r\n", b"\n")

        def as_crlf(path_self):
            return orig_read(path_self).replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")

        kwargs = dict(dmrs_symbols=2, precoding="codebook", codebook_subset="partialAndNonCoherent",
                      full_power_mode="mode1", ruu_mode="linear")
        with patch.object(Path, "read_bytes", as_lf):
            h_lf = simulation_hash(True, True, "pilot_ls", "receiver", 0, **kwargs)
        with patch.object(Path, "read_bytes", as_crlf):
            h_crlf = simulation_hash(True, True, "pilot_ls", "receiver", 0, **kwargs)
        self.assertEqual(h_lf, h_crlf)
        self.assertEqual(simulation_hash(True, True, "pilot_ls", "receiver", 0, **kwargs), h_lf)
