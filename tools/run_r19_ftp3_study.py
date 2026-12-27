"""Paired Rel-18/19 6.7 GHz UMa 256R×4T FTP Model 3 (burst-buffer) traffic study.

Compares six canonical 3GPP uplink traffic profiles on identical physical drops
(same UE positions, channels, speeds, and SRS realizations) under the flagship
high-fidelity Rel-18/19 receiver (2-symbol Type-1 DM-RS, linear dispersive R_uu,
3GPP 4T codebook mode1, 16D joint MMSE-IRC, receiver-matched FD-OCC PF + OLLA):

  1. ftp3_small_low :  50 kB, lambda=5.0/s/UE ->  2.0 Mbps/UE (~13.5% load, small bursts)
  2. ftp3_std_low   : 500 kB, lambda=0.5/s/UE ->  2.0 Mbps/UE (~13.5% load, 10x larger burst)
  3. ftp3_std_med   : 500 kB, lambda=1.5/s/UE ->  6.0 Mbps/UE (~40.5% load, medium load)
  4. ftp3_large_med :   2 MB, lambda=0.5/s/UE ->  8.0 Mbps/UE (~54.0% load, heavy bursts)
  5. ftp3_std_high  : 500 kB, lambda=3.0/s/UE -> 12.0 Mbps/UE (~81.0% load, near saturation)
  6. full_buffer    : infinite backlog         -> saturation upper-bound reference

Exports per-profile JSONs, summary.json, verified ECDF CSVs, publication-grade
throughput/UPT/delay CDF PNG charts, and a Chinese Markdown report (README.md).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass, replace
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from sls import engine as base  # noqa: E402
except ImportError:
    import run_r19_ue_cdf as base  # noqa: E402
from sls.r19_array import RX_ANTENNAS  # noqa: E402
from sls.r19_ul_codebook import CODEBOOK_SUBSETS, FULL_POWER_MODES, validate_codebook_config  # noqa: E402


@dataclass(frozen=True)
class TrafficProfile:
    key: str
    short_label: str
    cn_label: str
    traffic: str  # "ftp3" or "full_buffer"
    file_bytes: int
    lambda_per_ue: float
    color: str
    linestyle: str
    marker: str
    description_cn: str

    @property
    def offered_mbps_per_ue(self) -> float | None:
        if self.traffic != "ftp3":
            return None
        return self.file_bytes * 8.0 * self.lambda_per_ue / 1e6


# Ordered by display legend; execution uses Longest-Processing-Time-First (LPT) scheduling.
DEFAULT_PROFILES: tuple[TrafficProfile, ...] = (
    TrafficProfile(
        key="ftp3_small_low",
        short_label="FTP3 50 kB, λ=5.0/s (2 Mbps/UE)",
        cn_label="小包高频轻载 (50 kB, λ=5.0/s)",
        traffic="ftp3",
        file_bytes=50_000,
        lambda_per_ue=5.0,
        color="#0072B2",
        linestyle="-",
        marker="o",
        description_cn="3GPP TR 38.802 典型小包突发（传感/消息/轻交互），均值 2 Mbps/UE（~13.5% 负载）",
    ),
    TrafficProfile(
        key="ftp3_std_low",
        short_label="FTP3 0.5 MB, λ=0.5/s (2 Mbps/UE)",
        cn_label="3GPP 标准轻载 (0.5 MB, λ=0.5/s)",
        traffic="ftp3",
        file_bytes=500_000,
        lambda_per_ue=0.5,
        color="#009E73",
        linestyle="--",
        marker="s",
        description_cn="3GPP TR 36.872 标准 0.5 MB 轻载，与上行同 2 Mbps/UE 均值但突发粒度大 10×",
    ),
    TrafficProfile(
        key="ftp3_std_med",
        short_label="FTP3 0.5 MB, λ=1.5/s (6 Mbps/UE)",
        cn_label="3GPP 标准中载 (0.5 MB, λ=1.5/s)",
        traffic="ftp3",
        file_bytes=500_000,
        lambda_per_ue=1.5,
        color="#E69F00",
        linestyle="-.",
        marker="^",
        description_cn="3GPP 标准 0.5 MB 中等负载，均值 6 Mbps/UE（~40.5% 负载，中等并发竞争）",
    ),
    TrafficProfile(
        key="ftp3_large_med",
        short_label="FTP3 2 MB, λ=0.5/s (8 Mbps/UE)",
        cn_label="大文件强突发 (2 MB, λ=0.5/s)",
        traffic="ftp3",
        file_bytes=2_000_000,
        lambda_per_ue=0.5,
        color="#CC79A7",
        linestyle=(0, (5, 2, 1, 2)),
        marker="D",
        description_cn="短视频/云同步大文件强突发，单包 16 Mbit，均值 8 Mbps/UE（~54% 负载）",
    ),
    TrafficProfile(
        key="ftp3_std_high",
        short_label="FTP3 0.5 MB, λ=3.0/s (12 Mbps/UE)",
        cn_label="3GPP 标准重载 (0.5 MB, λ=3.0/s)",
        traffic="ftp3",
        file_bytes=500_000,
        lambda_per_ue=3.0,
        color="#D55E00",
        linestyle=":",
        marker="v",
        description_cn="临近饱和重载，均值 12 Mbps/UE（~81% 负载，边缘 UE 出现排队与长尾时延）",
    ),
    TrafficProfile(
        key="full_buffer",
        short_label="Full Buffer (saturation ceiling)",
        cn_label="Full Buffer（满缓存饱和上界）",
        traffic="full_buffer",
        file_bytes=500_000,
        lambda_per_ue=0.0,
        color="#222222",
        linestyle="-",
        marker="X",
        description_cn="无限缓存满载上界参照，全部 UE 每时隙均有数据可调度",
    ),
)

PROFILE_BY_KEY = {p.key: p for p in DEFAULT_PROFILES}
LPT_LOAD_FACTOR = {
    "full_buffer": 1.00,
    "ftp3_std_high": 0.78,
    "ftp3_std_med": 0.48,
    "ftp3_large_med": 0.45,
    "ftp3_std_low": 0.24,
    "ftp3_small_low": 0.22,
}


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _write_json_atomic(path: Path, payload: dict) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    _write_text_atomic(path, text)


def _profile_slot_budget(key: str, params: dict) -> tuple[int, int, int]:
    warm = int(params["warmup_slots"])
    prof = PROFILE_BY_KEY[key]
    fb_meas = params.get("full_buffer_measure_slots")
    meas = int(fb_meas) if (prof.traffic == "full_buffer" and fb_meas is not None) else int(params["measure_slots"])
    followup = int(params["followup_slots"]) if prof.traffic == "ftp3" else 0
    return warm, meas, followup


def _estimate_profile_cost(key: str, params: dict) -> float:
    warm, meas, followup = _profile_slot_budget(key, params)
    return float(warm + meas + followup) * LPT_LOAD_FACTOR.get(key, 0.5)


_WORKER_INIT_LOCK = None


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def _init_worker(init_lock, torch_threads: int) -> None:
    global _WORKER_INIT_LOCK
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("KMP_BLOCKTIME", "0")
    _WORKER_INIT_LOCK = init_lock
    torch.set_num_threads(int(torch_threads))


@torch.inference_mode()
def _simulate_single_profile(
    channel,
    seed: int,
    profile: TrafficProfile,
    params: dict,
    link,
) -> dict:
    """Run one paired traffic profile on a pre-drawn physical channel."""
    from sls.r19_receiver import Receiver

    started = time.perf_counter()
    warm, meas, followup = _profile_slot_budget(profile.key, params)
    dmrs_symbols = int(params["dmrs_symbols"])
    re_per_prb = 12 * (14 - dmrs_symbols)

    cfg = replace(
        base.NETWORK,
        num_rx_ant=int(params["num_rx_ant"]),
        users_per_sector=int(params["users_per_sector"]),
        p0_dbm=float(params["p0_dbm"]),
        alpha=float(params["alpha"]),
        re_per_prb=re_per_prb,
        traffic=profile.traffic,
        ftp_file_bytes=int(profile.file_bytes),
        ftp_lambda_per_ue=float(profile.lambda_per_ue) if profile.traffic == "ftp3" else 0.2,
    )

    serving = base.as_numpy(channel.serving).astype(int)
    state = base.TrafficCase(
        profile.traffic,
        seed,
        serving,
        warm,
        warm + meas,
        cfg,
        probe_slots=params["probe_slots"],
        trace_slots=0,
        pf_admission=True,
        min_mcs=0,
        rank1_rescue=True,
        mu_irc=True,
        matched_mu=True,
        dmrs_symbols=dmrs_symbols,
    )
    receiver = Receiver(
        channel,
        device=params["device"],
        seed=seed ^ 0x715C,
        band_prbs=base.BANDS,
        points_per_band=2,
        fixed_power=False,
        p0_dbm=cfg.p0_dbm,
        alpha=cfg.alpha,
        max_dbm=cfg.max_power_dbm,
        noise_figure_db=cfg.noise_figure_db,
        srs_csi=params["srs_csi"],
        dmrs_csi=params["dmrs_csi"],
        dmrs_model="nr_ls",
        mu_irc=True,
        srs_model="pilot_ls",
        matched_mu=True,
        dmrs_symbols=dmrs_symbols,
        precoding=params["precoding"],
        codebook_subset=params["codebook_subset"],
        full_power_mode=params["full_power_mode"],
        ruu_mode=params["ruu_mode"],
    )

    total_slots = warm + meas + followup
    expected_measure_ul = sum(1 for s in range(warm, warm + meas) if s % 5 == 4)
    half1_ul_target = expected_measure_ul // 2
    progress_step = max(1, total_slots // 5) if total_slots >= 4000 else total_slots + 1
    next_progress = progress_step

    ul_index = 0
    active_ue_samples = []
    half1_bits = None
    half1_active_count = 0
    for slot in range(warm + meas):
        if slot == warm:
            receiver.clear_interference_stats()
        state.traffic.step_arrivals(slot)
        if slot % 5 != 4:
            continue
        if slot >= warm:
            active_ue_samples.append(int(state.traffic.active_mask().sum().item()))
        receiver.update_srs(slot)
        state.transmit(slot, ul_index, receiver, link)
        if slot >= warm and half1_ul_target > 0 and len(active_ue_samples) == half1_ul_target:
            half1_bits = int(state.measured.sum())
            half1_active_count = len(active_ue_samples)
        ul_index += 1
        if slot + 1 >= next_progress and next_progress < total_slots:
            pct = int(round(100.0 * (slot + 1) / total_slots))
            elapsed = time.perf_counter() - started
            print(
                f"[ftp3-study] seed={seed} profile={profile.key} progress {pct}% "
                f"({slot + 1}/{total_slots} slots, elapsed={elapsed:.0f}s)",
                flush=True,
            )
            next_progress += progress_step

    # Capture exact [warm, warm + meas) measurement-window snapshot & accounting assertions.
    measure_res = state.result()
    measure_res["interference"] = receiver.interference_stats()
    measure_ul_slots = len(active_ue_samples)
    mean_active_ues = float(np.mean(active_ue_samples)) if active_ue_samples else 0.0

    # First-half vs second-half measurement stability diagnostics (aligned to DDDSU UL slots).
    slot_s = cfg.slot_seconds
    total_bits = int(np.sum(measure_res["ue_bits"]))
    half1_ul = half1_active_count
    half2_ul = measure_ul_slots - half1_ul
    if half1_ul > 0 and half2_ul > 0 and half1_bits is not None:
        half2_bits = total_bits - half1_bits
        half1_s = half1_ul * 5.0 * slot_s
        half2_s = half2_ul * 5.0 * slot_s
        half1_sys_mbps = half1_bits / (half1_s * 1e6)
        half2_sys_mbps = half2_bits / (half2_s * 1e6)
        mean_half = 0.5 * (half1_sys_mbps + half2_sys_mbps)
        half_drift_pct = ((half2_sys_mbps - half1_sys_mbps) / mean_half * 100.0) if mean_half > 0 else 0.0
    else:
        full_sys_mbps = total_bits / (meas * slot_s * 1e6) if meas > 0 else 0.0
        half1_sys_mbps = full_sys_mbps
        half2_sys_mbps = full_sys_mbps
        half_drift_pct = 0.0
    half1_active = float(np.mean(active_ue_samples[:half1_active_count])) if half1_active_count > 0 else mean_active_ues
    half2_active = (
        float(np.mean(active_ue_samples[half1_active_count:]))
        if len(active_ue_samples) > half1_active_count
        else mean_active_ues
    )

    # For FTP3, step a loaded follow-up drain window so files arriving near the end
    # of [warm, warm + meas) finish under realistic steady-state interference.
    cohort_metrics = None
    if profile.traffic == "ftp3":
        for slot in range(warm + meas, warm + meas + followup):
            state.traffic.step_arrivals(slot)
            if slot % 5 != 4:
                continue
            receiver.update_srs(slot)
            state.transmit(slot, ul_index, receiver, link)
            ul_index += 1
            if slot + 1 >= next_progress and next_progress < total_slots:
                pct = int(round(100.0 * (slot + 1) / total_slots))
                elapsed = time.perf_counter() - started
                print(
                    f"[ftp3-study] seed={seed} profile={profile.key} progress {pct}% "
                    f"({slot + 1}/{total_slots} slots, elapsed={elapsed:.0f}s)",
                    flush=True,
                )
                next_progress += progress_step

        file_bits = 8 * int(profile.file_bytes)
        cohort = state.traffic.cohort
        arrived_per_ue = np.zeros(cfg.num_users, dtype=np.int64)
        delays_s = []
        upt_mbps = []
        censored = 0
        for ue_idx, arr_slot, done_slot in cohort:
            arrived_per_ue[int(ue_idx)] += 1
            if done_slot is None:
                censored += 1
            else:
                d_s = (done_slot - arr_slot) * slot_s
                delays_s.append(d_s)
                upt_mbps.append(file_bits / (d_s * 1e6))
        ue_bits_arr = np.asarray(measure_res["ue_bits"], dtype=np.int64)
        zero_arrival_ues = int(np.count_nonzero(arrived_per_ue == 0))
        zero_rate_with_arrivals = int(np.count_nonzero((ue_bits_arr == 0) & (arrived_per_ue > 0)))
        cohort_metrics = {
            "cohort_arrived_files": len(cohort),
            "cohort_completed_files": len(delays_s),
            "cohort_unfinished_files": censored,
            "cohort_completion_rate": (len(delays_s) / len(cohort)) if cohort else 1.0,
            "zero_arrival_ues": zero_arrival_ues,
            "zero_rate_with_arrivals_ues": zero_rate_with_arrivals,
            "arrivals_per_ue_min": int(arrived_per_ue.min()) if arrived_per_ue.size else 0,
            "arrivals_per_ue_p5": float(np.percentile(arrived_per_ue, 5)) if arrived_per_ue.size else 0.0,
            "arrivals_per_ue_mean": float(arrived_per_ue.mean()) if arrived_per_ue.size else 0.0,
            "followup_seconds": followup * slot_s,
            "cohort_delays_s": delays_s,
            "cohort_upt_mbps": upt_mbps,
        }

    runtime_s = time.perf_counter() - started
    total_prb_slots = measure_ul_slots * cfg.num_sectors * int(sum(base.BANDS))
    used_prb_slots = int(measure_res["measurement_counts"].get("used_prb_slots", 0))
    prb_util = (used_prb_slots / total_prb_slots) if total_prb_slots > 0 else 0.0

    return {
        "seed": seed,
        "profile": asdict(profile),
        "measurement_seconds": meas * slot_s,
        "warmup_seconds": warm * slot_s,
        "followup_seconds": followup * slot_s,
        "measure_ul_slots": measure_ul_slots,
        "mean_active_ues": mean_active_ues,
        "stability": {
            "half1_sys_mbps": round(half1_sys_mbps, 4),
            "half2_sys_mbps": round(half2_sys_mbps, 4),
            "half_window_drift_pct": round(half_drift_pct, 3),
            "half1_mean_active_ues": round(half1_active, 3),
            "half2_mean_active_ues": round(half2_active, 3),
        },
        "prb_utilization": prb_util,
        "ue_metadata": {
            "serving": serving.tolist(),
            "speed_kmh": base.as_numpy(channel.speed_kmh).tolist(),
        },
        "measure_result": measure_res,
        "cohort_metrics": cohort_metrics,
        "runtime_seconds": round(runtime_s, 2),
    }


def _worker_shard_task(task: dict) -> list[dict]:
    """Executed inside a spawned OS process (shares one channel & SRS cache across its profiles)."""
    from sls.r19_link import BandLink
    from sls.r19_receiver import srs_report_cache

    seed = int(task["seed"])
    profile_keys = task["profile_keys"]
    params = task["params"]
    device = params["device"]
    dev = torch.device(device)
    dmrs_symbols = int(params["dmrs_symbols"])

    base_cfg = replace(
        base.NETWORK,
        num_rx_ant=int(params["num_rx_ant"]),
        users_per_sector=int(params["users_per_sector"]),
        p0_dbm=float(params["p0_dbm"]),
        alpha=float(params["alpha"]),
        re_per_prb=12 * (14 - dmrs_symbols),
    )
    link = BandLink(band_prbs=base.BANDS, min_mcs=0, target=base_cfg.bler_target, dmrs_symbols=dmrs_symbols)

    channel = None
    outputs = []
    try:
        lock = _WORKER_INIT_LOCK if _WORKER_INIT_LOCK is not None else _NullContext()
        with lock:
            channel = base.draw_channel(seed, device, "exact", base_cfg, True, True)
            if hasattr(channel, "_prepare_beamspace"):
                channel._prepare_beamspace()
            fingerprint = base.drop_fingerprint(channel)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                torch.cuda.empty_cache()

        max_slots = max(sum(_profile_slot_budget(k, params)) for k in profile_keys)
        use_srs_cache = len(profile_keys) > 1 and max_slots <= 20000
        srs_cache = {}
        try:
            for key in profile_keys:
                profile = PROFILE_BY_KEY[key]
                cache_ctx = srs_report_cache(srs_cache) if use_srs_cache else _NullContext()
                with cache_ctx:
                    row = _simulate_single_profile(channel, seed, profile, params, link)
                row["drop_fingerprint_sha256"] = fingerprint
                sys_mbps = float(np.sum(row["measure_result"]["ue_bits"]) / (row["measurement_seconds"] * 1e6))
                drift = row.get("stability", {}).get("half_window_drift_pct")
                drift_note = "" if drift is None else f", drift={drift:+.1f}%"
                upt_note = ""
                if row["cohort_metrics"] is not None and row["cohort_metrics"]["cohort_upt_mbps"]:
                    med_upt = float(np.median(row["cohort_metrics"]["cohort_upt_mbps"]))
                    comp = row["cohort_metrics"]["cohort_completion_rate"] * 100.0
                    zero_arr = row["cohort_metrics"].get("zero_arrival_ues", 0)
                    upt_note = f", UPT_P50={med_upt:.2f} Mbps, comp={comp:.1f}%, zero_arr={zero_arr}"
                print(
                    f"[ftp3-study] seed={seed} profile={key} done ({row['runtime_seconds']:.1f}s): "
                    f"sys={sys_mbps:.1f} Mbps, PRB_util={row['prb_utilization']*100:.1f}%{drift_note}{upt_note}",
                    flush=True,
                )
                outputs.append(row)
        finally:
            srs_cache.clear()
    finally:
        channel = None
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return outputs


def _ecdf_xy(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.sort(np.asarray(values, dtype=float))
    if arr.size == 0:
        return arr, arr
    y = np.arange(1, arr.size + 1, dtype=float) / arr.size
    return arr, y


def _quantiles(values: np.ndarray, qs=(5, 50, 95)) -> dict[str, float | None]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {f"p{q}": None for q in qs} | {"mean": None}
    res = {f"p{q}": float(np.percentile(arr, q)) for q in qs}
    res["mean"] = float(np.mean(arr))
    return res


def aggregate_study(rows: list[dict], profiles: list[TrafficProfile]) -> dict:
    """Aggregate per-(seed, profile) records into per-profile summaries and ECDF arrays."""
    by_key: dict[str, list[dict]] = {p.key: [] for p in profiles}
    for r in rows:
        key = r["profile"]["key"]
        if key in by_key:
            by_key[key].append(r)

    summary_profiles = []
    curves = {}
    for prof in profiles:
        grp = sorted(by_key[prof.key], key=lambda x: x["seed"])
        if not grp:
            continue
        ue_goodput_all = []
        sys_mbps_per_seed = []
        upt_all = []
        delay_ms_all = []
        arrived_files = completed_files = unfinished_files = 0
        zero_arrival_ues_total = 0
        zero_rate_with_arrivals_total = 0
        has_zero_arr_field = False
        arrivals_min_list = []
        arrivals_mean_list = []
        half_drifts = []
        half1_active_list = []
        half2_active_list = []
        first_att = first_nack = all_att = all_nack = 0
        mcs_weighted = 0.0
        rank_counts = np.zeros(4, dtype=np.int64)
        total_layer_tbs = 0
        total_attempt_tbs = 0
        occ_band_slots = 0
        total_band_slots = 0
        mu_shared_slots = 0
        mu_groups = np.zeros(4, dtype=np.int64)
        ue_attempts_mc = 0
        has_mc = False
        prb_utils = []
        active_ues = []
        runtimes = []

        for r in grp:
            meas_s = float(r["measurement_seconds"])
            ue_mbps = np.asarray(r["measure_result"]["ue_bits"], dtype=float) / (meas_s * 1e6)
            ue_goodput_all.append(ue_mbps)
            sys_mbps_per_seed.append(float(ue_mbps.sum()))
            prb_utils.append(float(r["prb_utilization"]))
            active_ues.append(float(r["mean_active_ues"]))
            runtimes.append(float(r["runtime_seconds"]))
            mc = r["measure_result"].get("measurement_counts")
            ul_slots = int(r.get("measure_ul_slots", 0))
            if isinstance(mc, dict) and "occupied_cell_band_slots" in mc and ul_slots > 0:
                has_mc = True
                occ_i = int(mc["occupied_cell_band_slots"])
                sh_i = int(mc.get("mu_shared_cell_band_slots", 0))
                occ_band_slots += occ_i
                total_band_slots += ul_slots * base.NETWORK.num_sectors * len(base.BANDS)
                mu_shared_slots += sh_i
                mu_groups[0] += max(0, occ_i - sh_i)
                if any(f"mu_shared_groups_{k}" in mc for k in (2, 3, 4)):
                    mu_groups[1] += int(mc.get("mu_shared_groups_2", 0))
                    mu_groups[2] += int(mc.get("mu_shared_groups_3", 0))
                    mu_groups[3] += int(mc.get("mu_shared_groups_4", 0))
                else:
                    mu_groups[1] += sh_i
                ue_attempts_mc += int(mc.get("first_attempts", 0)) + int(mc.get("retries", 0))
            stab = r.get("stability")
            if isinstance(stab, dict):
                if stab.get("half_window_drift_pct") is not None:
                    half_drifts.append(float(stab["half_window_drift_pct"]))
                if stab.get("half1_mean_active_ues") is not None:
                    half1_active_list.append(float(stab["half1_mean_active_ues"]))
                if stab.get("half2_mean_active_ues") is not None:
                    half2_active_list.append(float(stab["half2_mean_active_ues"]))

            for rc in r["measure_result"]["radio_counts"]:
                tbs = int(rc["tbs_count"])
                nacks = int(rc["nacks"])
                all_att += tbs
                all_nack += nacks
                total_attempt_tbs += tbs
                total_layer_tbs += tbs * int(rc["rank"])
                if rc["attempt"] == "initial":
                    first_att += tbs
                    first_nack += nacks
                    mcs_weighted += tbs * int(rc["mcs"])
                    rank_counts[int(rc["rank"]) - 1] += tbs

            cm = r["cohort_metrics"]
            if cm is not None:
                arrived_files += int(cm["cohort_arrived_files"])
                completed_files += int(cm["cohort_completed_files"])
                unfinished_files += int(cm["cohort_unfinished_files"])
                if "zero_arrival_ues" in cm:
                    has_zero_arr_field = True
                    zero_arrival_ues_total += int(cm["zero_arrival_ues"])
                    zero_rate_with_arrivals_total += int(cm.get("zero_rate_with_arrivals_ues", 0))
                    arrivals_min_list.append(int(cm.get("arrivals_per_ue_min", 0)))
                    arrivals_mean_list.append(float(cm.get("arrivals_per_ue_mean", 0.0)))
                upt_all.extend(cm["cohort_upt_mbps"])
                delay_ms_all.extend(d * 1e3 for d in cm["cohort_delays_s"])

        ue_vec = np.concatenate(ue_goodput_all)
        upt_vec = np.asarray(upt_all, dtype=float)
        delay_vec = np.asarray(delay_ms_all, dtype=float)
        num_users = len(grp[0]["measure_result"]["ue_bits"])
        offered_sys = (
            prof.offered_mbps_per_ue * num_users
            if prof.offered_mbps_per_ue is not None
            else None
        )
        rank_pct = (rank_counts / max(1, int(rank_counts.sum())) * 100.0).tolist()

        entry = {
            "key": prof.key,
            "short_label": prof.short_label,
            "cn_label": prof.cn_label,
            "traffic": prof.traffic,
            "file_bytes": prof.file_bytes if prof.traffic == "ftp3" else None,
            "lambda_per_ue": prof.lambda_per_ue if prof.traffic == "ftp3" else None,
            "measurement_seconds": float(grp[0]["measurement_seconds"]),
            "offered_mbps_per_ue": prof.offered_mbps_per_ue,
            "offered_system_mbps": offered_sys,
            "delivered_system_mbps": float(np.mean(sys_mbps_per_seed)),
            "ues_per_seed": int(num_users),
            "ue_samples": int(ue_vec.size),
            "zero_rate_ues": int(np.count_nonzero(ue_vec == 0.0)),
            "zero_arrival_ues": zero_arrival_ues_total if (prof.traffic == "ftp3" and has_zero_arr_field) else (0 if prof.traffic == "full_buffer" else None),
            "zero_rate_with_arrivals_ues": zero_rate_with_arrivals_total if (prof.traffic == "ftp3" and has_zero_arr_field) else (int(np.count_nonzero(ue_vec == 0.0)) if prof.traffic == "full_buffer" else None),
            "arrivals_per_ue_min": min(arrivals_min_list) if arrivals_min_list else None,
            "arrivals_per_ue_mean": round(float(np.mean(arrivals_mean_list)), 2) if arrivals_mean_list else None,
            "half_window_drift_pct": round(float(np.mean(half_drifts)), 3) if half_drifts else None,
            "half1_mean_active_ues": round(float(np.mean(half1_active_list)), 2) if half1_active_list else None,
            "half2_mean_active_ues": round(float(np.mean(half2_active_list)), 2) if half2_active_list else None,
            "ue_goodput_mbps": _quantiles(ue_vec),
            "cohort_arrived_files": arrived_files if prof.traffic == "ftp3" else None,
            "cohort_completed_files": completed_files if prof.traffic == "ftp3" else None,
            "cohort_unfinished_files": unfinished_files if prof.traffic == "ftp3" else None,
            "cohort_completion_rate": (completed_files / arrived_files) if (prof.traffic == "ftp3" and arrived_files) else None,
            "file_upt_mbps": _quantiles(upt_vec) if prof.traffic == "ftp3" else None,
            "file_delay_ms": _quantiles(delay_vec) if prof.traffic == "ftp3" else None,
            "prb_utilization": float(np.mean(prb_utils)),
            "band_utilization": (occ_band_slots / total_band_slots) if (has_mc and total_band_slots > 0) else None,
            "mu_shared_ratio": (mu_shared_slots / occ_band_slots) if (has_mc and occ_band_slots > 0) else None,
            "mu_group_pct": (
                [round(float(x), 2) for x in (mu_groups / occ_band_slots * 100.0)]
                if (has_mc and occ_band_slots > 0)
                else None
            ),
            "avg_ues_per_occupied_band": (
                round(ue_attempts_mc / occ_band_slots, 3) if (has_mc and occ_band_slots > 0) else None
            ),
            "avg_layers_per_occupied_band": (
                round((ue_attempts_mc / occ_band_slots) * (total_layer_tbs / max(1, total_attempt_tbs)), 3)
                if (has_mc and occ_band_slots > 0 and total_attempt_tbs > 0)
                else None
            ),
            "mean_active_ues": float(np.mean(active_ues)),
            "initial_bler": (first_nack / first_att) if first_att else None,
            "all_bler": (all_nack / all_att) if all_att else None,
            "mean_initial_mcs": (mcs_weighted / first_att) if first_att else None,
            "initial_rank_pct": [round(x, 2) for x in rank_pct],
            "mean_runtime_seconds": round(float(np.mean(runtimes)), 2),
        }
        summary_profiles.append(entry)
        curves[prof.key] = {
            "ue_goodput_mbps": ue_vec,
            "file_upt_mbps": upt_vec,
            "file_delay_ms": delay_vec,
        }

    return {"profiles": summary_profiles, "curves": curves}


def _export_ecdf_csv(path: Path, curves: dict, field: str, col_name: str) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            w = csv.writer(fh)
            w.writerow(["profile", "rank_index", col_name, "cdf_probability"])
            for key, data in curves.items():
                xs, ys = _ecdf_xy(data[field])
                for idx, (x, y) in enumerate(zip(xs, ys), start=1):
                    w.writerow([key, idx, f"{x:.6f}", f"{y:.6f}"])
                    rows_written += 1
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return rows_written


def _plot_figures(out_dir: Path, agg: dict, profiles: list[TrafficProfile], meta: dict) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    prof_map = {p.key: p for p in profiles}
    curves = agg["curves"]
    summaries = {e["key"]: e for e in agg["profiles"]}

    def _draw_cdf_panel(ax, field: str, xlabel: str, title: str, *, include_fb: bool = True, log_x: bool = False):
        max_x = 0.0
        for p in profiles:
            if not include_fb and p.traffic != "ftp3":
                continue
            if p.key not in curves:
                continue
            vals = curves[p.key][field]
            if vals.size == 0:
                continue
            xs, ys = _ecdf_xy(vals)
            max_x = max(max_x, float(np.percentile(xs, 99.5)))
            step_n = max(1, len(xs) // 9)
            ax.step(
                xs,
                ys,
                where="post",
                label=p.short_label,
                color=p.color,
                linestyle=p.linestyle,
                linewidth=2.0 if p.key != "full_buffer" else 2.2,
                marker=p.marker,
                markevery=(step_n // 2, step_n),
                markersize=5.0,
                markerfacecolor="white",
                markeredgewidth=1.4,
            )
        for q_val, q_lbl in ((0.05, "P5"), (0.50, "P50"), (0.95, "P95")):
            ax.axhline(q_val, color="#888888", linestyle="--", linewidth=0.8, alpha=0.55)
            ax.text(
                0.992,
                q_val + 0.012,
                q_lbl,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="bottom",
                fontsize=7.5,
                color="#666666",
            )
        ax.set_ylim(0.0, 1.03)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        if log_x and max_x > 0:
            ax.set_xscale("log")
        elif max_x > 0:
            ax.set_xlim(0.0, max_x * 1.06)
        ax.set_xlabel(xlabel, fontsize=10, labelpad=6)
        ax.set_ylabel("Cumulative probability (CDF)", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=8)
        ax.grid(True, which="both", linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # 1) Main 1x2 Side-by-Side Throughput CDF figure (UE Goodput + File UPT)
    fig1 = Figure(figsize=(13.4, 5.9), dpi=240, layout="constrained")
    FigureCanvasAgg(fig1)
    ax1, ax2 = fig1.subplots(1, 2)
    _draw_cdf_panel(
        ax1,
        "ue_goodput_mbps",
        "UE calendar-time uplink goodput (Mbit/s)",
        "(a) UE Calendar-Time Goodput CDF (vs. Full Buffer)",
        include_fb=True,
    )
    _draw_cdf_panel(
        ax2,
        "file_upt_mbps",
        "Burst file User-Perceived Throughput — UPT (Mbit/s)",
        "(b) FTP Model 3 Burst-File UPT CDF (3GPP TR 36.872)",
        include_fb=False,
    )
    handles, labels = ax1.get_legend_handles_labels()
    if handles:
        fig1.legend(
            handles,
            labels,
            loc="outside lower center",
            ncol=min(3, len(handles)),
            frameon=True,
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            fontsize=9,
            columnspacing=1.4,
            handlelength=2.4,
            borderpad=0.6,
        )
    srs_tag = str(meta.get("srs_csi", "rce")).upper()
    dmrs_tag = str(meta.get("dmrs_csi", "rce")).upper()
    csi_tag = f"SRS/DMRS {srs_tag}" if srs_tag == dmrs_tag else f"SRS {srs_tag}/DMRS {dmrs_tag}"
    fb_meas_s = meta.get("full_buffer_measure_seconds", meta["measure_seconds"])
    win_str = (
        f"FTP3 {meta['measure_seconds']:g} s + {meta['followup_seconds']:g} s drain · FB {fb_meas_s:g} s"
        if fb_meas_s != meta["measure_seconds"]
        else f"{meta['measure_seconds']:g} s window"
    )
    fig1.suptitle(
        f"5G NR Rel-19 6.7 GHz UMa {meta['num_rx_ant']}R×4T High-Fidelity ({csi_tag}) · "
        f"FTP Model 3 Traffic Profiles ({meta['total_ues_per_curve']} UEs, {win_str})",
        fontsize=11.5,
        fontweight="bold",
    )
    fig1.savefig(out_dir / "ftp3_thp_cdf.png", dpi=240, bbox_inches="tight", pad_inches=0.14)

    # 2) Comprehensive 2x2 Dashboard figure
    fig2 = Figure(figsize=(13.8, 10.3), dpi=240, layout="constrained")
    FigureCanvasAgg(fig2)
    axes = fig2.subplots(2, 2)
    _draw_cdf_panel(
        axes[0, 0],
        "ue_goodput_mbps",
        "UE calendar-time uplink goodput (Mbit/s)",
        "(a) UE Calendar-Time Goodput CDF",
        include_fb=True,
    )
    _draw_cdf_panel(
        axes[0, 1],
        "file_upt_mbps",
        "Burst file User-Perceived Throughput — UPT (Mbit/s)",
        "(b) FTP3 Burst-File UPT CDF (Completed Cohort)",
        include_fb=False,
    )
    _draw_cdf_panel(
        axes[1, 0],
        "file_delay_ms",
        "Burst file completion delay (ms, log scale)",
        "(c) FTP3 File Completion Delay CDF",
        include_fb=False,
        log_x=True,
    )

    # Panel (d): Offered vs Delivered System Throughput & PRB Utilization
    ax_bar = axes[1, 1]
    ordered_keys = [p.key for p in profiles if p.key in summaries]
    x = np.arange(len(ordered_keys))
    width = 0.36
    delivered = [summaries[k]["delivered_system_mbps"] for k in ordered_keys]
    offered = [summaries[k]["offered_system_mbps"] for k in ordered_keys]
    prb_pct = [summaries[k]["prb_utilization"] * 100.0 for k in ordered_keys]
    short_xticks = [
        k.replace("ftp3_", "").replace("_", "\n") if k != "full_buffer" else "full\nbuffer"
        for k in ordered_keys
    ]
    off_x = [xi - width / 2 for xi, ov in zip(x, offered) if ov is not None]
    off_v = [ov for ov in offered if ov is not None]
    del_x = [xi + width / 2 if ov is not None else float(xi) for xi, ov in zip(x, offered)]
    if off_x:
        ax_bar.bar(
            off_x,
            off_v,
            width=width,
            color="#CBD5E1",
            edgecolor="#64748B",
            linewidth=0.8,
        )
    bars_del = ax_bar.bar(
        del_x,
        delivered,
        width=width,
        color=[prof_map[k].color for k in ordered_keys],
        alpha=0.90,
    )
    max_bar = max([*delivered, *(off_v or [0.0]), 1.0])
    for b, val, ov, prb in zip(bars_del, delivered, offered, prb_pct):
        top_y = max(val, ov or 0.0)
        label_x = b.get_x() + b.get_width() / 2 if ov is None else (b.get_x() + b.get_width() * 0.55)
        ax_bar.text(
            label_x,
            top_y + max_bar * 0.025,
            f"{val:.0f}\n({prb:.0f}% PRB)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#1E293B",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
    ax_bar.set_xticks(x, short_xticks, fontsize=8.8)
    ax_bar.set_ylabel("21-sector system throughput (Mbit/s)", fontsize=10)
    ax_bar.set_ylim(0.0, max_bar * 1.28)
    ax_bar.set_title("(d) Offered vs. Delivered System Goodput & PRB Utilization", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax_bar.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    bar_legend_handles = [
        Patch(facecolor="#CBD5E1", edgecolor="#64748B", linewidth=0.8, label="Nominal offered (Mbit/s)"),
        Patch(facecolor="#475569", alpha=0.90, label="Delivered goodput (colored by profile)"),
    ]
    ax_bar.legend(handles=bar_legend_handles, loc="upper left", frameon=False, fontsize=8.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig2.legend(
            handles,
            labels,
            loc="outside lower center",
            ncol=min(3, len(handles)),
            frameon=True,
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            fontsize=9,
            columnspacing=1.4,
            handlelength=2.4,
            borderpad=0.6,
        )
    fig2.suptitle(
        f"5G NR Rel-19 {meta['num_rx_ant']}R×4T High-Fidelity ({csi_tag}) · FTP Model 3 Comprehensive Evaluation",
        fontsize=12.5,
        fontweight="bold",
    )
    fig2.savefig(out_dir / "ftp3_dashboard.png", dpi=240, bbox_inches="tight", pad_inches=0.14)


def _write_markdown_report(out_dir: Path, agg: dict, meta: dict) -> None:
    def _fmt(v, fmt=".2f"):
        return "—" if v is None else format(v, fmt)

    fb_meas_s = meta.get("full_buffer_measure_seconds", meta["measure_seconds"])
    fb_win_note = (
        f"（Full Buffer 测量窗 `{fb_meas_s:g} s`）" if fb_meas_s != meta["measure_seconds"] else ""
    )
    n_seeds = max(1, len(meta.get("seeds") or [1]))
    n_profs = len(agg["profiles"])
    users_per_sector = int(meta.get("users_per_sector", 10))
    total_ues_per_seed = users_per_sector * base.NETWORK.num_sectors
    dmrs_symbols = int(meta.get("dmrs_symbols", 2))
    re_per_prb = 12 * (14 - dmrs_symbols)
    dmrs_desc = f"双符号 Type-1 DM-RS {re_per_prb}-RE" if dmrs_symbols == 2 else f"单符号 Type-1 DM-RS {re_per_prb}-RE"
    ruu_desc = "线性色散 `R_uu`" if meta.get("ruu_mode", "linear") == "linear" else "平坦 `R_uu`"
    if meta.get("precoding", "codebook") == "codebook":
        cb_sub = meta.get("codebook_subset", "partialAndNonCoherent")
        fp_mode = meta.get("full_power_mode", "mode1")
        prec_desc = f"3GPP 4T 码本 `{cb_sub} / {fp_mode}`"
    else:
        prec_desc = "SVD 预编码"
    max_mu_ues = 4 if dmrs_symbols == 2 else 2
    lines = [
        "# 5G NR Rel-19 上行 FTP Model 3（突发缓存）典型业务模型吞吐率 CDF 仿真报告",
        "",
        f"- **无线与接收机配置**：6.7 GHz UMa 7 站 21 小区（{total_ues_per_seed} 室外混速 UE：80% 3 km/h + 20% 30 km/h），"
        f"**{meta['num_rx_ant']}R × 4T**，高保真 Rel-18/19 模式（{dmrs_desc} + {ruu_desc} + {prec_desc} + 16D 联合 MMSE-IRC + {max_mu_ues}-UE FD-OCC PF + 7 上下文 OLLA），"
        f"CSI 设定：`SRS {meta['srs_csi'].upper()} / DMRS {meta['dmrs_csi'].upper()}`。",
        f"- **配对与时间窗**：种子 `{meta['seeds']}`（同种子 {n_profs} 组业务共享完全相同的物理无线信道撒点），预热 `{meta['warmup_seconds']:g} s` + FTP3 正式测量 `{meta['measure_seconds']:g} s` + 稳态排空随访 `{meta['followup_seconds']:g} s`{fb_win_note}。",
        "",
        "![FTP Model 3 吞吐率 CDF 主图](ftp3_thp_cdf.png)",
        "",
        "![FTP Model 3 四联综合仪表板](ftp3_dashboard.png)",
        "",
        f"## 一、{n_profs} 组典型业务模型参数与核心吞吐/时延对比",
        "",
        "| 业务工况 | 包大小 | 到达率 λ (/s/UE) | 名义提供负载 (Mbps/UE · 系统) | 实测系统交付 (Mbps) | UE 日历吞吐 P5 / P50 / P95 (Mbps) | 突发文件 UPT P5 / P50 / P95 (Mbps) | 文件时延 P50 / P95 (ms) | 队列完成率 | PRB 利用率 | 首传 BLER | 均 MCS |",
        "| --- | ---: | ---: | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for e in agg["profiles"]:
        size_str = "∞" if e["file_bytes"] is None else (
            f"{e['file_bytes']//1_000_000} MB" if e["file_bytes"] >= 1_000_000 else f"{e['file_bytes']//1000} kB"
        )
        lam_str = "∞" if e["lambda_per_ue"] is None else f"{e['lambda_per_ue']:.1f}"
        off_str = "满缓存" if e["offered_mbps_per_ue"] is None else f"{e['offered_mbps_per_ue']:.1f} · {e['offered_system_mbps']:.0f}"
        ug = e["ue_goodput_mbps"]
        ug_str = f"{_fmt(ug['p5'], '.3f')} / {_fmt(ug['p50'], '.3f')} / {_fmt(ug['p95'], '.3f')}"
        if e["file_upt_mbps"] is not None:
            fu = e["file_upt_mbps"]
            upt_str = f"{_fmt(fu['p5'], '.2f')} / {_fmt(fu['p50'], '.2f')} / {_fmt(fu['p95'], '.2f')}"
            fd = e["file_delay_ms"]
            del_str = f"{_fmt(fd['p50'], '.1f')} / {_fmt(fd['p95'], '.1f')}"
            comp_pct = "—" if e["cohort_completion_rate"] is None else f"{e['cohort_completion_rate']*100:.1f}%"
            comp_str = f"{comp_pct} ({e['cohort_completed_files']}/{e['cohort_arrived_files']})"
        else:
            upt_str = "—"
            del_str = "—"
            comp_str = "—"
        bler_str = "—" if e["initial_bler"] is None else f"{e['initial_bler']*100:.2f}%"
        lines.append(
            f"| **{e['cn_label']}** | {size_str} | {lam_str} | {off_str} | **{e['delivered_system_mbps']:.1f}** | "
            f"{ug_str} | {upt_str} | {del_str} | {comp_str} | {e['prb_utilization']*100:.1f}% | "
            f"{bler_str} | {_fmt(e['mean_initial_mcs'], '.2f')} |"
        )

    lines.extend([
        "",
        "## 二、各场景资源利用率（RU）与 MU-MIMO 空分复用明细",
        "",
        "| 业务工况 | PRB RU 率 | 子带时隙 RU 率 | MU-MIMO 复用率 | 1 / 2 / 3 / 4 UE 占用占比 | 每占用子带均 UE / 均空分层数 | 平均活跃 UE |",
        "| --- | ---: | ---: | ---: | :---: | ---: | ---: |",
    ])
    for e in agg["profiles"]:
        band_ru = "—" if e.get("band_utilization") is None else f"{e['band_utilization']*100:.2f}%"
        mu_ru = "—" if e.get("mu_shared_ratio") is None else f"{e['mu_shared_ratio']*100:.2f}%"
        grp_pct = (
            "—"
            if e.get("mu_group_pct") is None
            else " / ".join(f"{v:.1f}%" for v in e["mu_group_pct"])
        )
        avg_ul = (
            "—"
            if e.get("avg_ues_per_occupied_band") is None
            else f"{e['avg_ues_per_occupied_band']:.2f} UE / {_fmt(e.get('avg_layers_per_occupied_band'), '.2f')} 层"
        )
        ues_per_seed = e.get("ues_per_seed") or (e["ue_samples"] // n_seeds)
        lines.append(
            f"| **{e['cn_label']}** | **{e['prb_utilization']*100:.2f}%** | {band_ru} | {mu_ru} | "
            f"{grp_pct} | {avg_ul} | {e['mean_active_ues']:.1f} / {ues_per_seed} |"
        )

    lines.extend([
        "",
        "## 三、稳态收敛与零到达核验",
        "",
        "| 业务工况 | 单 UE 最少/均值到达数 | 无包到达 UE | 有包零速率 UE | 前/后半窗活跃 UE | 半窗吞吐漂移 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for e in agg["profiles"]:
        arr_stat = (
            "—"
            if e.get("arrivals_per_ue_min") is None
            else f"{e['arrivals_per_ue_min']} / {e['arrivals_per_ue_mean']:.1f}"
        )
        za = "—" if e.get("zero_arrival_ues") is None else str(e["zero_arrival_ues"])
        zr = "—" if e.get("zero_rate_with_arrivals_ues") is None else str(e["zero_rate_with_arrivals_ues"])
        act = (
            "—"
            if e.get("half1_mean_active_ues") is None
            else f"{e['half1_mean_active_ues']:.1f} → {e['half2_mean_active_ues']:.1f}"
        )
        drift = "—" if e.get("half_window_drift_pct") is None else f"{e['half_window_drift_pct']:+.2f}%"
        lines.append(f"| **{e['cn_label']}** | {arr_stat} | {za} | {zr} | {act} | {drift} |")

    lines.extend([
        "",
        "## 四、关键物理层与队列指标说明",
        "",
        "- **UE 日历时间吞吐率（Calendar-Time Goodput）**：正式测量窗内单 UE 成功交付净比特除以测量时长，轻中载下紧贴名义到达负载，重载下被边缘 UE 的无线容量瓶颈和 Full-Buffer 饱和包络截断。",
        "- **突发文件用户感知吞吐率（UPT, User-Perceived Throughput）**：3GPP TR 36.872 标准非满缓存吞吐指标（`文件比特数 / 从到达至最终 ACK 完成时延`）。低负载下由于小区内竞争少、跨小区干扰轻，单次突发可瞬时占满带宽，UPT 显著高于 Full-Buffer 均摊速率；负载上升或大文件长时间占道时，UPT 随竞争与干扰增强而下降。",
        "- **同均值不同突发粒度对比（`50 kB × 5.0/s` vs `0.5 MB × 0.5/s`）**：两组名义均值负载均为 `2.0 Mbps/UE`（21 小区共 `420 Mbps`），可直接观察突发包增大 10 倍后对 UPT、传输时延及短时干扰突刺的影响。",
        "",
        "## 五、产物文件",
        "",
        "- 汇总指标：[summary.json](summary.json)",
        "- 经验 CDF 明细：[ecdf_ue_goodput.csv](ecdf_ue_goodput.csv) · [ecdf_file_upt.csv](ecdf_file_upt.csv)",
        "- 仿真图：[ftp3_thp_cdf.png](ftp3_thp_cdf.png) · [ftp3_dashboard.png](ftp3_dashboard.png)",
        "",
    ])
    _write_text_atomic(out_dir / "README.md", "\n".join(lines))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--first-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--warmup-slots", type=int, default=8000)
    parser.add_argument("--measure-slots", type=int, default=40000)
    parser.add_argument("--followup-slots", type=int, default=8000)
    parser.add_argument(
        "--full-buffer-measure-slots",
        type=int,
        default=None,
        help="Optional separate measurement slots for full_buffer (defaults to --measure-slots).",
    )
    parser.add_argument("--num-rx-ant", type=int, choices=RX_ANTENNAS, default=256)
    parser.add_argument("--users-per-sector", type=int, default=10)
    parser.add_argument("--p0-dbm", type=float, default=-96.0)
    parser.add_argument("--alpha", type=float, default=0.8)
    parser.add_argument("--srs-csi", choices=("ice", "rce"), default="rce")
    parser.add_argument("--dmrs-csi", choices=("ice", "rce"), default="rce")
    parser.add_argument("--dmrs-symbols", type=int, choices=(1, 2), default=2)
    parser.add_argument("--precoding", choices=("svd", "codebook"), default="codebook")
    parser.add_argument("--codebook-subset", choices=CODEBOOK_SUBSETS, default=None)
    parser.add_argument("--full-power-mode", choices=FULL_POWER_MODES, default=None)
    parser.add_argument("--ruu-mode", choices=("flat", "linear"), default="linear")
    parser.add_argument("--floor-probe-ms", type=float, default=400.0)
    parser.add_argument("--workers", type=int, default=None, help="Concurrent spawned workers (auto-tuned when unset)")
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument("--profiles", nargs="+", choices=tuple(PROFILE_BY_KEY.keys()), default=None)
    parser.add_argument(
        "--replot-only",
        action="store_true",
        help="Regenerate PNG charts from saved profiles/*.json and summary.json in --output without re-running simulation.",
    )
    args = parser.parse_args(argv)
    if args.first_seed < 0:
        parser.error("--first-seed must be >= 0")
    if args.seeds < 1:
        parser.error("--seeds must be >= 1")
    if args.warmup_slots < 0:
        parser.error("--warmup-slots must be >= 0")
    if args.measure_slots < 1:
        parser.error("--measure-slots must be >= 1")
    if args.followup_slots < 0:
        parser.error("--followup-slots must be >= 0")
    if args.full_buffer_measure_slots is not None and args.full_buffer_measure_slots < 1:
        parser.error("--full-buffer-measure-slots must be >= 1")
    if args.users_per_sector < 1:
        parser.error("--users-per-sector must be >= 1")
    if not math.isfinite(args.p0_dbm):
        parser.error("--p0-dbm must be finite")
    if not math.isfinite(args.alpha) or not (0.0 <= args.alpha <= 1.0):
        parser.error("--alpha must be finite and in [0, 1]")
    if args.floor_probe_ms is not None and (not math.isfinite(args.floor_probe_ms) or args.floor_probe_ms < 0.0):
        parser.error("--floor-probe-ms must be finite and >= 0")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.torch_threads is not None and args.torch_threads < 1:
        parser.error("--torch-threads must be >= 1")
    if args.precoding == "codebook":
        if args.codebook_subset is None:
            args.codebook_subset = "partialAndNonCoherent"
        if args.full_power_mode is None:
            args.full_power_mode = "mode1"
        try:
            validate_codebook_config(args.codebook_subset, args.full_power_mode)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        if args.codebook_subset is None:
            args.codebook_subset = "fullyAndPartialAndNonCoherent"
        if args.full_power_mode is None:
            args.full_power_mode = "full"
        if args.codebook_subset != "fullyAndPartialAndNonCoherent" or args.full_power_mode != "full":
            parser.error("non-default --codebook-subset or --full-power-mode requires --precoding codebook")
    if args.profiles is not None:
        args.profiles = list(dict.fromkeys(args.profiles))
    return args


def _resolve_device(requested: str) -> str:
    raw = str(requested).strip()
    if not raw or raw == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if raw == "cuda":
        raw = "cuda:0"
    dev = torch.device(raw)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device {raw!r} is unavailable; pass --device cpu or --device auto")
    return raw


def _auto_tune_workers(device: str, num_rx_ant: int, total_jobs: int, req_workers: int | None, req_threads: int | None) -> tuple[int, int]:
    dev = torch.device(device)
    cpus = os.cpu_count() or 4
    if dev.type == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() > 0:
        vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
        steady = {256: 1.8, 128: 1.1, 64: 0.8, 32: 0.6}.get(num_rx_ant, 1.8)
        spike = {256: 2.8, 128: 1.6, 64: 1.0, 32: 0.7}.get(num_rx_ant, 2.8)
        vram_cap = max(1, int(max(0.0, vram_gb * 0.90 - spike) // steady))
        auto_w = max(1, min(total_jobs, vram_cap, cpus, 6))
    else:
        auto_w = max(1, min(total_jobs, max(1, cpus // 2), 4))
    workers = max(1, min(int(req_workers), total_jobs)) if req_workers is not None else auto_w
    threads = int(req_threads) if req_threads is not None else max(1, min(4, cpus // workers))
    return workers, threads


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.replot_only:
        out_dir = Path(args.output)
        raw_dir = out_dir / "profiles"
        summary_path = out_dir / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"summary.json not found in {out_dir}")
        prev_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        meta = prev_summary["meta"]
        raw_files = sorted(raw_dir.glob("*.json")) if raw_dir.is_dir() else []
        if not raw_files:
            raise ValueError(f"no profile JSON files found in {raw_dir}")
        all_rows = [json.loads(p.read_text(encoding="utf-8")) for p in raw_files]
        present_keys = {r["profile"]["key"] for r in all_rows}
        if args.profiles:
            selected = [PROFILE_BY_KEY[k] for k in args.profiles if k in present_keys]
        else:
            selected = [p for p in DEFAULT_PROFILES if p.key in present_keys]
        if not selected:
            raise ValueError(f"none of the requested profiles exist in {raw_dir} (found {sorted(present_keys)})")
        agg = aggregate_study(all_rows, selected)
        ecdf_ue_rows = _export_ecdf_csv(
            out_dir / "ecdf_ue_goodput.csv", agg["curves"], "ue_goodput_mbps", "ue_goodput_mbps"
        )
        ecdf_upt_rows = _export_ecdf_csv(
            out_dir / "ecdf_file_upt.csv", agg["curves"], "file_upt_mbps", "file_upt_mbps"
        )
        summary_payload = {
            "meta": meta,
            "ecdf_ue_goodput_rows": ecdf_ue_rows,
            "ecdf_file_upt_rows": ecdf_upt_rows,
            "profiles": agg["profiles"],
        }
        _write_json_atomic(summary_path, summary_payload)
        _plot_figures(out_dir, agg, selected, meta)
        _write_markdown_report(out_dir, agg, meta)
        print(f"[ftp3-study] Replotted figures and updated reports in {out_dir}", flush=True)
        return 0
    device = _resolve_device(args.device)
    selected = [PROFILE_BY_KEY[k] for k in args.profiles] if args.profiles else list(DEFAULT_PROFILES)
    seed_list = list(range(args.first_seed, args.first_seed + args.seeds))
    probe_slots = None if args.floor_probe_ms is None else int(np.ceil(args.floor_probe_ms / (base.NETWORK.slot_seconds * 1000.0)))

    params = {
        "device": device,
        "warmup_slots": args.warmup_slots,
        "measure_slots": args.measure_slots,
        "followup_slots": args.followup_slots,
        "full_buffer_measure_slots": args.full_buffer_measure_slots,
        "num_rx_ant": args.num_rx_ant,
        "users_per_sector": args.users_per_sector,
        "p0_dbm": args.p0_dbm,
        "alpha": args.alpha,
        "srs_csi": args.srs_csi,
        "dmrs_csi": args.dmrs_csi,
        "dmrs_symbols": args.dmrs_symbols,
        "precoding": args.precoding,
        "codebook_subset": args.codebook_subset,
        "full_power_mode": args.full_power_mode,
        "ruu_mode": args.ruu_mode,
        "probe_slots": probe_slots,
    }

    # Build dynamic LPT-ordered (seed, profile) work items based on actual slot × load budget
    # so the heaviest jobs always start immediately on worker 0..k-1.
    lpt_keys = sorted([p.key for p in selected], key=lambda k: -_estimate_profile_cost(k, params))
    total_units = len(seed_list) * len(lpt_keys)
    workers, torch_threads = _auto_tune_workers(device, args.num_rx_ant, total_units, args.workers, args.torch_threads)
    fb_tag = (
        f", fb_measure={args.full_buffer_measure_slots}"
        if args.full_buffer_measure_slots is not None
        else ""
    )
    print(
        f"[ftp3-study] Starting {len(selected)} profiles × {len(seed_list)} seed(s) "
        f"({args.num_rx_ant}R, {args.warmup_slots}+{args.measure_slots}+{args.followup_slots} slots{fb_tag}) "
        f"with workers={workers}, torch_threads={torch_threads}, device={device}, lpt={lpt_keys}",
        flush=True,
    )

    tasks = []
    if len(seed_list) >= workers:
        for s in seed_list:
            tasks.append({"seed": s, "profile_keys": list(lpt_keys), "params": params})
    else:
        shards_per_seed = max(1, workers // len(seed_list))
        for s in seed_list:
            # Snake/round-robin LPT assignment balances total load across workers while
            # sharing the channel & SRS cache inside each worker.
            buckets = [[] for _ in range(min(shards_per_seed, len(lpt_keys)))]
            for idx, key in enumerate(lpt_keys):
                slot_idx = idx % len(buckets) if (idx // len(buckets)) % 2 == 0 else (len(buckets) - 1 - (idx % len(buckets)))
                buckets[slot_idx].append(key)
            for b in buckets:
                tasks.append({"seed": s, "profile_keys": b, "params": params})

    t0 = time.perf_counter()
    all_rows: list[dict] = []
    if len(tasks) == 1 or workers == 1:
        torch.set_num_threads(torch_threads)
        for task in tasks:
            all_rows.extend(_worker_shard_task(task))
    else:
        ctx = multiprocessing.get_context("spawn")
        init_lock = ctx.Lock()
        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(init_lock, torch_threads),
        ) as pool:
            futs = [pool.submit(_worker_shard_task, t) for t in tasks]
            for fut in as_completed(futs):
                all_rows.extend(fut.result())

    wall_s = round(time.perf_counter() - t0, 2)
    print(f"[ftp3-study] All {len(all_rows)} runs finished in wall={wall_s:.1f}s", flush=True)

    out_dir = Path(args.output)
    raw_dir = out_dir / "profiles"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for row in all_rows:
        fname = f"{row['profile']['key']}_seed{row['seed']}.json"
        _write_json_atomic(raw_dir / fname, row)

    agg = aggregate_study(all_rows, selected)
    fb_meas_slots = (
        args.full_buffer_measure_slots if args.full_buffer_measure_slots is not None else args.measure_slots
    )
    meta = {
        "seeds": seed_list,
        "num_rx_ant": args.num_rx_ant,
        "users_per_sector": args.users_per_sector,
        "total_ues_per_curve": len(seed_list) * args.users_per_sector * 21,
        "warmup_seconds": args.warmup_slots * base.NETWORK.slot_seconds,
        "measure_seconds": args.measure_slots * base.NETWORK.slot_seconds,
        "followup_seconds": args.followup_slots * base.NETWORK.slot_seconds,
        "full_buffer_measure_seconds": fb_meas_slots * base.NETWORK.slot_seconds,
        "srs_csi": args.srs_csi,
        "dmrs_csi": args.dmrs_csi,
        "dmrs_symbols": args.dmrs_symbols,
        "precoding": args.precoding,
        "codebook_subset": args.codebook_subset,
        "full_power_mode": args.full_power_mode,
        "ruu_mode": args.ruu_mode,
        "workers": workers,
        "torch_threads": torch_threads,
        "wall_seconds": wall_s,
    }
    ecdf_ue_rows = _export_ecdf_csv(out_dir / "ecdf_ue_goodput.csv", agg["curves"], "ue_goodput_mbps", "ue_goodput_mbps")
    ecdf_upt_rows = _export_ecdf_csv(out_dir / "ecdf_file_upt.csv", agg["curves"], "file_upt_mbps", "file_upt_mbps")

    summary_payload = {
        "meta": meta,
        "ecdf_ue_goodput_rows": ecdf_ue_rows,
        "ecdf_file_upt_rows": ecdf_upt_rows,
        "profiles": agg["profiles"],
    }
    _write_json_atomic(out_dir / "summary.json", summary_payload)
    _plot_figures(out_dir, agg, selected, meta)
    _write_markdown_report(out_dir, agg, meta)
    print(f"[ftp3-study] Reports and figures saved to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
