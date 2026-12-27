"""High-level configuration, preset, execution, and CLI API for R19 PUSCH SLS."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
import math
import multiprocessing
from numbers import Integral, Real
from pathlib import Path
import re
import threading
import time
from typing import Sequence

import numpy as np
import torch

from sls.config import SimConfig
from sls.engine import (
    BANDS,
    FREQUENCIES,
    NATIVE_DMRS_RE_MODEL,
    NETWORK,
    SLOT_CONSTANT_DATA_TIMING,
    STRATIFIED_DATA_TIMING,
    draw_channel,
    drop_fingerprint,
    resumable_seed,
    save_json,
    simulate,
    simulation_hash,
)
from sls.r19_array import RX_ANTENNAS, rx_panel, rx_signature
from sls.r19_link import BandLink
from sls.result_io import check_layout, simulation_outputs, staged_outputs
from sls.reporting import (
    CSI_MODES,
    _validate_output_dir,
    _preflight_report_dir,
    case_name,
    power_signature,
    save_csi_report,
    save_single_report,
    seed_payload_sha256,
    summarize_csi_sweep,
    summarize_csi_sweep_records,
    summarize_single_run,
)


def _cuda_usable() -> bool:
    return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)


def resolve_device(device: str) -> str:
    """Normalize device strings ('auto', 'cuda', 'cuda:<idx>', 'cpu')."""
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a non-empty string")
    value = device.strip()
    if value == "auto":
        return "cuda:0" if _cuda_usable() else "cpu"
    if value == "cpu":
        return "cpu"
    if value == "cuda":
        value = "cuda:0"
    elif not re.fullmatch(r"cuda:(?:0|[1-9][0-9]*)", value, re.ASCII):
        raise ValueError(f"Unsupported device {device!r}; expected 'auto', 'cpu', 'cuda', or 'cuda:<index>'")
    idx = int(value.split(":", 1)[1])
    if idx > 127:
        raise ValueError(f"CUDA device index {idx} out of valid range")
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        if idx >= count:
            raise ValueError(f"CUDA device index {idx} out of range (available: {count})")
    return value


def _require_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _require_float(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite number")
    return out


def _require_bool(value, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


@dataclass(frozen=True)
class SimulationConfig:
    """Validated configuration for the 5G NR Rel-19 32R/64R/128R/256R x 4T uplink PUSCH SLS."""

    first_seed: int = 42
    seeds: int = 1
    warmup_slots: int = 8000
    measurement_slots: int = 8000
    device: str = "auto"
    channel_model: str = "exact"
    users_per_sector: int = 10
    p0_dbm: float = -96.0
    alpha: float = 0.8
    max_power_dbm: float = 17.0
    noise_figure_db: float = 5.0
    rank_policy: str = "capacity"
    traffic_modes: tuple[str, ...] = ("full_buffer",)
    outdoor_only: bool = True
    outdoor_mixed_speeds: bool = True
    srs_csi: str = "rce"
    dmrs_csi: str = "rce"
    srs_model: str = "pilot_ls"
    dmrs_model: str = "nr_ls"
    mu_irc: bool = True
    mu_prediction: str = "receiver"
    pf_admission: bool = True
    rank1_rescue: bool = True
    min_mcs: int = 0
    floor_probe_ms: float | None = 400.0
    trace_slots: int = 2000
    dmrs_symbols: int = 1
    precoding: str = "svd"
    codebook_subset: str = "fullyAndPartialAndNonCoherent"
    full_power_mode: str = "full"
    ruu_mode: str = "flat"
    num_rx_ant: int = 256

    def __post_init__(self):
        from sls.r19_ul_codebook import validate_codebook_config

        object.__setattr__(self, "first_seed", _require_int(self.first_seed, "first_seed"))
        object.__setattr__(self, "seeds", _require_int(self.seeds, "seeds"))
        object.__setattr__(self, "warmup_slots", _require_int(self.warmup_slots, "warmup_slots"))
        object.__setattr__(self, "measurement_slots", _require_int(self.measurement_slots, "measurement_slots"))
        object.__setattr__(self, "num_rx_ant", _require_int(self.num_rx_ant, "num_rx_ant"))
        object.__setattr__(self, "users_per_sector", _require_int(self.users_per_sector, "users_per_sector"))
        object.__setattr__(self, "min_mcs", _require_int(self.min_mcs, "min_mcs"))
        object.__setattr__(self, "trace_slots", _require_int(self.trace_slots, "trace_slots"))
        object.__setattr__(self, "dmrs_symbols", _require_int(self.dmrs_symbols, "dmrs_symbols"))

        object.__setattr__(self, "p0_dbm", _require_float(self.p0_dbm, "p0_dbm"))
        object.__setattr__(self, "alpha", _require_float(self.alpha, "alpha"))
        object.__setattr__(self, "max_power_dbm", _require_float(self.max_power_dbm, "max_power_dbm"))
        object.__setattr__(self, "noise_figure_db", _require_float(self.noise_figure_db, "noise_figure_db"))
        if self.floor_probe_ms is not None:
            object.__setattr__(self, "floor_probe_ms", _require_float(self.floor_probe_ms, "floor_probe_ms"))

        for flag in ("outdoor_only", "outdoor_mixed_speeds", "mu_irc", "pf_admission", "rank1_rescue"):
            object.__setattr__(self, flag, _require_bool(getattr(self, flag), flag))

        object.__setattr__(self, "device", resolve_device(self.device))

        if isinstance(self.traffic_modes, str) or not isinstance(self.traffic_modes, Sequence):
            raise ValueError("traffic_modes must be a sequence such as ('full_buffer',) or ('full_buffer', 'ftp3')")
        modes = tuple(self.traffic_modes)
        if any(not isinstance(m, str) for m in modes):
            raise ValueError("traffic_modes must be ('full_buffer',) or ('full_buffer', 'ftp3')")
        mode_set = set(modes)
        if len(modes) != len(mode_set) or mode_set not in ({"full_buffer"}, {"full_buffer", "ftp3"}):
            raise ValueError("traffic_modes must be ('full_buffer',) or ('full_buffer', 'ftp3')")
        canonical_modes = ("full_buffer",) if mode_set == {"full_buffer"} else ("full_buffer", "ftp3")
        object.__setattr__(self, "traffic_modes", canonical_modes)

        if self.seeds < 1:
            raise ValueError("seeds must be at least 1")
        if self.first_seed < 0 or self.first_seed + self.seeds > 2**64:
            raise ValueError("all drop seeds must fit within uint64")
        if self.warmup_slots < 0 or self.measurement_slots < 1:
            raise ValueError("warmup_slots must be nonnegative and measurement_slots must be positive")
        if self.trace_slots < 0:
            raise ValueError("trace_slots must be nonnegative")
        if self.trace_slots and (self.trace_slots % 5 or self.warmup_slots % 5):
            raise ValueError("trace_slots and warmup_slots must span complete DDDSU periods when tracing")
        if self.floor_probe_ms is not None and not 0.0 <= self.floor_probe_ms <= 1e9:
            raise ValueError("floor_probe_ms must be in [0, 1e9]")
        if not -200.0 <= self.p0_dbm <= 40.0:
            raise ValueError("p0_dbm must be in [-200, 40] dBm")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if not -40.0 <= self.max_power_dbm <= 60.0:
            raise ValueError("max_power_dbm must be in [-40, 60] dBm")
        if not 0.0 <= self.noise_figure_db <= 50.0:
            raise ValueError("noise_figure_db must be in [0, 50] dB")

        if self.channel_model not in ("exact", "four-group"):
            raise ValueError("channel_model must be 'exact' or 'four-group'")
        if self.srs_csi not in ("ice", "rce") or self.dmrs_csi not in ("ice", "rce"):
            raise ValueError("srs_csi and dmrs_csi must each be 'ice' or 'rce'")
        if self.srs_model not in ("pilot_ls", "fixed_nmse"):
            raise ValueError("srs_model must be 'pilot_ls' or 'fixed_nmse'")
        if self.dmrs_model not in ("nr_ls", "legacy_ls"):
            raise ValueError("dmrs_model must be 'nr_ls' or 'legacy_ls'")
        if self.mu_prediction not in ("receiver", "single_user"):
            raise ValueError("mu_prediction must be 'receiver' or 'single_user'")
        if self.rank_policy not in ("capacity", "goodput", "headroom"):
            raise ValueError("rank_policy must be 'capacity', 'goodput', or 'headroom'")
        if self.min_mcs not in (0, 3):
            raise ValueError("min_mcs must be 0 or 3")

        if self.outdoor_mixed_speeds and not self.outdoor_only:
            raise ValueError("outdoor_mixed_speeds requires outdoor_only=True")
        if self.rank1_rescue and not self.pf_admission:
            raise ValueError("rank1_rescue requires pf_admission=True")
        if self.srs_model == "pilot_ls" and self.channel_model != "exact":
            raise ValueError("srs_model='pilot_ls' requires channel_model='exact'")
        if self.mu_irc and (
            self.channel_model != "exact"
            or self.dmrs_model != "nr_ls"
            or self.rank_policy != "capacity"
            or not self.pf_admission
            or not self.rank1_rescue
        ):
            raise ValueError(
                "mu_irc=True requires channel_model='exact', dmrs_model='nr_ls', "
                "rank_policy='capacity', pf_admission=True, and rank1_rescue=True"
            )
        if self.mu_prediction == "receiver" and not (self.mu_irc and self.srs_model == "pilot_ls"):
            raise ValueError("mu_prediction='receiver' requires mu_irc=True and srs_model='pilot_ls'")
        if self.dmrs_symbols not in (1, 2):
            raise ValueError("dmrs_symbols must be 1 or 2")
        if self.dmrs_symbols == 2 and self.mu_prediction != "receiver":
            raise ValueError("dmrs_symbols=2 requires mu_prediction='receiver' (with mu_irc and pilot_ls)")
        if self.precoding not in ("svd", "codebook"):
            raise ValueError("precoding must be 'svd' or 'codebook'")
        validate_codebook_config(self.codebook_subset, self.full_power_mode)
        if self.precoding != "codebook" and (
            self.codebook_subset != "fullyAndPartialAndNonCoherent" or self.full_power_mode != "full"
        ):
            raise ValueError("non-default codebook_subset or full_power_mode requires precoding='codebook'")
        if self.ruu_mode not in ("flat", "linear"):
            raise ValueError("ruu_mode must be 'flat' or 'linear'")
        if self.ruu_mode == "linear" and not self.mu_irc:
            raise ValueError("ruu_mode='linear' requires mu_irc=True")

        self.network_config()

    @property
    def only_full(self) -> bool:
        return self.traffic_modes == ("full_buffer",)

    @property
    def seed_range(self) -> range:
        return range(self.first_seed, self.first_seed + self.seeds)

    @property
    def probe_slots(self) -> int | None:
        if self.floor_probe_ms is None:
            return None
        return int(np.ceil(self.floor_probe_ms / (1000.0 * NETWORK.slot_seconds)))

    def network_config(self) -> SimConfig:
        return replace(
            NETWORK,
            users_per_sector=self.users_per_sector,
            num_rx_ant=self.num_rx_ant,
            p0_dbm=self.p0_dbm,
            alpha=self.alpha,
            max_power_dbm=self.max_power_dbm,
            noise_figure_db=self.noise_figure_db,
            min_mcs=self.min_mcs,
            re_per_prb=12 * (14 - self.dmrs_symbols),
        )


PRESETS: dict[str, SimulationConfig] = {
    "smoke": SimulationConfig(
        first_seed=42,
        seeds=1,
        users_per_sector=2,
        warmup_slots=10,
        measurement_slots=20,
        trace_slots=0,
        floor_probe_ms=None,
        traffic_modes=("full_buffer",),
        outdoor_only=True,
        outdoor_mixed_speeds=True,
        p0_dbm=-96.0,
        alpha=0.8,
        mu_irc=True,
        mu_prediction="receiver",
        srs_model="pilot_ls",
        dmrs_model="nr_ls",
        pf_admission=True,
        rank1_rescue=True,
        min_mcs=0,
    ),
    "quick": SimulationConfig(
        first_seed=42,
        seeds=2,
        users_per_sector=4,
        warmup_slots=200,
        measurement_slots=400,
        trace_slots=200,
        floor_probe_ms=400.0,
        traffic_modes=("full_buffer",),
        outdoor_only=True,
        outdoor_mixed_speeds=True,
        p0_dbm=-96.0,
        alpha=0.8,
        mu_irc=True,
        mu_prediction="receiver",
        srs_model="pilot_ls",
        dmrs_model="nr_ls",
        pf_admission=True,
        rank1_rescue=True,
        min_mcs=0,
    ),
    "outdoor_4mode": SimulationConfig(
        first_seed=42,
        seeds=10,
        users_per_sector=10,
        p0_dbm=-96.0,
        alpha=0.8,
        max_power_dbm=17.0,
        noise_figure_db=5.0,
        warmup_slots=8000,
        measurement_slots=8000,
        trace_slots=2000,
        pf_admission=True,
        rank1_rescue=True,
        floor_probe_ms=400.0,
        mu_irc=True,
        mu_prediction="receiver",
        srs_model="pilot_ls",
        dmrs_model="nr_ls",
        outdoor_only=True,
        outdoor_mixed_speeds=True,
        traffic_modes=("full_buffer",),
        min_mcs=0,
    ),
    "mixed_210ue": SimulationConfig(
        first_seed=42,
        seeds=10,
        users_per_sector=10,
        outdoor_only=False,
        outdoor_mixed_speeds=False,
        traffic_modes=("full_buffer", "ftp3"),
        warmup_slots=800,
        measurement_slots=5000,
        trace_slots=0,
        floor_probe_ms=None,
        p0_dbm=-102.0,
        alpha=0.9,
        max_power_dbm=17.0,
        noise_figure_db=5.0,
        rank_policy="headroom",
        srs_model="fixed_nmse",
        dmrs_model="nr_ls",
        srs_csi="rce",
        dmrs_csi="ice",
        mu_irc=False,
        mu_prediction="single_user",
        pf_admission=False,
        rank1_rescue=False,
        min_mcs=0,
    ),
    "high_fidelity": SimulationConfig(
        first_seed=42,
        seeds=2,
        users_per_sector=10,
        p0_dbm=-96.0,
        alpha=0.8,
        max_power_dbm=17.0,
        noise_figure_db=5.0,
        warmup_slots=8000,
        measurement_slots=8000,
        trace_slots=2000,
        pf_admission=True,
        rank1_rescue=True,
        floor_probe_ms=400.0,
        mu_irc=True,
        mu_prediction="receiver",
        srs_model="pilot_ls",
        dmrs_model="nr_ls",
        outdoor_only=True,
        outdoor_mixed_speeds=True,
        traffic_modes=("full_buffer",),
        min_mcs=0,
        dmrs_symbols=2,
        precoding="codebook",
        codebook_subset="partialAndNonCoherent",
        full_power_mode="mode1",
        ruu_mode="linear",
    ),
}


def preset_config(name: str, **overrides) -> SimulationConfig:
    """Return a built-in preset SimulationConfig with optional field overrides."""
    if not isinstance(name, str) or name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; available presets: {', '.join(PRESETS)}")
    updates = dict(overrides)
    updates.setdefault("device", "auto")
    if "only_full" in updates:
        only_full = _require_bool(updates.pop("only_full"), "only_full")
        if "traffic_modes" in updates:
            raise ValueError("Specify either only_full or traffic_modes, not both")
        updates["traffic_modes"] = ("full_buffer",) if only_full else ("full_buffer", "ftp3")
    return replace(PRESETS[name], **updates)


def _seed_signature_prefix(config: SimulationConfig, model_hash: str) -> list:
    prefix = [
        model_hash,
        config.warmup_slots,
        config.measurement_slots,
        config.device,
        config.channel_model,
        config.users_per_sector,
        config.p0_dbm,
        config.alpha,
        config.rank_policy,
        config.only_full,
    ]
    if config.probe_slots is not None or config.trace_slots:
        prefix.extend([config.probe_slots, config.trace_slots])
    for enabled, flag in (
        (config.pf_admission, "pf-admission"),
        (config.min_mcs == 0, "mcs0-28"),
        (config.outdoor_only, "outdoor-only"),
        (config.outdoor_mixed_speeds, "outdoor-mixed-speeds"),
    ):
        if enabled:
            prefix.append(flag)
    prefix.append(config.dmrs_model)
    for enabled, flag in (
        (config.rank1_rescue, "rank1-rescue"),
        (config.mu_irc, "mu-irc"),
        (config.srs_model == "pilot_ls", "srs-pilot-ls"),
        (config.mu_prediction == "receiver", "matched-mu"),
    ):
        if enabled:
            prefix.append(flag)
    if config.dmrs_symbols == 2:
        prefix.append("dmrs-symbols=2")
    if config.precoding == "codebook":
        prefix.append(f"precoding=codebook:{config.codebook_subset}:{config.full_power_mode}")
    if config.ruu_mode == "linear":
        prefix.append("ruu-mode=linear")
    prefix.extend(rx_signature(config.num_rx_ant))
    prefix.append(power_signature(config.max_power_dbm, config.noise_figure_db))
    return prefix


def _configuration_record(
    config: SimulationConfig,
    srs_csi: str,
    dmrs_csi: str,
    model_hash: str,
    base_signature: list,
) -> dict:
    net_cfg = config.network_config()
    network = asdict(net_cfg)
    for key in ("phase", "drops", "ul_slots", "speed_kmh", "traffic", "seed"):
        network.pop(key)
    record = dict(
        network=network,
        cases=list(config.traffic_modes),
        floor_probe_slots=config.probe_slots,
        feedback_trace_slots=config.trace_slots,
        pf_admission=config.pf_admission,
        min_mcs=config.min_mcs,
        rank_policy=config.rank_policy,
        seed_first=config.first_seed,
        seeds=config.seeds,
        warmup_slots=config.warmup_slots,
        measurement_slots=config.measurement_slots,
        association="strongest long-term reference power",
        uplink_timing="serving-site first arrival; relative geometric delay at other sites",
        dmrs_gain_mapping="mismatched APP bit metrics to modulation-matched AWGN",
        srs_period_ms=80,
        full_sweep_ms=400,
        csi_release_delay_slots=6 if config.srs_model == "pilot_ls" else 1,
        max_grant_prbs=65,
        system_bandwidth_mhz=100,
        ue_channel_bandwidth_mhz=25,
        bs_height_m=25,
        isd_m=500,
        indoor_fraction=0.0 if config.outdoor_only else 0.8,
        high_loss_fraction_of_indoor=None if config.outdoor_only else 0.2,
        ue_environment="outdoor" if config.outdoor_only else "mixed",
        o2i_penetration="disabled" if config.outdoor_only else "mixed low/high loss",
        outdoor_mixed_speeds=config.outdoor_mixed_speeds,
        indoor_kmh=None if config.outdoor_mixed_speeds else 3,
        outdoor_kmh=None if config.outdoor_mixed_speeds else 30,
        bs_panel=list(rx_panel(config.num_rx_ant)),
        ue_ports=4,
        ranks=[1, 2, 3, 4],
        tx_power=f"open-loop PUSCH capped at {config.max_power_dbm:g} dBm",
        receiver="MMSE-IRC",
        band_prbs=list(BANDS),
        frequency_sample_weights=list(FREQUENCIES),
        device=config.device,
        channel_model=config.channel_model,
        simulation_sha256=model_hash,
        torch=str(torch.__version__),
        seed_signature_prefix=base_signature,
        srs_csi=srs_csi,
        dmrs_csi=dmrs_csi,
        srs_model=config.srs_model,
        srs_nmse_db=-15 if srs_csi == "rce" and config.srs_model == "fixed_nmse" else None,
        dmrs_model=config.dmrs_model,
        rank1_rescue=config.rank1_rescue,
        dmrs_pilot_re=6,
        dmrs_pilot_boost_db=float(10 * np.log10(2)) if config.dmrs_model == "nr_ls" else 0.0,
        dmrs_cdm_groups_without_data=2,
        dmrs_interference_covariance="known",
        dmrs_rce_rx_beamspace_dim=16,
        dmrs_data_timing=(
            STRATIFIED_DATA_TIMING if config.dmrs_model == "nr_ls" else SLOT_CONSTANT_DATA_TIMING
        ),
        dmrs_rce_model=(
            "SRS-selected DFT ports, local PRB type-1 LS, PCI=sector, type A l=2, n_SCID=0, common CRB0"
            if config.dmrs_model == "nr_ls"
            else "SRS-selected DFT ports, Gaussian intercell pilot projections"
        ),
    )
    if config.outdoor_mixed_speeds:
        record["outdoor_speed_fractions"] = {"3": 0.8, "30": 0.2}
    if config.mu_irc:
        del record["dmrs_rce_rx_beamspace_dim"]
        record.update(
            mu_irc=True,
            mu_prediction=config.mu_prediction,
            ruu_estimator="dmrs_residual",
            dmrs_interference_covariance="dmrs_residual",
            rx_beamspace_dim=16,
            dmrs_local_prbs=3,
            dmrs_rce_model="adaptive central-PRB and three-PRB LS, estimated complex decision gain",
            pilot_symbol=2,
            dmrs_re_model=NATIVE_DMRS_RE_MODEL,
            dmrs_data_timing=STRATIFIED_DATA_TIMING,
            olla_contexts=(
                ["solo1", "solo2", "solo3", "solo4", "mu1", "mu2"] + (["mu3"] if config.dmrs_symbols == 2 else [])
                if config.mu_prediction == "receiver"
                else ["per_ue"]
            ),
        )
        if config.mu_prediction == "receiver":
            record.update(
                srs_forecast="two observed CFR snapshots, per-UE Doppler correlation",
                harq_pair_score="incremental expected bits after conditional Chase combining",
            )
    if config.dmrs_symbols == 2:
        record.pop("pilot_symbol", None)
        record.update(
            dmrs_symbols=2,
            pilot_symbols=[2, 3],
            dmrs_pilot_re=12,
            dmrs_port_allocation="fd_occ",
            max_mu_users_per_band=4,
        )
    if config.precoding == "codebook":
        record.update(
            precoding=config.precoding,
            codebook_subset=config.codebook_subset,
            full_power_mode=config.full_power_mode,
        )
    if config.ruu_mode == "linear":
        record["ruu_mode"] = config.ruu_mode
    if config.srs_model == "pilot_ls":
        from sls.r19_srs_pilots import srs_hop_resources

        origins, widths = srs_hop_resources(BANDS)
        record.update(
            srs_first_slot=3,
            srs_symbol=13,
            srs_comb=2,
            srs_ports=4,
            srs_bandwidth_prbs=list(widths),
            srs_start_prbs=list(origins),
            srs_estimator="full_hop_delay_ls",
            srs_scheduling="three-sector reuse phases plus local comb overflow",
            srs_power=f"P0 and alpha shared with PUSCH, actual SRS width, total {config.max_power_dbm:g} dBm cap",
            srs_noise_estimation="full-hop delay LS, empirical Bayes angular SNR mixture and posterior variance",
            srs_sequence="PCI mod 30, base cyclic shift 0, sequence hopping disabled",
            srs_timing="last UL symbol of synchronized special slot; no PUSCH in that slot",
        )
    return record


PARALLEL_BACKENDS = ("auto", "process", "thread")
_WORKER_INIT_LOCK = None
_WORKER_LINK_CACHE = {}


class _null_context:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def _resolve_backend(parallel_backend: str, workers: int, device_type: str) -> str:
    if not isinstance(parallel_backend, str) or parallel_backend not in PARALLEL_BACKENDS:
        raise ValueError(f"parallel_backend must be one of {PARALLEL_BACKENDS}, got {parallel_backend!r}")
    if workers <= 1:
        return "thread"
    if parallel_backend == "auto":
        return "process" if device_type == "cuda" else "thread"
    return parallel_backend


def _resolve_torch_threads(requested: int | None, backend: str, workers: int) -> int:
    if requested is not None:
        return _require_int(requested, "torch_threads")
    if backend == "process" and workers > 1:
        return max(2, min(4, (os.cpu_count() or 8) // (2 * workers)))
    return 4 if workers > 1 else min(3, os.cpu_count() or 1)


def _partition_modes_contiguous(
    modes_list: Sequence[tuple[str, str]],
    num_shards: int,
) -> list[list[tuple[str, str]]]:
    """Partition sorted modes into contiguous shards so same-srs_csi pairs stay together."""
    ordered = sorted(modes_list)
    if not ordered:
        return []
    k = max(1, min(int(num_shards), len(ordered)))
    q, r = divmod(len(ordered), k)
    chunks = []
    offset = 0
    for shard in range(k):
        size = q + (1 if shard < r else 0)
        chunks.append(ordered[offset : offset + size])
        offset += size
    return chunks


def _init_process_worker(init_lock, torch_threads: int) -> None:
    global _WORKER_INIT_LOCK
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("KMP_BLOCKTIME", "0")
    _WORKER_INIT_LOCK = init_lock
    torch.set_num_threads(int(torch_threads))


def _process_worker_task(task: dict):
    """Picklable top-level worker executing one seed or mode-shard in a spawned process."""
    from sls.r19_receiver import srs_report_cache

    seed = task["seed"]
    modes_to_run = task["modes"]
    paths = task["paths"]
    signatures = task["signatures"]
    cached_fps = task["cached_fingerprints"]
    config: SimulationConfig = task["config"]
    net_cfg: SimConfig = task["net_cfg"]
    verbose: bool = task["verbose"]
    dev = torch.device(config.device)

    link_key = (config.min_mcs, net_cfg.bler_target, config.dmrs_symbols)
    link = _WORKER_LINK_CACHE.get(link_key)
    if link is None:
        link = BandLink(
            band_prbs=BANDS,
            min_mcs=config.min_mcs,
            target=net_cfg.bler_target,
            dmrs_symbols=config.dmrs_symbols,
        )
        _WORKER_LINK_CACHE[link_key] = link

    channel = None
    done_rows = {}
    use_srs_cache = config.rank_policy == "capacity"
    srs_cache = {} if use_srs_cache else None
    try:
        lock = _WORKER_INIT_LOCK if _WORKER_INIT_LOCK is not None else _null_context()
        with lock:
            channel = draw_channel(
                seed,
                config.device,
                config.channel_model,
                net_cfg,
                config.outdoor_only,
                config.outdoor_mixed_speeds,
            )
            if hasattr(channel, "_prepare_beamspace"):
                channel._prepare_beamspace()
            fingerprint = drop_fingerprint(channel)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                torch.cuda.empty_cache()

        active_srs_mode = None
        for srs, dmrs in modes_to_run:
            if cached_fps.get((srs, dmrs)) == fingerprint:
                continue
            if use_srs_cache and srs != active_srs_mode:
                srs_cache.clear()
                active_srs_mode = srs
            cache_ctx = srs_report_cache(srs_cache) if use_srs_cache else _null_context()
            with cache_ctx:
                row = simulate(
                    seed,
                    config.warmup_slots,
                    config.measurement_slots,
                    config.device,
                    link,
                    config.channel_model,
                    net_cfg,
                    config.rank_policy,
                    config.only_full,
                    config.probe_slots,
                    config.trace_slots,
                    config.pf_admission,
                    config.outdoor_only,
                    config.outdoor_mixed_speeds,
                    srs,
                    dmrs,
                    channel,
                    config.dmrs_model,
                    config.rank1_rescue,
                    config.mu_irc,
                    config.srs_model,
                    config.mu_prediction,
                    dmrs_symbols=config.dmrs_symbols,
                    precoding=config.precoding,
                    codebook_subset=config.codebook_subset,
                    full_power_mode=config.full_power_mode,
                    ruu_mode=config.ruu_mode,
                )
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            row.update(signature=signatures[srs, dmrs], drop_fingerprint_sha256=fingerprint)
            row["payload_sha256"] = seed_payload_sha256(row)
            if paths is not None:
                save_json(Path(paths[srs, dmrs]), row)
            done_rows[srs, dmrs] = row
            if verbose:
                print(
                    f"seed {seed} SRS {srs} DMRS {dmrs} complete ({row['runtime_seconds']:.1f} s)",
                    flush=True,
                )
        return seed, fingerprint, done_rows
    finally:
        if srs_cache is not None:
            srs_cache.clear()
        if channel is not None:
            channel = None
            if dev.type == "cuda":
                torch.cuda.empty_cache()


def _install_threadsafe_home(channel) -> None:
    """Give each worker thread its own channel.home(slot) cache without mutating channel."""
    if hasattr(channel, "_compute_home"):
        tls = threading.local()

        @torch.inference_mode()
        def _home(slot):
            if getattr(tls, "slot", None) != slot:
                tls.cache = channel._compute_home(slot)
                tls.slot = slot
            return tls.cache

        channel.home = _home
        return
    if not hasattr(channel, "_home_omega"):
        return
    tls = threading.local()
    if hasattr(channel, "_direct"):

        @torch.inference_mode()
        def _home(slot):
            if getattr(tls, "slot", None) != slot:
                phase = torch.polar(torch.ones_like(channel._home_omega), channel._home_omega * (slot * 0.0005))
                nlos = (channel._home_freq * phase[:, None]) @ channel._home_rays
                omega = channel._direct_omega[channel.serving, channel._uids]
                direct = channel._direct[channel.serving, channel._uids]
                los = direct * torch.polar(torch.ones_like(omega), omega * (slot * 0.0005))[:, None, None]
                tls.cache = (nlos + los).unflatten(-1, (-1, 4))
                tls.slot = slot
            return tls.cache

    elif hasattr(channel, "_bank"):

        @torch.inference_mode()
        def _home(slot):
            if getattr(tls, "slot", None) != slot:
                angle = channel._home_omega * (slot * 0.0005)
                phase = torch.polar(torch.ones_like(angle), angle)
                nlos = (channel._home_freq * phase[:, None]) @ channel._home_rays
                los_angle = channel._omega[channel.serving, channel._uids, -1] * (slot * 0.0005)
                los_phase = torch.polar(torch.ones_like(los_angle), los_angle)
                los = channel._bank[channel.serving, channel._uids, :, -1] * los_phase[:, None, None]
                tls.cache = (nlos + los).unflatten(-1, (-1, 4))
                tls.slot = slot
            return tls.cache

    else:
        return
    channel.home = _home


def _prewarm_device_caches(channel, config: SimulationConfig, num_cells: int) -> None:
    """Materialize shared read-only GPU/CPU caches on the default stream before threading."""
    dev = torch.device(config.device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda:0")
    if hasattr(channel, "_prepare_beamspace"):
        channel._prepare_beamspace()
    widths = tuple(int(b) for b in BANDS)
    if config.mu_irc:
        from sls.r19_mu_irc import _training_pilots

        for slot_in_frame in range(20):
            _training_pilots(widths, num_cells, slot_in_frame, dev, config.dmrs_symbols, config.ruu_mode)
    if config.mu_irc or config.dmrs_model == "nr_ls":
        from sls.r19_dmrs import dmrs_ls_projections, dmrs_pilot_symbols
        from sls.r19_soft_qam import _awgn_curve, _constants, _pam_tree_signs, _piecewise_nodes, _stacked_bit_indices

        for slot_in_frame in range(20):
            dmrs_pilot_symbols(widths, num_cells, slot_in_frame, dev)
            dmrs_ls_projections(widths, num_cells, slot_in_frame, dev)
        for dtype in (torch.float32, torch.float64):
            _piecewise_nodes(dev, dtype)
            for order in (2, 4, 6):
                _constants(order, dev, dtype)
                if order in (4, 6):
                    _pam_tree_signs(order, dev, dtype)
                    _stacked_bit_indices(order, dev, dtype)
        for order in (2, 4, 6):
            _awgn_curve(order, dev, True)
    if config.srs_model == "pilot_ls":
        from sls.r19_srs_pilots import full_hop_filters, overlapping_noise_roots, srs_hop_resources

        starts, hop_widths = srs_hop_resources(widths)
        for hop in range(len(widths)):
            for comb in (0, 1):
                full_hop_filters(widths, hop, comb, num_cells, dev)
        for b in range(1, len(starts)):
            if starts[b] < starts[b - 1] + hop_widths[b - 1]:
                for comb in (0, 1):
                    overlapping_noise_roots(widths, b - 1, b, comb, num_cells, dev)
    if config.precoding == "codebook":
        from sls.r19_ul_codebook import candidate_tpmis, codebook_matrices

        for rank in (1, 2, 3, 4):
            candidate_tpmis(
                rank,
                subset=config.codebook_subset,
                full_power_mode=config.full_power_mode,
                device=dev,
            )
            for dtype in (torch.complex64, torch.complex128):
                codebook_matrices(
                    rank,
                    subset=config.codebook_subset,
                    full_power_mode=config.full_power_mode,
                    device=dev,
                    dtype=dtype,
                )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _run_process_modes(
    config: SimulationConfig,
    net_cfg: SimConfig,
    modes: Sequence[tuple[str, str]],
    mode_dirs: dict,
    signatures: dict,
    output_dir: Path | None,
    *,
    resume: bool,
    verbose: bool,
    workers: int,
    torch_threads: int,
    records: dict,
) -> None:
    """Execute seeds/mode-shards across spawned OS processes with serialized channel init."""
    t_sweep = time.perf_counter()
    seed_list = list(config.seed_range)
    seed_cached = {}
    seed_done = {seed: {} for seed in seed_list}
    seed_paths = {
        seed: (
            {mode: mode_dirs[mode] / "seeds" / f"seed_{seed}.json" for mode in modes}
            if output_dir is not None
            else None
        )
        for seed in seed_list
    }
    pending_seeds = []

    for seed in seed_list:
        cached = {}
        if output_dir is not None and resume:
            for srs, dmrs in modes:
                cached[srs, dmrs] = resumable_seed(
                    seed_paths[seed][srs, dmrs],
                    seed,
                    signatures[srs, dmrs],
                    srs,
                    dmrs,
                    config.srs_model,
                    only_full=config.only_full,
                    num_users=net_cfg.num_users,
                    num_rx_ant=config.num_rx_ant,
                    dmrs_symbols=config.dmrs_symbols,
                    precoding=config.precoding,
                    codebook_subset=config.codebook_subset,
                    full_power_mode=config.full_power_mode,
                    ruu_mode=config.ruu_mode,
                )
        seed_cached[seed] = cached
        cached_drops = {row["drop_fingerprint_sha256"] for row in cached.values() if row is not None}
        if len(cached_drops) == 1 and len(cached) == len(modes) and all(row is not None for row in cached.values()):
            for srs, dmrs in modes:
                row = cached[srs, dmrs]
                seed_done[seed][srs, dmrs] = row
                if verbose:
                    print(f"seed {seed} SRS {srs} DMRS {dmrs} complete (cached)", flush=True)
        else:
            pending_seeds.append(seed)

    # Hybrid sharding:
    # - When pending_seeds >= workers: shard whole seeds across processes (zero duplicate draw_channel).
    # - When pending_seeds < workers: split each seed's pending modes into contiguous shards,
    #   keeping same-srs_csi pairs together in one process.
    tasks = []
    seed_authoritative_fp = {}
    if pending_seeds:
        whole_seed_mode = len(pending_seeds) >= workers
        shards_per_seed = 1 if whole_seed_mode else max(1, workers // len(pending_seeds))
        for seed in pending_seeds:
            cached = seed_cached[seed]
            cached_fps = {
                m: row["drop_fingerprint_sha256"]
                for m, row in cached.items()
                if row is not None
            }
            if whole_seed_mode:
                mode_shards = [list(modes)]
            else:
                cached_drops = set(cached_fps.values())
                if len(cached_drops) == 1:
                    to_run = [m for m in modes if m not in cached_fps]
                    if not to_run:
                        to_run = list(modes)
                else:
                    to_run = list(modes)
                mode_shards = _partition_modes_contiguous(to_run, shards_per_seed)
            str_paths = None if seed_paths[seed] is None else {m: str(p) for m, p in seed_paths[seed].items()}
            for shard_modes in mode_shards:
                tasks.append(
                    dict(
                        seed=seed,
                        modes=shard_modes,
                        paths=str_paths,
                        signatures=signatures,
                        cached_fingerprints=cached_fps,
                        config=config,
                        net_cfg=net_cfg,
                        verbose=verbose,
                    )
                )

    if len(tasks) == 1:
        # Single unit of work: run in-process without spawn overhead.
        seed, fp, done_rows = _process_worker_task(tasks[0])
        seed_authoritative_fp[seed] = fp
        seed_done[seed].update(done_rows)
    elif len(tasks) > 1:
        effective_workers = min(workers, len(tasks))
        ctx = multiprocessing.get_context("spawn")
        init_lock = ctx.Lock()
        pool = ProcessPoolExecutor(
            max_workers=effective_workers,
            mp_context=ctx,
            initializer=_init_process_worker,
            initargs=(init_lock, torch_threads),
        )
        futures = {}
        try:
            futures = {pool.submit(_process_worker_task, task): task for task in tasks}
            for fut in as_completed(futures):
                seed, fp, done_rows = fut.result()
                seed_authoritative_fp[seed] = fp
                seed_done[seed].update(done_rows)
        except BaseException:
            for fut in futures:
                fut.cancel()
            procs = getattr(pool, "_processes", None)
            if procs:
                for proc in list(procs.values()):
                    if proc.is_alive():
                        proc.terminate()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)

    # Reconcile any cached rows against authoritative drop fingerprints.
    for seed in pending_seeds:
        fp = seed_authoritative_fp[seed]
        cached = seed_cached[seed]
        mismatched = []
        for srs, dmrs in modes:
            if (srs, dmrs) in seed_done[seed]:
                continue
            row = cached.get((srs, dmrs))
            if row is not None and row["drop_fingerprint_sha256"] == fp:
                seed_done[seed][srs, dmrs] = row
                if verbose:
                    print(f"seed {seed} SRS {srs} DMRS {dmrs} complete (cached)", flush=True)
            else:
                mismatched.append((srs, dmrs))
        if mismatched:
            str_paths = None if seed_paths[seed] is None else {m: str(p) for m, p in seed_paths[seed].items()}
            _, _, extra_rows = _process_worker_task(
                dict(
                    seed=seed,
                    modes=mismatched,
                    paths=str_paths,
                    signatures=signatures,
                    cached_fingerprints={},
                    config=config,
                    net_cfg=net_cfg,
                    verbose=verbose,
                )
            )
            seed_done[seed].update(extra_rows)

    if verbose and pending_seeds:
        print(
            f"process sweep ({len(pending_seeds)} seeds, {len(tasks)} shards) "
            f"wall={time.perf_counter() - t_sweep:.1f} s",
            flush=True,
        )

    for seed in seed_list:
        for mode in modes:
            records[mode].append(seed_done[seed][mode])


def _run_thread_modes(
    config: SimulationConfig,
    net_cfg: SimConfig,
    dev: torch.device,
    modes: Sequence[tuple[str, str]],
    mode_dirs: dict,
    signatures: dict,
    output_dir: Path | None,
    *,
    resume: bool,
    verbose: bool,
    workers: int,
    records: dict,
) -> None:
    """Execute seeds sequentially, optionally overlapping CSI modes via shared-channel threads."""
    link = BandLink(
        band_prbs=BANDS,
        min_mcs=config.min_mcs,
        target=net_cfg.bler_target,
        dmrs_symbols=config.dmrs_symbols,
    )
    for seed in config.seed_range:
        cached = {}
        if output_dir is not None and resume:
            for srs, dmrs in modes:
                seed_path = mode_dirs[srs, dmrs] / "seeds" / f"seed_{seed}.json"
                cached[srs, dmrs] = resumable_seed(
                    seed_path,
                    seed,
                    signatures[srs, dmrs],
                    srs,
                    dmrs,
                    config.srs_model,
                    only_full=config.only_full,
                    num_users=net_cfg.num_users,
                    num_rx_ant=config.num_rx_ant,
                    dmrs_symbols=config.dmrs_symbols,
                    precoding=config.precoding,
                    codebook_subset=config.codebook_subset,
                    full_power_mode=config.full_power_mode,
                    ruu_mode=config.ruu_mode,
                )
        cached_drops = {row["drop_fingerprint_sha256"] for row in cached.values() if row is not None}
        channel = None
        srs_caches = {}
        try:
            if len(cached_drops) != 1 or len(cached) != len(modes) or any(row is None for row in cached.values()):
                channel = draw_channel(
                    seed,
                    config.device,
                    config.channel_model,
                    net_cfg,
                    config.outdoor_only,
                    config.outdoor_mixed_speeds,
                )
                fingerprint = drop_fingerprint(channel)
            else:
                fingerprint = next(iter(cached_drops))

            pending = []
            done_rows = {}
            for srs, dmrs in modes:
                row = cached.get((srs, dmrs))
                if row is not None and row["drop_fingerprint_sha256"] == fingerprint:
                    done_rows[srs, dmrs] = row
                    if verbose:
                        print(f"seed {seed} SRS {srs} DMRS {dmrs} complete (cached)", flush=True)
                else:
                    pending.append((srs, dmrs))

            if pending:
                from sls.r19_receiver import srs_report_cache

                abort = threading.Event()
                use_srs_cache = config.rank_policy == "capacity"
                srs_caches = {srs: {} for srs, _ in pending} if use_srs_cache else {}

                def _run_mode(srs: str, dmrs: str, shared_channel):
                    if abort.is_set():
                        return None
                    try:
                        # Share the default CUDA stream so PyTorch reuses a single caching
                        # allocator pool across worker threads while overlapping CPU
                        # scheduling/NumPy work with GPU kernel execution.
                        cache_ctx = srs_report_cache(srs_caches[srs]) if use_srs_cache else _null_context()
                        with cache_ctx:
                            row = simulate(
                                seed,
                                config.warmup_slots,
                                config.measurement_slots,
                                config.device,
                                link,
                                config.channel_model,
                                net_cfg,
                                config.rank_policy,
                                config.only_full,
                                config.probe_slots,
                                config.trace_slots,
                                config.pf_admission,
                                config.outdoor_only,
                                config.outdoor_mixed_speeds,
                                srs,
                                dmrs,
                                shared_channel,
                                config.dmrs_model,
                                config.rank1_rescue,
                                config.mu_irc,
                                config.srs_model,
                                config.mu_prediction,
                                dmrs_symbols=config.dmrs_symbols,
                                precoding=config.precoding,
                                codebook_subset=config.codebook_subset,
                                full_power_mode=config.full_power_mode,
                                ruu_mode=config.ruu_mode,
                            )
                        if dev.type == "cuda":
                            torch.cuda.synchronize(dev)
                        row.update(signature=signatures[srs, dmrs], drop_fingerprint_sha256=fingerprint)
                        row["payload_sha256"] = seed_payload_sha256(row)
                        if output_dir is not None:
                            save_json(mode_dirs[srs, dmrs] / "seeds" / f"seed_{seed}.json", row)
                        return (srs, dmrs), row
                    except BaseException:
                        abort.set()
                        raise

                effective_workers = min(workers, len(pending))
                if effective_workers > 1:
                    _install_threadsafe_home(channel)
                    _prewarm_device_caches(channel, config, net_cfg.num_sectors)
                    pool = ThreadPoolExecutor(max_workers=effective_workers)
                    futures = {}
                    try:
                        futures = {
                            pool.submit(_run_mode, srs, dmrs, channel): (srs, dmrs) for srs, dmrs in pending
                        }
                        for fut in as_completed(futures):
                            result = fut.result()
                            if result is None:
                                continue
                            key, row = result
                            done_rows[key] = row
                            if verbose:
                                print(
                                    f"seed {seed} SRS {key[0]} DMRS {key[1]} complete ({row['runtime_seconds']:.1f} s)",
                                    flush=True,
                                )
                    except BaseException:
                        abort.set()
                        for fut in futures:
                            fut.cancel()
                        pool.shutdown(wait=True, cancel_futures=True)
                        raise
                    else:
                        pool.shutdown(wait=True)
                else:
                    for srs, dmrs in pending:
                        key, row = _run_mode(srs, dmrs, channel)
                        done_rows[key] = row
                        if verbose:
                            print(
                                f"seed {seed} SRS {key[0]} DMRS {key[1]} complete ({row['runtime_seconds']:.1f} s)",
                                flush=True,
                            )
        finally:
            for cache in srs_caches.values():
                cache.clear()
            srs_caches.clear()
            if channel is not None:
                channel = None
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        for mode in modes:
            records[mode].append(done_rows[mode])


def _preflight_output_paths(
    output_dir: Path,
    mode_dirs: dict,
    seed_range: range,
    *,
    check_reports: bool = False,
    is_sweep: bool = False,
) -> None:
    """Validate output directory hierarchy and target file types without creating directories."""
    _validate_output_dir(output_dir)
    check_layout(output_dir, is_sweep=is_sweep)
    if check_reports and is_sweep:
        _preflight_report_dir(output_dir)
    checked_dirs = []
    for mdir in mode_dirs.values():
        if mdir not in checked_dirs:
            checked_dirs.append(mdir)
    for mdir in checked_dirs:
        if "\x00" in str(mdir):
            raise ValueError("output_dir must not contain NUL bytes")
        for candidate in (mdir, *mdir.parents):
            try:
                exists = candidate.exists()
            except OSError as exc:
                raise ValueError(f"Invalid output path {mdir}: {exc}") from exc
            if exists and not candidate.is_dir():
                raise ValueError(f"Output path cannot traverse or overwrite non-directory: {candidate}")
        if check_reports:
            _preflight_report_dir(mdir)

        seeds_dir = mdir / "seeds"
        try:
            seeds_exists = seeds_dir.exists()
        except OSError as exc:
            raise ValueError(f"Invalid seeds path {seeds_dir}: {exc}") from exc
        if seeds_exists and not seeds_dir.is_dir():
            raise ValueError(f"Seeds path exists and is not a directory: {seeds_dir}")

        cfg_path = mdir / "configuration.json"
        try:
            cfg_exists = cfg_path.exists()
        except OSError as exc:
            raise ValueError(f"Invalid configuration path {cfg_path}: {exc}") from exc
        if cfg_exists and not cfg_path.is_file():
            raise ValueError(f"Configuration path exists and is not a regular file: {cfg_path}")

        if seeds_exists:
            if seed_range.stop - seed_range.start <= 1024:
                for seed in seed_range:
                    seed_path = seeds_dir / f"seed_{seed}.json"
                    try:
                        seed_exists = seed_path.exists()
                    except OSError as exc:
                        raise ValueError(f"Invalid seed path {seed_path}: {exc}") from exc
                    if seed_exists and not seed_path.is_file():
                        raise ValueError(f"Target seed path exists and is not a regular file: {seed_path}")
            else:
                seed_lo, seed_hi = seed_range.start, seed_range.stop
                for entry in seeds_dir.iterdir():
                    match = re.fullmatch(r"seed_(0|[1-9][0-9]*)\.json", entry.name, re.ASCII)
                    if match is not None:
                        seed_num = int(match.group(1))
                        if seed_lo <= seed_num < seed_hi and not entry.is_file():
                            raise ValueError(f"Target seed path exists and is not a regular file: {entry}")


def _execute_modes(
    config: SimulationConfig,
    modes: Sequence[tuple[str, str]],
    output_dir: Path | None,
    *,
    is_sweep: bool,
    resume: bool,
    verbose: bool,
    workers: int = 1,
    torch_threads: int | None = None,
    parallel_backend: str = "auto",
    check_reports: bool = False,
):
    if not isinstance(config, SimulationConfig):
        raise ValueError("config must be a SimulationConfig instance")
    _require_bool(resume, "resume")
    _require_bool(verbose, "verbose")
    _require_bool(check_reports, "check_reports")
    if output_dir is not None:
        output_dir = _validate_output_dir(output_dir)
    workers = _require_int(workers, "workers")
    if workers < 1 or workers > 4:
        raise ValueError("workers must be between 1 and 4")
    if torch_threads is not None:
        torch_threads = _require_int(torch_threads, "torch_threads")
        if torch_threads < 1:
            raise ValueError("torch_threads must be at least 1")
    resolved_device = resolve_device(config.device)
    dev = torch.device(resolved_device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"CUDA device {resolved_device!r} requested, but CUDA is not available")
        idx = 0 if dev.index is None else int(dev.index)
        count = torch.cuda.device_count()
        if idx >= count:
            raise ValueError(f"CUDA device index {idx} out of range (available: {count})")
    mode_dirs = {}
    if output_dir is not None:
        for srs, dmrs in modes:
            mode_dirs[srs, dmrs] = output_dir / case_name(srs, dmrs) if is_sweep else output_dir
        _preflight_output_paths(
            output_dir,
            mode_dirs,
            config.seed_range,
            check_reports=check_reports,
            is_sweep=is_sweep,
        )
    backend = _resolve_backend(parallel_backend, workers, dev.type)
    resolved_threads = _resolve_torch_threads(torch_threads, backend, workers)
    net_cfg = config.network_config()
    model_hash = simulation_hash(
        config.pf_admission,
        config.mu_irc,
        config.srs_model,
        config.mu_prediction,
        config.min_mcs,
        dmrs_symbols=config.dmrs_symbols,
        precoding=config.precoding,
        codebook_subset=config.codebook_subset,
        full_power_mode=config.full_power_mode,
        ruu_mode=config.ruu_mode,
    )
    base_signature = _seed_signature_prefix(config, model_hash)
    signatures = {(srs, dmrs): base_signature + [f"srs-{srs}", f"dmrs-{dmrs}"] for srs, dmrs in modes}

    mode_configs = {}
    for srs, dmrs in modes:
        mode_configs[srs, dmrs] = _configuration_record(config, srs, dmrs, model_hash, base_signature)

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(resolved_threads)
    try:
        records = {mode: [] for mode in modes}
        with simulation_outputs(mode_dirs, mode_configs, save_json) as working_dirs:
            if backend == "process" and workers > 1:
                _run_process_modes(
                    config,
                    net_cfg,
                    modes,
                    working_dirs,
                    signatures,
                    output_dir,
                    resume=resume,
                    verbose=verbose,
                    workers=workers,
                    torch_threads=resolved_threads,
                    records=records,
                )
            else:
                _run_thread_modes(
                    config,
                    net_cfg,
                    dev,
                    modes,
                    working_dirs,
                    signatures,
                    output_dir,
                    resume=resume,
                    verbose=verbose,
                    workers=workers,
                    records=records,
                )
        return mode_dirs, mode_configs, records
    finally:
        torch.set_num_threads(prev_threads)


def run_simulation(
    config: SimulationConfig,
    output_dir: str | Path | None = None,
    *,
    resume: bool = True,
    generate_report: bool = True,
    verbose: bool = True,
    workers: int = 1,
    torch_threads: int | None = None,
    parallel_backend: str = "auto",
) -> dict:
    """Run a single (srs_csi, dmrs_csi) configuration with optional atomic caching and reporting."""
    if not isinstance(config, SimulationConfig):
        raise ValueError("config must be a SimulationConfig instance")
    _require_bool(generate_report, "generate_report")
    out = _validate_output_dir(output_dir) if output_dir is not None else None
    mode = (config.srs_csi, config.dmrs_csi)
    _, configs, records = _execute_modes(
        config,
        [mode],
        out,
        is_sweep=False,
        resume=resume,
        verbose=verbose,
        workers=workers,
        torch_threads=torch_threads,
        parallel_backend=parallel_backend,
        check_reports=generate_report,
    )
    rows = records[mode]
    cfg_dict = configs[mode]
    if out is not None and generate_report:
        summary = save_single_report(out, rows)
    else:
        summary = summarize_single_run(rows, config=cfg_dict)
        if not config.only_full and rows:
            has_ftp3 = ["ftp3" in row.get("cases", {}) for row in rows]
            if any(has_ftp3) and not all(has_ftp3):
                raise ValueError("Inconsistent ftp3 traffic presence across seeds")
            if all(has_ftp3):
                summary["ftp3"] = summarize_single_run(rows, traffic="ftp3", config=cfg_dict)
    result = {"configuration": cfg_dict, "records": rows, "summary": summary}
    if out is not None:
        result["output_dir"] = str(out)
    return result


def _save_sweep_reports(out, records=None):
    with staged_outputs() as stage:
        for mode in CSI_MODES:
            rows = records[mode] if records is not None else None
            save_single_report(out / case_name(*mode), rows, _stage=stage)
        return save_csi_report(out, _stage=stage)


def run_csi_sweep(
    config: SimulationConfig,
    output_dir: str | Path,
    *,
    resume: bool = True,
    generate_report: bool = True,
    verbose: bool = True,
    workers: int = 1,
    torch_threads: int | None = None,
    parallel_backend: str = "auto",
) -> dict:
    """Run all four paired (SRS ICE/RCE x DMRS ICE/RCE) modes on identical channel drops."""
    if not isinstance(config, SimulationConfig):
        raise ValueError("config must be a SimulationConfig instance")
    _require_bool(generate_report, "generate_report")
    out = _validate_output_dir(output_dir)
    mode_dirs, configs, records = _execute_modes(
        config,
        CSI_MODES,
        out,
        is_sweep=True,
        resume=resume,
        verbose=verbose,
        workers=workers,
        torch_threads=torch_threads,
        parallel_backend=parallel_backend,
        check_reports=generate_report,
    )
    if generate_report:
        summary = _save_sweep_reports(out, records)
    else:
        mode_rows = {case_name(*mode): records[mode] for mode in CSI_MODES}
        mode_cfgs = {case_name(*mode): configs[mode] for mode in CSI_MODES}
        summary, _ = summarize_csi_sweep_records(mode_rows, mode_cfgs)
    return {
        "output_dir": str(out),
        "modes": {case_name(*mode): str(mdir) for mode, mdir in mode_dirs.items()},
        "records": {case_name(*mode): records[mode] for mode in CSI_MODES},
        "summary": summary,
    }


def _default_output_dir(preset_name: str | None, config: SimulationConfig, csi_sweep: bool) -> Path:
    stem = preset_name or (
        f"r19_{'outdoor' if config.outdoor_only else 'mixed'}_{config.users_per_sector}ue_s{config.seeds}"
    )
    if not preset_name:
        if config.dmrs_symbols == 2:
            stem += "_dmrs2"
        if config.precoding == "codebook":
            stem += f"_cb_{config.codebook_subset}_{config.full_power_mode}"
        if config.ruu_mode == "linear":
            stem += "_ruulin"
    if config.num_rx_ant != 256:
        stem += f"_{config.num_rx_ant}r"
    if csi_sweep:
        stem += "_csi_sweep"
    else:
        stem += f"_{case_name(config.srs_csi, config.dmrs_csi)}"
    return Path("results") / stem


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="5G NR Rel-19 6.7 GHz UMa 32R/64R/128R/256R x 4T Uplink PUSCH System-Level Simulator",
    )
    parser.add_argument("--preset", choices=tuple(PRESETS), default=None, help="Named configuration preset")
    parser.add_argument("--list-presets", action="store_true", help="Print built-in presets and exit")
    parser.add_argument("--csi-sweep", action="store_true", help="Run all 4 paired SRS x DMRS CSI modes")
    parser.add_argument("--srs-csi", choices=("ice", "rce"), default=None)
    parser.add_argument("--dmrs-csi", choices=("ice", "rce"), default=None)
    parser.add_argument("--srs-model", choices=("pilot_ls", "fixed_nmse"), default=None)
    parser.add_argument("--dmrs-model", choices=("nr_ls", "legacy_ls"), default=None)
    parser.add_argument(
        "--dmrs-symbols",
        type=int,
        choices=(1, 2),
        default=None,
        help="Front-loaded Type-1 DM-RS symbols (1=156 RE/PRB, 2=144 RE/PRB with FD-OCC up to 4 UEs)",
    )
    parser.add_argument(
        "--precoding",
        choices=("svd", "codebook"),
        default=None,
        help="UL transmit precoding: wideband SVD eigenmodes or 3GPP TS 38.211 4-port TPMI codebook",
    )
    parser.add_argument(
        "--codebook-subset",
        choices=("fullyAndPartialAndNonCoherent", "partialAndNonCoherent", "nonCoherent"),
        default=None,
        help="TS 38.331 codebookSubset (requires --precoding codebook)",
    )
    parser.add_argument(
        "--full-power-mode",
        choices=("full", "mode1"),
        default=None,
        help="TS 38.213 §7.1.1 UL power scaling mode (requires --precoding codebook)",
    )
    parser.add_argument(
        "--ruu-mode",
        choices=("flat", "linear"),
        default=None,
        help="DM-RS residual covariance nullspace: flat (24*sym DoF) or linear frequency-slope nulled (12*sym DoF)",
    )
    parser.add_argument("--mu-irc", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mu-prediction", choices=("receiver", "single_user"), default=None)
    parser.add_argument("--rank-policy", choices=("capacity", "goodput", "headroom"), default=None)
    parser.add_argument("--channel-model", choices=("exact", "four-group"), default=None)
    parser.add_argument("--pf-admission", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--rank1-rescue", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--outdoor-only", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--outdoor-mixed-speeds", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--only-full", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--min-mcs", type=int, choices=(0, 3), default=None)
    parser.add_argument("--floor-probe-ms", type=float, default=None)
    parser.add_argument("--no-floor-probe", action="store_true", help="Disable floor-probe interval gating")
    parser.add_argument("--trace-slots", type=int, default=None)
    parser.add_argument("--num-rx-ant", type=int, choices=RX_ANTENNAS, help="BS receive ports per sector (default 256)")
    parser.add_argument("--users-per-sector", type=int, default=None)
    parser.add_argument("--first-seed", type=int, default=None)
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--warmup-slots", type=int, default=None)
    parser.add_argument("--measure-slots", type=int, default=None)
    parser.add_argument("--p0-dbm", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--max-power-dbm", type=float, default=None)
    parser.add_argument("--noise-figure-db", type=float, default=None)
    parser.add_argument("--device", default=None, help="Compute device: auto, cpu, cuda, cuda:<idx>")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent workers for --csi-sweep or multi-seed runs (1..4; 2 recommended for 8 GB GPUs)",
    )
    parser.add_argument(
        "--parallel-backend",
        choices=PARALLEL_BACKENDS,
        default="auto",
        help="Parallel backend when --workers > 1: 'auto' uses 'process' (spawn) on CUDA and 'thread' on CPU",
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=None,
        help="Override PyTorch intra-op CPU thread count per worker (auto-tuned when unset)",
    )
    parser.add_argument("--output", type=str, default=None, help="Output directory for seeds and reports")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--report-only", action="store_true", help="Regenerate report from --output without simulating")
    return parser


def _print_presets() -> None:
    print("Built-in presets:")
    for name, cfg in PRESETS.items():
        env = "outdoor-mixed-3/30" if cfg.outdoor_mixed_speeds else ("outdoor" if cfg.outdoor_only else "80%-indoor/20%-outdoor")
        prec = cfg.precoding if cfg.precoding == "svd" else f"cb:{cfg.codebook_subset}/{cfg.full_power_mode}"
        print(
            f"  {name:<14} seeds={cfg.seeds} ({cfg.first_seed}..{cfg.first_seed + cfg.seeds - 1}) "
            f"rx={cfg.num_rx_ant}R ue/sec={cfg.users_per_sector:<2} warm={cfg.warmup_slots:<4} meas={cfg.measurement_slots:<4} "
            f"dmrs={cfg.dmrs_symbols} ruu={cfg.ruu_mode:<6} prec={prec} "
            f"mu_irc={str(cfg.mu_irc):<5} srs={cfg.srs_model:<10} env={env} traffic={'+'.join(cfg.traffic_modes)}"
        )


def cli_main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.list_presets:
        _print_presets()
        return 0
    if args.report_only:
        if args.output is None:
            parser.error("--report-only requires --output")
        out = _validate_output_dir(args.output)
        is_sweep = args.csi_sweep or any((out / case_name(*m)).is_dir() for m in CSI_MODES)
        check_layout(out, is_sweep=is_sweep)
        if is_sweep:
            # Validate all 4 modes, cross-mode pairing, and report targets before writing any report files.
            summarize_csi_sweep(out)
            _preflight_report_dir(out)
            for mode in CSI_MODES:
                _preflight_report_dir(out / case_name(*mode))
            _save_sweep_reports(out)
        else:
            save_single_report(out)
        return 0

    explicit_out = _validate_output_dir(args.output) if args.output is not None else None

    base = PRESETS[args.preset] if args.preset else SimulationConfig()
    overrides = {}
    mapping = {
        "first_seed": args.first_seed,
        "seeds": args.seeds,
        "warmup_slots": args.warmup_slots,
        "measurement_slots": args.measure_slots,
        "device": args.device,
        "channel_model": args.channel_model,
        "users_per_sector": args.users_per_sector,
        "num_rx_ant": args.num_rx_ant,
        "p0_dbm": args.p0_dbm,
        "alpha": args.alpha,
        "max_power_dbm": args.max_power_dbm,
        "noise_figure_db": args.noise_figure_db,
        "rank_policy": args.rank_policy,
        "outdoor_only": args.outdoor_only,
        "outdoor_mixed_speeds": args.outdoor_mixed_speeds,
        "srs_csi": args.srs_csi,
        "dmrs_csi": args.dmrs_csi,
        "srs_model": args.srs_model,
        "dmrs_model": args.dmrs_model,
        "dmrs_symbols": args.dmrs_symbols,
        "precoding": args.precoding,
        "codebook_subset": args.codebook_subset,
        "full_power_mode": args.full_power_mode,
        "ruu_mode": args.ruu_mode,
        "mu_irc": args.mu_irc,
        "mu_prediction": args.mu_prediction,
        "pf_admission": args.pf_admission,
        "rank1_rescue": args.rank1_rescue,
        "min_mcs": args.min_mcs,
        "trace_slots": args.trace_slots,
    }
    for key, val in mapping.items():
        if val is not None:
            overrides[key] = val
    if args.device is None:
        overrides["device"] = "auto"
    if args.no_floor_probe and args.floor_probe_ms is not None:
        parser.error("cannot pass both --floor-probe-ms and --no-floor-probe")
    if args.no_floor_probe:
        overrides["floor_probe_ms"] = None
    elif args.floor_probe_ms is not None:
        overrides["floor_probe_ms"] = args.floor_probe_ms
    if args.only_full is not None:
        overrides["traffic_modes"] = ("full_buffer",) if args.only_full else ("full_buffer", "ftp3")
    if args.pf_admission is False and args.rank1_rescue is None:
        overrides["rank1_rescue"] = False
    if (
        args.channel_model == "four-group"
        or args.pf_admission is False
        or overrides.get("rank1_rescue") is False
        or args.dmrs_model == "legacy_ls"
        or (args.rank_policy is not None and args.rank_policy != "capacity")
    ) and args.mu_irc is None:
        overrides["mu_irc"] = False
    if args.channel_model == "four-group" and args.srs_model is None:
        overrides["srs_model"] = "fixed_nmse"
    eff_mu_irc = overrides.get("mu_irc")
    eff_srs_model = overrides.get("srs_model")
    if (eff_mu_irc is False or eff_srs_model == "fixed_nmse") and args.mu_prediction is None:
        overrides["mu_prediction"] = "single_user"
    if eff_mu_irc is False and args.ruu_mode is None:
        overrides["ruu_mode"] = "flat"
    if (
        eff_mu_irc is False
        or eff_srs_model == "fixed_nmse"
        or overrides.get("mu_prediction") == "single_user"
    ) and args.dmrs_symbols is None:
        overrides["dmrs_symbols"] = 1
    if args.precoding == "svd":
        if args.codebook_subset is None:
            overrides["codebook_subset"] = "fullyAndPartialAndNonCoherent"
        if args.full_power_mode is None:
            overrides["full_power_mode"] = "full"
    else:
        if args.codebook_subset in ("partialAndNonCoherent", "nonCoherent") and args.precoding is None:
            overrides["precoding"] = "codebook"
        if args.codebook_subset == "fullyAndPartialAndNonCoherent" and args.full_power_mode is None:
            overrides["full_power_mode"] = "full"
    if args.outdoor_only is False and args.outdoor_mixed_speeds is None:
        overrides["outdoor_mixed_speeds"] = False

    if args.workers < 1 or args.workers > 4:
        parser.error("--workers must be between 1 and 4")
    if args.torch_threads is not None and args.torch_threads < 1:
        parser.error("--torch-threads must be at least 1")

    try:
        config = replace(base, **overrides)
    except ValueError as exc:
        parser.error(str(exc))

    out = explicit_out if explicit_out is not None else _default_output_dir(args.preset, config, args.csi_sweep)
    if args.csi_sweep:
        run_csi_sweep(
            config,
            out,
            resume=args.resume,
            generate_report=True,
            workers=args.workers,
            torch_threads=args.torch_threads,
            parallel_backend=args.parallel_backend,
        )
    else:
        run_simulation(
            config,
            out,
            resume=args.resume,
            generate_report=True,
            workers=args.workers,
            torch_threads=args.torch_threads,
            parallel_backend=args.parallel_backend,
        )
    return 0
