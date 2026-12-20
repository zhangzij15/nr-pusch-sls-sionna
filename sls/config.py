"""NR uplink presets. All powers are in dBm unless explicitly marked otherwise."""

from dataclasses import dataclass, fields, replace
import math
from numbers import Integral, Real

from .r19_array import rx_panel


def normalize_numeric_fields(config):
    """Validate numeric settings before use and keep their JSON representation native."""
    for field in fields(config):
        value = getattr(config, field.name)
        if field.type is int:
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{field.name} must be an integer")
            object.__setattr__(config, field.name, int(value))
        elif field.type in (float, float | None):
            if value is None and field.type != float:
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{field.name} must be a finite number")
            object.__setattr__(config, field.name, float(value))


@dataclass(frozen=True)
class SimConfig:
    scenario: str = "umi"
    num_rings: int = 1
    users_per_sector: int = 5
    drops: int = 10
    ul_slots: int = 50
    seed: int = 42
    tdd_pattern: str = "DDDSU"
    carrier_hz: float = 3.5e9
    scs_hz: int = 30_000
    num_prbs: int = 51
    re_per_prb: int = 156
    downtilt_deg: float = 12.0
    speed_kmh: float = 3.0
    p0_dbm: float = -90.0
    alpha: float = 0.8
    max_power_dbm: float = 23.0
    noise_figure_db: float = 5.0
    bler_target: float = 0.1
    phase: int = 1
    traffic: str = "full_buffer"
    scheduler: str = "rr"
    link_adaptation: str = "illa"
    ftp_lambda_per_ue: float = 0.2
    ftp_file_bytes: int = 500_000
    pf_beta: float = 0.95
    olla_step_db: float = 0.9
    harq_processes: int = 4
    harq_rtt_ul_slots: int = 2
    harq_max_attempts: int = 1
    min_mcs: int = 0
    num_rx_ant: int = 256

    def __post_init__(self):
        normalize_numeric_fields(self)
        rx_panel(self.num_rx_ant)
        if self.scenario not in ("umi", "uma") or self.num_rings not in (0, 1, 2):
            raise ValueError("supported scenarios are umi/uma with 0/1/2 rings")
        if min(self.users_per_sector, self.drops, self.ul_slots, self.num_prbs) < 1:
            raise ValueError("users_per_sector, drops, ul_slots and num_prbs must be positive")
        if not isinstance(self.tdd_pattern, str) or "U" not in self.tdd_pattern or set(self.tdd_pattern) - set("DSU"):
            raise ValueError("TDD pattern must be a string using D/S/U and include a U slot")
        if self.scs_hz not in (15_000, 30_000, 60_000) or not 1 <= self.re_per_prb <= 156:
            raise ValueError("expected FR1 SCS and 1..156 data RE per PRB")
        if not 0 <= self.alpha <= 1 or not 0 < self.bler_target < 1:
            raise ValueError("alpha must be in [0, 1] and BLER target in (0, 1)")
        if not 0.0 <= self.noise_figure_db <= 50.0:
            raise ValueError("noise_figure_db must be in [0, 50] dB")
        if not -40.0 <= self.max_power_dbm <= 60.0:
            raise ValueError("max_power_dbm must be in [-40, 60] dBm")
        if not -200.0 <= self.p0_dbm <= 40.0:
            raise ValueError("p0_dbm must be in [-200, 40] dBm")
        if not 0 <= self.seed < 2**64 or self.speed_kmh < 0 or self.carrier_hz <= 0:
            raise ValueError("seed must be uint64, speed nonnegative and carrier frequency positive")
        if self.traffic not in ("ftp3", "full_buffer") or self.scheduler not in ("rr", "pf"):
            raise ValueError("expected ftp3/full_buffer traffic and rr/pf scheduling")
        if self.phase not in (1, 2):
            raise ValueError("phase must be 1 or 2")
        if self.link_adaptation not in ("illa", "olla"):
            raise ValueError("link_adaptation must be illa or olla")
        if self.min_mcs not in (0, 3):
            raise ValueError("min_mcs must be 0 (full table) or 3 (legacy)")
        if not 0.0 <= self.ftp_lambda_per_ue <= 1e5 or not 1 <= self.ftp_file_bytes <= 10**12:
            raise ValueError("FTP arrival rate must be finite in [0, 1e5], and file size in [1, 10**12] bytes")
        if not 0 < self.pf_beta < 1 or not 0.0 < self.olla_step_db <= 20.0:
            raise ValueError("PF beta must be in (0,1) and OLLA step finite in (0, 20] dB")
        if min(self.harq_processes, self.harq_max_attempts, self.harq_rtt_ul_slots) < 1:
            raise ValueError("HARQ processes, maximum attempts and RTT must be positive")

    @property
    def num_sites(self):
        return 1 + 3 * self.num_rings * (self.num_rings + 1)

    @property
    def num_sectors(self):
        return 3 * self.num_sites

    @property
    def num_users(self):
        return self.num_sectors * self.users_per_sector

    @property
    def mu(self):
        return int(math.log2(self.scs_hz / 15_000))

    @property
    def slot_seconds(self):
        return 0.001 / 2**self.mu

    @property
    def uses_mac(self):
        return (self.phase == 2 or self.traffic == "ftp3" or self.scheduler == "pf"
                or self.link_adaptation == "olla" or self.harq_max_attempts > 1
                or self.harq_processes != SimConfig.harq_processes
                or self.harq_rtt_ul_slots != SimConfig.harq_rtt_ul_slots)


def preset(name: str) -> SimConfig:
    if name in ("baseline", "baseline_7site"):
        return SimConfig()
    if name in ("smoke", "smoke_1site"):
        return replace(SimConfig(), num_rings=0, users_per_sector=2, drops=2, ul_slots=20)
    if name in ("phase2", "phase2_7site", "phase2_19site"):
        scale = name == "phase2_19site"
        return replace(SimConfig(), phase=2, num_rings=2 if scale else 1,
                       drops=1 if scale else 2, ul_slots=400 if scale else 1000,
                       traffic="ftp3", scheduler="pf", link_adaptation="olla", harq_max_attempts=4)
    raise ValueError(f"unknown preset {name!r}")
