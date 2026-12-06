# CLI 与 Python API 参考手册

本文档提供 `nr-pusch-sls-sionna` 的完整命令行参数、内置预设、Python 编程接口、断点续跑校验规则及输出文件模式说明。所有符号与默认值均严格对齐 `sls/api.py`、`sls/reporting.py`、`sls/engine.py` 与 `run_pusch_sls.py`。

---

## 1. 命令行接口（CLI）

安装或检出仓库后，以下三种调用方式完全等价：

```bash
python run_pusch_sls.py [OPTIONS]
python -m sls [OPTIONS]
pusch-sls [OPTIONS]          # 通过 `pip install -e .` 安装后可用
```

### 1.1 完整命令行参数表

未指定 `--preset` 时，以 `SimulationConfig()` 默认配置（见 §3.1）为基准；指定 `--preset` 时，以对应预设为基准，并通过其余命令行参数覆盖单个字段。

| 参数 | 类型 / 可选值 | 默认值 / 说明 |
| --- | --- | --- |
| `--preset` | `{smoke, quick, outdoor_4mode, mixed_210ue}` | 选用内置预设配置 |
| `--list-presets` | flag | 打印所有内置预设摘要并退出 |
| `--csi-sweep` | flag | 在相同信道撒点上运行全部 4 种成对 `(SRS ICE/RCE) × (DMRS ICE/RCE)` 模式并输出对比报告 |
| `--srs-csi` | `{ice, rce}` | 单模式下的 SRS 信道估计模式（默认随基准配置） |
| `--dmrs-csi` | `{ice, rce}` | 单模式下的 DM-RS 信道估计模式（默认随基准配置） |
| `--srs-model` | `{pilot_ls, fixed_nmse}` | SRS 物理导频估计或固定 `-15 dB` NMSE 对比模型 |
| `--dmrs-model` | `{nr_ls, legacy_ls}` | TS 38.211 Type-1 导频估计或传统高斯投影近似 |
| `--mu-irc` / `--no-mu-irc` | bool | 启用/关闭 16 维波束域多用户联合 MMSE-IRC 接收机与双用户配对 |
| `--mu-prediction` | `{receiver, single_user}` | 接收机匹配多用户联合预测（含因果 `R_uu` 与 $J_0^2$ 老化）或传统单用户预测 |
| `--rank-policy` | `{capacity, goodput, headroom}` | 秩选择策略 |
| `--channel-model` | `{exact, four-group}` | 精确逐路径多普勒信道（`R19ExactChannel`）或非服务 4 组聚类加速信道 |
| `--pf-admission` / `--no-pf-admission` | bool | 启用/关闭 PF 候选准入控制 |
| `--rank1-rescue` / `--no-rank1-rescue` | bool | 启用/关闭低信噪比单流抢救逻辑 |
| `--outdoor-only` / `--no-outdoor-only` | bool | 纯室外场景（关闭 O2I）或 80% 室内 / 20% 室外混合场景 |
| `--outdoor-mixed-speeds` / `--no-outdoor-mixed-speeds` | bool | 纯室外模式下按 80% `3 km/h` + 20% `30 km/h` 分配速度 |
| `--only-full` / `--no-only-full` | bool | 仅仿真 Full-Buffer（`True`）或同时仿真 Full-Buffer + FTP3（`False`） |
| `--min-mcs` | `{0, 3}` | 允许调度的最低 NR Table 1 MCS 索引 |
| `--floor-probe-ms` | float | 最低 MCS 兜底防饿死探针周期（毫秒，例如 `400.0`） |
| `--no-floor-probe` | flag | 禁用防饿死探针周期门控（不可与 `--floor-probe-ms` 同时传入） |
| `--trace-slots` | int | 诊断窗口长度（时隙数，`0` 表示关闭；非零时与 `warmup_slots` 均须为 5 的倍数） |
| `--users-per-sector` | int | 每扇区平均 UE 数（21 扇区总 UE 数 = `21 × users_per_sector`） |
| `--first-seed` | int | 起始随机种子（`uint64` 非负整数） |
| `--seeds` | int | 连续仿真的种子数量（`>= 1`） |
| `--warmup-slots` | int | 预热时隙数（`>= 0`，1 slot = `0.5 ms`） |
| `--measure-slots` | int | 统计测量窗口时隙数（`>= 1`，对应 `SimulationConfig.measurement_slots`） |
| `--p0-dbm` | float | 开环功率控制目标接收功率 $P_0$（dBm） |
| `--alpha` | float | 开环路径损耗补偿因子 $\alpha$ |
| `--max-power-dbm` | float | 终端最大总发射功率上限 $P_{\max}$（dBm） |
| `--noise-figure-db` | float | 基站接收机噪声系数 NF（dB） |
| `--device` | str | 计算设备：`auto`（有 CUDA 自动用 `cuda:0`，否则 `cpu`）、`cpu`、`cuda` 或 `cuda:<idx>` |
| `--output` | path | 输出目录；省略时自动生成至 `results/<preset_or_tag>_<mode>` |
| `--resume` / `--no-resume` | bool | 默认启用 `--resume`，自动复用通过完整性与指纹校验的已有 `seeds/seed_<N>.json` |
| `--report-only` | flag | 不运行仿真，仅从 `--output` 已有种子结果重新生成图、CSV、JSON 与 Markdown 报告 |

> **CLI 自动联动规则**（见 `sls/api.py` `cli_main`）：
> - 显式传入 `--no-mu-irc` 且未指定 `--mu-prediction` 时，自动将 `mu_prediction` 切换为 `single_user`；
> - 显式传入 `--srs-model fixed_nmse` 且未指定 `--mu-prediction` 时，自动将 `mu_prediction` 切换为 `single_user`；
> - 显式传入 `--no-outdoor-only` 且未指定 `--outdoor-mixed-speeds` 时，自动将 `outdoor_mixed_speeds` 设为 `False`。

### 1.2 常用命令示例

```bash
# 1. 查看全部内置预设
python run_pusch_sls.py --list-presets

# 2. 快速冒烟验证（1 种子、42 UE、10 预热 + 20 测量时隙，数秒完成）
python run_pusch_sls.py --preset smoke --output results/smoke_demo

# 3. 运行 4 条件成对 CSI 扫描（快速配置，2 种子）
python run_pusch_sls.py --preset quick --csi-sweep --output results/quick_4mode

# 4. 完整复现 10 种子 210 UE 4 条件室外基准（自动断点续跑）
python run_pusch_sls.py --preset outdoor_4mode --csi-sweep --device cuda:0 --output results/outdoor_4mode_full

# 5. 单模式自定义扫参（例如仅跑 RCE/RCE，修改 P0 与设备）
python run_pusch_sls.py --preset quick --srs-csi rce --dmrs-csi rce --p0-dbm -100 --device cpu --output results/custom_p0

# 6. 从已有结果目录重新汇总并重绘 CDF 图与摘要
python run_pusch_sls.py --report-only --output results/outdoor_4mode_full
```

---

## 2. 内置预设（`PRESETS`）

| 预设名 | `seeds`（范围） | `users_per_sector`（总 UE） | `warmup / measurement` 时隙 | 环境与业务 | 接收机 / SRS / 预测 | 功控 `(P0, α)` & `rank_policy` |
| --- | --- | --- | --- | --- | --- | --- |
| `smoke` | `1`（`42`） | `2`（`42`） | `10 / 20`（`trace=0`, `probe=None`） | 室外混合 3/30 km/h，Full-Buffer | `mu_irc=True`, `pilot_ls`, `nr_ls`, `receiver` | `(-96 dBm, 0.8)`, `capacity` |
| `quick` | `2`（`42..43`） | `4`（`84`） | `200 / 400`（`trace=200`, `probe=400 ms`） | 室外混合 3/30 km/h，Full-Buffer | `mu_irc=True`, `pilot_ls`, `nr_ls`, `receiver` | `(-96 dBm, 0.8)`, `capacity` |
| `outdoor_4mode` | `10`（`42..51`） | `10`（`210`） | `8000 / 8000`（`trace=2000`, `probe=400 ms`） | 室外混合 3/30 km/h，Full-Buffer | `mu_irc=True`, `pilot_ls`, `nr_ls`, `receiver` | `(-96 dBm, 0.8)`, `capacity` |
| `mixed_210ue` | `10`（`42..51`） | `10`（`210`） | `800 / 5000`（`trace=0`, `probe=None`） | 80% 室内 / 20% 室外，Full-Buffer + FTP3 | `mu_irc=False`, `fixed_nmse`, `nr_ls`, `single_user`, `srs_csi=rce`, `dmrs_csi=ice` | `(-102 dBm, 0.9)`, `headroom` |

---

## 3. Python 高层 API

顶层包 `sls` 直接导出所有常用类与函数（`from sls import ...`）。

### 3.1 `SimulationConfig` 与 `preset_config`

`SimulationConfig` 为不可变数据类（`@dataclass(frozen=True)`），构造时执行严格类型、数值范围与物理一致性校验：

- **默认配置**：`first_seed=42`, `seeds=1`, `warmup_slots=8000`, `measurement_slots=8000`, `device="auto"`, `channel_model="exact"`, `users_per_sector=10`, `p0_dbm=-96.0`, `alpha=0.8`, `max_power_dbm=17.0`, `noise_figure_db=5.0`, `rank_policy="capacity"`, `traffic_modes=("full_buffer",)`, `outdoor_only=True`, `outdoor_mixed_speeds=True`, `srs_csi="rce"`, `dmrs_csi="rce"`, `srs_model="pilot_ls"`, `dmrs_model="nr_ls"`, `mu_irc=True`, `mu_prediction="receiver"`, `pf_admission=True`, `rank1_rescue=True`, `min_mcs=0`, `floor_probe_ms=400.0`, `trace_slots=2000`。
- **关键约束校验**：
  - `device` 经 `resolve_device()` 规范化：`auto` → 有可用 GPU 时为 `cuda:0` 否则 `cpu`；`cuda` → `cuda:0`；支持 `cpu` 与 `cuda:<int>`。
  - `traffic_modes` 仅允许 `("full_buffer",)` 或 `("full_buffer", "ftp3")`；`preset_config()` 额外接受 `only_full=True/False` 快捷别名。
  - `outdoor_mixed_speeds=True` 要求 `outdoor_only=True`；`rank1_rescue=True` 要求 `pf_admission=True`。
  - `srs_model="pilot_ls"` 要求 `channel_model="exact"`。
  - `mu_irc=True` 要求 `channel_model="exact"`、`dmrs_model="nr_ls"`、`rank_policy="capacity"`、`pf_admission=True`、`rank1_rescue=True`。
  - `mu_prediction="receiver"` 要求 `mu_irc=True` 且 `srs_model="pilot_ls"`。
  - 当 `trace_slots > 0` 时，`trace_slots` 与 `warmup_slots` 均须为 TDD 周期 `5` 的整数倍。
- **派生属性与方法**：
  - `cfg.only_full -> bool`
  - `cfg.seed_range -> range`
  - `cfg.probe_slots -> int | None`（按 `ceil(floor_probe_ms / (1000 * 0.0005))` 换算为时隙数）
  - `cfg.network_config() -> SimConfig`（返回底层网络参数对象）

### 3.2 执行与报告函数

| 函数签名 | 返回值与说明 |
| --- | --- |
| `preset_config(name: str, **overrides) -> SimulationConfig` | 基于 `PRESETS[name]` 创建配置，支持覆写任意字段及 `only_full` 别名 |
| `run_simulation(config, output_dir=None, *, resume=True, generate_report=True, verbose=True) -> dict` | 运行单一 `(srs_csi, dmrs_csi)` 配置。`output_dir=None` 时纯内存执行不落盘。返回 `{"configuration", "records", "summary", ["output_dir"]}` |
| `run_csi_sweep(config, output_dir, *, resume=True, generate_report=True, verbose=True) -> dict` | 在相同信道撒点上运行全部 4 种成对模式（`srs_ice_dmrs_ice`、`srs_ice_dmrs_rce`、`srs_rce_dmrs_ice`、`srs_rce_dmrs_rce`），生成各子目录报告与总对照报告。返回 `{"output_dir", "modes", "records", "summary"}` |
| `summarize_single_run(rows, *, traffic="full_buffer", config=None) -> dict` | 汇总 UE 分位数（P5/P25/P50/P75/P95）、均值、系统吞吐量、零速率 UE、初传/总 BLER、秩占比、分速度统计、每种子指标及可选 MU/SRS/Oracle 诊断 |
| `summarize_csi_sweep(output_dir, *, traffic="full_buffer") -> tuple[dict, dict[str, np.ndarray]]` | 加载并跨模式校验 `drop_fingerprint_sha256` 与种子一致性，返回 `(summary_dict, curves_dict)` |
| `save_single_report(output_dir, rows=None, *, traffic="full_buffer") -> dict` | 输出单模式 `ue_thp_cdf.png`、`ue_thp_ecdf.csv`、`summary.json`、`README.md`，并执行 `verify_saved_ecdf` 校验 |
| `save_csi_report(output_dir, *, traffic="full_buffer") -> dict` | 输出 4 条件对照 `ue_thp_cdf.png`、`ue_thp_ecdf.csv`、`summary.json`、`README.md`，含 4,000 次成对自助法 95% 置信区间 |
| `paired_bootstrap_change(base, variant, seeds=None, *, draws=4000, rng_seed=41803) -> dict` | 支持任意种子数（`>= 1`）的成对系统吞吐量相对/绝对变化与 95% 置信区间 |
| `srs_quantile_changes(curves, seeds=None, *, draws=4000, rng_seed=41803) -> dict` | 计算固定 DM-RS 条件下 SRS ICE → RCE 的 P5/P50/P95 成对分位变化与 95% CI |
| `load_seed_records(directory)` / `read_seed(path)` / `verify_saved_ecdf(output_dir, curves)` | 种子加载、SHA-256 载荷校验与 ECDF CSV 逐行精度核验（容差 `1e-12`） |

### 3.3 Python 调用示例

```python
from sls import (
    preset_config,
    run_simulation,
    run_csi_sweep,
    load_seed_records,
    summarize_single_run,
)

# 1. 纯内存快速冒烟运行（不落盘）
cfg = preset_config("smoke", srs_csi="rce", dmrs_csi="rce", device="auto")
res = run_simulation(cfg, output_dir=None, verbose=False)
print("UE P50 (Mbps):", res["summary"]["quantiles_mbps"]["p50"])
print("System (Mbps):", res["summary"]["system_mbps"])

# 2. 运行 4 条件成对 CSI 扫描并落盘绘图
sweep_cfg = preset_config("quick", seeds=2, device="auto")
sweep_res = run_csi_sweep(sweep_cfg, output_dir="results/quick_sweep_demo", resume=True)
for item in sweep_res["summary"]["paired_system_goodput_changes"]:
    print(item["reference"], "->", item["variant"], f"{item['change']:+.2%}")

# 3. 事后加载已有种子文件做自定义分析
rows = load_seed_records("results/quick_sweep_demo/srs_rce_dmrs_rce")
summary = summarize_single_run(rows)
print("Init BLER:", summary["initial_bler"], "MU pair ratio:", summary["mu_scheduling"]["simultaneous_pair_fraction"])
```

---

## 4. 输出目录结构、断点续跑与数据模式

### 4.1 输出目录布局

**单模式运行（`run_simulation`）**：
```text
<output_dir>/
├── configuration.json       # 完整运行配置、simulation_sha256 与 seed_signature_prefix
├── seeds/
│   ├── seed_42.json         # 单种子原子落盘结果（含 payload_sha256 与 drop_fingerprint_sha256）
│   └── ...
├── summary.json             # 汇总指标（strict JSON，allow_nan=False）
├── ue_thp_ecdf.csv          # 精确阶梯 ECDF 数据表
├── ue_thp_cdf.png           # 200 DPI UE 吞吐量 CDF 图
└── README.md                # 自动生成的 Markdown 结果摘要
```

**4 条件成对扫描（`run_csi_sweep` / `--csi-sweep`）**：
```text
<output_dir>/
├── srs_ice_dmrs_ice/        # 同上单模式完整子目录（含独立 seeds/ 与报告）
├── srs_ice_dmrs_rce/
├── srs_rce_dmrs_ice/
├── srs_rce_dmrs_rce/
├── summary.json             # 4 条件汇总、成对系统吞吐量变化 CI、SRS 分位数变化 CI 与 drop 指纹
├── ue_thp_ecdf.csv          # 4 条曲线合并的精确阶梯 ECDF
├── ue_thp_cdf.png           # 4 曲线对照 CDF 图
└── README.md                # 4 条件 Markdown 对照表
```

### 4.2 `--resume` 断点续跑与完整性校验规则

每个种子结果在落盘前会写入 `signature`、`drop_fingerprint_sha256` 与 `payload_sha256`，并通过临时文件原子替换写入 `seeds/seed_<N>.json`。启用 `--resume`（默认开启）时，`resumable_seed()` 仅在满足以下**全部**条件时复用缓存，否则自动重新仿真该种子：

1. JSON 可解析且 `payload_sha256` 与 `seed_payload_sha256(record)` 一致；
2. `seed`、`srs_csi`、`dmrs_csi`、`srs_model` 及完整 `signature`（`seed_signature_prefix + ["srs-<mode>", "dmrs-<mode>"]`）完全匹配；
3. `signature[0]` 携带的 `simulation_sha256` 一致（涵盖 `sls/engine.py`、全部启用的核心 `sls/` 模块源码、3 份 `sls/data/*.json`、Sionna `PDSCH_table1.json` 以及 `sionna`/`torch`/`numpy`/`scipy` 版本号）；
4. `warmup_seconds`、`measurement_seconds`、`device`、业务集（`full_buffer` / `ftp3`）及 UE 总数一致，且能通过 `summarize_single_run` 完整性校验；
5. 在 `--csi-sweep` 模式下，4 种模式在同一个 `seed` 上必须具有完全相同的 64 位十六进制 `drop_fingerprint_sha256`，确保成对统计严格基于同一物理撒点。

### 4.3 `ue_thp_ecdf.csv` 与 `summary.json` 关键字段

- **`ue_thp_ecdf.csv`**：UTF-8 编码，严格包含 6 列：
  `srs_csi,dmrs_csi,ue_goodput_mbps,ues_at_or_below,ues_total,cdf`
  每次生成报告后均自动调用 `verify_saved_ecdf()` 逐行比对原始每 UE 吞吐量数组（绝对容差 `1e-12`），校验通过的阶梯总数记录在 `summary.json["ecdf_steps_verified"]`。
- **`summary.json` 核心键**：
  - 单模式：`traffic`, `seeds`, `num_seeds`, `ues`, `ues_per_seed`, `zero_rate_ues`, `zero_rate_fraction`, `quantiles_mbps` (`p5/p25/p50/p75/p95`), `mean_ue_mbps`, `system_mbps`, `system_mbps_per_seed`, `initial_bler`, `all_attempt_bler`, `initial_rank_shares`, `all_rank_shares`, `speed_groups`, `per_seed`, `ecdf_steps_verified`，以及可选诊断块 `mu_scheduling`, `same_grant_forecast_error`, `same_grant_oracle`, `srs_estimation`。
  - 4 条件扫描：`traffic`, `seeds`, `configurations`, `cases`（映射 4 个 `srs_<mode>_dmrs_<mode>` 单模式摘要）, `paired_system_goodput_changes`, `srs_quantile_changes`, `drop_fingerprint_sha256`, `ecdf_steps_verified`。
