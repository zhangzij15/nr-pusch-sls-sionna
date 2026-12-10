[← 返回首页](../README.md) · [系统架构](architecture.md) · [物理模型](physical_models.md) · **CLI & API**

# CLI 与 Python API 参考手册

本文档提供 `nr-pusch-sls-sionna` 的完整命令行参数、场景速查、内置预设、Python 编程接口、断点续跑校验规则与输出数据模式说明。所有参数与导出符号均严格对齐 [`sls/api.py`](../sls/api.py)、[`sls/reporting.py`](../sls/reporting.py)、[`sls/engine.py`](../sls/engine.py) 与 [`run_pusch_sls.py`](../run_pusch_sls.py)。

## 目录

- [1. 命令行接口（CLI）与常见场景速查](#1-命令行接口cli与常见场景速查)
- [2. 内置预设（`PRESETS`）对照表](#2-内置预设presets对照表)
- [3. 完整 CLI 参数分组手册（48 项）](#3-完整-cli-参数分组手册48-项)
- [4. Python 高层编程接口](#4-python-高层编程接口)
- [5. 输出目录、断点续跑与数据模式](#5-输出目录断点续跑与数据模式)

---

## 1. 命令行接口（CLI）与常见场景速查

安装或检出仓库后，以下三种 CLI 启动入口完全等价：

```bash
python run_pusch_sls.py [OPTIONS]
python -m sls [OPTIONS]
pusch-sls [OPTIONS]          # 通过 `pip install -e .` 安装后可用
```

### 常见场景速查（Task Cookbook）

| 我想做什么 | 一行复制即跑的命令 |
| --- | --- |
| **5 秒冒烟验证环境与端到端链路** | `python run_pusch_sls.py --preset smoke --output results/smoke_demo` |
| **2 种子快速 4 工况 CSI 对照扫描** | `python run_pusch_sls.py --preset quick --csi-sweep --output results/quick_4mode` |
| **完整复现 10 种子 210 UE 室外 4 条件基准** | `python run_pusch_sls.py --preset outdoor_4mode --csi-sweep --device cuda:0 --output results/outdoor_4mode_full --resume` |
| **运行高保真模式（双符号 DMRS + 线性 `R_uu` + 3GPP 码本，2 路共享信道并行）** | `python run_pusch_sls.py --preset high_fidelity --csi-sweep --workers 2 --device cuda:0 --output results/hifi_4mode --resume` |
| **单工况自定义功控并在 CPU 上运行** | `python run_pusch_sls.py --preset quick --srs-csi rce --dmrs-csi rce --p0-dbm -100 --device cpu --output results/custom_p0` |
| **不重跑仿真，仅从已有目录重绘图表与报告** | `python run_pusch_sls.py --report-only --output results/outdoor_4mode_full` |
| **查看全部内置预设及核心参数摘要** | `python run_pusch_sls.py --list-presets` |

---

## 2. 内置预设（`PRESETS`）对照表

未指定 `--preset` 时以 `SimulationConfig()` 默认配置为基准；指定 `--preset` 时以对应预设为基准，再用其余命令行参数按需覆盖单个字段。

| 预设名 | 种子数（范围） | UE / 扇区（总数） | 预热 / 测量时隙 | 环境与业务 | 接收机 / SRS / 预测 | 功控 `(P0, α)` · 选秩 | 推荐用途 |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| `smoke` | `1` (`42`) | `2` (`42`) | `10 / 20` | 室外 3/30 km/h · Full-Buffer | `mu_irc=True`, `pilot_ls`, `nr_ls`, `receiver` | `(-96, 0.8)` · `capacity` | 安装验收与快速冒烟（数秒） |
| `quick` | `2` (`42..43`) | `4` (`84`) | `200 / 400` | 室外 3/30 km/h · Full-Buffer | `mu_irc=True`, `pilot_ls`, `nr_ls`, `receiver` | `(-96, 0.8)` · `capacity` | 调参预演与快速 4 工况对比 |
| `outdoor_4mode` | `10` (`42..51`) | `10` (`210`) | `8000 / 8000` | 室外 3/30 km/h · Full-Buffer | `mu_irc=True`, `pilot_ls`, `nr_ls`, `receiver` | `(-96, 0.8)` · `capacity` | 完整 10 种子室外基准复现 |
| `high_fidelity` | `2` (`42..43`) | `10` (`210`) | `8000 / 8000` | 室外 3/30 km/h · Full-Buffer | `dmrs=2 (144 RE)`, `ruu=linear`, `codebook (partialAndNonCoherent/mode1)` | `(-96, 0.8)` · `capacity` | 双符号 FD-OCC + 色散线性 `R_uu` + 3GPP 码本高保真对照 |
| `mixed_210ue` | `10` (`42..51`) | `10` (`210`) | `800 / 5000` | 80% 室内 / 20% 室外 · FB + FTP3 | `mu_irc=False`, `fixed_nmse`, `nr_ls`, `single_user` (`rce/ice`) | `(-102, 0.9)` · `headroom` | 混合室内外多业务功控对比 |

> 补充差异：`smoke` 与 `mixed_210ue` 默认关闭诊断窗与探针门控（`trace_slots=0`, `floor_probe_ms=None`）；`quick` 与 `outdoor_4mode` 默认启用 `floor_probe_ms=400.0` 及 `trace_slots=200` / `2000`。

---

## 3. 完整 CLI 参数分组手册（48 项）

以下 5 组表格涵盖 [`sls/api.py`](../sls/api.py) `build_arg_parser()` 定义的全部 48 个 CLI 标志（含 `BooleanOptionalAction` 的肯定/否定成对形式）。

### 3.1 预设与扫描模式（5 项）

| 参数 | 类型 / 可选值 | 说明 |
| --- | --- | --- |
| `--preset` | `{smoke, quick, outdoor_4mode, high_fidelity, mixed_210ue}` | 选用内置预设配置作为基准 |
| `--list-presets` | flag | 打印全部内置预设摘要并退出 |
| `--csi-sweep` | flag | 在相同信道撒点上运行全部 4 种成对 `(SRS ICE/RCE) × (DMRS ICE/RCE)` 模式并生成总对照报告 |
| `--srs-csi` | `{ice, rce}` | 单模式下的 SRS 信道估计模式（默认随基准配置） |
| `--dmrs-csi` | `{ice, rce}` | 单模式下的 DM-RS 信道估计模式（默认随基准配置） |

### 3.2 物理模型与接收机（12 项）

| 参数 | 类型 / 可选值 | 说明 |
| --- | --- | --- |
| `--srs-model` | `{pilot_ls, fixed_nmse}` | TS 38.211 物理导频估计（含邻区污染）或固定 `-15 dB` NMSE 对比抽象 |
| `--dmrs-model` | `{nr_ls, legacy_ls}` | TS 38.211 Type-1 导频估计或传统高斯投影近似 |
| `--dmrs-symbols` | `{1, 2}` | 前置 Type-1 DM-RS 符号数：`1`（156 RE/PRB，单/双 UE 配对）或 `2`（144 RE/PRB 实测校准，FD-OCC 最多 4 UE 共享） |
| `--precoding` | `{svd, codebook}` | 上行预编码模式：宽带连续 SVD 特征基或 3GPP TS 38.211 4 端口 TPMI 码本 |
| `--codebook-subset` | `{fullyAndPartialAndNonCoherent, partialAndNonCoherent, nonCoherent}` | TS 38.331 码本子集（需 `--precoding codebook`） |
| `--full-power-mode` | `{full, mode1}` | TS 38.213 §7.1.1 上行功率缩放：`full`（理想总功率）或 `mode1`（$`\rho/4`$ 单 PA 限幅，需 `--precoding codebook`） |
| `--ruu-mode` | `{flat, linear}` | DM-RS 残差协方差零空间：`flat`（`24×sym` DoF）或 `linear`（线性频域斜率正交补，`12×sym` DoF，防色散自零陷） |
| `--mu-irc` / `--no-mu-irc` | bool | 启用/关闭 16 维波束域联合 MMSE-IRC 接收机与同扇区多用户复用 |
| `--mu-prediction` | `{receiver, single_user}` | 接收机匹配多用户联合预测（因果 `R_uu` + $`J_0^2`$ 老化）或传统单用户预测 |
| `--rank-policy` | `{capacity, goodput, headroom}` | 空间秩选择策略（启用 `--mu-irc` 时须为 `capacity`） |
| `--channel-model` | `{exact, four-group}` | 精确逐路径多普勒信道（`R19ExactChannel`）或非服务 4 组多普勒聚类加速信道 |

### 3.3 调度、准入与场景（14 项）

| 参数 | 类型 / 可选值 | 说明 |
| --- | --- | --- |
| `--pf-admission` / `--no-pf-admission` | bool | 启用/关闭 PF 候选 MCS 预筛准入控制 |
| `--rank1-rescue` / `--no-rank1-rescue` | bool | 启用/关闭低信噪比秩 1 抢救机制（依赖 `--pf-admission`） |
| `--outdoor-only` / `--no-outdoor-only` | bool | 纯室外无 O2I 损耗场景或 80% 室内 / 20% 室外混合场景 |
| `--outdoor-mixed-speeds` / `--no-outdoor-mixed-speeds` | bool | 纯室外模式下按 80% `3 km/h` + 20% `30 km/h` 分配终端移动速度 |
| `--only-full` / `--no-only-full` | bool | 仅运行 Full-Buffer（`True`）或同时运行 Full-Buffer + FTP3（`False`） |
| `--min-mcs` | `{0, 3}` | 允许调度的最低 NR Table 1 MCS 索引（`0` 为全范围 `0–28`） |
| `--floor-probe-ms` | float | 最低 MCS 防饿死兜底探针周期（毫秒，例如 `400.0`） |
| `--no-floor-probe` | flag | 禁用兜底探针周期门控（不可与 `--floor-probe-ms` 同时传入） |
| `--trace-slots` | int | 诊断窗口长度（时隙数，`0` 为关闭；非零时与 `warmup_slots` 均须为 5 的倍数） |

### 3.4 规模、种子与功控（9 项）

| 参数 | 类型 / 可选值 | 说明 |
| --- | --- | --- |
| `--users-per-sector` | int | 每扇区平均 UE 数（21 扇区全网总 UE 数 = `21 × users_per_sector`） |
| `--first-seed` | int | 起始随机种子（`uint64` 非负整数） |
| `--seeds` | int | 连续仿真的独立种子数量（`>= 1`） |
| `--warmup-slots` | int | 预热时隙数（`>= 0`，1 slot = `0.5 ms`） |
| `--measure-slots` | int | 测量窗口时隙数（`>= 1`，映射至 `SimulationConfig.measurement_slots`） |
| `--p0-dbm` | float | 开环功率控制目标接收功率 $`P_0`$（dBm） |
| `--alpha` | float | 开环路径损耗补偿因子 $`\alpha`$ |
| `--max-power-dbm` | float | 终端最大总发射功率上限 $`P_{\max}`$（dBm） |
| `--noise-figure-db` | float | 基站接收机噪声系数 NF（dB） |

### 3.5 设备、并发、输出与断点续跑（8 项）

| 参数 | 类型 / 可选值 | 说明 |
| --- | --- | --- |
| `--device` | str | 计算设备：`auto`（有 CUDA 自动选 `cuda:0`，否则 `cpu`）、`cpu`、`cuda` 或 `cuda:<idx>` |
| `--workers` | int (`1..4`) | `--csi-sweep` 或多种子运行的并发工作数（默认 `1`；8 GB GPU 推荐 `2`，且与串行 `--workers 1` 逐比特一致） |
| `--parallel-backend` | `{auto, process, thread}` | `--workers > 1` 时的并发后端：`auto`（默认，CUDA 选用 `spawn` 多进程并串行化信道初始化、CPU 选用共享信道多线程）、`process`（独立 OS 进程混合分片：多种子按整颗种子分片，单种子按同 `srs_csi` 模式对分片）或 `thread`（单种子共享只读信道多线程） |
| `--torch-threads` | int (`>= 1`) | 覆写每个 worker 的 PyTorch CPU 算子内线程数（未指定时自动调优：串行 `3`、多线程 `4`、多进程每进程 `clamp(cpu // (2*workers), 2, 4)`） |
| `--output` | path | 结果输出目录；省略时自动生成至 `results/<preset_or_tag>_<mode>` |
| `--resume` / `--no-resume` | bool | 默认启用 `--resume`，自动复用通过哈希与指纹校验的已有 `seeds/seed_<N>.json`（不同 `--workers` 与 `--parallel-backend` 之间 100% 互通） |
| `--report-only` | flag | 不运行仿真，仅从 `--output` 已有种子重新生成图、CSV、JSON 与 Markdown 报告（须配合 `--output`；4 条件扫描目录会先逐一重生成 4 个子模式报告再生成顶层对照报告） |

> [!TIP]
> **CLI 自动联动规则**（见 [`sls/api.py`](../sls/api.py) `cli_main`）：为避免逐项手填依赖参数，CLI 在检测到以下覆写时自动对齐关联字段：
> - 显式传入 `--no-mu-irc` 且未指定 `--mu-prediction`/`--ruu-mode`/`--dmrs-symbols` → 自动设为 `single_user`/`flat`/`1`；
> - 显式传入 `--srs-model fixed_nmse` 且未指定 `--mu-prediction`/`--dmrs-symbols` → 自动设为 `single_user`/`1`；
> - 显式传入 `--precoding svd` 且未指定 `--codebook-subset`/`--full-power-mode` → 自动重置为默认全集与 `full`；
> - 显式传入 `--no-outdoor-only` 且未指定 `--outdoor-mixed-speeds` → 自动设为 `False`。

---

## 4. Python 高层编程接口

> **源码对应**：[`sls/__init__.py`](../sls/__init__.py) · [`sls/api.py`](../sls/api.py) · [`sls/reporting.py`](../sls/reporting.py) · [`sls/engine.py`](../sls/engine.py)

顶层包 `sls` 直接导出全部核心配置、执行、报告与底层仿真接口（`from sls import ...`）。

### 4.1 `SimulationConfig` 与物理一致性约束

`SimulationConfig` 为不可变数据类（`@dataclass(frozen=True)`），提供以下派生属性与方法：
- `cfg.only_full -> bool`：是否仅运行 `("full_buffer",)`；
- `cfg.seed_range -> range`：待运行的连续种子区间；
- `cfg.probe_slots -> int | None`：按 $`\lceil \text{floor\_probe\_ms} / 0.5 \rceil`$ 换算的时隙间隔；
- `cfg.network_config() -> SimConfig`：生成底层网络配置对象。

> [!IMPORTANT]
> **`SimulationConfig.__post_init__` 强校验不变量**：
> - `device` 经 `resolve_device()` 规范化（`auto` → `cuda:0`/`cpu`；裸 `cuda` → `cuda:0`；支持 `cpu` 与 `cuda:<int>`）；
> - `traffic_modes` 仅允许 `("full_buffer",)` 或 `("full_buffer", "ftp3")`（`preset_config()` 额外接受 `only_full=bool` 快捷别名）；
> - `outdoor_mixed_speeds=True` 要求 `outdoor_only=True`；`rank1_rescue=True` 要求 `pf_admission=True`；
> - `srs_model="pilot_ls"` 要求 `channel_model="exact"`；
> - `mu_irc=True` 要求 `channel_model="exact"`、`dmrs_model="nr_ls"`、`rank_policy="capacity"`、`pf_admission=True`、`rank1_rescue=True`；
> - `mu_prediction="receiver"` 要求 `mu_irc=True` 且 `srs_model="pilot_ls"`；
> - `trace_slots > 0` 时，`trace_slots` 与 `warmup_slots` 均须为 TDD 周期 `5` 的整数倍。

<details>
<summary>展开查看 <code>SimulationConfig</code> 全部 31 个字段默认值</summary>

| 字段 | 默认值 | 字段 | 默认值 |
| --- | --- | --- | --- |
| `first_seed` | `42` | `outdoor_only` | `True` |
| `seeds` | `1` | `outdoor_mixed_speeds` | `True` |
| `warmup_slots` | `8000` | `srs_csi` | `"rce"` |
| `measurement_slots` | `8000` | `dmrs_csi` | `"rce"` |
| `device` | `"auto"` | `srs_model` | `"pilot_ls"` |
| `channel_model` | `"exact"` | `dmrs_model` | `"nr_ls"` |
| `users_per_sector` | `10` | `mu_irc` | `True` |
| `p0_dbm` | `-96.0` | `mu_prediction` | `"receiver"` |
| `alpha` | `0.8` | `pf_admission` | `True` |
| `max_power_dbm` | `17.0` | `rank1_rescue` | `True` |
| `noise_figure_db` | `5.0` | `min_mcs` | `0` |
| `rank_policy` | `"capacity"` | `floor_probe_ms` | `400.0` |
| `traffic_modes` | `("full_buffer",)` | `trace_slots` | `2000` |
| `dmrs_symbols` | `1` | `precoding` | `"svd"` |
| `codebook_subset` | `"fullyAndPartialAndNonCoherent"` | `full_power_mode` | `"full"` |
| `ruu_mode` | `"flat"` | | |

</details>

### 4.2 核心函数与导出符号表

| 函数 / 对象 | 所属模块 | 功能与返回值 |
| --- | --- | --- |
| `PRESETS` / `preset_config(name, **overrides)` | [`sls/api.py`](../sls/api.py) | 基于内置预设生成 `SimulationConfig`，支持覆写任意字段及 `only_full` 别名 |
| `resolve_device(device)` | [`sls/api.py`](../sls/api.py) | 规范化 `auto` / `cpu` / `cuda` / `cuda:<idx>` 设备字符串 |
| `run_simulation(config, output_dir=None, *, resume=True, generate_report=True, verbose=True, workers=1, torch_threads=None, parallel_backend="auto")` | [`sls/api.py`](../sls/api.py) | 运行单一 `(srs_csi, dmrs_csi)` 配置（支持 `workers=1..4` 与 `parallel_backend="auto"\|"process"\|"thread"` 多种子并发）；`output_dir=None` 为纯内存模式（双业务时同样附加 `summary["ftp3"]` 与落盘模式对齐）；返回 `{"configuration", "records", "summary", ["output_dir"]}` |
| `run_csi_sweep(config, output_dir, *, resume=True, generate_report=True, verbose=True, workers=1, torch_threads=None, parallel_backend="auto")` | [`sls/api.py`](../sls/api.py) | 在相同物理撒点上运行全部 4 种成对模式（支持 `workers=1..4` 与 `parallel_backend="auto"\|"process"\|"thread"` 并发且 0-ULP 逐比特一致）并生成子目录与总对照报告；返回 `{"output_dir", "modes", "records", "summary"}` |
| `cli_main(argv=None)` | [`sls/api.py`](../sls/api.py) | 以编程方式调用完整命令行入口，返回进程退出码 `0` |
| `summarize_single_run(rows, *, traffic="full_buffer", config=None)` | [`sls/reporting.py`](../sls/reporting.py) | 聚合 UE 分位数、均值、系统吞吐量、零速率比例、初传/总 BLER、秩占比、分速度统计及可选 MU/SRS/Oracle 诊断 |
| `summarize_csi_sweep(output_dir, *, traffic="full_buffer")` | [`sls/reporting.py`](../sls/reporting.py) | 跨 4 子目录校验 `drop_fingerprint_sha256` 与种子一致性，返回 `(summary_dict, curves_dict)` |
| `save_single_report(output_dir, rows=None, *, traffic="full_buffer")` | [`sls/reporting.py`](../sls/reporting.py) | 生成单模式 `ue_thp_cdf.png`、`ue_thp_ecdf.csv`、`summary.json`、`README.md` 并执行 `verify_saved_ecdf` |
| `save_csi_report(output_dir, *, traffic="full_buffer")` | [`sls/reporting.py`](../sls/reporting.py) | 生成 4 条件对照图、CSV、JSON（含 4,000 次成对自助法 95% CI）与 Markdown 摘要 |
| `paired_bootstrap_change` / `srs_quantile_changes` | [`sls/reporting.py`](../sls/reporting.py) | 支持任意种子数（`>= 1`）与零基线的成对系统/分位数变化及 95% 置信区间 |
| `load_seed_records` / `read_seed` / `verify_saved_ecdf` / `seed_payload_sha256` | [`sls/reporting.py`](../sls/reporting.py) | 种子读取、SHA-256 载荷校验与 ECDF CSV 逐阶梯精度核验（容差 `1e-12`） |
| `CSI_MODES` / `case_name` / `step_points` / `ecdf_quantiles` / `parameter_text` / `power_signature` | [`sls/reporting.py`](../sls/reporting.py) | 模式命名、阶梯 ECDF 工具与 `-0.0` 规范化参数标签工具 |
| `simulate` / `draw_channel` / `drop_fingerprint` / `simulation_hash` / `TrafficCase` / `BANDS` / `FREQUENCIES` / `NETWORK` / `SimConfig` | [`sls/engine.py`](../sls/engine.py) / [`sls/config.py`](../sls/config.py) | 底层单种子执行引擎、信道抽样、物理指纹与代码版本哈希接口 |
| `CODEBOOK_SUBSETS` / `FULL_POWER_MODES` / `codebook_matrices` / `select_tpmi` | [`sls/r19_ul_codebook.py`](../sls/r19_ul_codebook.py) | 3GPP TS 38.211 4 端口 62-TPMI 上行码本查询与宽带加权容量最优 TPMI 选择器 |

### 4.3 Runnable Python 示例

```python
from sls import (
    load_seed_records,
    preset_config,
    run_csi_sweep,
    run_simulation,
    summarize_single_run,
)

# 1. 纯内存快速冒烟运行（不写磁盘，适合单元测试或算法原型验证）
cfg = preset_config("smoke", srs_csi="rce", dmrs_csi="rce", device="auto")
res = run_simulation(cfg, output_dir=None, verbose=False)
print("UE P50 (Mbps):", res["summary"]["quantiles_mbps"]["p50"])
print("System (Mbps):", res["summary"]["system_mbps"])

# 2. 运行 4 条件成对 CSI 扫描并自动绘图、核验 ECDF、落盘汇总
sweep_cfg = preset_config("quick", seeds=2, device="auto")
sweep_res = run_csi_sweep(sweep_cfg, output_dir="results/quick_sweep_demo", resume=True)
for item in sweep_res["summary"]["paired_system_goodput_changes"]:
    print(f"{item['reference']} -> {item['variant']}: {item['change']:+.2%}")

# 3. 事后加载已完成种子记录做二次分析
rows = load_seed_records("results/quick_sweep_demo/srs_rce_dmrs_rce")
summary = summarize_single_run(rows)
print(
    "Init BLER:",
    summary["initial_bler"],
    "MU pair fraction:",
    summary["mu_scheduling"]["simultaneous_pair_fraction"],
)
```

---

## 5. 输出目录、断点续跑与数据模式

### 5.1 输出目录布局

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

### 5.2 `--resume` 断点续跑与完整性校验规则

每个种子结果在落盘前均写入 `signature`、`drop_fingerprint_sha256` 与 `payload_sha256`，并通过临时文件原子替换写入 `seeds/seed_<N>.json`。启用 `--resume`（默认开启）时，`resumable_seed()` 仅在满足以下全部 5 条条件时复用缓存：

1. JSON 可解析且 `payload_sha256` 与 `seed_payload_sha256(record)` 完全一致；
2. `seed`、`srs_csi`、`dmrs_csi`、`srs_model` 及完整 `signature`（`seed_signature_prefix + ["srs-<mode>", "dmrs-<mode>"]`）完全匹配；
3. `signature[0]` 携带的 `simulation_sha256` 一致（覆盖 [`sls/engine.py`](../sls/engine.py)、全部启用的核心 `sls/` 模块源码、对应 RE/PRB 校准 `sls/data/*.json`、Sionna `PDSCH_table1.json` 及 `sionna`/`torch`/`numpy`/`scipy` 版本号）；
4. `warmup_seconds`、`measurement_seconds`、`device`、业务集及 UE 总数一致，且能通过 `summarize_single_run` 完整性校验；
5. 在 `--csi-sweep` 模式下，4 种模式在同一 `seed` 上必须具有完全相同的 64 位十六进制 `drop_fingerprint_sha256`，确保成对统计严格基于同一物理撒点。

> [!WARNING]
> **缓存失效触发条件**：修改任意受 `simulation_sha256` 追踪的核心物理源码/校准表、变更任意无线/功率/设备参数、升级 `torch`/`sionna`/`numpy`/`scipy` 版本，或手工改动 `seed_<N>.json` 中任一字段，均会导致 `--resume` 自动拒绝旧缓存并重新计算该种子，防止混用跨版本数据。

### 5.3 导出文件 Schema 规范

<details>
<summary>展开查看 <code>ue_thp_ecdf.csv</code> 与 <code>summary.json</code> 完整字段说明</summary>

#### `ue_thp_ecdf.csv`

UTF-8 编码，严格包含 6 列：

```csv
srs_csi,dmrs_csi,ue_goodput_mbps,ues_at_or_below,ues_total,cdf
```

每次生成报告后均自动执行 `verify_saved_ecdf()` 逐行比对原始每 UE 吞吐量数组（绝对容差 `1e-12`），校验通过的阶梯总数记录在 `summary.json["ecdf_steps_verified"]`。

#### `summary.json`（严格 JSON，`allow_nan=False`）

- **单模式核心字段**：
  - 基础与分布：`traffic`, `seeds`, `num_seeds`, `ues`, `ues_per_seed`, `zero_rate_ues`, `zero_rate_fraction`, `quantiles_mbps`（`p5`/`p25`/`p50`/`p75`/`p95`）, `mean_ue_mbps`, `system_mbps`, `system_mbps_per_seed`
  - 无线链路统计：`initial_attempts`, `initial_nacks`, `initial_bler`, `retry_attempts`, `retry_nacks`, `retry_bler`, `all_attempts`, `all_nacks`, `all_attempt_bler`, `mean_initial_mcs`, `mean_all_mcs`, `initial_rank_shares`, `all_rank_shares`
  - 分组与核验：`speed_groups`, `per_seed`, `ecdf_steps_verified`（双业务运行还附带 `ftp3` 子摘要）
  - 可选诊断块：`mu_scheduling`（含 2-UE 口径 `simultaneous_pair_fraction`/`paired_ue_attempts`/`paired_ue_attempt_fraction`、全体 MU 共享口径 `simultaneous_mu_fraction`/`shared_ue_attempts`/`shared_ue_attempt_fraction` 及双符号时的 `shared_grants_by_ue_count`）、`same_grant_forecast_error`、`same_grant_oracle`、`srs_estimation`
- **4 条件扫描核心字段**：
  - `traffic`, `seeds`, `configurations`, `cases`（映射 4 个 `srs_<mode>_dmrs_<mode>` 单模式摘要）, `paired_system_goodput_changes`, `srs_quantile_changes`, `drop_fingerprint_sha256`, `ecdf_steps_verified`（若 4 种模式均含 FTP3 记录且主口径为 `full_buffer`，同时内嵌 `ftp3` 对照子摘要块）

</details>

---

[← 物理模型](physical_models.md) · [返回首页](../README.md)
