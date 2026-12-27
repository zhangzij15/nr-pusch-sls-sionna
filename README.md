<div align="center">

<img src="docs/assets/hero_banner.svg" alt="nr-pusch-sls-sionna" width="100%" />

<p>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/PyTorch-2.9%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.9+" />
  <img src="https://img.shields.io/badge/Sionna-2.2%2B-0D9488?style=flat-square&logo=nvidia&logoColor=white" alt="Sionna 2.2+" />
  <img src="https://img.shields.io/badge/3GPP%20Rel--19-6.7%20GHz%20UMa-1D4ED8?style=flat-square" alt="3GPP Rel-19 6.7 GHz UMa" />
  <img src="https://img.shields.io/badge/Array-32R%E2%80%93256R%20%C3%97%204T%20MU--IRC-0284C7?style=flat-square" alt="32R-256R x 4T MU-IRC" />
  <img src="https://img.shields.io/badge/Tests-389%20Passing-059669?style=flat-square" alt="389 Tests Passing" />
  <img src="https://img.shields.io/badge/License-MIT-64748B?style=flat-square" alt="MIT License" />
</p>

<p>
  <strong>5G NR Rel-19 上行大阵列（6.7 GHz · 32R 至 256R × 4T）系统级仿真器</strong><br />
  基于 PyTorch 与 NVIDIA Sionna，在 7 站 21 扇区城市网络中量化真实导频估计（SRS / DM-RS）、商用 4T 码本、MU-MIMO 与突发业务的上行 PUSCH 吞吐量表现
</p>

<p>
  <a href="#项目简介与场景">场景概览</a> &nbsp;·&nbsp;
  <a href="#实现方法与仓库结构">结构与实现</a> &nbsp;·&nbsp;
  <a href="#快速上手与用法">快速上手</a> &nbsp;·&nbsp;
  <a href="#核心仿真基准速览">核心结果</a> &nbsp;·&nbsp;
  <a href="#二级文档导航">详细文档</a>
</p>

</div>

---

## 项目简介与场景

本仓库面向 **3GPP Release 19 6.7 GHz 城市宏蜂窝（UMa）上行 PUSCH** 构建端到端多站多用户系统级仿真（SLS）：7 基站 / 21 扇区（ISD = 500 m、六边形环绕、100 MHz / 273 PRB、TDD `DDDSU`），每扇区可选 **32R / 64R / 128R / 256R** 双极化阵列，支持最多 **210 部 4T 终端**（80% `3 km/h` + 20% `30 km/h`）同频上行复用。

<p align="center">
  <img src="docs/assets/simulation_scenario.png" alt="5G NR Rel-19 上行多站多用户仿真场景示意图" width="96%" />
</p>

- **建模范围**：完整覆盖 TR 38.901 多径射线信道、物理导频 SRS/DM-RS 估计、3GPP 4T 码本与 SVD 预编码、16D 波束域联合 MMSE-IRC 接收、失配软判决 QAM/EESM 链路抽象、4 进程 Chase HARQ、多上下文 OLLA，以及 Full Buffer 与 3GPP FTP Model 3 突发业务。
- **范围之外**：不包含下行 PDSCH 波形、L2/L3 协议栈（RLC/PDCP/RRC）及逐比特 LDPC 译码（链路误块率由 Sionna AWGN 实测曲线标定）。

---

## 实现方法与仓库结构

### 核心闭环实现（TDD `DDDSU`，1 slot = 0.5 ms）

仿真坚持**零未来信息泄露的因果闭环**，每个上行周期按 4 步推进：

1. **SRS 信道探测（特殊时隙 `S`）**：终端发送 4 端口 Comb-2 跳频 SRS，基站经波束域经验贝叶斯去噪后写入延迟发布队列（至少间隔 6 时隙才对调度器可见）。
2. **因果预测与比例公平调度（上行时隙 `U` · 调度前）**：冻结历史全阵列干扰协方差（80 ms 半衰期），结合 $J_0^2$ 多普勒老化执行接收机匹配预测，按比例公平（PF）联合决策单用户或 **1–4 UE 同频共享**授权及 6/7 上下文 OLLA 选档（MCS 0–28）。
3. **16D 联合抗干扰接收与链路映射（上行时隙 `U` · 物理接收）**：逐路径合成全网 21 扇区服务与同频干扰信号，在 8 方向双极化 16D 波束域执行 DM-RS 局部估计（支持单符号 `156 RE` / 双符号 `144 RE` 及抗色散 `linear` `R_uu`）、联合 MMSE-IRC 均衡与失配 APP 软判决 QAM → 三分层 EESM → AWGN 标定 BLER 译码判定。
4. **HARQ / OLLA 记账与只读审计（上行时隙 `U` · 解码后）**：成功交付计入吞吐量，NACK 进入 4 进程异步 Chase HARQ 重传队列，延迟 2 个上行机会回传 ACK/NACK 更新 OLLA；实测干扰协方差在解码后写回历史账本，并周期执行只读容量上界核验。

> 更细的时序图、因果屏障与数学推导见 [系统架构与模块设计](docs/architecture.md) 和 [物理层与数学模型说明书](docs/physical_models.md)。

### 仓库主干结构

| 路径 | 职责说明 |
| :--- | :--- |
| [`run_pusch_sls.py`](run_pusch_sls.py) · [`pyproject.toml`](pyproject.toml) | 命令行主入口（与 `python -m sls`、`pusch-sls` 等价）及打包配置 |
| [`sls/api.py`](sls/api.py) · [`sls/engine.py`](sls/engine.py) | 配置类 `SimulationConfig`、5 套预设、并发编排与主仿真引擎 |
| [`sls/r19_*.py`](sls/) | 6.7 GHz 精确信道、物理 SRS/DM-RS、62-TPMI 4T 码本、16D MMSE-IRC、软判决与 1–4 UE 调度核心 |
| [`sls/traffic.py`](sls/traffic.py) · [`sls/harq.py`](sls/harq.py) · [`sls/link_adapt.py`](sls/link_adapt.py) | Full Buffer / FTP3 突发队列、4 进程 Chase HARQ 与链路自适应查表 |
| [`sls/reporting.py`](sls/reporting.py) · [`sls/result_io.py`](sls/result_io.py) | 统计聚合、配对自助法、ECDF 绘图与 SHA-256 原子断点续跑 |
| [`sls/data/`](sls/data/) · [`tools/`](tools/) | 4 份 156/144-RE AWGN 实测标定表；13-PRB 标定脚本与 6 组配对 FTP3 评估脚本 |
| [`docs/`](docs/) · [`tests/`](tests/) | 4 份二级技术文档与图表资产；44 个单元测试与回归测试模块（389 项用例） |

---

## 快速上手与用法

### 1. 安装

要求 **Python >= 3.11**、**PyTorch >= 2.9.1**、**Sionna >= 2.2**（先按硬件装好 CUDA/CPU 版 PyTorch）：

```bash
pip install -e ".[dev]"
```

### 2. 常用命令行

```bash
# 1) 快速冒烟（1 种子、42 UE，确认环境正常）
python run_pusch_sls.py --preset smoke --output results/smoke_demo

# 2) 10 种子经典 SVD 基线 4 工况 CSI 扫描（单符号 DM-RS，支持断点续跑）
python run_pusch_sls.py --preset outdoor_4mode --csi-sweep --workers 2 --output results/outdoor_4mode_full --resume

# 3) 10 种子高保真模式 4 工况扫描（双符号 DM-RS + 线性 R_uu + 3GPP 4T 码本 mode1）
python run_pusch_sls.py --preset high_fidelity --seeds 10 --csi-sweep --workers 2 --output results/hifi_4mode_10seed --resume

# 4) 6 组配对 3GPP FTP Model 3 突发业务 20 s 稳态评估（输出 UPT / 时延 CDF 与多口径 RU）
python tools/run_r19_ftp3_study.py --device cuda:0 --full-buffer-measure-slots 8000 --output results/ftp3_study_20s
```

- **切换基站阵面**：追加 `--num-rx-ant 32|64|128|256`（默认 `256`；分别对应 `4×4 / 8×4 / 8×8 / 16×8` 双极化阵面，UE 保持 4T）。
- **离线重绘与断点**：输出目录自动生成 `ue_thp_cdf.png`、`README.md`、`summary.json`、`ue_thp_ecdf.csv` 与 `seeds/seed_<N>.json`；追加 `--report-only` 可离线重绘图表。不同实验请指定独立 `--output` 目录。

### 3. Python API 最小示例

```python
from sls import preset_config, run_csi_sweep, run_simulation

if __name__ == "__main__":  # Windows 多进程 (workers > 1) 必须置于 __main__ 保护块内
    cfg = preset_config("smoke", srs_csi="rce", dmrs_csi="rce", device="auto")
    res = run_simulation(cfg, output_dir=None, verbose=False)
    print(f"UE P50={res['summary']['quantiles_mbps']['p50']:.2f} Mbps, Sys={res['summary']['system_mbps']:.1f} Mbps")

    sweep = run_csi_sweep(preset_config("quick", device="auto"), output_dir="results/quick_4mode", workers=2, resume=True)
```

> 全部 5 套预设、49 项 CLI 参数、FTP3 脚本参数、Python API 与排障说明见 [CLI & Python API 手册](docs/api_and_cli.md)。

---

## 核心仿真基准速览

下表汇总 256R × 4T 下的三组核心基准结论（完整 5 张仿真图、全部指标表、95% 配对置信区间与 RU 明细见 [**实验基准与仿真结果**](docs/benchmarks.md)）：

| 基准实验 | 配置与规模 | 核心结果 |
| :--- | :--- | :--- |
| **10 种子经典 SVD 基准** (`outdoor_4mode`) | 2,100 UE/曲线 · 单符号 DM-RS · 4 种 CSI 配对 | `ICE/ICE → RCE/RCE` 整网 `4420.8 → 3801.2 Mbps`；约 **14%** 损失主因在 **DM-RS**（`-13.9% ~ -14.3%`），去噪后 SRS 影响仅 `±0.32%` |
| **10 种子高保真对照** (`high_fidelity`) | 同撒点 2,100 UE/曲线 · 双符号 DM-RS + 线性 `R_uu` + 4T 码本 `mode1` | `RCE/RCE` 整网 `2948.6 Mbps`（较 SVD `-22.4%`），但真实解调下**边缘 UE P5 逆势提升 `+5.3% ~ +9.6%`**，3/4-UE 共享占 `66.6% – 71.5%` |
| **20 s 稳态 FTP Model 3 突发业务** | 210 UE 高保真 `RCE/RCE` · `4s+20s+4s` · 6 组业务配对（42,183 文件） | 全工况零到达 UE 为 **`0/210`**，BLER 收敛至 `9.5% – 11.0%`；突发文件 **UPT 中位数随 PRB RU 严格单调分层**：轻载 `25.00 Mbps`（`17–19% RU`，`1.82×` Full Buffer UE 中位数）→ 重载 `8.73 Mbps`（`75.8% RU`） |

---

## 二级文档导航

| 文档 | 内容说明 |
| :--- | :--- |
| [**系统架构与模块设计**](docs/architecture.md) | 4 步 `DDDSU` 因果流水线、架构/时序 Mermaid 图、因果防泄露守卫、35 个模块地图与二次开发核验清单 |
| [**CLI & Python API 手册**](docs/api_and_cli.md) | 常用任务配方、FTP3 20 s 脚本专节、8 组核心开关、5 套预设、49 项完整 CLI 参数、Python API 与排障速查 |
| [**物理层与数学模型说明书**](docs/physical_models.md) | 6.7 GHz 信道、跳频 SRS、双符号 DM-RS、线性色散 `R_uu`、62-TPMI 4T 码本、软判决 QAM/EESM、OLLA/PF 与 3GPP 协议对照 |
| [**实验基准与仿真结果**](docs/benchmarks.md) | 10 种子 SVD 基准、10 种子高保真对照与 20 s 稳态 FTP Model 3（含各场景 PRB/子带/MU RU 表）全部图表与复现命令 |

### 测试与开源协议

```bash
pytest  # 全量 44 个测试模块：389 项用例 / 1,361 子测试（独立克隆跳过 2 项跨仓测试运行 387 项）
```

基于 [MIT License](LICENSE) 开源（Copyright © 2026 Zijian Zhang），依托 [PyTorch](https://pytorch.org/) 与 [NVIDIA Sionna](https://github.com/NVlabs/sionna) 构建。
