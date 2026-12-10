<div align="center">

<img src="docs/assets/hero_banner.svg" alt="nr-pusch-sls-sionna" width="100%" />

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.2+" />
  <img src="https://img.shields.io/badge/Sionna-2.2-0D9488?style=flat-square" alt="Sionna 2.2" />
  <img src="https://img.shields.io/badge/3GPP%20Rel--19-6.7%20GHz%20UMa-1D4ED8?style=flat-square" alt="3GPP Rel-19 6.7 GHz UMa" />
  <img src="https://img.shields.io/badge/Array-256R%20%C3%97%204T%20MU--IRC-0284C7?style=flat-square" alt="256R x 4T MU-IRC" />
  <img src="https://img.shields.io/badge/Tests-223%20Passing-059669?style=flat-square" alt="223 Tests Passing" />
  <img src="https://img.shields.io/badge/Compute-CUDA%20%26%20CPU-475569?style=flat-square" alt="CUDA and CPU" />
</p>

<p>
  <strong>面向 3GPP Release 19（6.7 GHz UMa、256R×4T）的端到端 5G NR 上行 PUSCH 系统级仿真器</strong><br />
  集成物理跳频 SRS、单/双符号 Type-1 DM-RS、色散线性 <code>R_uu</code> 16D 联合 MMSE-IRC、3GPP 4T 码本预编码与零泄露因果调度闭环
</p>

<p>
  <a href="#快速开始">快速开始</a> &nbsp;·&nbsp;
  <a href="#核心亮点">核心亮点</a> &nbsp;·&nbsp;
  <a href="#10-种子基准">10 种子基准</a> &nbsp;·&nbsp;
  <a href="#高保真模式对照">高保真对照</a> &nbsp;·&nbsp;
  <a href="docs/architecture.md">架构设计</a> &nbsp;·&nbsp;
  <a href="docs/physical_models.md">物理模型</a> &nbsp;·&nbsp;
  <a href="docs/api_and_cli.md">CLI &amp; API</a>
</p>

</div>

---

## 核心亮点

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>6.7 GHz UMa 256R×4T 精确多径信道</strong><br />
      基于 3GPP TR 38.901 v19.2（7 站 21 扇区、ISD = 500 m、环绕拓扑、100 MHz / 273 PRB、TDD <code>DDDSU</code>），通过 <code>R19ExactChannel</code> 精确存储可分离空间导向矢量与逐路径多普勒/时延相位，支持 CUDA 与 CPU 无缝运行。
    </td>
    <td width="50%" valign="top">
      <strong>TS 38.211 物理跳频 SRS + 3GPP 4T 码本</strong><br />
      严格按 4 端口 Comb-2、5 跳 Zadoff-Chu 合成物理导频；经时延受限核插值 LS 与 128D 波束域 EM 维纳收缩输出后验信道；支持宽带 SVD 与 <strong>TS 38.211 §6.3.1.5 全部 62-TPMI 码本</strong>（含 3 档 <code>codebookSubset</code> 与 TS 38.213 <code>mode1</code> 单 PA 限幅）。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>单/双符号 Type-1 DM-RS + 色散线性 <code>R_uu</code></strong><br />
      支持单符号（156 RE/PRB，≤2 UE）与双符号 FD-OCC/TD-OCC（<strong>144 RE/PRB 实测校准，≤4 UE 共享</strong>）；除经典 <code>flat</code>（24×sym DoF）外，提供 <strong><code>linear</code> 频域斜率正交补</strong>残差 <code>R_uu</code>（自信号泄漏中位下降 <code>-18.75 dB</code>）。
    </td>
    <td width="50%" valign="top">
      <strong>失配 APP 软判决 QAM + 3 分层 EESM</strong><br />
      <code>soft_decision_sinr</code> 对齐 Sionna BP（<code>llr_max = 20.0</code>）精确量化幅相与方差失配；按 13/12 符号三分层执行 EESM、NR Table 1 MCS 0–28（156/144 RE 独立实测校准表）BLER 查表与 4 进程 Chase HARQ。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>零泄露因果调度 + 6 上下文 OLLA</strong><br />
      256D 公共 DFT 坐标因果 <code>R_uu</code> 历史（80 ms 半衰期）、<i>J</i><sub>0</sub><sup>2</sup> 多普勒老化接收机匹配 MU 预测、1–2 UE / 1–4 UE FD-OCC PF 调度与 6 上下文独立 OLLA；运行期零反馈抽检 256R/16D 参考阶梯与 Weyl/Fan 优超 log-det 上界。
    </td>
    <td width="50%" valign="top">
      <strong>友好 CLI / API + 多进程/共享信道并行续跑</strong><br />
      内置 5 套即用预设（含 <code>high_fidelity</code>）、<code>--workers 2..4</code> 与 <code>--parallel-backend {auto,process,thread}</code>（CUDA <code>spawn</code> 多进程混合分片 / CPU 共享只读信道多线程，0-ULP 逐比特一致）、三重 SHA-256 校验 <code>--resume</code>，自动输出出版级 CDF 图、CSV、JSON 与 Markdown 报告。
    </td>
  </tr>
</table>

---

## 快速开始

### 1. 环境安装

要求 **Python >= 3.10**、**PyTorch >= 2.2**、**Sionna >= 2.0**（已在 Sionna 2.2.1 + PyTorch CUDA/CPU 环境完整验证）。建议先按硬件安装对应版本 PyTorch，再执行可编辑安装：

```bash
pip install -e ".[dev]"
```

### 2. 命令行（CLI）

```bash
# 5 秒冒烟验证（1 种子、42 UE、10 预热 + 20 测量时隙，自动选用 CUDA 或 CPU）
python run_pusch_sls.py --preset smoke --output results/smoke_demo

# 2 种子快速 4 工况成对 CSI 扫描（输出 4 曲线 CDF 与成对自助法报告）
python run_pusch_sls.py --preset quick --csi-sweep --workers 2 --output results/quick_4mode

# 高保真模式 4 工况扫描（双符号 DM-RS 144 RE + 线性 R_uu + 3GPP 码本 mode1，2 路共享信道并行）
python run_pusch_sls.py --preset high_fidelity --csi-sweep --workers 2 --device cuda:0 --output results/hifi_4mode --resume
```

安装后亦可直接使用 `python -m sls ...` 或 `pusch-sls ...`（与 `run_pusch_sls.py` 完全等价）。

### 3. Python API

```python
from sls import preset_config, run_simulation, run_csi_sweep

# 单模式内存仿真（不落盘）
cfg = preset_config("smoke", srs_csi="rce", dmrs_csi="rce", device="auto")
res = run_simulation(cfg, output_dir=None, verbose=False)
print(f"UE P50 = {res['summary']['quantiles_mbps']['p50']:.3f} Mbps, System = {res['summary']['system_mbps']:.2f} Mbps")

# 4 条件成对 CSI 扫描（原子保存单种子缓存 + 2 路共享信道并发 + 自动绘制报告）
sweep_cfg = preset_config("quick", device="auto")
sweep = run_csi_sweep(sweep_cfg, output_dir="results/quick_4mode", workers=2, resume=True)
```

> [!TIP]
> 运行 `python -m sls --list-presets` 查看全部内置预设详情；已有实验目录可直接通过 `python run_pusch_sls.py --report-only --output <dir>` 无重跑重新汇总并出图。完整参数见 [CLI & API 参考手册](docs/api_and_cli.md)。

---

## 10 种子基准

> **基准配置（`outdoor_4mode`）**：10 个独立种子（`42..51`） · 每种子 210 个纯室外 UE（80% `3 km/h` + 20% `30 km/h`，每曲线 2,100 UE 样本） · `4 s` 预热 + `4 s` 测量（`8000 + 8000` slots） · $`P_0 = -96\ \text{dBm},\; \alpha = 0.8,\; P_{\max} = 17\ \text{dBm}`$ · 16D 波束域联合 MU-IRC · 物理 SRS (`pilot_ls`) · Type-1 逐 RE DM-RS (`nr_ls`) · 接收机匹配 MU 预测 · MCS 0–28。同一随机种子在四种 CSI 组合下严格共享同一物理信道撒点。

<p align="center">
  <img src="docs/assets/ue_thp_cdf.png" alt="SRS 与 DM-RS 四种组合的 UE 上行有效吞吐率 CDF" width="88%" /><br />
  <em>图 1：纯室外 210 UE × 10 种子（每曲线 2,100 UE 观测）在四种 SRS / DM-RS 信道估计组合下的 UE 上行有效吞吐率经验 CDF。</em>
</p>

<p align="center">
  <img src="docs/assets/benchmark_dashboard.png" alt="10 种子 4 条件对比与 SRS 经验贝叶斯去噪仪表板" width="100%" /><br />
  <em>图 2：10 种子成对基准三联仪表板 — (a) 四工况 UE 分位数与系统平均吞吐量；(b) 单因子切换系统吞吐量相对变化及 95% 成对自助法置信区间；(c) 物理 SRS 经验贝叶斯波束域去噪增益（NMSE P5 / P50 / P95）。</em>
</p>

### 核心吞吐量与误块率（单位：Mbit/s）

| SRS / DMRS | UE P5 | UE P50 | UE P95 | UE 均值 | 系统均值 | 零吞吐 UE | 首传 BLER | 含重传 BLER |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ICE / ICE` | 6.067 | 19.803 | 40.594 | 21.024 | **4415.06** | 0 | 8.785% | 8.233% |
| `ICE / RCE` | 3.760 | 16.250 | 38.401 | 18.076 | **3795.93** | 0 | 9.184% | 8.977% |
| `RCE / ICE` | 5.735 | 19.883 | 40.670 | 21.018 | **4413.84** | 0 | 8.793% | 8.257% |
| `RCE / RCE` | 3.564 | 16.256 | 38.560 | 18.088 | **3798.53** | 0 | 9.187% | 9.001% |

### 单因子成对相对变化（10 种子 4,000 次配对自助法 95% CI）

| 切换方向（起点 → 终点） | 评估维度 | 相对变化 | 配对 95% 置信区间 |
| :--- | :--- | ---: | ---: |
| `ICE / ICE` → `RCE / ICE` | 系统平均吞吐量（SRS 效应，固定 DM-RS ICE） | **-0.03%** | `[-0.13%, +0.07%]` |
| `ICE / RCE` → `RCE / RCE` | 系统平均吞吐量（SRS 效应，固定 DM-RS RCE） | **+0.07%** | `[-0.09%, +0.22%]` |
| `ICE / ICE` → `ICE / RCE` | 系统平均吞吐量（DM-RS 效应，固定 SRS ICE） | **-14.02%** | `[-14.74%, -13.30%]` |
| `RCE / ICE` → `RCE / RCE` | 系统平均吞吐量（DM-RS 效应，固定 SRS RCE） | **-13.94%** | `[-14.71%, -13.17%]` |
| 固定 DM-RS `ICE`（SRS ICE → RCE） | UE 分位数（P5 / P50 / P95） | **-5.48%** / +0.40% / +0.19% | `[-10.66%, -3.00%]` / `[-0.07%, +1.37%]` / `[-0.72%, +0.80%]` |
| 固定 DM-RS `RCE`（SRS ICE → RCE） | UE 分位数（P5 / P50 / P95） | **-5.23%** / +0.04% / +0.41% | `[-10.36%, +0.66%]` / `[-0.87%, +1.75%]` / `[-0.40%, +1.35%]` |

> [!IMPORTANT]
> **三项核心物理发现与验证结论**
> 1. **SRS 经验贝叶斯去噪消除系统级均值损失**：128 维波束域 EM 维纳收缩将全体 2,100 个 UE 的中位 SRS NMSE 从原始 LS 的 `-2.35 dB` 压低至 **`-8.86 dB`**，使 SRS RCE 对系统平均吞吐量影响收敛在 `±0.1%` 以内（损耗主要集中于边缘 P5 约 `-5.2% ~ -5.5%`）；约 **`-14.0%`** 的系统吞吐损失几乎完全由 DM-RS 信道估计失配主导。
> 2. **高密 MU-MIMO 配对与频谱利用**：四工况下双 UE 同频配对率达 **`85.91% – 88.09%`**（配对 TB 占比 `92.42% – 93.67%`），物理 PRB 利用率 **`96.69% – 96.84%`**。
> 3. **接收机匹配预测与物理容量上界 100% 通过**：联合接收机预测加权 MAE 仅 **`2.32 – 2.81 dB`**（较传统单用户预测 `5.18 – 7.39 dB` 降幅超 50%）；全部 **`6,000 / 6,000`** 个抽检多用户授权观测点均严格满足 `接收机和速率 <= 固定预编码 log-det <= 最优预编码 log-det` 上界。

**一键复现完整 10 种子 4 条件基准**：

```bash
python run_pusch_sls.py --preset outdoor_4mode --csi-sweep --workers 2 --device cuda:0 --output results/outdoor_4mode_full --resume
```

---

## 高保真模式对照

> **高保真配置（`high_fidelity`，配对种子 `42..43`）**：在与经典 `outdoor_4mode` **完全相同的物理信道撒点**（逐种子 `drop_fingerprint_sha256` 100% 匹配，每曲线 420 UE 观测、`8000 + 8000` slots）上，联合开启三项 Rel-18/19 物理保真升级：**双符号 Type-1 DM-RS（`144 RE/PRB` 实测校准，FD-OCC 最多 4 UE 共享 + TD-OCC Rank 3/4）** · **色散线性频域斜率正交补残差 `R_uu`（`--ruu-mode linear`）** · **3GPP TS 38.211 4T 码本预编码（`partialAndNonCoherent`）与 TS 38.213 §7.1.1 `mode1` 单 PA 功率缩放**。

<p align="center">
  <img src="docs/assets/hifi_vs_baseline.png" alt="配对 2 种子高保真模式与经典 SVD 基线三联对比" width="100%" /><br />
  <em>图 3：配对 2 种子（<code>42–43</code>）高保真 vs 经典 SVD 三联对比 — (a) 配对 UE 吞吐量经验 CDF；(b) 四工况系统吞吐量及配对变化率；(c) 双符号 FD-OCC 2/3/4-UE 同频多用户共享分布。</em>
</p>

### 高保真 2 种子核心指标与配对基线对比（单位：Mbit/s，种子 `42..43`）

| SRS / DMRS | UE P5 | UE P50 | UE P95 | 系统均值（vs 配对 SVD） | 零吞吐 UE | 首传 BLER | MU 共享分布 (2 / 3 / 4 UE) | Oracle 上界 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ICE / ICE` | 5.339 (`-4.3%`) | 16.008 (`-19.9%`) | 27.920 (`-31.2%`) | **3481.03** (`-21.70%`) | 0 | 9.877% | 161.2k / 41.6k / 2.9k | 1,344 / 1,344 |
| `ICE / RCE` | 3.730 (`+3.8%`) | 14.287 (`-13.9%`) | 25.278 (`-33.6%`) | **3046.68** (`-20.57%`) | 0 | 9.956% | 157.6k / 44.5k / 4.2k | 1,308 / 1,308 |
| `RCE / ICE` | 4.582 (`-13.8%`) | 16.291 (`-19.0%`) | 27.499 (`-31.3%`) | **3498.96** (`-21.20%`) | 0 | 9.845% | 161.2k / 43.2k / 3.1k | 1,338 / 1,338 |
| `RCE / RCE` | 3.030 (`-9.0%`) | 14.517 (`-10.6%`) | 25.265 (`-33.8%`) | **3042.93** (`-20.68%`) | 0 | 9.944% | 144.8k / 51.2k / 5.4k | 1,386 / 1,386 |

> [!IMPORTANT]
> **高保真模式物理机制洞察与实测验证**
> 1. **从理想 SVD 到标准商用终端的真实差距（`-20.6% ~ -21.7%`）**：峰值 P95 下降 `-31.2% ~ -33.8%` 主要来自 `156 → 144 RE/PRB`（`-7.69%` 导频开销）、`partialAndNonCoherent` 码本量化及 `mode1` 非满端口 PA 功率限幅；而边缘用户受惠于双符号 DM-RS 导频增益与线性 `R_uu` 去自零陷，在 `ICE / RCE` 下 P5 反而 **提升 `+3.83%`**（`3.593 → 3.730 Mbps`），整体 DM-RS RCE 系统代价从经典基线的 `-13.7% / -13.6%` 收敛至 **`-12.48% / -13.03%`**。
> 2. **多用户 FD-OCC 充分激活与零速率清零**：双符号 FD-OCC 在 `RCE / RCE` 下将 3-UE 与 4-UE 同频共享占比分别推升至 **`25.4%`**（`51,156` 子带时隙）与 **`2.7%`**（`5,353` 子带时隙），全部 4 工况 `1,680` UE 观测零速率为 `0`，首传 BLER 精准收敛于 `9.85% – 9.96%`（紧贴 10% OLLA 目标），全部 **`5,376 / 5,376`** 个码本授权观测点 100% 通过 Weyl/Fan 容量上界核验。
> 3. **共享信道并发实测加速**：在单张 RTX 4060 Laptop（8 GB 显存）上，原生 `--workers 2`（共享默认 CUDA Stream，单显存池峰值 `~6.4 GiB`）将单种子 4 模式总壁钟从串行 `8991.5 s` 缩短至 **`6496.1 s`**（实测净提速 **`1.38×`**），且与串行 `--workers 1` 保持逐比特一致。

**一键复现高保真 2 种子 4 条件基准**：

```bash
python run_pusch_sls.py --preset high_fidelity --csi-sweep --workers 2 --device cuda:0 --output results/hifi_4mode --resume
```

---

## 仓库概览

| 路径 | 职责说明 |
| :--- | :--- |
| [`run_pusch_sls.py`](run_pusch_sls.py) · [`pyproject.toml`](pyproject.toml) | 命令行主入口、PEP 621 打包配置与 `pusch-sls` 脚本注册 |
| [`sls/api.py`](sls/api.py) · [`sls/engine.py`](sls/engine.py) · [`sls/reporting.py`](sls/reporting.py) | `SimulationConfig`、`PRESETS`、原生 `--workers` 共享信道并发、端到端主循环、成对自助法统计与绘图 |
| [`sls/r19_*.py`](sls/) | 6.7 GHz UMa 精确多径信道、物理 SRS/DM-RS、3GPP 4T 码本、16D MU-IRC、失配软判决 QAM、1–4 UE 调度与反事实审计 |
| [`sls/data/`](sls/data/) | 5 份链路级 AWGN 校准只读表（`156 RE` 3 份 + `144 RE` 2 份，严格隔离防混用） |
| [`docs/`](docs/) | 架构设计、物理与数学模型说明书、CLI/API 参考手册及可视化资产（`docs/assets/`） |
| [`tests/`](tests/) | 35 个单元测试与回归测试模块（含 Phase 1 0-ULP 校验、原生基准及多进程/多线程并发逐比特等价性校验） |

<details>
<summary>展开查看完整模块目录（33 个 <code>sls/*.py</code> 源码模块 + 5 份校准数据）</summary>

```text
nr-pusch-sls-sionna/
├── README.md                    # 项目主页、快速上手、10 种子基准与高保真对照
├── pyproject.toml               # 依赖声明、pytest 配置与 pusch-sls 入口
├── run_pusch_sls.py             # 独立 CLI 入口脚本
├── sls/
│   ├── __init__.py              # 顶层公开 Python API 导出（36 个公开符号）
│   ├── __main__.py              # `python -m sls` 模块入口
│   ├── api.py                   # SimulationConfig / PRESETS / run_simulation / run_csi_sweep (--workers) / CLI
│   ├── engine.py                # R19 端到端主仿真引擎、信道撒点、代码指纹与断点续跑
│   ├── reporting.py             # 单模式与 4 条件成对自助法统计、ECDF 校验与绘图
│   ├── config.py                # 基础网络配置数据类
│   ├── tdd_traffic.py           # DDDSU TDD 帧日历
│   ├── traffic.py               # Full-Buffer 与 3GPP FTP3 业务缓存
│   ├── harq.py                  # 4 进程异步 Chase HARQ 状态机（含 FD-OCC 重传端口保留）
│   ├── link_adapt.py            # 6 上下文独立 OLLA 闭环
│   ├── pusch_bler_table.py      # Sionna Table 1 + 大码块校准锚点与 BG2/BG1 分界（156/144 RE）
│   ├── pusch_low_lookup.py      # 底层低 MCS 与 13-PRB 拟合查表辅助
│   ├── r19_low_mcs.py           # MCS 0–2 校准查找与多码块合成（156/144 RE 隔离）
│   ├── r19_link.py              # NR Table 1 TBS、防下溢 EESM 与多码块 BLER
│   ├── r19_channel.py           # 6.7 GHz UMa 256R×4T 拓扑与信道构建
│   ├── r19_exact.py             # 精确逐路径可分离波束域 / 逐 RE DM-RS（sym 2/3）/ 全跳 SRS 缩并
│   ├── r19_dmrs.py              # TS 38.211 Type-1 单/双符号 DM-RS Gold+FD/TD-OCC 与 3 分层网格
│   ├── r19_srs_pilots.py        # TS 38.211 Comb-2 4 端口 5 跳 SRS 序列与滤波器
│   ├── r19_srs.py               # 物理 SRS 探测与 128 维波束域经验贝叶斯估计
│   ├── r19_ul_codebook.py       # TS 38.211 §6.3.1.5 完整 62-TPMI 4 端口上行码本与 mode1 功率缩放
│   ├── r19_enhanced_mu_policy.py# Rel-18/19 Enhanced Type-2（24 端口 / 6 UE）DCI 端口分配策略
│   ├── r19_causal_covariance.py # 256D DFT 因果干扰协方差历史与保对角 PSD 投影
│   ├── r19_mu_irc.py            # 分层 Ledoit-Wolf Ruu（flat / linear 斜率正交补）与联合 MMSE-IRC
│   ├── r19_mu_prediction.py     # 8 方向选择与 J0^2 老化接收机匹配 MU 预测（1–4 UE）
│   ├── r19_mu_radio.py          # 多用户物理层收发编排、TS 38.212 端口合法性守卫与 16D 波束投影
│   ├── r19_mu_reference.py      # 零反馈 256R >= 16D Oracle >= ICE 阶梯审计
│   ├── r19_mu_oracle.py         # 零反馈固定/Weyl-Fan 最优预编码器 log-det 容量上界审计
│   ├── r19_receiver.py          # 开环功控、SVD/TPMI 预编码与接收机公共状态
│   ├── r19_soft_qam.py          # 失配 BICM APP 软判决 QAM 等效 SINR 映射
│   ├── r19_pf_admission.py      # PF 准入控制、最低 MCS 兜底与单流抢救
│   ├── r19_pair_scheduler.py    # 单符号 DM-RS 1–2 UE 配对 PF 调度与重传增量评分
│   ├── r19_fd_occ_scheduler.py  # 双符号 DM-RS 1–4 UE FD-OCC / Rank 3–4 TD-OCC PF 调度器
│   ├── r19_feedback_trace.py    # 预测误差与 OLLA 轨迹诊断
│   └── data/                    # 156-RE 3 份 + 144-RE 2 份（low_mcs_awgn_144 / r19_grant_awgn_144）
├── docs/
│   ├── architecture.md          # 系统分层架构、TDD 因果时序、共享信道并发与模块索引
│   ├── physical_models.md       # 完整物理层、码本、色散 Ruu 与调度数学模型说明书
│   ├── api_and_cli.md           # CLI 全部 48 参数、5 套预设、Python API 与输出格式手册
│   └── assets/                  # hero_banner.svg · architecture_overview.svg · ue_thp_cdf.png · benchmark_dashboard.png · hifi_vs_baseline.png
└── tests/                       # 35 个测试模块（223 passed）
```

</details>

---

## 文档导航与测试

<table>
  <tr>
    <td width="33%" valign="top">
      <strong><a href="docs/architecture.md">系统架构与时序设计</a></strong><br />
      五层解耦架构图、TDD <code>DDDSU</code> 因果流水线、原生 <code>--workers</code> 并发架构与双 SHA-256 断点续跑机制。
    </td>
    <td width="33%" valign="top">
      <strong><a href="docs/physical_models.md">物理与数学模型说明书</a></strong><br />
      6.7 GHz UMa 精确多径分解、单/双符号 DM-RS、色散线性 <code>R_uu</code>、TS 38.211 4T 码本与因果调度公式。
    </td>
    <td width="33%" valign="top">
      <strong><a href="docs/api_and_cli.md">CLI &amp; Python API 手册</a></strong><br />
      任务速查表、5 套内置预设、全部 48 项命令行参数、<code>SimulationConfig</code> 约束与输出 JSON/CSV 规范。
    </td>
  </tr>
</table>

运行完整测试套件（共 223 项用例，覆盖物理不变量、3GPP 码本、双符号 DM-RS、色散 `R_uu`、Phase 1 0-ULP 优化、API/CLI、多进程/多线程并发与逐比特等价性）：

```bash
pytest
```
