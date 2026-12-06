<div align="center">

<img src="docs/assets/hero_banner.svg" alt="nr-pusch-sls-sionna" width="100%" />

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.2+" />
  <img src="https://img.shields.io/badge/Sionna-2.2-0D9488?style=flat-square" alt="Sionna 2.2" />
  <img src="https://img.shields.io/badge/3GPP%20Rel--19-6.7%20GHz%20UMa-1D4ED8?style=flat-square" alt="3GPP Rel-19 6.7 GHz UMa" />
  <img src="https://img.shields.io/badge/Array-256R%20%C3%97%204T%20MU--IRC-0284C7?style=flat-square" alt="256R x 4T MU-IRC" />
  <img src="https://img.shields.io/badge/Tests-152%20Passing-059669?style=flat-square" alt="152 Tests Passing" />
  <img src="https://img.shields.io/badge/Compute-CUDA%20%26%20CPU-475569?style=flat-square" alt="CUDA and CPU" />
</p>

<p>
  <strong>面向 3GPP Release 19（6.7 GHz UMa、256R×4T）的端到端 5G NR 上行 PUSCH 系统级仿真器</strong><br />
  集成物理跳频 SRS、Type-1 DM-RS、16D 波束域联合 MMSE-IRC、失配软判决 QAM 与零信息泄露因果调度闭环
</p>

<p>
  <a href="#快速开始">快速开始</a> &nbsp;·&nbsp;
  <a href="#核心亮点">核心亮点</a> &nbsp;·&nbsp;
  <a href="#10-种子基准">10 种子基准</a> &nbsp;·&nbsp;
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
      <strong>TS 38.211 物理跳频 SRS + 经验贝叶斯</strong><br />
      严格按 4 端口 Comb-2、5 跳 Zadoff-Chu（含末跳 3-PRB 重叠与相关热噪声）合成物理导频；经时延受限核插值最小二乘、零空间干扰探针与 128 维波束域 EM 维纳收缩输出后验信道与宽带特征预编码。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>Type-1 DM-RS + 16D 联合 MMSE-IRC</strong><br />
      Symbol 2 单符号、2 无数据 CDM 组、+3.01 dB 功率提升与逐 RE 复相位合成；基于本小区 4 端口正交补构建 <strong>24 自由度分层复数 Ledoit-Wolf <code>R_uu</code></strong>（ICE/RCE 共用）及噪声自适应 3-PRB 曲率平滑信道估计。
    </td>
    <td width="50%" valign="top">
      <strong>失配 APP 软判决 QAM + 3 分层 EESM</strong><br />
      <code>soft_decision_sinr</code> 对齐 Sionna BP（<code>llr_max = 20.0</code>）精确量化幅相与方差失配；按符号 <code>(3, 7, 11)</code> 权重 <code>(5, 4, 4)/13</code> 执行三分层 EESM、NR Table 1 MCS 0–28（含 BG2/BG1 校准接缝）BLER 查表与 4 进程 Chase HARQ。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>零泄露因果调度 + 6 上下文 OLLA</strong><br />
      256D 公共 DFT 坐标因果 <code>R_uu</code> 历史（80 ms 半衰期）、<i>J</i><sub>0</sub><sup>2</sup> 多普勒老化接收机匹配 MU 预测、单/双 UE 配对 PF 调度与 6 上下文独立 OLLA；运行期零反馈抽检 256R/16D 参考阶梯与 log-det 容量上界。
    </td>
    <td width="50%" valign="top">
      <strong>友好 CLI / Python API + 原子断点续跑</strong><br />
      内置 4 套即用预设（<code>smoke</code> / <code>quick</code> / <code>outdoor_4mode</code> / <code>mixed_210ue</code>）、单模式与 4 工况成对扫描、源码+配置+载荷三重 SHA-256 校验 <code>--resume</code>，自动输出出版级 CDF 图、CSV、JSON 与 Markdown 报告。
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
python run_pusch_sls.py --preset quick --csi-sweep --output results/quick_4mode
```

安装后亦可直接使用 `python -m sls ...` 或 `pusch-sls ...`（与 `run_pusch_sls.py` 完全等价）。

### 3. Python API

```python
from sls import preset_config, run_simulation, run_csi_sweep

# 单模式内存仿真（不落盘）
cfg = preset_config("smoke", srs_csi="rce", dmrs_csi="rce", device="auto")
res = run_simulation(cfg, output_dir=None, verbose=False)
print(f"UE P50 = {res['summary']['quantiles_mbps']['p50']:.3f} Mbps, System = {res['summary']['system_mbps']:.2f} Mbps")

# 4 条件成对 CSI 扫描（原子保存单种子缓存 + 自动绘制报告）
sweep_cfg = preset_config("quick", device="auto")
sweep = run_csi_sweep(sweep_cfg, output_dir="results/quick_4mode", resume=True)
```

> [!TIP]
> 运行 `python -m sls --list-presets` 查看全部内置预设详情；已有实验目录可直接通过 `python run_pusch_sls.py --report-only --output <dir>` 无重跑重新汇总并出图。完整参数见 [CLI & API 参考手册](docs/api_and_cli.md)。

---

## 10 种子基准

> **基准配置（`outdoor_4mode`）**：10 个独立种子（`42..51`） · 每种子 210 个纯室外 UE（80% `3 km/h` + 20% `30 km/h`，每曲线 2,100 UE 样本） · `4 s` 预热 + `4 s` 测量（`8000 + 8000` slots） · $P_0 = -96\ \text{dBm},\; \alpha = 0.8,\; P_{\max} = 17\ \text{dBm}$ · 16D 波束域联合 MU-IRC · 物理 SRS (`pilot_ls`) · Type-1 逐 RE DM-RS (`nr_ls`) · 接收机匹配 MU 预测 · MCS 0–28。同一随机种子在四种 CSI 组合下严格共享同一物理信道撒点。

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
python run_pusch_sls.py --preset outdoor_4mode --csi-sweep --device cuda:0 --output results/outdoor_4mode_full --resume
```

---

## 仓库概览

| 路径 | 职责说明 |
| :--- | :--- |
| [`run_pusch_sls.py`](run_pusch_sls.py) · [`pyproject.toml`](pyproject.toml) | 命令行主入口、PEP 621 打包配置与 `pusch-sls` 脚本注册 |
| [`sls/api.py`](sls/api.py) · [`sls/engine.py`](sls/engine.py) · [`sls/reporting.py`](sls/reporting.py) | `SimulationConfig`、`PRESETS`、端到端主仿真循环、成对自助法统计与绘图报告 |
| [`sls/r19_*.py`](sls/) | 6.7 GHz UMa 精确多径信道、物理 SRS/DM-RS、16D MU-IRC、失配软判决 QAM、因果预测、配对调度与反事实审计 |
| [`sls/data/`](sls/data/) | 3 份链路级 AWGN 校准只读表（`low_mcs_awgn.json`、`pusch_cb_awgn.json`、`r19_grant_awgn.json`） |
| [`docs/`](docs/) | 架构设计、物理与数学模型说明书、CLI/API 参考手册及可视化资产（`docs/assets/`） |
| [`tests/`](tests/) | 29 个单元测试与回归测试模块（含与原生基准的逐比特等价性校验） |

<details>
<summary>展开查看完整模块目录（30 个 <code>sls/*.py</code> 源码模块 + 校准数据）</summary>

```text
nr-pusch-sls-sionna/
├── README.md                    # 项目主页、快速上手与 10 种子基准
├── pyproject.toml               # 依赖声明、pytest 配置与 pusch-sls 入口
├── run_pusch_sls.py             # 独立 CLI 入口脚本
├── sls/
│   ├── __init__.py              # 顶层公开 Python API 导出（32 个公开符号）
│   ├── __main__.py              # `python -m sls` 模块入口
│   ├── api.py                   # SimulationConfig / PRESETS / run_simulation / run_csi_sweep / CLI
│   ├── engine.py                # R19 端到端主仿真引擎、信道撒点、代码指纹与断点续跑
│   ├── reporting.py             # 单模式与 4 条件成对自助法统计、ECDF 校验与绘图
│   ├── config.py                # 基础网络配置数据类
│   ├── tdd_traffic.py           # DDDSU TDD 帧日历
│   ├── traffic.py               # Full-Buffer 与 3GPP FTP3 业务缓存
│   ├── harq.py                  # 4 进程异步 Chase HARQ 状态机
│   ├── link_adapt.py            # 6 上下文独立 OLLA 闭环
│   ├── pusch_bler_table.py      # Sionna Table 1 + 大码块校准锚点与 BG2/BG1 分界
│   ├── pusch_low_lookup.py      # 底层低 MCS 与 13-PRB 拟合查表辅助
│   ├── r19_low_mcs.py           # MCS 0–2 校准查找与多码块合成
│   ├── r19_link.py              # NR Table 1 TBS、防下溢 EESM 与多码块 BLER
│   ├── r19_channel.py           # 6.7 GHz UMa 256R×4T 拓扑与信道构建
│   ├── r19_exact.py             # 精确逐路径可分离波束域 / 逐 RE DM-RS / 全跳 SRS 缩并
│   ├── r19_dmrs.py              # TS 38.211 Type-1 DM-RS Gold+OCC 导频与 3 分层数据网格
│   ├── r19_srs_pilots.py        # TS 38.211 Comb-2 4 端口 5 跳 SRS 序列与滤波器
│   ├── r19_srs.py               # 物理 SRS 探测与 128 维波束域经验贝叶斯估计
│   ├── r19_causal_covariance.py # 256D DFT 因果干扰协方差历史与保对角 PSD 投影
│   ├── r19_mu_irc.py            # 24-DoF 分层 Ledoit-Wolf Ruu、自适应平滑与联合 MMSE-IRC
│   ├── r19_mu_prediction.py     # 8 方向选择与 J0^2 老化接收机匹配 MU 预测
│   ├── r19_mu_radio.py          # 多用户物理层收发编排与 16D 波束投影
│   ├── r19_mu_reference.py      # 零反馈 256R >= 16D Oracle >= ICE 阶梯审计
│   ├── r19_mu_oracle.py         # 零反馈固定/最优预编码器 log-det 容量上界审计
│   ├── r19_receiver.py          # 开环功控、热噪声归一化与接收机公共状态
│   ├── r19_soft_qam.py          # 失配 BICM APP 软判决 QAM 等效 SINR 映射
│   ├── r19_pf_admission.py      # PF 准入控制、最低 MCS 兜底与单流抢救
│   ├── r19_pair_scheduler.py    # 单用户 / 双用户配对 PF 调度与重传增量评分
│   ├── r19_feedback_trace.py    # 预测误差与 OLLA 轨迹诊断
│   └── data/                    # low_mcs_awgn.json · pusch_cb_awgn.json · r19_grant_awgn.json
├── docs/
│   ├── architecture.md          # 系统分层架构、TDD 因果时序与模块索引
│   ├── physical_models.md       # 完整物理层、接收机与调度数学模型说明书
│   ├── api_and_cli.md           # CLI 全部 40 参数、预设、Python API 与输出格式手册
│   └── assets/                  # hero_banner.svg · architecture_overview.svg · ue_thp_cdf.png · benchmark_dashboard.png
└── tests/                       # 29 个测试模块（152 passed, 112 subtests passed）
```

</details>

---

## 文档导航与测试

<table>
  <tr>
    <td width="33%" valign="top">
      <strong><a href="docs/architecture.md">系统架构与时序设计</a></strong><br />
      五层解耦架构图、TDD <code>DDDSU</code> 因果流水线、全模块源码索引与双 SHA-256 断点续跑机制。
    </td>
    <td width="33%" valign="top">
      <strong><a href="docs/physical_models.md">物理与数学模型说明书</a></strong><br />
      6.7 GHz UMa 精确多径分解、物理 SRS/DM-RS 估计、16D MU-IRC、失配软判决 QAM 与因果调度公式。
    </td>
    <td width="33%" valign="top">
      <strong><a href="docs/api_and_cli.md">CLI &amp; Python API 手册</a></strong><br />
      任务速查表、4 套内置预设、全部 40 项命令行参数、<code>SimulationConfig</code> 约束与输出 JSON/CSV 规范。
    </td>
  </tr>
</table>

运行完整测试套件（共 152 项用例 + 112 项子测试，覆盖物理不变量、链路抽象、API/CLI、报告与逐比特等价性）：

```bash
pytest
```
