<div align="center">

<img src="docs/assets/hero_banner.svg" alt="nr-pusch-sls-sionna" width="100%" />

<p>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/PyTorch-2.9%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.9+" />
  <img src="https://img.shields.io/badge/Sionna-2.2%2B-0D9488?style=flat-square&logo=nvidia&logoColor=white" alt="Sionna 2.2+" />
  <img src="https://img.shields.io/badge/3GPP%20Rel--19-6.7%20GHz%20UMa-1D4ED8?style=flat-square" alt="3GPP Rel-19 6.7 GHz UMa" />
  <img src="https://img.shields.io/badge/Array-32R%20%2F%2064R%20%2F%20128R%20%2F%20256R%20%C3%97%204T%20MU--IRC-0284C7?style=flat-square" alt="32R / 64R / 128R / 256R x 4T MU-IRC" />
  <img src="https://img.shields.io/badge/Tests-367%20Passing-059669?style=flat-square" alt="367 Tests Passing" />
  <img src="https://img.shields.io/badge/License-MIT-64748B?style=flat-square" alt="MIT License" />
  <img src="https://img.shields.io/badge/Compute-CUDA%20%26%20CPU-475569?style=flat-square" alt="CUDA and CPU" />
</p>

<p>
  <strong>5G NR Rel-19 上行大阵列（6.7 GHz · 每扇区 32R 至 256R）系统级仿真器</strong><br />
  在 21 小区、最多 210 部终端/手机 (UE) 同频上传的城市网络中，精确量化“理想信道估计”与“真实导频估计”的吞吐量差距
</p>

<p>
  <a href="#一分钟看懂这个项目">一分钟看懂</a> &nbsp;·&nbsp;
  <a href="#仿真场景与干扰建模">仿真场景</a> &nbsp;·&nbsp;
  <a href="#快速上手">快速上手</a> &nbsp;·&nbsp;
  <a href="#核心仿真能力一览">核心能力</a> &nbsp;·&nbsp;
  <a href="#10-种子仿真基准">10 种子基准</a> &nbsp;·&nbsp;
  <a href="#高保真模式对照">高保真对照</a> &nbsp;·&nbsp;
  <a href="#ftp-model-3-突发业务对照">FTP3 突发业务</a> &nbsp;·&nbsp;
  <a href="docs/architecture.md">架构设计</a> &nbsp;·&nbsp;
  <a href="docs/api_and_cli.md">CLI &amp; API</a> &nbsp;·&nbsp;
  <a href="docs/physical_models.md">物理模型</a>
</p>

</div>

---

## 一分钟看懂这个项目

<table width="100%">
  <tr>
    <td align="center" width="25%"><strong>7 站 · 21 扇区</strong><br /><sub>6.7 GHz UMa · ISD 500 m · 环绕拓扑</sub></td>
    <td align="center" width="25%"><strong>32R 至 256R × 4T</strong><br /><sub>210 部 4T 终端 (UE) · 1–4 UE 同频复用</sub></td>
    <td align="center" width="25%"><strong>100 MHz / 273 PRB</strong><br /><sub>5 调度子带 · TDD <code>DDDSU</code> (0.5 ms)</sub></td>
    <td align="center" width="25%"><strong>10 种子成对基准</strong><br /><sub>每曲线 2,100 UE · 零泄露因果闭环</sub></td>
  </tr>
</table>

`nr-pusch-sls-sionna` 是基于 PyTorch 与 NVIDIA Sionna、严格对齐 **3GPP Release 19** 的**端到端 5G 上行（UE → 基站）系统级仿真平台**：

- **模拟什么网络？** 一片 **6.7 GHz 城市宏蜂窝（UMa）** 移动网络：共 **7 座基站、21 个扇区小区**（站间距 500 m、六边形环绕拓扑、100 MHz 带宽），每扇区可选 **32、64、128 或 256 个接收端口**，最多支持 **210 部 4 天线终端/手机 (UE)**（80% 步行 3 km/h + 20% 车载 30 km/h）同时发送上行共享信道（PUSCH）数据。
- **回答什么问题？** 在完全相同的 UE 撒点与 3D 无线传播环境下，精准对比**理想信道估计 (ICE)**（基站已知完美信道）与**真实导频估计 (RCE)**（基站仅凭实测导频估测信道）带来的单 UE 与整网吞吐量差距，并拆解损失究竟源于**探路信号 (SRS)** 还是**解调导频 (DM-RS)**。
- **为什么可信？** 全链路严守**零未来信息泄露**的因果闭环：调度、MCS 选档与抗干扰完全基于历史因果测量，真实发送后再由物理信道结算误块率（BLER）与 HARQ 重传；链路曲线经链路级 AWGN 实测严格校准，并在运行期持续抽检信息论容量上界。

> [!NOTE]
> **建模范围与边界**
> - **完整建模**：3GPP Rel-19 `6.7 GHz` UMa 上行 **PUSCH PHY + MAC 调度 + 4 进程 Chase HARQ + OLLA + 满缓存 (Full Buffer) / 突发业务 (FTP Model 3)**，逐路径保留 3D 多径相位与逐 RE 导频物理缩并。
> - **不在本仓范围**：下行链路（PDSCH / PDCCH 波形）、高层协议栈（RLC / PDCP / RRC 信令）及逐比特 LDPC 译码（由 Sionna 实测校准的 EESM + BLER 查找表抽象）。

### 你是谁？按需阅读指南

| 你的阅读目标 | 推荐阅读路径 |
| :--- | :--- |
| **无线新手 / 初次浏览**：想 3 分钟摸清网络场景、干扰来源与核心术语 | 先看 [仿真场景与干扰建模](#仿真场景与干扰建模) 与 [核心概念大白话速查](#核心概念大白话速查)，再读 [系统架构与时序设计](docs/architecture.md) |
| **算法与实验用户**：想立刻安装环境、跑出 CDF 曲线或二次开发 | 直达 [快速上手](#快速上手)，完整参数、预设与脚本查 [CLI & Python API 手册](docs/api_and_cli.md) |
| **性能评估与研究者**：想直接看 ICE/RCE 差距、商用码本代价与突发业务规律 | 直达 [10 种子仿真基准](#10-种子仿真基准)、[高保真模式对照](#高保真模式对照) 与 [FTP Model 3 突发业务对照](#ftp-model-3-突发业务对照) |
| **物理层与协议专家**：想逐条核对 3GPP Rel-19 方程、色散 `R_uu` 与源码 | 直达 [物理与数学模型说明书](docs/physical_models.md) 与 [仓库目录概览](#仓库目录概览) |

---

## 仿真场景与干扰建模

在真实蜂窝网络中，决定上行容量上限的往往不是热噪声，而是**多用户空间复用与多站同频发射交织而成的复合干扰**。下图直观展示了本仿真器在每个上行时隙中精确建模的多站多用户拓扑、目标上行波束与三类上行干扰来源：

<p align="center">
  <img src="docs/assets/simulation_scenario.png" alt="5G NR Rel-19 上行多站多用户仿真场景示意图：展示 7 站 21 扇区六边形环绕拓扑、目标上行波束、站内同扇区 MU-MIMO 干扰、站内异扇区干扰与站外上行同频干扰" width="100%" /><br />
  <em>图 1：5G NR Rel-19 6.7 GHz UMa 上行多站多用户仿真场景示意图 — 涵盖 7 站 21 扇区六边形环绕网络（ISD = 500 m）、256R × 4T 室外步行/车载终端/手机 (UE)、1–4 UE 上行 MU-MIMO 目标波束，以及站内同扇区、站内异扇区与站外跨站同频干扰。</em>
</p>

| 信号 / 干扰类型 | 物理来源与场景含义 | 本仿真器建模与处理方式 |
| :--- | :--- | :--- |
| **目标上行信号**<br />*(Serving UL)* | 服务扇区双极化阵列（默认 256R）接收本扇区 1–4 部同频调度终端/手机 (UE) 的 PUSCH 数据及 SRS / DM-RS 导频。 | 逐路径保留 3D 多径相位、多普勒与极化响应；先压缩至能量最强的 16 维波束域，再结合宽带 SVD 或 3GPP 4T 码本（`mode1`）定向接收。 |
| **站内同扇区干扰**<br />*(Intra-cell MU)* | 同一服务扇区、同一 65 PRB 频带内同时“拼车”发射的 2–4 部 UE 之间的空间流间干扰。 | 单符号解调导频 (DM-RS) 支持 ≤2 UE、双符号 FD-OCC 支持 ≤4 UE 同频复用；接收端由 16D **联合 MMSE-IRC** 按实时估计信道联合分离。 |
| **站内异扇区干扰**<br />*(Intra-site)* | 同一基站其余两个 120° 扇区的上行 UE 信号，经天线方向图旁瓣与楼宇多径散射泄漏进服务扇区。 | 按 3GPP TR 38.901 精确扇区阵元方向图与城市多径射线实时合成，自然计入接收信号与干扰协方差矩阵 `R_uu`。 |
| **站外上行同频干扰**<br />*(Inter-site)* | 周边 6 座邻站（及六边形环绕边界）同频发射的上行 UE 信号跨站到达服务基站，且携带非零几何传播时延差。 | 保留全网 21 扇区同频发射与跨站时延相位因子；经局部 DM-RS 残差估计（`flat` / `linear` 斜率正交补）刻画干扰空间结构，并由 **MMSE-IRC 主动挖零陷抑制**。 |

### 核心概念大白话速查

第一次接触无线系统级仿真？记住这 6 组核心术语就能顺畅读懂全仓配置与图表：

| 术语 | 一句话大白话解释 |
| :--- | :--- |
| **探路信号 (SRS)** | 终端/手机 (UE) 定期发送的探测参考信号，帮基站提前摸清每部 UE 的方位、信号强弱与适合传几路流，好安排谁跟谁一起发。 |
| **解调导频 (DM-RS)** | 随上行数据包一起发送的“实时标尺”解调参考信号，基站收包时靠它现场校准瞬时信道变化并顺带估算周边干扰。 |
| **ICE vs RCE** | **ICE** 是理想“上帝视角”（假设基站零误差掌握真实信道）；**RCE** 是真实世界测量（带热噪声、随移动老化、受邻区导频污染）。 |
| **MU-MIMO（多用户复用）** | 基站利用大阵列空间指向性，让 **2–4 部不同方向的终端/手机 (UE)** 在同一频段“拼车”同频发数据，成倍提升整网容量。 |
| **经典模式 vs 高保真模式** | **经典模式（`outdoor_4mode`）** 用理想连续 SVD 预编码与单符号 DM-RS 作理论基线；**高保真模式（`high_fidelity`）** 换成贴近商用 5G 终端的 **3GPP 4T 离散码本 + 双符号 DM-RS（≤4 UE 同频共享）+ 抗色散线性干扰估计**。 |
| **满缓存 (Full Buffer) vs 突发业务 (FTP Model 3)** | **满缓存 (Full Buffer)** 假设每部 UE 时刻有无限数据可发，测系统吞吐上限；**突发业务 (FTP Model 3)** 模拟泊松随机到达的间歇文件上传，重点衡量 **PRB 利用率 (PRB RU)**、文件时延与用户感知吞吐率（**UPT**）。 |

---

## 快速上手

### 1. 安装环境

要求 **Python >= 3.11**、**PyTorch >= 2.9.1**、**Sionna >= 2.2**（与 Sionna 2.2 依赖一致，已在 PyTorch CUDA / CPU 环境下完整验证）。先按本地硬件安装对应版本 PyTorch，再执行可编辑安装：

```bash
pip install -e ".[dev]"
```

程序会自动检测并启用 NVIDIA GPU（CUDA）与多进程并行加速，同时完整兼容纯 CPU 环境。

### 2. 常用命令行示例

安装后，`python run_pusch_sls.py`、`python -m sls` 与 `pusch-sls` 三种命令完全等价。直接复制下方命令即可开跑：

```bash
# ① 快速冒烟验证（1 种子、42 部 UE、10 预热 + 20 测量时隙，确认环境装好）
python run_pusch_sls.py --preset smoke --output results/smoke_demo

# ② 小规模快速 4 工况成对 CSI 扫描（2 种子、84 部 UE，输出 4 曲线 CDF 与统计报告）
python run_pusch_sls.py --preset quick --csi-sweep --output results/quick_4mode

# ③ 复现 10 种子经典 SVD 基线 4 工况扫描（210 部 UE、双路并行 + 自动断点续跑）
python run_pusch_sls.py --preset outdoor_4mode --csi-sweep --workers 2 --output results/outdoor_4mode_full --resume

# ④ 复现 10 种子高保真模式 4 工况扫描（双符号 DM-RS + 线性 R_uu + 3GPP 4T 码本）
python run_pusch_sls.py --preset high_fidelity --seeds 10 --csi-sweep --workers 2 --output results/hifi_4mode_10seed --resume
```

> [!TIP]
> 运行 `python -m sls --list-presets` 可查看全部 5 套内置预设；对已跑完的实验目录，可直接用 `python run_pusch_sls.py --report-only --output <dir>` 离线重新汇总并出图，无需重跑。完整参数见 [CLI & Python API 手册](docs/api_and_cli.md)。

### 3. 选择基站接收天线数（32R / 64R / 128R / 256R）

`R` 表示每个扇区的接收端口总数（已包含双极化）。全网扇区统一使用同一档位，省略参数时默认 **256R**：

| 命令行参数 | 阵面行数 × 列数 × 极化数 | 可选空间方向数 |
| :--- | :---: | ---: |
| `--num-rx-ant 32` | 4 × 4 × 2 | 16 |
| `--num-rx-ant 64` | 8 × 4 × 2 | 32 |
| `--num-rx-ant 128` | 8 × 8 × 2 | 64 |
| `--num-rx-ant 256` | 16 × 8 × 2 | 128 |

- **不变的接收机接口**：Sionna 按所选阵面生成真实信道；终端/手机 (UE) 保持 4T，多用户接收机仍选 8 个空间方向 × 2 种极化（共 16 维波束域），切换阵面不改变单 UE 最大发送层数与导频端口规则。
- **使用示例**：CLI 试跑 64R 可运行 `python run_pusch_sls.py --preset smoke --num-rx-ant 64`；Python API 使用 `preset_config("smoke", num_rx_ant=64)`。四档均支持全部预设与 `--csi-sweep`，建议为不同档位指定独立 `--output` 目录以便对比留存。

### 4. Python API 示例

```python
from sls import preset_config, run_simulation, run_csi_sweep


if __name__ == "__main__":
    # 单工况纯内存运行（不落盘，适合脚本调参或快速实验）
    cfg = preset_config("smoke", srs_csi="rce", dmrs_csi="rce", device="auto")
    res = run_simulation(cfg, output_dir=None, verbose=False)
    print(
        f"UE P50 = {res['summary']['quantiles_mbps']['p50']:.3f} Mbps, "
        f"System = {res['summary']['system_mbps']:.2f} Mbps"
    )

    # 4 工况成对 CSI 扫描（自动断点续跑与出图；workers > 1 采用 spawn 多进程，所有顶层调用请放入 __main__ 保护块）
    sweep_cfg = preset_config("quick", device="auto")
    sweep = run_csi_sweep(
        sweep_cfg,
        output_dir="results/quick_4mode",
        workers=2,
        resume=True,
    )
```

### 5. 输出目录说明

每次运行完成后，输出目录会自动生成可直接审阅的图表、摘要与原始数据（4 工况 `--csi-sweep` 会在根目录产出总对比报告，并附带 `srs_ice_dmrs_ice/` 等 4 个独立子目录）：

| 输出文件 | 作用与查看方式 |
| :--- | :--- |
| `ue_thp_cdf.png` | 终端/手机 (UE) 上行有效吞吐量的经验 CDF 曲线，直观对比边缘（P5）、中位（P50）与峰值（P95）表现。 |
| `README.md` | 自动生成的实验指标汇总表，打开即可查看核心吞吐量、BLER 与 95% 置信区间。 |
| `summary.json` | 完整结构化统计结果（吞吐分位数、BLER、秩分布、MU 配对率、SRS 估计误差、容量上界审计等），便于二次分析。 |
| `ue_thp_ecdf.csv` | 精确阶梯 ECDF 原始数据表，可直接导入 Excel、MATLAB 或 Python 重绘图表。 |
| `seeds/seed_<N>.json` | 逐颗种子的原子落盘结果与完整性校验指纹，支持 `--resume` 断点续跑与 `--report-only` 离线重绘。 |

> [!NOTE]
> **请为每个实验单独指定输出目录。** 单模式与四组 CSI 对比应分开保存；若更换参数后沿用旧目录，程序会等新一批种子全部算完再替换旧数据。如需保留历史实验或支持中断后按新参数续跑，请使用新目录。

---

## 核心仿真能力一览

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>6.7 GHz 城市大阵列多径信道</strong><br />
      遵循 3GPP TR 38.901 v19.2（7 站 21 小区、ISD = 500 m、环绕拓扑、100 MHz / 273 PRB、TDD <code>DDDSU</code>），逐路径保留空间导向矢量与多普勒/时延相位，完整刻画 32R–256R 大阵列波束域空间结构与频率选择性。
    </td>
    <td width="50%" valign="top">
      <strong>物理跳频探路信号 (SRS) + 3GPP 4T 商用码本</strong><br />
      按 TS 38.211 合成 4 端口 Comb-2、5 跳 Zadoff-Chu 探测信号，经波束域经验贝叶斯去噪输出后验信道；支持理想宽带 SVD 与 <strong>TS 38.211 §6.3.1.5 全部 62-TPMI 码本</strong>（含 3 档天线相干能力子集与 <code>mode1</code> 单功放限幅）。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>单/双符号解调导频 (DM-RS) + 抗色散线性干扰估计</strong><br />
      支持单符号（156 RE/PRB，≤2 UE）与双符号（<strong>144 RE/PRB 独立实测校准，≤4 UE 同频复用</strong>）；除经典平坦 <code>flat</code> 残差估计外，提供 <strong><code>linear</code> 频域斜率正交补</strong>估计，将宽带色散下的自信号泄漏中位压低 <code>18.0–18.7 dB</code>。
    </td>
    <td width="50%" valign="top">
      <strong>失配软判决 QAM + 三分层 EESM 链路映射</strong><br />
      <code>soft_decision_sinr</code> 对齐 Sionna BP（<code>llr_max = 20.0</code>）精确量化信道估计幅相与方差失配，按 13/12 符号三分层执行 EESM、NR Table 1 MCS 0–28 查表（156/144 RE 严格隔离；13 PRB 授权由 Sionna 实测标定 76 条单/多秩 AWGN 曲线，独立留出 77,824 TB 检验 BLER <code>9.89%</code>，见 <a href="sls/data/r19_edge_awgn.json">实测数据</a> 与 <a href="tools/calibrate_r19_edge_bler.py">复现脚本</a>）及 4 进程 Chase HARQ 重传。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>零泄露因果调度 + 实时物理上界审计</strong><br />
      全阵列公共 DFT 坐标因果干扰历史（80 ms 半衰期）、多普勒老化接收机匹配预测、1–4 UE 比例公平（PF）调度与按用户层数及共享情况独立更新的 OLLA 闭环；运行期对照全阵列与 16 维接收结果，并持续核验 Weyl/Fan 容量上界。
    </td>
    <td width="50%" valign="top">
      <strong>开箱即用预设、断点续跑与自动出图</strong><br />
      内置 5 套即用实验预设，支持 4 工况同撒点成对对比、带 SHA-256 完整性校验的 <code>--resume</code> 断点续跑与 <code>--report-only</code> 离线重绘，一键产出 CDF 图、CSV、JSON 与 Markdown 报告。
    </td>
  </tr>
</table>

---

## 10 种子仿真基准

**核心结论一句话**：在 `256R × 4T` 经典基线下，真实信道估计带来的约 **14%** 整网吞吐损失几乎全部源于**解调导频 (DM-RS)**（`-13.94% ~ -14.29%`），而经波束域经验贝叶斯去噪后的**探路信号 (SRS)** 对整网均值的影响仅在 `±0.32%` 以内。

> [!NOTE]
> **经典基线配置（`256R × 4T`，预设 `outdoor_4mode`）**
> - **成对撒点与规模**：10 颗独立随机种子（`42..51`），每种子 210 部纯室外 UE（80% 步行 `3 km/h` + 20% 车载 `30 km/h`），每曲线共 **2,100 个 UE 样本**；同一随机种子在 4 种 CSI 组合下严格共享完全相同的物理信道撒点。
> - **时窗与功控**：`4 s` 预热 + `4 s` 测量（`8000 + 8000` 时隙）；开环功控 `P0 = -96 dBm`、`α = 0.8`、最大发射功率 `17 dBm`。
> - **导频与链路**：16 维波束域联合 MMSE-IRC · 物理跳频探路信号 SRS（`pilot_ls`） · 单符号 Type-1 解调导频 DM-RS（`nr_ls`，`156 RE/PRB`） · MCS 0–28（含 76 条 Sionna 实测 13-PRB AWGN 曲线校准）。

<p align="center">
  <img src="docs/assets/ue_thp_cdf.png" alt="SRS 与 DM-RS 四种组合的 UE 上行有效吞吐率 CDF（含 5% 边缘放大视图）" width="88%" /><br />
  <em>图 2：纯室外 210 UE × 10 种子（每曲线 2,100 部终端/手机 (UE) 观测）在四种 SRS / DM-RS 信道估计组合下的上行有效吞吐率经验 CDF，右下角附 0–10% 边缘 UE 放大视图与 P5 数值标注。</em>
</p>

<p align="center">
  <img src="docs/assets/benchmark_dashboard.png" alt="10 种子 4 条件对比与 SRS 经验贝叶斯去噪仪表板" width="100%" /><br />
  <em>图 3：10 种子成对基准三联仪表板 — (a) 四工况 UE 分位数与整网平均吞吐量；(b) 单因子切换的整网吞吐量相对变化及 95% 成对自助法置信区间；(c) 物理 SRS 经验贝叶斯波束域去噪增益（NMSE P5 / P50 / P95）。</em>
</p>

### 核心吞吐量与误块率（吞吐量单位：Mbit/s）

| SRS / DM-RS | 边缘 P5 | 中位 P50 | 峰值 P95 | UE 均值 | 整网均值 | 零速率 UE | 首传 BLER | 含重传 BLER |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ICE / ICE` | 6.165 | 19.741 | 40.632 | 21.051 | **4420.81** | 0 | 8.789% | 8.232% |
| `ICE / RCE` | 3.764 | 16.256 | 38.385 | 18.044 | **3789.21** | 0 | 9.178% | 8.978% |
| `RCE / ICE` | 5.619 | 19.843 | 40.651 | 21.034 | **4417.14** | 0 | 8.797% | 8.253% |
| `RCE / RCE` | 3.517 | 16.193 | 38.870 | 18.101 | **3801.23** | 0 | 9.180% | 8.987% |

### 单因子成对相对变化（10 种子 4,000 次配对自助法 95% CI）

| 切换方向（起点 → 终点） | 评估维度 | 相对变化 | 配对 95% 置信区间 |
| :--- | :--- | ---: | ---: |
| `ICE / ICE` → `RCE / ICE` | 整网均值（SRS 误差，固定 DM-RS 为理想） | **-0.08%** | `[-0.27%, +0.11%]` |
| `ICE / RCE` → `RCE / RCE` | 整网均值（SRS 误差，固定 DM-RS 为真实） | **+0.32%** | `[+0.11%, +0.52%]` |
| `ICE / ICE` → `ICE / RCE` | 整网均值（DM-RS 误差，固定 SRS 为理想） | **-14.29%** | `[-15.02%, -13.57%]` |
| `RCE / ICE` → `RCE / RCE` | 整网均值（DM-RS 误差，固定 SRS 为真实） | **-13.94%** | `[-14.76%, -13.15%]` |
| 固定 DM-RS `ICE`（SRS 理想 → 真实） | UE 分位数（P5 / P50 / P95） | P5: **-8.85%**<br />P50: +0.51%<br />P95: +0.05% | `[-12.32%, -3.85%]`<br />`[-0.63%, +1.27%]`<br />`[-0.84%, +0.60%]` |
| 固定 DM-RS `RCE`（SRS 理想 → 真实） | UE 分位数（P5 / P50 / P95） | P5: **-6.58%**<br />P50: -0.38%<br />P95: +1.26% | `[-10.98%, -2.65%]`<br />`[-1.17%, +1.41%]`<br />`[-0.19%, +2.22%]` |

> [!IMPORTANT]
> **三项核心物理发现**
> - **约 14% 的吞吐量损失主因在解调导频 (DM-RS)，而非探路信号 (SRS)**：波束域经验贝叶斯去噪将 2,100 部 UE 的中位 SRS 估计误差（NMSE）从 `-2.35 dB` 压低至 **`-8.86 dB`**（边缘 20% UE 由 `+4.38 dB` 压低至 **`-5.20 dB`**，净降 `9.6 dB`），使 SRS RCE 对整网平均吞吐量的影响控制在 `±0.32%` 以内（最边缘 5% UE 略降 `6.6%–8.8%`）；真正造成 **`-13.9%～-14.3%`** 整网损失的核心因素是收包时的 DM-RS 信道估计失配。
> - **频谱几乎满载、绝大多数 UE 处于同频复用**：四工况下双 UE 同频配对率达 **`86.36% – 87.96%`**（配对数据包占比 `92.68% – 93.59%`），物理 **PRB 利用率 (PRB RU)** 达 **`96.71% – 96.74%`**，零吞吐 UE 数为 `0`。
> - **调度预测精准且 100% 满足信息论上界**：接收机匹配预测的加权误差仅 **`2.31 – 2.81 dB`**（较传统单用户预测的 `5.18 – 7.39 dB` 减少一半以上）；全部 **`24,000 / 24,000`** 个运行期抽检点（每工况 `6,000` 个）100% 满足 `接收机和速率 <= 固定预编码容量上界 <= 最优预编码容量上界`。

---

## 高保真模式对照

**核心结论一句话**：从理想 SVD 切换至商用 4T 码本 + 双符号 DM-RS（≤4 UE 复用）+ 线性色散 `R_uu` 后，整网均值代价为 **`21.9% – 24.2%`**，但真实解调下的**边缘 UE（P5）吞吐量逆势提升 `+5.3% – +9.6%`**。

> [!NOTE]
> **高保真配置（预设 `high_fidelity`，完整 10 种子 `42..51`）**
> - **同撒点成对规模**：与经典基线完全一致的 **10 颗随机种子**（逐种子信道撒点指纹 `10/10` 一致、`8000 + 8000` 时隙），每曲线 **2,100 部 UE 观测**（共 40 条完整曲线、**8,400 个 UE 观测点**）。
> - **三项 Rel-18/19 商用特性联合开启**：
>   - **双符号 Type-1 解调导频 (DM-RS)**：`144 RE/PRB` 实测校准，支持最多 **4 部 UE 同频共享**及 `(3,1)` / 19 种协议端口布局。
>   - **抗色散线性干扰估计（`--ruu-mode linear`）**：频域斜率正交补抑制强多径自信号泄漏。
>   - **3GPP 4T 商用码本**：TS 38.211 / 38.212 完整码本（`partialAndNonCoherent`、`mode1` 单功放限幅，含单层满功率 TPMI 12–15）。
> - **对照口径**：两套预设同时切换了导频、干扰估计、预编码与调度方式，下表差距对应两套完整配置的端到端对照。

<p align="center">
  <img src="docs/assets/hifi_vs_baseline.png" alt="配对 10 种子高保真模式与经典 SVD 基线三联对比" width="100%" /><br />
  <em>图 4：配对 10 种子（<code>42–51</code>，每曲线 2,100 部 UE 观测）高保真模式 vs 经典 SVD 基线三联对比 — (a) 配对 UE 吞吐量经验 CDF；(b) 四工况整网吞吐量及变化率；(c) 双符号 FD-OCC 2/3/4 部 UE 同频拼车分布。</em>
</p>

### 高保真 10 种子核心指标与同种子基线对比

*吞吐量单位：Mbit/s（种子 `42..51`）；括号内为相对 10 种子经典 SVD 基线的变化率。*

| SRS / DM-RS | 边缘 P5 | 中位 P50 | 峰值 P95 | 整网均值<br />*(vs 10 种子 SVD)* | 零速率 | 首传 BLER | 同频共享分布<br />*(2 / 3 / 4 UE)* | 容量上界<br />核验 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ICE / ICE` | 5.492<br /><sub>(-10.9%)</sub> | 15.562<br /><sub>(-21.2%)</sub> | 28.620<br /><sub>(-29.6%)</sub> | **3367.84**<br /><sub>(-23.82%)</sub> | 0 | 9.245% | 296.3k / 353.3k / 334.4k | 9,174 / 9,174 |
| `ICE / RCE` | 4.124<br /><sub><strong>(+9.6%)</strong></sub> | 13.642<br /><sub>(-16.1%)</sub> | 26.130<br /><sub>(-31.9%)</sub> | **2960.18**<br /><sub>(-21.88%)</sub> | 0 | 9.521% | 309.9k / 369.9k / 307.7k | 9,048 / 9,048 |
| `RCE / ICE` | 5.215<br /><sub>(-7.2%)</sub> | 15.720<br /><sub>(-20.8%)</sub> | 28.695<br /><sub>(-29.4%)</sub> | **3350.49**<br /><sub>(-24.15%)</sub> | 0 | 9.221% | 299.0k / 348.4k / 333.3k | 9,288 / 9,288 |
| `RCE / RCE` | 3.702<br /><sub><strong>(+5.3%)</strong></sub> | 13.702<br /><sub>(-15.4%)</sub> | 26.215<br /><sub>(-32.6%)</sub> | **2948.62**<br /><sub>(-22.43%)</sub> | 0 | 9.521% | 311.4k / 366.9k / 305.7k | 9,126 / 9,126 |

> [!IMPORTANT]
> **10 种子高保真对照核心结论（2,100 UE / 曲线）**
> - **商用码本与双符号导频的整网代价为 `21.9% – 24.2%`**：近点峰值（P95）下降 `29.4% – 32.6%`，主要源于双符号 DM-RS 多占 `7.69%` 时频资源（`156 → 144 RE/PRB`）及离散码本/单功放约束；但高保真组合把 DM-RS RCE 的整网代价收窄至 **`-12.10% [-12.51%, -11.68%]` / `-11.99% [-12.51%, -11.48%]`**（SRS RCE 整网代价仅 `-0.52% / -0.39%`）。
> - **真实解调下的边缘 UE（P5）显著逆势提升**：双符号导频、抗色散线性 `R_uu` 与支持单层 4 端口满功率（TPMI 12–15）的 `mode1` 码本联合将边缘 5% 吞吐量推高 **`+9.56%`**（`ICE / RCE`：`3.764 → 4.124 Mbps`，配对 95% CI `[+2.81%, +11.70%]`）与 **`+5.28%`**（`RCE / RCE`：`3.517 → 3.702 Mbps`，95% CI `[+2.94%, +11.63%]`）。
> - **3–4 部 UE 同频复用规模化释放**：依托 `mode1` 完整单层满功率候选（实际发射功率触顶比例 `29.07% – 29.60%`，与功控目标触顶 `29.28% – 29.77%` 几乎一致）与 19 种双符号 FD-OCC 端口组合，四工况下 **3 UE 共享占 `35.5% – 37.5%`**、**4 UE 共享占 `31.1% – 34.0%`**（`RCE / RCE` 分别为 `366.9k` 和 `305.7k` 子带时隙），并发共享发送占比升至 **`89.03% – 90.13%`**。
> - **高调度占空比与宽子带高效装载**：单 UE 上行时隙调度占空比达 **`98.50% – 98.73%`**（经典 2-UE 基线为 `86.72% – 87.22%`），且 **`95.2% – 96.5%`** 的授权落在 65 PRB 宽子带（PRB 利用率 (PRB RU) `86.94% – 87.90%`，因 3–4 UE 同频拼车已将单扇区 10 部 UE 高效装入宽子带，极少溢出到 13 PRB 尾子带）。
> - **全窗稳态收敛与 100% 物理上界核验**：全部 8,400 个 UE 观测零速率为 `0`；四段 1 s 测量窗首传 BLER 稳定在 **`9.19% – 9.58%`**（前后半窗吞吐漂移 `<= 0.39%`）；全部 **`36,636 / 36,636`** 个抽检点 100% 通过 Weyl/Fan 容量上界核验。

---

## FTP Model 3 突发业务对照

**核心结论一句话**：在 `20 s` 稳态观测下，突发文件用户感知吞吐率（**UPT**）随 **PRB 利用率 (PRB RU)** 严格单调分层，轻载中位 UPT 达 **`25.00 Mbps`**（为满缓存 UE 中位 `13.70 Mbps` 的 **`1.82×`**）。

> [!NOTE]
> **配对长窗稳态突发业务配置（`256R × 4T` 高保真 `SRS RCE / DM-RS RCE`）**
> - **共享物理信道**：在同一撒点（`seed = 42`、210 部纯室外混速 UE、双符号 Type-1 DM-RS `144 RE/PRB`、线性色散 `R_uu`、3GPP 4T 码本 `partialAndNonCoherent / mode1`）上，配对评估 **5 组典型 3GPP TR 36.872 / TR 38.802 突发业务 (FTP Model 3)** 与 **满缓存 (Full Buffer) 上界参照**。
> - **20 s 长窗稳态设计**：为彻底消除低到达率泊松“零到达 UE”与大文件右删失偏差，突发业务 (FTP Model 3) 采用 **`4 s` 预热 + `20 s` 正式测量 + `4 s` 稳态排空随访**（累计完成 **`42,183`** 个文件，全部 6 工况无包到达 UE 均为 **`0 / 210`**，单 UE 最少到达 `3–76` 个文件）；满缓存 (Full Buffer) 参照采用标准 `4 s + 4 s`。
> - **复现脚本**：[`tools/run_r19_ftp3_study.py`](tools/run_r19_ftp3_study.py)。

<p align="center">
  <img src="docs/assets/ftp3_thp_cdf.png" alt="Rel-19 256R×4T 高保真模式下 6 组典型 FTP Model 3（20 s 稳态）与 Full Buffer 业务的 UE 日历吞吐率 CDF 与突发文件 UPT CDF" width="100%" /><br />
  <em>图 5：Rel-19 256R × 4T 高保真（SRS / DM-RS RCE）配对信道下的 6 组典型业务 20 s 稳态吞吐率 CDF — (a) UE 日历时间有效吞吐率 CDF（全工况零到达 UE 为 0，对比满缓存 (Full Buffer) 容量包络）；(b) 3GPP TR 36.872 突发文件用户感知吞吐率（UPT）CDF（42,183 完成文件）。</em>
</p>

<p align="center">
  <img src="docs/assets/ftp3_dashboard.png" alt="FTP Model 3 20 s 稳态四联综合评估仪表板：UE 吞吐 CDF、文件 UPT CDF、完成时延 CDF 及系统交付与 PRB RU 利用率" width="100%" /><br />
  <em>图 6：突发业务 (FTP Model 3) 20 s 稳态四联仪表板 — 同时呈现 UE 日历吞吐 CDF、文件 UPT CDF、文件完成时延对数 CDF 与 21 小区名义提供/实测交付吞吐及 PRB 利用率 (PRB RU)。</em>
</p>

### 6 组典型业务 20 s 稳态吞吐与时延对比

*配置：`256R × 4T`，`SRS RCE / DM-RS RCE`，`seed = 42`；名义负载、交付与吞吐单位均为 `Mbps`，完成时延单位为 `ms`。*

| 业务模型 | 包大小 · λ | 名义负载<br />*(UE · 系统)* | 实测交付 | UE 吞吐<br />*(P5 / P50 / P95)* | 文件 UPT<br />*(P5 / P50 / P95)* | 完成时延<br />*(P50 / P95)* | 队列完成率 | 首传<br />BLER | 均<br />MCS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **小包高频轻载** | `50 kB` · `5.0/s` | `2` · `420` | **416.1** | 1.66 / 1.98 / 2.28 | 6.78 / **25.00** / 47.06 | 16.0 / 59.0 | 99.6%<br /><sub>20794/20876</sub> | 10.38% | 15.81 |
| **3GPP 标准轻载** | `0.5 MB` · `0.5/s` | `2` · `420` | **411.6** | 0.88 / 2.00 / 3.00 | 6.89 / **25.00** / 41.88 | 160.0 / 580.2 | 99.6%<br /><sub>2063/2072</sub> | 11.00% | 16.52 |
| **3GPP 标准中载** | `0.5 MB` · `1.5/s` | `6` · `1260` | **1207.6** | 3.77 / 5.72 / 7.71 | 2.66 / **16.99** / 36.20 | 235.5 / 1505.0 | 97.9%<br /><sub>6062/6191</sub> | 9.88% | 17.23 |
| **大文件强突发** | `2 MB` · `0.5/s` | `8` · `1680` | **1556.5** | 3.20 / 7.20 / 11.97 | 3.32 / **14.21** / 33.97 | 1126.0 / 4825.5 | 94.6%<br /><sub>1961/2072</sub> | 9.84% | 17.80 |
| **3GPP 标准重载** | `0.5 MB` · `3.0/s` | `12` · `2520` | **2232.6** | 4.23 / 11.10 / 13.95 | 0.63 / **8.73** / 30.08 | 458.0 / 6340.8 | 90.5%<br /><sub>11303/12492</sub> | 9.72% | 17.72 |
| **满缓存 (Full Buffer) 参照** | `∞`（满缓存） | 满载 | **3113.0** | 4.03 / 13.70 / 28.52 | — | — | — | 9.51% | 19.11 |

### 各场景 PRB 利用率 (PRB RU) 与稳态收敛核验

| 业务模型 | PRB 利用率<br />*(PRB RU)* | 子带时隙<br />RU | MU-MIMO<br />复用率 | 1 / 2 / 3 / 4 UE<br />占用占比 | 每占用子带均值<br />*(UE / 空分层)* | 平均活跃<br />UE | 无到达<br />UE | 半窗漂移 |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **小包高频轻载** | **19.36%** | 16.58% | 23.69% | 76.3% / 19.4% / 4.1% / 0.2% | 1.28 UE / 3.02 层 | 22.7 / 210 | **0** | -2.31% |
| **3GPP 标准轻载** | **17.06%** | 14.50% | 30.88% | 69.1% / 22.8% / 7.3% / 0.8% | 1.40 UE / 3.12 层 | 21.9 / 210 | **0** | +4.97% |
| **3GPP 标准中载** | **43.99%** | 38.01% | 56.63% | 43.4% / 27.1% / 23.3% / 6.3% | 1.92 UE / 3.34 层 | 77.6 / 210 | **0** | +0.77% |
| **大文件强突发** | **53.64%** | 46.40% | 61.30% | 38.7% / 23.8% / 26.6% / 10.9% | 2.10 UE / 3.41 层 | 102.9 / 210 | **0** | +7.03% |
| **3GPP 标准重载** | **75.75%** | 67.12% | 65.68% | 34.3% / 25.1% / 26.9% / 13.7% | 2.20 UE / 3.50 层 | 156.4 / 210 | **0** | -0.45% |
| **满缓存 (Full Buffer) 参照** | **89.48%** | 81.72% | 72.68% | 27.3% / 24.7% / 26.9% / 21.1% | 2.42 UE / 3.61 层 | 210.0 / 210 | **0** | +0.55% |

> [!IMPORTANT]
> **四项突发业务与长窗稳态核心规律**
> - **为何突发业务 (FTP Model 3) 必须采用长窗（`20 s` 测量 + `4 s` 排空）**：相比短窗（`4 s` 测量 + `1 s` 排空），长窗将低到达率（`λ=0.5/s/UE`）的无包到达 UE 从 `24/210` 与 `21/210` 彻底清零至 **`0/210`**（消除 UE P5 假零值：`0.00 → 0.88 / 3.20 Mbps`）；全部工况首传 BLER 稳定收敛至 OLLA 10% 目标附近（`9.51%–11.00%`，消除短窗轻载 `14.96%` 瞬态），并将 `2 MB` 与重载队列完成率分别推高至 **`94.6%` / `90.5%`**（修正短窗因右删失导致的 UPT 虚高：`17.13 → 14.21 Mbps`、`10.54 → 8.73 Mbps`）。
> - **轻载突发 UPT 显著高于满缓存 (Full Buffer) 均摊速率**：在 `2 Mbps/UE` 轻载（`PRB RU = 17.1%–19.4%`，活跃 UE 仅 `22–23 / 210`）下，跨小区干扰弱且约七成占用子带为单 UE 独占，两组轻载的突发文件 **UPT 中位数均达 `25.00 Mbps`**（为满缓存 UE 中位数 `13.70 Mbps` 的 **`1.82×`**），P95 达 `41.9–47.1 Mbps`。
> - **UPT 随 PRB 利用率 (PRB RU) 严格单调分层**：修正右删失后，5 条 FTP3 UPT CDF 曲线按资源利用率从低到高清晰分层：`17–19% PRB RU`（`25.00 Mbps`） → `44.0% PRB RU`（`16.99 Mbps`） → `53.6% PRB RU`（`14.21 Mbps`） → `75.8% PRB RU`（`8.73 Mbps`）；同等 `2 Mbps/UE` 轻载下，`0.5 MB` 比 `50 kB` 触发略高的同频并发（MU 复用率 `30.88%` vs `23.69%`）、更低 PRB RU（`17.06%` vs `19.36%`）与更高初始均 MCS（`16.52` vs `15.81`）。
> - **重载迫近饱和与 MU-MIMO 空间深化**：从轻载到重载（`PRB RU 17.1% → 75.8%`），MU-MIMO 复用率由 `23.7%` 攀升至 `65.7%`（满缓存 `72.7%`）、3/4-UE 同频共享占比由 `4.3%` 升至 `40.6%`（每占用子带均 UE 数 `1.28 → 2.20`），同时空间竞争推动 Rank-1 占比升至 `59.5%`，边缘 UE 触及满缓存容量包络（日历 P5 `4.23` vs `4.03 Mbps`）并产生长尾排队（时延 P95 `6.34 s`）。

一键复现上述 20 s 长窗稳态配对实验（支持自动多进程并行与 `--replot-only` 离线更新报告与图表）：

```bash
python tools/run_r19_ftp3_study.py --device cuda:0 --warmup-slots 8000 --measure-slots 40000 --followup-slots 8000 --full-buffer-measure-slots 8000 --output results/ftp3_study_20s
```

---

## 文档导航、仓库结构与测试

按需求选择对应技术文档深入阅读：

| 核心文档 | 适合谁看 / 主要内容 |
| :--- | :--- |
| [**CLI & Python API 手册**](docs/api_and_cli.md) | 想要直接跑实验或做二次开发：涵盖安装步骤、常用命令速查、核心开关白话解释、全部 49 个 CLI 参数、Python API 与输出 JSON / CSV 说明。 |
| [**系统架构与时序设计**](docs/architecture.md) | 想要理解代码如何串起来：一文看懂每个上行时隙“探路 → 排班 → 收信 → 记账”四步流程、因果防泄露原则与 35 个源码文件的职责索引。 |
| [**物理与数学模型说明书**](docs/physical_models.md) | 想要核对 3GPP 无线模型与公式：每节公式前均配有通俗导读，完整覆盖 6.7 GHz 信道、SRS / DM-RS、色散 `R_uu`、4T 码本与调度推导。 |

### 仓库目录概览

| 路径 | 职责说明 |
| :--- | :--- |
| [`run_pusch_sls.py`](run_pusch_sls.py) · [`pyproject.toml`](pyproject.toml) | 命令行主入口、Python 打包配置与 `pusch-sls` 命令注册 |
| [`sls/api.py`](sls/api.py) · [`sls/engine.py`](sls/engine.py) · [`sls/reporting.py`](sls/reporting.py) · [`sls/result_io.py`](sls/result_io.py) | 配置预设、并行任务调度、端到端主仿真循环、统计分析与自动出图 |
| [`sls/r19_*.py`](sls/) | 无线多径信道、物理 SRS / DM-RS、4T 码本、16D 联合抗干扰接收、软判决 QAM 与 1–4 UE 调度核心 |
| [`sls/data/`](sls/data/) | 4 份链路级 AWGN 实测校准表（`156/144 RE` 低阶 MCS 表各 1 份、大码块锚点表 1 份、双布局 13-PRB 授权表 1 份，严格隔离防混用） |
| [`tools/`](tools/) | 链路级 AWGN 标定脚本（[`calibrate_r19_edge_bler.py`](tools/calibrate_r19_edge_bler.py)）与 6 组配对突发业务 (FTP Model 3) 评估脚本（[`run_r19_ftp3_study.py`](tools/run_r19_ftp3_study.py)） |
| [`docs/`](docs/) | 系统架构、CLI & API 手册、物理模型说明与项目图表资产（`docs/assets/`） |
| [`tests/`](tests/) | **40 个测试模块**（自动化单元测试与回归测试，覆盖物理不变量、3GPP 码本、调度逻辑、FTP3 评估、并发一致性与 CLI / API） |

<details>
<summary>展开查看完整文件目录（35 个 <code>sls/*.py</code> 源码模块 + 4 份校准表 + 2 个工具脚本 + 40 个测试模块）</summary>

```text
nr-pusch-sls-sionna/
├── LICENSE                      # MIT 开源许可证
├── README.md                    # 项目简介、快速上手、仿真基准图表与文档导航
├── pyproject.toml               # 依赖声明、pytest 配置与 pusch-sls 入口
├── run_pusch_sls.py             # 独立命令行入口脚本
├── sls/
│   ├── __init__.py              # 顶层公开 Python API 导出（36 个公开符号）
│   ├── __main__.py              # `python -m sls` 模块入口
│   ├── api.py                   # SimulationConfig / PRESETS / run_simulation / run_csi_sweep / CLI
│   ├── engine.py                # R19 端到端主仿真引擎、6/7 上下文 OLLA、信道撒点、代码指纹与断点续跑
│   ├── result_io.py             # 结果文件校验、断点保护与写入失败时的恢复
│   ├── reporting.py             # 单模式与 4 条件成对自助法统计、ECDF 校验与绘图
│   ├── config.py                # 基础网络配置数据类
│   ├── tdd_traffic.py           # DDDSU TDD 帧日历
│   ├── traffic.py               # Full-Buffer 与 3GPP FTP3 业务缓存
│   ├── harq.py                  # 4 进程异步 Chase HARQ 状态机（含 FD-OCC 重传端口保留）
│   ├── link_adapt.py            # 上行链路自适应与误块率查表
│   ├── pusch_bler_table.py      # Sionna Table 1 + 大码块校准锚点与 BG2/BG1 分界（156/144 RE）
│   ├── pusch_low_lookup.py      # 底层低 MCS 与 13-PRB 拟合查表辅助
│   ├── r19_low_mcs.py           # MCS 0–2 校准查找与多码块合成（156/144 RE 隔离）
│   ├── r19_link.py              # NR Table 1 TBS、防下溢 EESM 与多码块 BLER
│   ├── r19_array.py             # 基站双极化阵面与接收端口数校验
│   ├── r19_channel.py           # 6.7 GHz UMa 32R–256R × 4T 拓扑与信道构建
│   ├── r19_exact.py             # 精确逐路径可分离波束域 / 逐 RE DM-RS / 全跳 SRS 缩并
│   ├── r19_dmrs.py              # TS 38.211 Type-1 单/双符号 DM-RS Gold+FD/TD-OCC 与 3 分层网格
│   ├── r19_srs_pilots.py        # TS 38.211 Comb-2 4 端口 5 跳 SRS 序列与滤波器
│   ├── r19_srs.py               # 物理 SRS 探测与波束域经验贝叶斯估计
│   ├── r19_ul_codebook.py       # TS 38.211 §6.3.1.5 完整 62-TPMI 4 端口上行码本与 mode1 功率缩放
│   ├── r19_enhanced_mu_policy.py# Rel-18/19 Enhanced Type-2（24 端口 / 6 UE）DCI 端口分配策略
│   ├── r19_causal_covariance.py # 全阵列 DFT 因果干扰协方差历史与保对角 PSD 投影
│   ├── r19_mu_irc.py            # 分层 Ledoit-Wolf R_uu（flat / linear 斜率正交补）与联合 MMSE-IRC
│   ├── r19_mu_prediction.py     # 8 方向选择与多普勒老化接收机匹配 MU 预测（1–4 UE）
│   ├── r19_mu_radio.py          # 多用户物理层收发编排、TS 38.212 端口合法性守卫与 16D 波束投影
│   ├── r19_mu_reference.py      # 零反馈 全阵列 >= 16D Oracle >= ICE 阶梯审计
│   ├── r19_mu_oracle.py         # 零反馈固定/Weyl-Fan 最优预编码器 log-det 容量上界审计
│   ├── r19_receiver.py          # 开环功控、SVD/TPMI 预编码与接收机公共状态
│   ├── r19_soft_qam.py          # 失配 BICM APP 软判决 QAM 等效 SINR 映射
│   ├── r19_pf_admission.py      # PF 准入控制、最低 MCS 兜底与单流抢救
│   ├── r19_pair_scheduler.py    # 单符号 DM-RS 1–2 UE 配对 PF 调度器
│   ├── r19_fd_occ_scheduler.py  # 双符号 DM-RS 1–4 UE FD-OCC / Rank 3–4 TD-OCC PF 调度器
│   ├── r19_feedback_trace.py    # 预测误差与 OLLA 轨迹诊断
│   └── data/                    # 4 份链路级 AWGN 校准表（low_mcs_awgn[_144]、pusch_cb_awgn、r19_edge_awgn）
├── tools/
│   ├── calibrate_r19_edge_bler.py # 13-PRB 单/双符号 PUSCH AWGN 标定与独立留出复验脚本
│   └── run_r19_ftp3_study.py      # 6 组典型 3GPP FTP Model 3 突发业务与 Full Buffer 配对 CDF 评估脚本
├── docs/
│   ├── architecture.md          # 系统分层架构、4 步时隙流程与模块白话索引
│   ├── api_and_cli.md           # 常用命令速查、核心开关白话解释、CLI 参数、API 与输出规范
│   ├── physical_models.md       # 带通俗导读的完整物理层、码本、色散 R_uu 与调度数学说明书
│   └── assets/                  # hero_banner.svg · simulation_scenario.png · architecture_overview.svg · ue_thp_cdf.png · benchmark_dashboard.png · hifi_vs_baseline.png · ftp3_thp_cdf.png · ftp3_dashboard.png
└── tests/                       # 40 个测试模块（367 passed, 1300 subtests passed）
```

</details>

### 运行测试

运行本仓库完整测试套件（共 **40 个测试模块**、**367 项用例**、**1,300 个子测试**，含 **365 项独立核心测试**与 2 项跨仓等价性测试，覆盖物理模型不变量、3GPP 4T 码本、双符号 DM-RS、线性色散 `R_uu`、因果调度逻辑、FTP3 评估脚本、并发一致性及 CLI / API）：

```bash
pytest
```

> [!NOTE]
> 在不含同级参考仓库的独立克隆环境中会自动运行 **365 项独立核心测试**（2 项跨仓等价性测试自动跳过）；在纯 CPU 机器上，16 项 CUDA 专项测试会自动跳过。

### 常见问题排查（FAQ）

<details>
<summary>展开查看 4 项高频运行问题（CUDA/CPU 切换、显存 OOM、Windows 多进程、<code>--resume</code> 重算机制）</summary>

- **Q1：如何在 GPU（CUDA）与 CPU 之间切换？**
  默认 `--device auto` 自动优先使用 `cuda:0`，无可用 GPU 时回退到 `cpu`；也可显式指定 `--device cpu`、`--device cuda` 或 `--device cuda:<idx>`。
- **Q2：多进程并行触发 GPU 显存不足（OOM）怎么办？**
  将并发进程降为 `--workers 1`，或先用小规模预设（`--preset smoke` / `--preset quick`）确认显存占用；显存极度受限时可切换 `--device cpu`。
- **Q3：在 Windows 上调用 `run_csi_sweep(..., workers=2)` 报错或反复启动子进程？**
  `workers > 1` 采用 Python `spawn` 多进程，所有顶层调用必须放入 `if __name__ == "__main__":` 保护块内（见上方 [Python API 示例](#4-python-api-示例)）。
- **Q4：开启 `--resume` 后为什么仍然重新计算了已有种子？**
  断点恢复机制会严格校验代码签名（`signature`）、数据指纹（`payload_sha256`、`drop_fingerprint_sha256`）及核心物理参数（`num_rx_ant`、`dmrs_symbols`、`precoding`、`codebook_subset`、`full_power_mode`、`ruu_mode` 等）；一旦源码修改、切换天线档位或变更参数，旧缓存不会混用而是安全重算。请为不同参数实验使用独立 `--output` 目录。

</details>

---

## 开源协议、致谢与引用

- **开源协议**：本项目基于 [MIT License](LICENSE) 开源（Copyright © 2026 Zijian Zhang）。
- **致谢**：基于 [PyTorch](https://pytorch.org/) 与 [NVIDIA Sionna](https://github.com/NVlabs/sionna) 构建，无线建模参考 3GPP Release 19 技术规范（TR 38.901、TS 38.211 / 38.212 / 38.213 / 38.214、TR 36.872 / TR 38.802）。

<details>
<summary>展开复制 BibTeX 软件引用</summary>

```bibtex
@software{nr_pusch_sls_sionna,
  author  = {Zhang, Zijian},
  title   = {nr-pusch-sls-sionna: 5G NR Rel-19 6.7 GHz UMa 32R/64R/128R/256R x 4T Uplink PUSCH System-Level Simulator},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/zhangzij15/nr-pusch-sls-sionna}
}
```

</details>
