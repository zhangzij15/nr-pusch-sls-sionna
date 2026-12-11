<div align="center">

<img src="docs/assets/hero_banner.svg" alt="nr-pusch-sls-sionna" width="100%" />

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.2+" />
  <img src="https://img.shields.io/badge/Sionna-2.2-0D9488?style=flat-square&logo=nvidia&logoColor=white" alt="Sionna 2.2" />
  <img src="https://img.shields.io/badge/3GPP%20Rel--19-6.7%20GHz%20UMa-1D4ED8?style=flat-square" alt="3GPP Rel-19 6.7 GHz UMa" />
  <img src="https://img.shields.io/badge/Array-256R%20%C3%97%204T%20MU--IRC-0284C7?style=flat-square" alt="256R x 4T MU-IRC" />
  <img src="https://img.shields.io/badge/Tests-242%20Passing-059669?style=flat-square" alt="242 Tests Passing" />
  <img src="https://img.shields.io/badge/Compute-CUDA%20%26%20CPU-475569?style=flat-square" alt="CUDA and CPU" />
</p>

<p>
  <strong>5G NR Rel-19 上行大阵列（6.7 GHz · 256 天线基站）系统级仿真器</strong><br />
  在 21 小区、最多 210 部手机同时发上行数据的城市网络中，精确量化“理想信道估计”与“真实导频估计”的吞吐量差距
</p>

<p>
  <a href="#一分钟看懂这个项目">一分钟看懂</a> &nbsp;·&nbsp;
  <a href="#快速上手">快速上手</a> &nbsp;·&nbsp;
  <a href="#核心仿真能力一览">核心能力</a> &nbsp;·&nbsp;
  <a href="#10-种子仿真基准">10 种子基准</a> &nbsp;·&nbsp;
  <a href="#高保真模式对照">高保真对照</a> &nbsp;·&nbsp;
  <a href="docs/architecture.md">架构设计</a> &nbsp;·&nbsp;
  <a href="docs/api_and_cli.md">CLI &amp; API</a> &nbsp;·&nbsp;
  <a href="docs/physical_models.md">物理模型</a>
</p>

</div>

---

## 一分钟看懂这个项目

这是一个**端到端的 5G 上行（手机 → 基站）网络系统级仿真平台**，基于 PyTorch 与 NVIDIA Sionna，依据 3GPP Release 19 无线标准构建：

- **它模拟的是什么网络？** 一片 **6.7 GHz 城市宏蜂窝（UMa）** 移动网络：共 **7 座基站、21 个扇区小区**（站间距 500 米、100 MHz 带宽），每座基站装备 **256 根接收天线**，最多让 **210 部 4 天线手机**同时往基站上传数据（PUSCH 上行共享信道）。
- **它要回答什么核心问题？** 在完全相同的手机位置和三维无线电波环境下，对比 **“理想信道估计（ICE，基站直接知道完美信道）”** 和 **“真实导频估计（RCE，基站只能靠手机发来的参考信号现场估测）”**，到底会让单部手机和整网的上行吞吐量差多少？损失主要出在探路阶段（SRS）还是解调阶段（DM-RS）？
- **它为什么可信？** 仿真全程坚持 **“零未来信息泄露”** 的因果闭环：基站只能用历史测到的导频信息做排班调度、选编码速率和抗干扰，真实发送后再用真实物理信道算误块率与 HARQ 重传；调制解调与编码曲线均用链路级 AWGN 实测表严格校准，并在运行期持续抽检信息论容量上界。

### 核心概念大白话速查

第一次接触无线系统级仿真？记住这 5 个词就能顺畅看懂仓库里的所有配置和图表：

| 术语 | 大白话解释（一句话看懂） |
| :--- | :--- |
| **SRS（探测参考信号）** | 手机定期发的**“探路信号”**，基站靠它提前摸清每部手机在哪个方向、信号强不强、适合传几路数据，好安排谁跟谁一起发。 |
| **DM-RS（解调参考信号）** | 随上行数据一起发送的**“标尺信号”**，基站收包时靠它现场校准这一瞬间无线信道的变化，并顺带估算周边干扰。 |
| **ICE vs RCE** | **ICE** 是理想“上帝视角”（假设基站零误差知道真实信道）；**RCE** 是真实世界的测量（带热噪声、会随移动老化、会受邻区导频污染）。 |
| **MU-MIMO（多用户复用）** | 基站利用 256 根天线的空间指向性，让 **2～4 部不同方向的手机在同一个频段“拼车”同时发数据**，成倍提升整网容量。 |
| **经典模式 vs 高保真模式** | **经典模式（`outdoor_4mode`）** 用理想连续 SVD 预编码和单符号导频作理论基线；**高保真模式（`high_fidelity`）** 换成贴近真实商用 5G 终端的 **3GPP 4T 离散码本 + 双符号 DM-RS（最多 4 手机同频共享）+ 抗色散线性干扰估计**。 |

---

## 快速上手

### 1. 安装环境

要求 **Python >= 3.10**、**PyTorch >= 2.2**、**Sionna >= 2.0**（已在 Sionna 2.2 + PyTorch CUDA/CPU 环境下完整验证）。先按本地硬件安装对应版本 PyTorch，再执行可编辑安装：

```bash
pip install -e ".[dev]"
```

程序会自动检测并使用 NVIDIA GPU（CUDA）与多进程并行加速，也兼容纯 CPU 环境。

### 2. 常用命令行示例

安装后，`python run_pusch_sls.py`、`python -m sls` 与 `pusch-sls` 三种命令完全等价。直接复制下面的命令即可开跑：

```bash
# ① 快速冒烟验证（1 种子、42 部手机、10 预热 + 20 测量时隙，确认环境装好）
python run_pusch_sls.py --preset smoke --output results/smoke_demo

# ② 小规模快速 4 工况成对 CSI 扫描（2 种子、84 部手机，输出 4 曲线 CDF 与统计报告）
python run_pusch_sls.py --preset quick --csi-sweep --output results/quick_4mode

# ③ 复现 10 种子经典 SVD 基线 4 工况扫描（210 部手机、双路并行 + 自动断点续跑）
python run_pusch_sls.py --preset outdoor_4mode --csi-sweep --workers 2 --output results/outdoor_4mode_full --resume

# ④ 复现 10 种子高保真模式 4 工况扫描（双符号 DM-RS + 线性 R_uu + 3GPP 4T 码本）
python run_pusch_sls.py --preset high_fidelity --seeds 10 --csi-sweep --workers 2 --output results/hifi_4mode_10seed --resume
```

> [!TIP]
> 运行 `python -m sls --list-presets` 可查看全部 5 套内置预设；对已经跑完的实验目录，可直接用 `python run_pusch_sls.py --report-only --output <dir>` 无需重跑重新汇总并出图。完整参数说明见 [CLI & Python API 手册](docs/api_and_cli.md)。

### 3. Python API 示例

```python
from sls import preset_config, run_simulation, run_csi_sweep

# 单工况纯内存运行（不落盘，适合脚本调参或快速实验）
cfg = preset_config("smoke", srs_csi="rce", dmrs_csi="rce", device="auto")
res = run_simulation(cfg, output_dir=None, verbose=False)
print(
    f"UE P50 = {res['summary']['quantiles_mbps']['p50']:.3f} Mbps, "
    f"System = {res['summary']['system_mbps']:.2f} Mbps"
)

# 4 工况成对 CSI 扫描（自动断点续跑与出图；Windows 下使用 workers > 1 请放入 __main__ 保护块）
if __name__ == "__main__":
    sweep_cfg = preset_config("quick", device="auto")
    sweep = run_csi_sweep(
        sweep_cfg,
        output_dir="results/quick_4mode",
        workers=2,
        resume=True,
    )
```

### 4. 跑完后输出目录里有什么？

每次运行完成后，输出目录会自动生成可直接查看的图表、摘要与原始数据（4 工况 `--csi-sweep` 会在根目录下生成总对比结果，并附带 `srs_ice_dmrs_ice/` 等 4 个独立子目录）：

| 输出文件 | 作用与怎么看 |
| :--- | :--- |
| `ue_thp_cdf.png` | 手机上行有效吞吐量的经验 CDF 曲线图，直观对比边缘（P5）、中位（P50）与峰值（P95）表现。 |
| `README.md` | 自动生成的实验指标汇总表，打开就能直接看核心吞吐量、BLER 与 95% 置信区间。 |
| `summary.json` | 完整结构化统计数据（吞吐分位数、BLER、秩分布、MU 配对率、SRS 估计误差、容量上界审计等），方便脚本二次分析。 |
| `ue_thp_ecdf.csv` | 精确阶梯 ECDF 原始数据表，可直接导入 Excel、MATLAB 或 Python 重绘图表。 |
| `seeds/seed_<N>.json` | 每颗随机种子的原子落盘结果与完整性校验指纹，支持 `--resume` 断点续跑与 `--report-only` 离线重绘。 |

---

## 核心仿真能力一览

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>6.7 GHz 城市大阵列多径信道</strong><br />
      遵循 3GPP TR 38.901 v19.2（7 站 21 小区、ISD = 500 m、环绕拓扑、100 MHz / 273 PRB、TDD <code>DDDSU</code>），逐路径保留空间导向矢量与多普勒/时延相位，完整刻画大阵列波束域空间结构与频率选择性。
    </td>
    <td width="50%" valign="top">
      <strong>物理跳频 SRS 探路 + 3GPP 4T 商用码本</strong><br />
      按 TS 38.211 合成 4 端口 Comb-2、5 跳 Zadoff-Chu 探测信号，经 128 维波束域经验贝叶斯去噪输出后验信道；支持理想宽带 SVD 与 <strong>TS 38.211 §6.3.1.5 全部 62-TPMI 码本</strong>（含 3 档天线相干能力子集与 <code>mode1</code> 单功放限幅）。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>单/双符号 DM-RS + 抗色散线性干扰估计</strong><br />
      支持单符号（156 RE/PRB，≤2 UE）与双符号（<strong>144 RE/PRB 独立实测校准，≤4 UE 同频复用</strong>）；除经典平坦 <code>flat</code> 残差估计外，提供 <strong><code>linear</code> 频域斜率正交补</strong>估计，显著抑制宽带色散下的自信号泄漏（中位压低 <code>18.0–18.7 dB</code>）。
    </td>
    <td width="50%" valign="top">
      <strong>失配软判决 QAM + 三分层 EESM 链路映射</strong><br />
      <code>soft_decision_sinr</code> 对齐 Sionna BP（<code>llr_max = 20.0</code>）精确量化信道估计幅相与方差失配，按 13/12 符号三分层执行 EESM、NR Table 1 MCS 0–28 查表（156/144 RE 严格隔离）与 4 进程 Chase HARQ 重传。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>零泄露因果调度 + 实时物理上界审计</strong><br />
      256 维公共 DFT 坐标因果干扰历史（80 ms 半衰期）、多普勒老化接收机匹配预测、1–4 UE 比例公平（PF）调度与 6 上下文独立 OLLA 闭环；运行期实时抽检 256R/16D 阶梯与 Weyl/Fan 理论容量天花板。
    </td>
    <td width="50%" valign="top">
      <strong>开箱即用预设、断点续跑与自动出图</strong><br />
      内置 5 套即用实验预设，支持 4 工况同撒点成对对比、带 SHA-256 完整性校验的 <code>--resume</code> 断点续跑与 <code>--report-only</code> 离线重绘，一键产出 CDF 图、CSV、JSON 与 Markdown 报告。
    </td>
  </tr>
</table>

---

## 10 种子仿真基准

> **经典基线配置（`outdoor_4mode`）**：10 颗独立随机种子（`42..51`） · 每种子 210 部纯室外手机（80% 步行 `3 km/h` + 20% 车载 `30 km/h`，每条曲线共 2,100 个手机样本） · `4 s` 预热 + `4 s` 测量（`8000 + 8000` 时隙） · 开环功控 `P0 = -96 dBm`、`α = 0.8`、最大发射功率 `17 dBm` · 16 维波束域联合 MMSE-IRC · 物理跳频 SRS（`pilot_ls`） · 单符号 Type-1 DM-RS（`nr_ls`） · MCS 0–28。同一随机种子在 4 种 CSI 组合下严格共享完全相同的物理信道撒点。

<p align="center">
  <img src="docs/assets/ue_thp_cdf.png" alt="SRS 与 DM-RS 四种组合的 UE 上行有效吞吐率 CDF（含 5% 边缘放大视图）" width="88%" /><br />
  <em>图 1：纯室外 210 UE × 10 种子（每曲线 2,100 部手机观测）在四种 SRS / DM-RS 信道估计组合下的上行有效吞吐率经验 CDF，右下角附 0–10% 边缘 UE 放大视图与 P5 数值标注。</em>
</p>

<p align="center">
  <img src="docs/assets/benchmark_dashboard.png" alt="10 种子 4 条件对比与 SRS 经验贝叶斯去噪仪表板" width="100%" /><br />
  <em>图 2：10 种子成对基准三联仪表板 — (a) 四工况手机分位数与整网平均吞吐量；(b) 单因子切换的整网吞吐量相对变化及 95% 成对自助法置信区间；(c) 物理 SRS 经验贝叶斯波束域去噪增益（NMSE P5 / P50 / P95）。</em>
</p>

### 核心吞吐量与误块率（单位：Mbit/s）

| SRS / DMRS | 边缘手机 P5 | 中位手机 P50 | 峰值手机 P95 | 单手机均值 | 整网均值 | 零吞吐手机 | 首传 BLER | 含重传 BLER |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ICE / ICE` | 6.008 | 19.792 | 40.608 | 21.057 | **4421.94** | 0 | 8.786% | 8.228% |
| `ICE / RCE` | 3.804 | 16.314 | 38.470 | 18.079 | **3796.61** | 0 | 9.178% | 8.975% |
| `RCE / ICE` | 5.671 | 19.688 | 40.776 | 21.020 | **4414.18** | 0 | 8.785% | 8.241% |
| `RCE / RCE` | 3.601 | 16.262 | 38.580 | 18.080 | **3796.71** | 0 | 9.178% | 8.986% |

### 单因子成对相对变化（10 种子 4,000 次配对自助法 95% CI）

| 切换方向（起点 → 终点） | 评估维度 | 相对变化 | 配对 95% 置信区间 |
| :--- | :--- | ---: | ---: |
| `ICE / ICE` → `RCE / ICE` | 整网平均吞吐量（SRS 误差影响，固定 DM-RS 为理想） | **-0.18%** | `[-0.33%, -0.04%]` |
| `ICE / RCE` → `RCE / RCE` | 整网平均吞吐量（SRS 误差影响，固定 DM-RS 为真实） | **+0.00%** | `[-0.13%, +0.13%]` |
| `ICE / ICE` → `ICE / RCE` | 整网平均吞吐量（DM-RS 误差影响，固定 SRS 为理想） | **-14.14%** | `[-14.89%, -13.40%]` |
| `RCE / ICE` → `RCE / RCE` | 整网平均吞吐量（DM-RS 误差影响，固定 SRS 为真实） | **-13.99%** | `[-14.70%, -13.25%]` |
| 固定 DM-RS `ICE`（SRS 理想 → 真实） | 手机分位数（P5 / P50 / P95） | **-5.62%** / -0.53% / +0.41% | `[-10.39%, -1.75%]` / `[-1.05%, +0.87%]` / `[-0.67%, +0.53%]` |
| 固定 DM-RS `RCE`（SRS 理想 → 真实） | 手机分位数（P5 / P50 / P95） | **-5.32%** / -0.32% / +0.29% | `[-8.47%, -1.10%]` / `[-1.27%, +0.79%]` / `[-0.22%, +1.62%]` |

> [!IMPORTANT]
> **三项核心物理发现（白话总结）**
> 1. **约 14% 的吞吐量损失主要来自解调导频（DM-RS），而不是探路信号（SRS）**：波束域经验贝叶斯去噪把 2,100 部手机的中位 SRS 估计误差（NMSE）从 `-2.35 dB` 压低到了 **`-8.86 dB`**，让 SRS 真实估计对整网平均吞吐量的影响控制在 `0.2%` 以内（仅使最边缘 5% 手机略降 `~5.3%–5.6%`）；真正拉低约 **`-14.0%～-14.1%`** 整网吞吐量的主要因素是收包时的 DM-RS 信道估计失配。
> 2. **频谱几乎吃满、大部分手机都在“同频拼车”**：四工况下双手机同频配对率达 **`86.06% – 88.34%`**（配对数据包占比 `92.51% – 93.81%`），物理 PRB 频谱利用率达 **`96.71% – 96.75%`**，零吞吐手机数为 `0`。
> 3. **调度预测精准且 100% 符合信息论物理天花板**：接收机匹配预测的加权误差仅 **`2.31 – 2.80 dB`**（比传统单用户预测的 `5.17 – 7.38 dB` 减少一半以上）；全部 **`24,000 / 24,000`** 个运行期抽检点（每工况 `6,000` 个）100% 满足 `接收机和速率 <= 固定预编码容量上界 <= 最优预编码容量上界`。

---

## 高保真模式对照

> **高保真配置（`high_fidelity`，完整 10 种子 `42..51`）**：在与经典基线**完全相同的 10 颗全局随机种子**（每曲线 **2,100 部手机观测**、`8000 + 8000` 时隙，总计 40 条完整曲线、8,400 个手机观测点）上，联合开启三项更贴近真实商用 5G 终端的 Rel-18/19 特性：**双符号 Type-1 DM-RS（`144 RE/PRB` 实测校准，支持最多 4 部手机同频共享）** · **抗色散线性频域斜率正交补干扰估计（`--ruu-mode linear`）** · **3GPP TS 38.211 4 天线商用码本（`partialAndNonCoherent`）与 TS 38.213 `mode1` 单功放限幅**。

<p align="center">
  <img src="docs/assets/hifi_vs_baseline.png" alt="配对 10 种子高保真模式与经典 SVD 基线三联对比" width="100%" /><br />
  <em>图 3：配对 10 种子（<code>42–51</code>，每曲线 2,100 部手机观测）高保真模式 vs 经典 SVD 基线三联对比 — (a) 配对手机吞吐量经验 CDF；(b) 四工况整网吞吐量及变化率；(c) 双符号 FD-OCC 2/3/4 部手机同频拼车分布。</em>
</p>

### 高保真 10 种子核心指标与同种子基线对比（单位：Mbit/s，种子 `42..51`）

| SRS / DMRS | 边缘 P5 | 中位 P50 | 峰值 P95 | 整网均值（vs 10 种子 SVD） | 零吞吐 | 首传 BLER | 同频共享分布 (2 / 3 / 4 UE) | 容量上界核验 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ICE / ICE` | 5.676 (`-5.5%`) | 15.901 (`-19.7%`) | 28.161 (`-30.7%`) | **3413.75** (`-22.80%`) | 0 | 9.858% | 777.0k / 225.7k / 15.8k | 6,708 / 6,708 |
| `ICE / RCE` | 3.850 (`+1.2%`) | 13.954 (`-14.5%`) | 26.336 (`-31.5%`) | **2993.27** (`-21.16%`) | 0 | 9.962% | 739.7k / 254.1k / 20.3k | 6,996 / 6,996 |
| `RCE / ICE` | 5.204 (`-8.2%`) | 16.167 (`-17.9%`) | 28.221 (`-30.8%`) | **3425.66** (`-22.39%`) | 0 | 9.852% | 760.7k / 239.8k / 18.7k | 6,774 / 6,774 |
| `RCE / RCE` | 3.466 (`-3.8%`) | 13.956 (`-14.2%`) | 26.210 (`-32.1%`) | **2993.65** (`-21.15%`) | 0 | 9.955% | 721.8k / 267.1k / 22.1k | 6,936 / 6,936 |

> [!IMPORTANT]
> **10 种子（2,100 UE）高保真模式的核心物理结论**
> 1. **从理想理论到真实商用手机的代价稳定在 `21.2% – 22.8%`**：近点峰值（P95）下降 `30.7% – 32.1%`，主要源于双符号导频多占 `7.69%` 的时频资源（`156 → 144 RE/PRB`），以及商用终端只能从离散码本选波束并受单功放限幅约束；但对最弱的边缘手机（P5），双符号导频与线性抗色散干扰估计在 `ICE / RCE` 下反而带来 **`+1.22%` 增益**（`3.804 → 3.850 Mbps`），整体 DM-RS RCE 代价收窄到 **`-12.32% [-12.75%, -11.86%]` / `-12.61% [-12.99%, -12.23%]`**（SRS RCE 整网变化收敛在 `+0.35% / +0.01%`）。
> 2. **3 手机与 4 手机同频拼车充分跑起来且全窗稳定**：在 `RCE / RCE` 下，3 部手机同频共享占比达 **`26.4%`**（`267,105` 个子带时隙）、4 部手机共享占 **`2.2%`**（`22,135` 个子带时隙），并发 UE 发送占比达 `80.07% – 80.30%`，物理 PRB 利用率 `96.83% – 97.23%`；8,400 个手机观测零速率为 `0`，四段 1 s 测量窗首传 BLER 全部贴合 `10%` 目标（`9.81% – 10.01%`，前后半窗吞吐漂移 `<= 0.32%`），全部 **`27,414 / 27,414`** 个抽检点 100% 通过 Weyl/Fan 容量上界核验。

---

## 文档导航、仓库结构与测试

按需求选择对应文档深入阅读：

| 核心文档 | 适合谁看 / 主要内容 |
| :--- | :--- |
| [**CLI & Python API 手册**](docs/api_and_cli.md) | 想要直接跑实验或做二次开发：包含安装步骤、常用命令速查表、核心开关白话解释、全部 48 个 CLI 参数、Python API 与输出 JSON/CSV 说明。 |
| [**系统架构与时序设计**](docs/architecture.md) | 想要理解代码怎么串起来：一文看懂每个上行时隙“探路 → 排班 → 收信 → 记账”四步流程、因果防泄露原则与 33 个源码文件的职责索引。 |
| [**物理与数学模型说明书**](docs/physical_models.md) | 想要核对 3GPP 无线模型与公式：每节公式前均配有通俗导读，完整覆盖 6.7 GHz 信道、SRS/DM-RS、色散 `R_uu`、4T 码本与调度推导。 |

### 仓库目录概览

| 路径 | 职责说明 |
| :--- | :--- |
| [`run_pusch_sls.py`](run_pusch_sls.py) · [`pyproject.toml`](pyproject.toml) | 命令行主入口、Python 打包配置与 `pusch-sls` 命令注册 |
| [`sls/api.py`](sls/api.py) · [`sls/engine.py`](sls/engine.py) · [`sls/reporting.py`](sls/reporting.py) | 配置预设、并行任务调度、端到端主仿真循环、统计分析与自动出图 |
| [`sls/r19_*.py`](sls/) | 无线多径信道、物理 SRS/DM-RS、4T 码本、16D 联合抗干扰接收、软判决 QAM 与 1–4 UE 调度核心 |
| [`sls/data/`](sls/data/) | 5 份链路级 AWGN 实测校准表（`156 RE` 3 份 + `144 RE` 2 份，严格隔离防混用） |
| [`docs/`](docs/) | 系统架构、CLI & API 手册、物理模型说明与项目图表资产（`docs/assets/`） |
| [`tests/`](tests/) | 37 个自动化单元测试与回归测试模块（覆盖物理不变量、3GPP 码本、调度逻辑、并发一致性与 CLI/API） |

<details>
<summary>展开查看完整文件目录（33 个 <code>sls/*.py</code> 源码模块 + 5 份校准表 + 37 个测试模块）</summary>

```text
nr-pusch-sls-sionna/
├── README.md                    # 项目简介、快速上手、仿真基准图表与文档导航
├── pyproject.toml               # 依赖声明、pytest 配置与 pusch-sls 入口
├── run_pusch_sls.py             # 独立命令行入口脚本
├── sls/
│   ├── __init__.py              # 顶层公开 Python API 导出（36 个公开符号）
│   ├── __main__.py              # `python -m sls` 模块入口
│   ├── api.py                   # SimulationConfig / PRESETS / run_simulation / run_csi_sweep / CLI
│   ├── engine.py                # R19 端到端主仿真引擎、信道撒点、代码指纹与断点续跑
│   ├── reporting.py             # 单模式与 4 条件成对自助法统计、ECDF 校验与绘图
│   ├── config.py                # 基础网络配置数据类
│   ├── tdd_traffic.py           # DDDSU TDD 帧日历
│   ├── traffic.py               # Full-Buffer 与 3GPP FTP3 业务缓存
│   ├── harq.py                  # 4 进程异步 Chase HARQ 状态机（含 FD-OCC 重传端口保留）
│   ├── link_adapt.py            # 6 上下文独立 OLLA 外环速率控制
│   ├── pusch_bler_table.py      # Sionna Table 1 + 大码块校准锚点与 BG2/BG1 分界（156/144 RE）
│   ├── pusch_low_lookup.py      # 底层低 MCS 与 13-PRB 拟合查表辅助
│   ├── r19_low_mcs.py           # MCS 0–2 校准查找与多码块合成（156/144 RE 隔离）
│   ├── r19_link.py              # NR Table 1 TBS、防下溢 EESM 与多码块 BLER
│   ├── r19_channel.py           # 6.7 GHz UMa 256R×4T 拓扑与信道构建
│   ├── r19_exact.py             # 精确逐路径可分离波束域 / 逐 RE DM-RS / 全跳 SRS 缩并
│   ├── r19_dmrs.py              # TS 38.211 Type-1 单/双符号 DM-RS Gold+FD/TD-OCC 与 3 分层网格
│   ├── r19_srs_pilots.py        # TS 38.211 Comb-2 4 端口 5 跳 SRS 序列与滤波器
│   ├── r19_srs.py               # 物理 SRS 探测与 128 维波束域经验贝叶斯估计
│   ├── r19_ul_codebook.py       # TS 38.211 §6.3.1.5 完整 62-TPMI 4 端口上行码本与 mode1 功率缩放
│   ├── r19_enhanced_mu_policy.py# Rel-18/19 Enhanced Type-2（24 端口 / 6 UE）DCI 端口分配策略
│   ├── r19_causal_covariance.py # 256D DFT 因果干扰协方差历史与保对角 PSD 投影
│   ├── r19_mu_irc.py            # 分层 Ledoit-Wolf R_uu（flat / linear 斜率正交补）与联合 MMSE-IRC
│   ├── r19_mu_prediction.py     # 8 方向选择与多普勒老化接收机匹配 MU 预测（1–4 UE）
│   ├── r19_mu_radio.py          # 多用户物理层收发编排、TS 38.212 端口合法性守卫与 16D 波束投影
│   ├── r19_mu_reference.py      # 零反馈 256R >= 16D Oracle >= ICE 阶梯审计
│   ├── r19_mu_oracle.py         # 零反馈固定/Weyl-Fan 最优预编码器 log-det 容量上界审计
│   ├── r19_receiver.py          # 开环功控、SVD/TPMI 预编码与接收机公共状态
│   ├── r19_soft_qam.py          # 失配 BICM APP 软判决 QAM 等效 SINR 映射
│   ├── r19_pf_admission.py      # PF 准入控制、最低 MCS 兜底与单流抢救
│   ├── r19_pair_scheduler.py    # 单符号 DM-RS 1–2 UE 配对 PF 调度器
│   ├── r19_fd_occ_scheduler.py  # 双符号 DM-RS 1–4 UE FD-OCC / Rank 3–4 TD-OCC PF 调度器
│   ├── r19_feedback_trace.py    # 预测误差与 OLLA 轨迹诊断
│   └── data/                    # 156-RE 3 份 + 144-RE 2 份（low_mcs_awgn_144 / r19_grant_awgn_144）
├── docs/
│   ├── architecture.md          # 系统分层架构、4 步时隙流程与模块白话索引
│   ├── api_and_cli.md           # 常用命令速查、核心开关白话解释、CLI 参数、API 与输出规范
│   ├── physical_models.md       # 带通俗导读的完整物理层、码本、色散 R_uu 与调度数学说明书
│   └── assets/                  # hero_banner.svg · architecture_overview.svg · ue_thp_cdf.png · benchmark_dashboard.png · hifi_vs_baseline.png
└── tests/                       # 37 个测试模块（242 passed, 424 subtests passed）
```

</details>

### 运行测试

运行本仓库完整测试套件（共 **242 项用例、424 个子测试**，覆盖物理模型不变量、3GPP 4T 码本、双符号 DM-RS、线性色散 `R_uu`、因果调度逻辑、并发一致性及 CLI/API）：

```bash
pytest
```
