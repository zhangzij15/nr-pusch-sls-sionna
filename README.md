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
  在 21 小区、最多 210 部手机同时发上行数据的城市网络中，精确量化"理想信道估计"与"真实导频估计"的吞吐量差距
</p>

<p>
  <a href="#一分钟看懂这个项目">一分钟看懂</a> &nbsp;·&nbsp;
  <a href="#近期性能优化总结通俗版">性能优化</a> &nbsp;·&nbsp;
  <a href="#最快上手命令">最快上手</a> &nbsp;·&nbsp;
  <a href="#10-种子基准">10 种子基准</a> &nbsp;·&nbsp;
  <a href="#高保真模式对照">高保真对照</a> &nbsp;·&nbsp;
  <a href="docs/performance_guide.md">提速指南</a> &nbsp;·&nbsp;
  <a href="docs/architecture.md">架构设计</a> &nbsp;·&nbsp;
  <a href="docs/physical_models.md">物理模型</a> &nbsp;·&nbsp;
  <a href="docs/api_and_cli.md">CLI &amp; API</a>
</p>

</div>

---

## 一分钟看懂这个项目

这个项目是一个**端到端的 5G 上行（手机 → 基站）网络仿真实验平台**，基于 PyTorch 与 NVIDIA Sionna，严格遵循 3GPP Release 19 无线标准构建：

- **它模拟的是什么场景？** 一片 **6.7 GHz 城市宏蜂窝（UMa）** 移动网络：共 **7 座基站、21 个扇区小区**（站间距 500 米、100 MHz 带宽），每座基站装备 **256 根接收天线**，最多让 **210 部 4 天线手机**同时往基站上传数据（PUSCH 上行共享信道）。
- **它最核心要回答什么问题？** 在完全相同的手机位置和三维无线电波环境下，对比 **"理想信道估计（ICE，基站开上帝视角直接知道完美信道）"** 和 **"真实导频估计（RCE，基站只能靠手机发来的参考信号现场去测）"**，到底会让手机和整网的上行吞吐量差多少？损耗主要出在探路阶段（SRS）还是解调阶段（DM-RS）？
- **它为什么可信？** 仿真全程坚持**"零未来信息泄露"**的因果闭环：基站只能用历史测到的信号做排班调度、选编码速率和抗干扰，真实发送后再用实测物理信道算误块率与 HARQ 重传；所有高/低阶调制解调曲线都用链路级 AWGN 实测表严格校准。

### 核心概念大白话速查

第一次接触无线系统级仿真？记住这 5 个词就能顺畅看懂所有图表与配置：

| 术语 | 大白话解释（一句话看懂） |
| :--- | :--- |
| **SRS（探测参考信号）** | 手机定期发的**"探路信号"**，基站靠它提前摸清每部手机在哪个方向、信号强不强、能同时传几路数据，好安排谁跟谁一起发。 |
| **DM-RS（解调参考信号）** | 随上行数据一起发送的**"标尺信号"**，基站收包时靠它现场校准刚才这一瞬间无线电波被扭曲成了什么样，同时估算周边干扰。 |
| **ICE vs RCE** | **ICE** 是理想"上帝视角"（假设基站零误差知道真实信道）；**RCE** 是真实世界的测量（带噪声、会老化、会受邻区导频干扰）。 |
| **MU-MIMO（多用户复用）** | 基站利用 256 根天线的精准指向性，让 **2～4 部不同方向的手机在同一个频段"拼车"同时发数据**，成倍放大整网容量。 |
| **高保真模式 vs 经典模式** | **经典模式（SVD）**用理想连续预编码和单符号导频作理论基线；**高保真模式**换成贴近真实商用 5G 手机的 **3GPP 4T 离散码本 + 双符号 DM-RS（最多 4 手机同频拼车）+ 抗色散线性干扰估计**。 |

---

## 近期性能优化总结（通俗版）

以前跑 210 部手机满频仿真又慢又吃显存：3 GB 的无线射线参数全塞在显卡里，单进程峰值就占到 **4.7 GB** 显存（8 GB 笔记本显卡一开多进程就爆显存变龟速）；而且显卡每算两步就要停下来喊 CPU 对账（每时隙多达 **1,171 次**同步等待），不少每 30 个时隙才变一次的调度表也在每个时隙傻傻重算。

我们分两个阶段做了一次彻底"瘦身与分工"（完整大白话原理解读见 [**性能优化通俗解读与提速指南**](docs/performance_guide.md)）：

1. **给显卡"腾桌面"（冷数据放内存，显存直降 75%）**：把庞大但不常整体改动的射线字典移到系统锁页内存（Pinned RAM），显卡里只留高频用到的波束投影，单进程显存峰值从 `4.7 GB` 降到 **`1.1 GB`**，8 GB 笔记本显卡不再卡顿爆显存。
2. **少喊 CPU 停下来"对账"（同步停顿砍掉 97%）**：清理零碎动态下标查询与单点拷贝，把每时隙 CPU↔GPU 强制同步次数从 **`1,171` 次压缩到 `38` 次**，显卡可以一口气算完再统一汇报。
3. **记住算过的答案 + 让 CPU 和 GPU 各干最擅长的活**：信道没更新的手机和组合直接查调度缓存；把游戏显卡很慢的高精度双精度（FP64）小矩阵求解搬回多核桌面 CPU（AVX-512），两边各展所长。
4. **砍掉白算的"废功"**：把原本重复读 5 遍的无线信道合并成 **1 遍读取**、跳过一半空频点，并删掉 64-QAM 软判决积分里约 **80% 宽度为 0 的无效区间**，核心物理核提速 `2.1× ~ 3.7×`。
5. **跨工况复用 SRS 探路 + 真双进程并行**：跑 4 种 CSI 组合时，同一批手机只要 SRS 设定相同就只测一次、直接复用（省一半 SRS 计算）；再配合 `--parallel-backend process --workers 2` 双进程并发，彻底绕开 Python GIL 锁。

### 优化前后核心指标对比（RTX 4060 Laptop 8 GB 实测）

| 评估指标（210 部手机满频，高保真 `RCE / RCE`） | 优化前 | **优化后（Phase 1 + Phase 2）** | 实际收益 |
| :--- | ---: | ---: | :--- |
| **满频稳态单时隙耗时**（单进程） | `~1,012 ms/时隙` | **`158.5 ms/时隙`** | 单进程提速约 **`6.4×`** |
| **单进程峰值显存占用** | `4,706 MB`（`~4.7 GB`） | **`1,132 MB`（`~1.1 GB`）** | 省下约 **75%** 显存，8 GB 卡稳跑双进程 |
| **每时隙 CPU↔GPU 同步等待次数** | `1,171 次` | **`38 次`** | 减少 **96.8%**（`30.8×`） |
| **10 种子 × 4 工况高保真完整实验实测耗时** | `~21 小时` | **`3 小时 44 分钟`（`13,417 s`）** | 实测提速 **`~5.6×`**（平均 `22.4 分钟/种子`，双进程 + 跨工况 SRS 复用） |
| **物理准确度核验（9/9 黄金测试场景）** | 基准值 | **每部手机吞吐量误差 `0.000 Mbps`** | `0` 次 MCS / 秩 / 重传跳变，测试全绿 |

> [!TIP]
> 想看每一步优化的通俗图解、三阶段详细数据表、如何亲手验证精度未变，以及不同显卡（纯 CPU / 8 GB / 16 GB / 24 GB+）的推荐参数？请阅读 [**性能优化通俗解读与提速指南**](docs/performance_guide.md)。

---

## 最快上手命令

### 1. 环境安装

要求 **Python >= 3.10**、**PyTorch >= 2.2**、**Sionna >= 2.0**（已在 Sionna 2.2.1 + PyTorch CUDA/CPU 环境完整验证）。建议先按硬件安装对应版本 PyTorch，再执行可编辑安装：

```bash
pip install -e ".[dev]"
```

### 2. 命令行（直接复制就能跑）

```bash
# ① 5 秒冒烟验证（1 种子、42 部手机、10 预热 + 20 测量时隙，自动选用 CUDA 或 CPU）
python run_pusch_sls.py --preset smoke --output results/smoke_demo

# ② 2 种子快速 4 工况成对 CSI 扫描（输出 4 曲线 CDF 与统计报告）
python run_pusch_sls.py --preset quick --csi-sweep --parallel-backend process --workers 2 --output results/quick_4mode

# ③ 高保真模式 4 工况正式扫描（双符号 DM-RS + 线性 R_uu + 3GPP 4T 码本，8 GB 卡推荐双进程 + 断点续跑）
python run_pusch_sls.py --preset high_fidelity --csi-sweep --parallel-backend process --workers 2 --device cuda:0 --output results/hifi_4mode --resume

# ④ 复现 10 种子经典基线 4 工况扫描（RTX 4060 8 GB 双进程约 2.5–3 小时跑完）
python run_pusch_sls.py --preset outdoor_4mode --csi-sweep --parallel-backend process --workers 2 --device cuda:0 --output results/outdoor_4mode_full --resume
```

安装后亦可直接使用 `python -m sls ...` 或 `pusch-sls ...`（与 `run_pusch_sls.py` 完全等价）。默认 `--parallel-backend auto` 会在 CUDA 上自动采用多进程 `process`，在纯 CPU 上自动采用共享信道多线程 `thread`。

### 3. Python API

```python
from sls import preset_config, run_simulation, run_csi_sweep

# 单模式内存仿真（不落盘，适合脚本调参）
cfg = preset_config("smoke", srs_csi="rce", dmrs_csi="rce", device="auto")
res = run_simulation(cfg, output_dir=None, verbose=False)
print(f"UE P50 = {res['summary']['quantiles_mbps']['p50']:.3f} Mbps, System = {res['summary']['system_mbps']:.2f} Mbps")

# 4 工况成对 CSI 扫描（双进程并发 + 跨工况 SRS 复用 + 自动断点续跑与出图）
sweep_cfg = preset_config("quick", device="auto")
sweep = run_csi_sweep(
    sweep_cfg,
    output_dir="results/quick_4mode",
    workers=2,
    parallel_backend="auto",
    resume=True,
)
```

> [!TIP]
> 运行 `python -m sls --list-presets` 查看全部 5 套内置预设；已有实验目录可直接通过 `python run_pusch_sls.py --report-only --output <dir>` 无需重跑重新汇总并出图。完整参数说明见 [CLI & Python API 手册](docs/api_and_cli.md)。

---

## 10 种子基准

> **经典基线配置（`outdoor_4mode`）**：10 颗独立随机种子（`42..51`） · 每种子 210 部纯室外手机（80% 步行 `3 km/h` + 20% 车载 `30 km/h`，每条曲线共 2,100 个手机样本） · `4 s` 预热 + `4 s` 测量（`8000 + 8000` 时隙） · 开环功控 `P0 = -96 dBm`、`α = 0.8`、最大发射功率 `17 dBm` · 16 维波束域联合 MMSE-IRC · 物理跳频 SRS（`pilot_ls`） · 单符号 Type-1 DM-RS（`nr_ls`） · MCS 0–28。同一随机种子在 4 种 CSI 组合下严格共享完全相同的物理信道撒点。

<p align="center">
  <img src="docs/assets/ue_thp_cdf.png" alt="SRS 与 DM-RS 四种组合的 UE 上行有效吞吐率 CDF" width="88%" /><br />
  <em>图 1：纯室外 210 UE × 10 种子（每曲线 2,100 部手机观测）在四种 SRS / DM-RS 信道估计组合下的上行有效吞吐率经验 CDF。</em>
</p>

<p align="center">
  <img src="docs/assets/benchmark_dashboard.png" alt="10 种子 4 条件对比与 SRS 经验贝叶斯去噪仪表板" width="100%" /><br />
  <em>图 2：10 种子成对基准三联仪表板 — (a) 四工况手机分位数与整网平均吞吐量；(b) 单因子切换的整网吞吐量相对变化及 95% 成对自助法置信区间；(c) 物理 SRS 经验贝叶斯波束域去噪增益（NMSE P5 / P50 / P95）。</em>
</p>

### 核心吞吐量与误块率（单位：Mbit/s）

| SRS / DMRS | 边缘手机 P5 | 中位手机 P50 | 峰值手机 P95 | 单手机均值 | 整网均值 | 零吞吐手机 | 首传 BLER | 含重传 BLER |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ICE / ICE` | 6.067 | 19.803 | 40.594 | 21.024 | **4415.06** | 0 | 8.785% | 8.233% |
| `ICE / RCE` | 3.760 | 16.250 | 38.401 | 18.076 | **3795.93** | 0 | 9.184% | 8.977% |
| `RCE / ICE` | 5.735 | 19.883 | 40.670 | 21.018 | **4413.84** | 0 | 8.793% | 8.257% |
| `RCE / RCE` | 3.564 | 16.256 | 38.560 | 18.088 | **3798.53** | 0 | 9.187% | 9.001% |

### 单因子成对相对变化（10 种子 4,000 次配对自助法 95% CI）

| 切换方向（起点 → 终点） | 评估维度 | 相对变化 | 配对 95% 置信区间 |
| :--- | :--- | ---: | ---: |
| `ICE / ICE` → `RCE / ICE` | 整网平均吞吐量（SRS 误差影响，固定 DM-RS 为理想） | **-0.03%** | `[-0.13%, +0.07%]` |
| `ICE / RCE` → `RCE / RCE` | 整网平均吞吐量（SRS 误差影响，固定 DM-RS 为真实） | **+0.07%** | `[-0.09%, +0.22%]` |
| `ICE / ICE` → `ICE / RCE` | 整网平均吞吐量（DM-RS 误差影响，固定 SRS 为理想） | **-14.02%** | `[-14.74%, -13.30%]` |
| `RCE / ICE` → `RCE / RCE` | 整网平均吞吐量（DM-RS 误差影响，固定 SRS 为真实） | **-13.94%** | `[-14.71%, -13.17%]` |
| 固定 DM-RS `ICE`（SRS 理想 → 真实） | 手机分位数（P5 / P50 / P95） | **-5.48%** / +0.40% / +0.19% | `[-10.66%, -3.00%]` / `[-0.07%, +1.37%]` / `[-0.72%, +0.80%]` |
| 固定 DM-RS `RCE`（SRS 理想 → 真实） | 手机分位数（P5 / P50 / P95） | **-5.23%** / +0.04% / +0.41% | `[-10.36%, +0.66%]` / `[-0.87%, +1.75%]` / `[-0.40%, +1.35%]` |

> [!IMPORTANT]
> **三项核心物理发现（白话总结）**
> 1. **14% 的吞吐量损失几乎全来自解调导频（DM-RS），而不是探路信号（SRS）**：波束域经验贝叶斯去噪把 2,100 部手机的中位 SRS 估计误差（NMSE）从 `-2.35 dB` 压低到了 **`-8.86 dB`**，让 SRS 真实估计对整网平均吞吐量的影响收敛在 `±0.1%` 以内（只让最边缘 5% 手机略降 `~5.2%–5.5%`）；真正拉低约 **`-14.0%`** 整网吞吐量的主要因素是收包时的 DM-RS 信道估计失配。
> 2. **频谱几乎吃满、大部分手机都在"同频拼车"**：四工况下双手机同频配对率达 **`85.91% – 88.09%`**（配对数据包占比 `92.42% – 93.67%`），物理 PRB 频谱利用率达 **`96.69% – 96.84%`**，零吞吐手机数为 `0`。
> 3. **调度预测精准且 100% 符合信息论物理天花板**：接收机匹配预测的加权误差仅 **`2.32 – 2.81 dB`**（比传统单用户预测的 `5.18 – 7.39 dB` 减少一半以上）；全部 **`6,000 / 6,000`** 个运行期抽检点 100% 满足 `接收机和速率 <= 固定预编码容量上界 <= 最优预编码容量上界`。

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
| `ICE / ICE` | 5.676 (`-6.4%`) | 15.901 (`-19.7%`) | 28.161 (`-30.6%`) | **3413.75** (`-22.68%`) | 0 | 9.858% | 777.0k / 225.7k / 15.8k | 6,708 / 6,708 |
| `ICE / RCE` | 3.850 (`+2.4%`) | 13.954 (`-14.1%`) | 26.336 (`-31.4%`) | **2993.27** (`-21.15%`) | 0 | 9.962% | 739.7k / 254.1k / 20.3k | 6,996 / 6,996 |
| `RCE / ICE` | 5.204 (`-9.3%`) | 16.167 (`-18.7%`) | 28.221 (`-30.6%`) | **3425.66** (`-22.39%`) | 0 | 9.852% | 760.7k / 239.8k / 18.7k | 6,774 / 6,774 |
| `RCE / RCE` | 3.466 (`-2.7%`) | 13.956 (`-14.1%`) | 26.210 (`-32.0%`) | **2993.65** (`-21.19%`) | 0 | 9.955% | 721.8k / 267.1k / 22.1k | 6,936 / 6,936 |

> [!IMPORTANT]
> **10 种子（2,100 UE）高保真模式的核心物理结论**
> 1. **从理想理论到真实商用手机的代价稳定在 `21.1% – 22.7%`**：近点峰值（P95）下降 `30.6% – 32.0%`，主要源于双符号导频多占 `7.69%` 的时频资源（`156 → 144 RE/PRB`），以及商用终端只能从离散码本选波束并受单功放限幅约束；但对最弱的边缘手机（P5），双符号导频与线性抗色散干扰估计在 `ICE / RCE` 下反而带来 **`+2.37%` 增益**（`3.760 → 3.850 Mbps`），整体 DM-RS RCE 代价收窄到 **`-12.32% [-12.75%, -11.86%]` / `-12.61% [-12.99%, -12.23%]`**（SRS RCE 整网变化收敛在 `+0.35% / +0.01%`）。
> 2. **3 手机与 4 手机同频拼车充分跑起来且全窗稳定**：在 `RCE / RCE` 下，3 部手机同频共享占比达 **`26.4%`**（`267,105` 个子带时隙）、4 部手机共享占 **`2.2%`**（`22,135` 个子带时隙），并发 UE 发送占比达 `80.07% – 80.30%`，物理 PRB 利用率 `96.83% – 97.23%`；8,400 个手机观测零速率为 `0`，四段 1 s 测量窗首传 BLER 全部贴合 `10%` 目标（`9.81% – 10.01%`，前后半窗吞吐漂移 `<= 0.32%`），全部 **`27,414 / 27,414`** 个抽检点 100% 通过 Weyl/Fan 容量上界核验。
> 3. **实测全量运行效率**：上述完整 **10 种子 × 4 模式（40 轮 × 16,000 时隙）** 在普通 **RTX 4060 Laptop（8 GB）** 上开启 `--parallel-backend process --workers 2` 实测总耗时仅 **`3 小时 44 分钟`（`13,416.7 s`，平均 `22.4 分钟/种子`）**，全程双进程显存稳定在 **`3.77 GB / 8 GB`**（零爆显存、零内存泄漏），相比优化前约 21 小时提速约 **`5.6×`**。

---

## 核心技术能力一览

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>6.7 GHz 城市大阵列精确多径信道</strong><br />
      基于 3GPP TR 38.901 v19.2（7 站 21 小区、ISD = 500 m、环绕拓扑、100 MHz / 273 PRB、TDD <code>DDDSU</code>），逐路径保留空间导向矢量与多普勒/时延相位，冷数据驻留系统内存、CUDA 与 CPU 无缝运行。
    </td>
    <td width="50%" valign="top">
      <strong>物理跳频 SRS 探路 + 3GPP 4T 商用码本</strong><br />
      严格按 TS 38.211 合成 4 端口 Comb-2、5 跳 Zadoff-Chu 探测信号，经波束域经验贝叶斯去噪输出后验信道；支持理想宽带 SVD 与 <strong>TS 38.211 §6.3.1.5 全部 62-TPMI 码本</strong>（含 3 档能力子集与 <code>mode1</code> 单功放限幅）。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>单/双符号 DM-RS + 抗色散线性干扰估计</strong><br />
      支持单符号（156 RE/PRB，≤2 UE）与双符号（<strong>144 RE/PRB 独立实测校准，≤4 UE 同频拼车</strong>）；除经典平坦 <code>flat</code> 残差估计外，提供 <strong><code>linear</code> 频域斜率正交补</strong>估计，将宽带色散下的自信号泄漏中位压低 <code>18.75 dB</code>。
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
      <strong>多进程并行 + 跨工况 SRS 复用 + 断点续跑</strong><br />
      内置 5 套即用预设、<code>--workers 1..4</code> 与 <code>--parallel-backend {auto,process,thread}</code>、同 SRS 工况自动缓存复用（0-ULP 逐比特一致）、三重 SHA-256 校验 <code>--resume</code>，自动产出出版级 CDF 图、CSV、JSON 与 Markdown 报告。
    </td>
  </tr>
</table>

---

## 文档导航与测试

不知道先看哪篇文档？按你的需求对号入座：

<table>
  <tr>
    <td width="50%" valign="top">
      <strong><a href="docs/performance_guide.md">性能优化通俗解读与提速指南</a></strong><br />
      用大白话讲清 ~6.4× 提速与 75% 省显存是怎么做到的、如何验证精度未变，以及不同显卡的推荐运行参数。
    </td>
    <td width="50%" valign="top">
      <strong><a href="docs/architecture.md">系统架构与时序设计</a></strong><br />
      一文看懂一个上行时隙里"探路 → 排班 → 收信 → 记账"四步全流程、CPU/GPU 分工以及每个源码文件的白话职责。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong><a href="docs/api_and_cli.md">CLI &amp; Python API 手册</a></strong><br />
      直接可复制的常用命令速查表、核心开关白话解释、全部命令行参数、Python API 与输出 JSON/CSV 格式说明。
    </td>
    <td width="50%" valign="top">
      <strong><a href="docs/physical_models.md">物理与数学模型说明书</a></strong><br />
      在每一节公式前都配有通俗导读，完整给出 3GPP 6.7 GHz 信道、SRS/DM-RS、色散 <code>R_uu</code>、4T 码本与调度数学推导。
    </td>
  </tr>
</table>

### 仓库概览

| 路径 | 白话职责 |
| :--- | :--- |
| [`run_pusch_sls.py`](run_pusch_sls.py) · [`pyproject.toml`](pyproject.toml) | 命令行主入口、Python 打包配置与 `pusch-sls` 命令注册 |
| [`sls/api.py`](sls/api.py) · [`sls/engine.py`](sls/engine.py) · [`sls/reporting.py`](sls/reporting.py) | 配置预设、多进程/多线程并行调度、端到端主循环、统计分析与自动出图 |
| [`sls/r19_*.py`](sls/) | 无线多径信道、物理 SRS/DM-RS、4T 码本、16D 联合抗干扰接收、软判决 QAM 与 1–4 UE 调度核心 |
| [`sls/data/`](sls/data/) | 5 份链路级 AWGN 实测校准表（`156 RE` 3 份 + `144 RE` 2 份，严格隔离防混用） |
| [`docs/`](docs/) | 提速指南、架构说明、物理模型、CLI/API 手册与项目图表资产（`docs/assets/`） |
| [`tests/`](tests/) | 37 个单元测试与回归测试模块（含 Phase 1/2 CPU & GPU 精度/显存/并行等价性校验） |

<details>
<summary>展开查看完整文件目录（33 个 <code>sls/*.py</code> 源码模块 + 5 份校准表 + 37 个测试模块）</summary>

```text
nr-pusch-sls-sionna/
├── README.md                    # 项目主页、一分钟看懂、提速总结、基准图表与文档导航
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
│   ├── r19_causal_covariance.py # CPU 驻留 256D DFT 因果干扰协方差历史与保对角 PSD 投影
│   ├── r19_mu_irc.py            # 分层 Ledoit-Wolf R_uu（flat / linear 斜率正交补）与联合 MMSE-IRC
│   ├── r19_mu_prediction.py     # CPU 驻留 8 方向选择与多普勒老化接收机匹配 MU 预测（1–4 UE）
│   ├── r19_mu_radio.py          # 多用户物理层收发编排、TS 38.212 端口合法性守卫与 16D 波束投影
│   ├── r19_mu_reference.py      # 零反馈 256R >= 16D Oracle >= ICE 阶梯审计
│   ├── r19_mu_oracle.py         # 零反馈固定/Weyl-Fan 最优预编码器 log-det 容量上界审计
│   ├── r19_receiver.py          # 开环功控、SVD/TPMI 预编码、接收机公共状态与跨工况 SRS 缓存
│   ├── r19_soft_qam.py          # 失配 BICM APP 软判决 QAM 等效 SINR 映射（紧凑活跃区间积分）
│   ├── r19_pf_admission.py      # PF 准入控制、最低 MCS 兜底与单流抢救
│   ├── r19_pair_scheduler.py    # 单符号 DM-RS 1–2 UE 配对 PF 调度与增量刷新
│   ├── r19_fd_occ_scheduler.py  # 双符号 DM-RS 1–4 UE FD-OCC / Rank 3–4 TD-OCC PF 调度器
│   ├── r19_feedback_trace.py    # 预测误差与 OLLA 轨迹诊断
│   └── data/                    # 156-RE 3 份 + 144-RE 2 份（low_mcs_awgn_144 / r19_grant_awgn_144）
├── docs/
│   ├── performance_guide.md     # 性能优化通俗解读、三阶段对比表、精度验证与硬件推荐配置
│   ├── architecture.md          # 系统分层架构、4 步时隙流程、CPU/GPU 分工与模块白话索引
│   ├── physical_models.md       # 带通俗导读的完整物理层、码本、色散 R_uu 与调度数学说明书
│   ├── api_and_cli.md           # 常用命令速查、核心开关白话解释、CLI 参数、API 与输出规范
│   └── assets/                  # hero_banner.svg · architecture_overview.svg · ue_thp_cdf.png · benchmark_dashboard.png · hifi_vs_baseline.png
└── tests/                       # 37 个测试模块（242 passed, 424 subtests passed）
```

</details>

### 运行自动化测试

运行本仓库完整测试套件（共 **242 项用例、424 个子测试**，覆盖物理不变量、3GPP 码本、双符号 DM-RS、色散 `R_uu`、Phase 1 & Phase 2 优化精度/显存守卫、API/CLI、多进程/多线程并发与逐比特等价性）：

```bash
pytest
```
