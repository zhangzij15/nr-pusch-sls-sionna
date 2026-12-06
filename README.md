# nr-pusch-sls-sionna

**5G NR Release 19（6.7 GHz UMa、256R×4T）上行 PUSCH 端到端系统级仿真器（Sionna + PyTorch）**

本项目提供一个轻量、可复现、物理层严格对齐 3GPP Release 19 的上行 PUSCH 系统级仿真框架（SLS），专为研究 **SRS 与 DM-RS 非理想信道估计（RCE vs ICE）**、**16 维波束域多用户联合 MMSE-IRC 接收机**、**失配软判决 QAM 链路抽象** 以及 **因果闭环 MU-MIMO 调度与 OLLA/HARQ** 而构建。

---

## 核心特性

- **6.7 GHz UMa 256R×4T 精确多径信道**：基于 3GPP TR 38.901 v19.2 UMa（7 站 21 扇区、ISD = 500 m、六边形环绕、100 MHz / 273 PRB、30 kHz SCS、TDD `DDDSU`），通过 `R19ExactChannel` 实现可分离空间导向矢量与精确逐路径多普勒/时延相位合成，同时支持 CPU 与 CUDA 加速。
- **物理层 4 端口 Comb-2 跳频 SRS（`pilot_ls`）**：严格按 TS 38.211 合成 5 跳 Zadoff-Chu 序列（含末跳 3-PRB 重叠干扰与相关热噪声），采用时延受限核插值最小二乘 + 零空间干扰探针 + 128 维波束域经验贝叶斯 EM 维纳估计与宽带特征预编码。
- **Type-1 单符号 DM-RS 与 16 维波束域联合 MMSE-IRC**：严格实现 symbol 2、2 无数据 CDM 组、+3.01 dB 功率提升与逐 RE 复相位合成；在局部 3-PRB 窗口构建本小区 4 端口正交补的 **24 自由度分层复数 Ledoit-Wolf `R_uu` 估计**（ICE 与 RCE 共用同一 `R_uu` 流程）及噪声自适应曲率平滑信道估计。
- **失配 BICM APP 软判决 QAM 与整时隙链路抽象**：利用 `soft_decision_sinr`（对齐 Sionna BP `llr_max = 20.0`）精确量化幅度/相位及干扰方差失配损失；按符号 `(3, 7, 11)` 权重 `(5, 4, 4)/13` 进行三时域分层 EESM 聚合、NR Table 1 MCS 0–28（含 BG2/BG1 校准接缝）BLER 查表与 4 进程 Chase HARQ 合并。
- **零信息泄露因果调度与物理不变量校验**：结合 256 维公共 DFT 坐标因果 `R_uu` 历史（80 ms 半衰期）、$J_0^2$ 多普勒老化接收机匹配 MU 预测、单用户/双用户配对 PF 调度与 6 上下文独立 OLLA；运行期零反馈抽检 256R/16D 参考阶梯与 $\log\det$ 容量上界。
- **高易用 CLI / Python API 与原子断点续跑**：内置 4 套开箱即用预设、单模式与 4 条件成对 CSI 扫描、源码与配置双重 SHA-256 指纹校验以及一键输出出版级 ECDF 图、CSV、JSON 与 Markdown 报告。

---

## 仓库结构

```text
nr-pusch-sls-sionna/
├── README.md                  # 项目概览、快速上手与 10 种子基准结果
├── pyproject.toml             # PEP 621 打包配置与 `pusch-sls` CLI 入口
├── run_pusch_sls.py           # 独立命令行仿真入口脚本
├── sls/
│   ├── __init__.py            # 顶层公开 Python API 导出
│   ├── __main__.py            # `python -m sls` 模块入口
│   ├── api.py                 # SimulationConfig / PRESETS / run_simulation / run_csi_sweep / CLI
│   ├── engine.py              # R19 端到端主仿真引擎、信道撒点、代码指纹与断点续跑
│   ├── reporting.py           # 单模式与 4 条件成对自助法统计、ECDF 校验与绘图
│   ├── r19_channel.py         # 6.7 GHz UMa 256R×4T 拓扑与信道构建
│   ├── r19_exact.py           # 精确逐路径可分离波束域 / 逐 RE DM-RS / 全跳 SRS 缩并
│   ├── r19_srs_pilots.py      # TS 38.211 Comb-2 4 端口 5 跳 SRS 序列与滤波器
│   ├── r19_srs.py             # 物理 SRS 探测与 128 维波束域经验贝叶斯估计
│   ├── r19_dmrs.py            # TS 38.211 Type-1 DM-RS Gold+OCC 导频与 3 分层数据网格
│   ├── r19_mu_irc.py          # 24-DoF 分层 Ledoit-Wolf Ruu、自适应平滑与联合 MMSE-IRC
│   ├── r19_mu_radio.py        # 多用户物理层收发编排与 16D 波束投影
│   ├── r19_receiver.py        # 开环功控、热噪声归一化与接收机公共状态
│   ├── r19_soft_qam.py        # 失配 BICM APP 软判决 QAM 等效 SINR 映射
│   ├── r19_link.py            # NR Table 1 TBS、防下溢 EESM 与多码块 BLER
│   ├── r19_low_mcs.py         # MCS 0–2 校准查找与多码块合成
│   ├── pusch_bler_table.py    # Sionna Table 1 + 大码块校准锚点与 BG2/BG1 分界
│   ├── pusch_low_lookup.py    # 底层低 MCS 与 13-PRB 拟合查表辅助
│   ├── r19_causal_covariance.py # 256D DFT 因果干扰协方差历史与保对角 PSD 投影
│   ├── r19_mu_prediction.py   # 8 方向选择与 J0^2 老化接收机匹配 MU 预测
│   ├── r19_pair_scheduler.py  # 单用户 / 双用户配对 PF 调度与重传增量评分
│   ├── r19_pf_admission.py    # PF 准入控制、最低 MCS 兜底与单流抢救
│   ├── r19_mu_reference.py    # 零反馈 256R >= 16D Oracle >= ICE 阶梯审计
│   ├── r19_mu_oracle.py       # 零反馈固定/最优预编码器 log-det 容量上界审计
│   ├── r19_feedback_trace.py  # 预测误差与 OLLA 轨迹诊断
│   ├── link_adapt.py          # 6 上下文独立 OLLA 闭环
│   ├── harq.py                # 4 进程异步 Chase HARQ 状态机
│   ├── traffic.py             # Full-Buffer 与 3GPP FTP3 业务缓存
│   ├── tdd_traffic.py         # DDDSU TDD 帧日历
│   ├── config.py              # 基础网络配置数据类
│   └── data/                  # 链路级 AWGN 校准 JSON（low_mcs / pusch_cb / r19_grant）
├── docs/
│   ├── architecture.md        # 系统分层架构、TDD 时序图与模块职责清单
│   ├── physical_models.md     # 物理层、导频估计、接收机、软判决与调度数学模型
│   ├── api_and_cli.md         # 完整 CLI 参数、PRESETS、Python API 与输出格式手册
│   └── assets/
│       └── ue_thp_cdf.png     # 10 种子 4 条件室外基准实测 CDF 图
└── tests/                     # 物理不变量、链路抽象、API 与端到端回归测试套件
```

---

## 环境安装

- **Python**：`>= 3.10`
- **核心依赖**：`torch >= 2.2`、`sionna >= 2.0`（已在 Sionna 2.2.1 + PyTorch CUDA/CPU 环境完整验证）、`numpy >= 1.26`、`scipy >= 1.11`、`matplotlib >= 3.8`

推荐先按自身硬件安装对应版本的 PyTorch（CPU 或 CUDA），再以可编辑模式安装本项目：

```bash
# 1. 安装项目及核心依赖（如需运行测试与静态检查，使用 .[dev]）
pip install -e ".[dev]"

# 2. 验证安装与预设列表
python -m sls --list-presets
```

---

## 30 秒快速上手

### 命令行（CLI）

```bash
# 快速冒烟运行（1 种子、42 UE、10 预热 + 20 测量时隙，自动选 CUDA 或 CPU）
python run_pusch_sls.py --preset smoke --output results/smoke_demo

# 快速 4 条件成对 CSI 扫描（2 种子、84 UE，生成 4 曲线 CDF 与自助法对比报告）
python run_pusch_sls.py --preset quick --csi-sweep --output results/quick_4mode
```

安装后也可直接使用 `pusch-sls` 或 `python -m sls` 替代 `python run_pusch_sls.py`。

### Python API

```python
from sls import preset_config, run_simulation, run_csi_sweep

# 单模式内存仿真（不写盘）
cfg = preset_config("smoke", srs_csi="rce", dmrs_csi="rce", device="auto")
out = run_simulation(cfg, output_dir=None, verbose=False)
print(f"UE P50 = {out['summary']['quantiles_mbps']['p50']:.3f} Mbps, System = {out['summary']['system_mbps']:.2f} Mbps")

# 4 条件成对 CSI 扫描（自动原子保存种子与生成报告）
sweep_cfg = preset_config("quick", device="auto")
sweep = run_csi_sweep(sweep_cfg, output_dir="results/quick_4mode", resume=True)
```

---

## 10 种子 4 条件基准结果（6.7 GHz UMa 256R×4T 纯室外）

以下结果来自内置 `outdoor_4mode` 基准配置：10 个独立种子（`42..51`），每种子 210 个室外 UE（168 个 `3 km/h` + 42 个 `30 km/h`，每曲线汇总 2,100 个 UE 样本），4 s 预热 + 4 s 测量（`8000 + 8000` slots），$P_0 = -96\ \text{dBm}$、$\alpha = 0.8$、$P_{\max} = 17\ \text{dBm}$，16D 波束域联合 MU-IRC、物理 SRS（`pilot_ls`）、Type-1 原生逐 RE DM-RS（`nr_ls`）、接收机匹配 MU 预测与 MCS 0–28。同一随机种子在四种 CSI 组合下共享完全相同的物理信道撒点。

![SRS 与 DM-RS 四种组合的 UE 上行有效吞吐率 CDF](docs/assets/ue_thp_cdf.png)

### 核心吞吐量与误块率（单位：Mbit/s）

| SRS / DMRS | UE P5 | UE P50 | UE P95 | UE 均值 | 系统均值 | 零吞吐 UE | 首传 BLER | 含重传 BLER |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ICE / ICE` | 6.067 | 19.803 | 40.594 | 21.024 | 4415.06 | 0 | 8.785% | 8.233% |
| `ICE / RCE` | 3.760 | 16.250 | 38.401 | 18.076 | 3795.93 | 0 | 9.184% | 8.977% |
| `RCE / ICE` | 5.735 | 19.883 | 40.670 | 21.018 | 4413.84 | 0 | 8.793% | 8.257% |
| `RCE / RCE` | 3.564 | 16.256 | 38.560 | 18.088 | 3798.53 | 0 | 9.187% | 9.001% |

### 成对系统吞吐量变化（10 种子 4,000 次配对自助法 95% CI）

| 起点（SRS / DMRS） | 终点（SRS / DMRS） | 系统吞吐变化 | 配对 95% 置信区间 |
| --- | --- | --- | --- |
| `ICE / ICE` | `RCE / ICE` | `-0.03%` | `[-0.13%, +0.07%]` |
| `ICE / RCE` | `RCE / RCE` | `+0.07%` | `[-0.09%, +0.22%]` |
| `ICE / ICE` | `ICE / RCE` | `-14.02%` | `[-14.74%, -13.30%]` |
| `RCE / ICE` | `RCE / RCE` | `-13.94%` | `[-14.71%, -13.17%]` |

### 固定 DM-RS 切换 SRS ICE → RCE 的 UE 分位数变化（配对 95% CI）

| 固定 DM-RS | UE P5 变化 | UE P50 变化 | UE P95 变化 |
| --- | --- | --- | --- |
| `ICE` | `-5.48% [-10.66%, -3.00%]` | `+0.40% [-0.07%, +1.37%]` | `+0.19% [-0.72%, +0.80%]` |
| `RCE` | `-5.23% [-10.36%, +0.66%]` | `+0.04% [-0.87%, +1.75%]` | `+0.41% [-0.40%, +1.35%]` |

### 关键物理诊断摘要

- **SRS 经验贝叶斯去噪增益**：物理 SRS 经 128 维波束域经验贝叶斯维纳收缩后，全体 2,100 个 UE 的中位 NMSE 从原始 LS 的 `-2.35 dB` 改善至 **`-8.86 dB`**，使 SRS RCE 对系统均值吞吐影响收敛至 `±0.1%` 量级，损耗主要体现在边缘 UE（P5 约 `-5.2% ~ -5.5%`）；而 DM-RS 导频信道估计失配主导了约 **`-14.0%`** 的系统吞吐损失。
- **MU-MIMO 配对与频谱利用**：四工况下有发送小区-频带-时隙的双 UE 同频配对率达 **`85.91% – 88.09%`**（配对 TB 占比 `92.42% – 93.67%`），物理 PRB 利用率 **`96.69% – 96.84%`**。
- **接收机匹配预测与物理上界校验**：新联合接收机预测加权 MAE 为 **`2.32 – 2.81 dB`**（较传统单用户预测 `5.18 – 7.39 dB` 下降超一半）；全部 **`6,000 / 6,000`** 个抽检多用户授权观测点均严格满足 `接收机和速率 <= 固定预编码器 log-det <= 最优预编码器 log-det` 容量上界。

### 一键复现完整 10 种子 4 条件基准

```bash
python run_pusch_sls.py --preset outdoor_4mode --csi-sweep --device cuda:0 --output results/outdoor_4mode_full --resume
```

---

## 文档与测试

- **系统架构与时序设计**：[docs/architecture.md](docs/architecture.md)
- **物理层与系统级数学模型**：[docs/physical_models.md](docs/physical_models.md)
- **CLI、内置预设与 Python API 参考**：[docs/api_and_cli.md](docs/api_and_cli.md)

运行测试套件（推荐关闭字节码缓存以保持工作树整洁）：

```bash
pytest
```
