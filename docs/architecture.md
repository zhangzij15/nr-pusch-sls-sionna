[← 返回首页](../README.md) · **系统架构** · [物理模型](physical_models.md) · [CLI & API](api_and_cli.md)

# 系统架构与模块设计（5 分钟看懂全局）

本文面向无线新手与仿真开发者，用 5 分钟带你走通 `nr-pusch-sls-sionna` 的内部运转逻辑：从每半毫秒一次的 **TDD `DDDSU` 四步上行流水线**、**五层解耦架构**与**防泄露因果铁律**，一路落到 **35 个核心源码文件的白话索引**、**二次开发入口**及**公平复现机制**。

**目录**：[1. 一句话看懂整个系统](#1-一句话看懂整个系统) · [2. 上行时隙里的 4 步流水线](#2-上行时隙里的-4-步流水线) · [3. 系统数据流与五层模块架构](#3-系统数据流与五层模块架构) · [4. 严防“偷看答案”的三大因果铁律](#4-严防偷看答案的三大因果铁律) · [5. 代码模块地图（文件与白话职责）](#5-代码模块地图文件与白话职责) · [6. 常见定制与二次开发指南](#6-常见定制与二次开发指南) · [7. 公平复现与断点续跑机制](#7-公平复现与断点续跑机制)

> [!TIP]
> **按需阅读路线（无需从头逐字读完）**
> - **3 分钟快速概览**：[§1 一句话看懂整个系统](#1-一句话看懂整个系统) → [§2 上行时隙里的 4 步流水线](#2-上行时隙里的-4-步流水线)
> - **因果审计与公平复现核查**：[§4 严防“偷看答案”的三大因果铁律](#4-严防偷看答案的三大因果铁律) → [§7 公平复现与断点续跑机制](#7-公平复现与断点续跑机制)
> - **源码定位与二次开发**：[§3 系统数据流与五层模块架构](#3-系统数据流与五层模块架构) → [§5 代码模块地图](#5-代码模块地图文件与白话职责) → [§6 常见定制与二次开发指南](#6-常见定制与二次开发指南)

---

## 1. 一句话看懂整个系统

`nr-pusch-sls-sionna` 是一个 **5G NR Rel-19 上行 PUSCH“虚拟城市网络”系统级仿真器**：它在 6.7 GHz 城市宏蜂窝（UMa）中按每半毫秒（1 个时隙）真实模拟信号的多径传播、手机探路、基站排班、多天线联合抗干扰接收与出错重传。

- **网络规模与阵列配置**：7 座基站、21 个扇区（每扇区可选 `32R / 64R / 128R / 256R` 双极化接收阵列，100 MHz / 273 PRB 带宽划分为 5 个调度子带 `(65, 65, 65, 65, 13)`）与最多 210 部 4 天线手机（`4T`）。
- **核心评估目标**：在完全相同的物理信道上，公平测出**理想信道估计（ICE，基站直接知道完美信道）**与**真实导频估计（RCE，基站只能靠真实导频去猜信道）**之间的吞吐量差距；同时支持从经典理论基线（宽带 SVD + 单符号 DM-RS）一键切换到贴近商用终端的高保真模式（3GPP 4T 62-TPMI 码本 `mode1` + 双符号 DM-RS + 抗色散 `linear` 干扰估计）。
- **计算后端**：底层张量计算原生支持 NVIDIA CUDA GPU 加速，同时完整兼容纯 CPU 环境。

<p align="center">
  <img src="assets/simulation_scenario.png" alt="5G NR Rel-19 上行多站多用户仿真场景示意图" width="100%" /><br />
  <em>图 1：多站多用户仿真场景与信号/干扰结构总览 — 7 站 21 扇区六边形环绕拓扑中同时建模目标上行 MU-MIMO 波束、站内同扇区复用干扰、站内异扇区泄漏与站外跨站同频干扰。</em>
</p>

### 建模范围与抽象边界

为了在系统级吞吐评估中兼顾**物理真实度**与**计算效率**，平台明确划分了“显式建模”“实测校准抽象”与“范围之外”三类边界：

| 层次 | 覆盖内容 |
| :--- | :--- |
| **精确显式建模**（逐路径 / 逐 RE / 逐时隙） | 6.7 GHz UMa 7 站 21 扇区六边形环绕拓扑与 Sionna TR 38.901 多径射线信道；Comb-2 4 端口 5 跳 SRS（含边缘 3-PRB 交叠噪声）与单/双符号 Type-1 DM-RS；3GPP 4T 62-TPMI 码本与 `mode1` 单功放约束；16 维波束域联合 MMSE-IRC 与 `flat`/`linear` 残差 `R_uu`；因果干扰账本、1–4 UE 比例公平调度、6/7 上下文 OLLA、4 进程异步 Chase HARQ 及 Full-Buffer / FTP3 业务队列。 |
| **实测校准抽象**（高保真链路层提速） | LDPC 传输块译码采用“失配 APP 软判决 QAM → 3 时域分层 EESM → AWGN 实测校准表（`sls/data/*.json`）”求取 BLER，替代逐比特迭代译码；`32R–256R` 阵列经 2D DFT 压缩至 16 维波束空间并由每 160 时隙的只读反事实审计校验压缩损耗。 |
| **非本仿真建模范围**（显式跳过） | 下行时隙 `D`（`slot % 5 ∈ {0, 1, 2}`）的 PDSCH/PDCCH 传输与控制信道反馈误码（ACK/NACK 建模为 2 个上行时隙的确定性时延回执）；高层协议栈（RLC / PDCP / RRC 切换与控制面开销）；模拟射频硬件非理想损伤（如相位噪声与功放非线性互调）。 |

---

## 2. 上行时隙里的 4 步流水线

现实中的 5G 网络按固定的上下行节拍运转。本仿真器采用经典的 **TDD `DDDSU` 5 时隙循环**（`30 kHz` 子载波间隔，每时隙 `0.5 ms`，每周期 `2.5 ms`）：

| 时隙类型 | 槽位规则 | 在本上行仿真中的作用 |
| :--- | :--- | :--- |
| **`D`（下行时隙）** | `slot % 5 ∈ {0, 1, 2}` | 跳过下行传输，仅按日历推进上行业务到达时钟（如 FTP3 文件到达）。 |
| **`S`（特殊时隙）** | `slot % 5 == 3` | 末符号（符号 13）用于手机定期发射 **SRS 探路信号**。 |
| **`U`（上行时隙）** | `slot % 5 == 4` | 完成完整上行闭环：**冻结历史 → 排班选 MCS → 联合收信拆包 → 记账、重传与写回历史**。 |

把每一次上行数据上传拆开看，就是一条首尾相接的 **4 步流水线**：

### 第 1 步：探路（SRS 信道探测 · 特殊时隙 `S`）
- **干了什么**：手机在特殊时隙 `S` 的最后一个符号发出已知的“探路信号”（Comb-2 4 端口 5 跳 SRS），基站借此摸清每部手机的来波方向、信号强度，以及最适合同时发几层数据（1–4 层，即空间秩 Rank）。
- **关键机制**：基站先做波束域经验贝叶斯去噪并算出预编码；为贴合真实硬件处理时延，这份探路报告会进入延迟发布队列，**至少等待 6 个时隙**后调度器才可见（例如 `S3` 测完，最早给 `U9` 排班使用）。

### 第 2 步：排班（MU-MIMO 调度与外环选速 · 上行时隙 `U` 调度前）
- **干了什么**：进入上行时隙 `U` 后，基站先冻结“历史干扰账本”并发布已到期的探路报告，再按**比例公平（PF）**原则把 5 个调度子带分给全扇区手机，同时决定是否多部手机同频共享以及每部手机的编码速率（MCS 0–28）。
- **关键机制**：
  - **多用户共享**：单符号 DM-RS 最多 **2 部手机**同频配对；双符号 FD-OCC DM-RS 最多 **4 部手机**正交共享（含 3+1 层共享、末 5 人 `3+2` 防孤立拆批与 `(1, 1)` 互补梳齿分配）。
  - **速率与重传协同**：结合多普勒信道老化（$`J_0^2`$）预测各种组合的 SINR，叠加 **6/7 上下文外环余量（OLLA）**（单符号 6 上下文 `solo1..4` / `mu1` / `mu2`，双符号增加 `mu3`），并优先为到期的 HARQ 重传预留资源。

### 第 3 步：收信拆包（16 维波束域联合接收 · 上行时隙 `U` 物理接收）
- **干了什么**：手机按排班把业务数据和“解调参考信号（DM-RS）”一起发向基站。基站实时估出目标手机信道和周边小区干扰形态，把混在同一频段的多路信号干净拆开，并算出本次传输的误块率（BLER）。
- **关键机制**：基站按历史探路选出 **8 个最佳角度 × 2 个极化 = 16 维波束空间**，用局部 3-PRB 导频估出信道与干扰协方差 `R_uu`（支持 `flat` / `linear`），执行**联合 MMSE-IRC 均衡**；再经失配软判决 QAM 映射与 3 时域分层 EESM 汇总，查校准表得到真实 BLER。

### 第 4 步：记账与重传（HARQ 与反馈闭环 · 上行时隙 `U` 解码后）
- **干了什么**：按 BLER 掷骰判定每个数据包是否收对——收对了把有效比特计入吞吐量，收错了送入重传队列，同时把结果写回账本，为未来时隙提供参考。
- **关键机制**：
  - **4 进程异步 Chase HARQ**：失败的数据包保留软信息，下次重传时按频段/层/3 时域分层叠加能量，提高重传成功率。
  - **延迟闭环更新**：ACK/NACK 回执延迟 **2 个上行时隙**后更新 OLLA 余量；本时隙实测外部干扰 `R_uu - I` 仅在解调全部完成后才写回历史干扰账本。

---

## 3. 系统数据流与五层模块架构

对每一个随机种子，仿真器只搭建一次三维城市网络与多径射线信道，随后在 `DDDSU` 日历驱动下逐时隙循环推进上述 4 步闭环：

```mermaid
flowchart TD
    subgraph INIT["初始化（每个随机种子只建一次）"]
        DROP["搭建 7 站 21 扇区与多径射线信道（Sionna TR 38.901）"]
        ASSOC["完成最强参考功率小区关联、定时提前与开环功控初始化"]
        DROP --> ASSOC
    end

    subgraph S1["第 1 步：探路（特殊时隙 S）"]
        SRS_RX["5 跳 Comb-2 4 端口 SRS 导频观测与波束域去噪估计"]
        SRS_Q["延迟发布队列（至少间隔 6 时隙后调度器才可见）"]
        SRS_RX --> SRS_Q
    end

    subgraph S2["第 2 步：排班（上行时隙 U · 调度前）"]
        COV_SNAP["冻结全阵列历史干扰账本，提取候选 16×16 干扰协方差"]
        PRED["结合多普勒老化预测单用户（1–4 层）与多用户共享 SINR"]
        SCH["比例公平排班（1–4 UE 共享）+ 6/7 上下文 OLLA 选 MCS + 预留重传"]
        COV_SNAP --> PRED
        SRS_Q --> PRED
        PRED --> SCH
    end

    subgraph S3["第 3 步：收信拆包（上行时隙 U · 物理接收）"]
        PHY["精确逐路径射线合成与 16 维波束域投影"]
        IRC["局部 3-PRB DM-RS 信道估计 + 分层 Ruu 估计 + 联合 MMSE-IRC"]
        SOFT["失配软判决 QAM 映射 → 3 分层 EESM 有效 SINR → 误块率 BLER"]
        SCH --> PHY
        ASSOC -. "提供物理信道与功控" .-> PHY
        PHY --> IRC --> SOFT
    end

    subgraph S4["第 4 步：记账与重传（上行时隙 U · 解码后）"]
        HARQ["判定成功计入吞吐量 / 失败进 4 进程 Chase HARQ 重传队列"]
        OLLA["延迟 2 个上行时隙回报 ACK/NACK 更新 OLLA 余量"]
        UPD["将本时隙实测干扰写回历史干扰账本"]
        AUDIT["只读体检：每 160 时隙做反事实物理边界校验（绝不回流）"]
        SOFT --> HARQ
        HARQ --> OLLA
        OLLA -. "影响未来排班" .-> SCH
        IRC -. "仅解码后写入" .-> UPD
        UPD -. "供未来时隙参考" .-> COV_SNAP
        IRC -. "零反馈抽检" .-> AUDIT
    end

    ASSOC -. "提供物理信道与功控" .-> SRS_RX
```

为了把这套物理与调度闭环清晰地落到代码里，仓库采用了**五层解耦架构**（下图左）：自上而下分别是 **Tier 5 入口与报告**、**Tier 4 因果状态与 MAC 闭环**、**Tier 3 导频估计与联合接收**、**Tier 2 精确射线信道与 3GPP 导频**，以及挂载在侧路的 **Tier 1 零反馈物理体检**；右侧则是与之严格对应的 `DDDSU` 因果执行时序。

<p align="center">
  <img src="assets/architecture_overview.svg" alt="五层解耦架构与 TDD DDDSU 因果流水线" width="100%" /><br />
  <em>图 2：五层解耦架构总览（左）与 TDD <code>DDDSU</code> 因果时隙执行流水线（右）。</em>
</p>

<details>
<summary>展开查看单时隙严格因果时序图（TDD DDDSU 模块逐步交互）</summary>

```mermaid
sequenceDiagram
    participant CLK as Radio Calendar · DDDSU
    participant SRS as r19_srs · SRS 探路
    participant COV as CausalMuCovariance · 历史干扰账本
    participant PRED as MatchedPrediction · 多用户预测
    participant SCH as Scheduler + HARQ/OLLA · 排班与重传
    participant PHY as MU-IRC + BandLink · 物理接收
    participant AUD as Counterfactual Audits · 只读校验

    Note over CLK,SRS: 特殊时隙 S（slot % 5 == 3，符号 13）
    CLK->>SRS: 触发错峰 5 跳 Comb-2 4 端口 SRS 探路
    SRS-->>SRS: 全跳 LS + 波束经验贝叶斯估计 + 预编码器
    SRS->>SRS: 进入延迟发布队列（release_slot >= slot + 6）

    Note over CLK,AUD: 上行时隙 U（slot % 5 == 4）
    CLK->>COV: snapshot(slot) 冻结历史干扰（严格要求 slot > 上次观测）
    SRS->>PRED: publish() 发布已到期的探路报告
    CLK->>PRED: advance(slot) 按 J0^2 量化表计算信道多普勒老化
    PRED->>SCH: 评估单用户（Rank 1..4）与多用户共享（1..4 UE）预测 SINR
    SCH->>SCH: 先预留到期 HARQ 重传，再贪心 PF 排班并结合 6/7 上下文 OLLA 选 MCS
    SCH->>PHY: 下发本时隙排班授权（频段、层数、MCS、DM-RS 端口）
    PHY->>PHY: 16 维波束域 + 逐 RE DM-RS 合成 + 分层 Ledoit-Wolf Ruu + 联合 MMSE-IRC
    PHY->>PHY: 3 时域分层数据接收 → 软判决等效 SINR → EESM → BLER 与 Chase 合并
    PHY->>SCH: 回报 ACK/NACK（2 个上行时隙后生效）
    PHY->>COV: observe(slot, Ruu_hat - I)（仅在 PUSCH 解码后写入）
    opt 每 160 时隙抽检一次（slot % 160 == 4）
        PHY-->>AUD: 对照全阵列与 16 维接收结果并检查容量上界（零反馈）
    end
```

</details>

---

## 4. 严防“偷看答案”的三大因果铁律

系统级仿真最容易踩的坑，是不小心把“未来时刻的干扰”或“上帝视角的真实信道”混进调度决策，导致吞吐量虚高。本平台在代码架构层面写死了三条不可违背的红线：

> [!IMPORTANT]
> **三大零泄露因果铁律（运行期代码强制校验）**
> 1. **探路报告必须延迟发布**：手机在特殊时隙 `S` 发出的 SRS 探测结果，至少延迟 **6 个时隙** 后才向调度器公开（如 `S3` 探测最早供 `U9` 排班），调度器永远拿不到当前时隙的真实无线信道。
> 2. **干扰账本严格先冻结、后写入**：排班前先冻结历史干扰状态并校验时隙严格递增；当前上行时隙实测到的外部干扰 `R_uu - I`，只能在 PUSCH 数据解调全部完成后才写回历史。
> 3. **物理边界体检完全只读**：反事实校验每隔 160 个时隙给接收机做一次“开卷体检”（验证性能不超过理论容量上限），但其结果**绝不回流**到调度器、预编码器或 OLLA 状态机。

| 因果铁律 | 代码强制防线位置 | 运行期保障机制 |
| :--- | :--- | :--- |
| **SRS 延迟发布（≥ 6 时隙）** | [`sls/r19_receiver.py`](../sls/r19_receiver.py) | `pilot_ls` 模式下强制校验 `delay >= 6` 且探测落在 `S` 时隙（`slot % 5 == 3`），仅在 `next_sound + delay <= calendar_slot` 时才发布给预测器。 |
| **干扰先冻结、解码后写回** | [`sls/r19_causal_covariance.py`](../sls/r19_causal_covariance.py) | `snapshot(slot)` 强制检查读取时隙严格晚于上次观测（否则抛 `ValueError`）；`observe(slot, ...)` 仅在 PUSCH 解调结束后单调递增写入。 |
| **只读反事实体检（零反馈）** | [`sls/r19_mu_radio.py`](../sls/r19_mu_radio.py) · [`sls/r19_mu_reference.py`](../sls/r19_mu_reference.py) · [`sls/r19_mu_oracle.py`](../sls/r19_mu_oracle.py) | 仅在 `slot % 160 == 4` 且存在多用户共享授权时旁路采样，校验“全阵列 ≥ 16D Oracle ≥ ICE”与理论容量上界，结果只进诊断日志。 |

---

## 5. 代码模块地图（文件与白话职责）

整个仓库的核心代码由 **35 个 `sls/` Python 模块**、**1 个根目录启动脚本**（[`run_pusch_sls.py`](../run_pusch_sls.py)）、**2 个独立工具脚本**（[`tools/calibrate_r19_edge_bler.py`](../tools/calibrate_r19_edge_bler.py) 与 [`tools/run_r19_ftp3_study.py`](../tools/run_r19_ftp3_study.py)）以及 **4 份实测误块率校准表**（`sls/data/*.json`）构成。下表按职责分组，每行用一句白话说明文件用途：

### 5.1 入口、并发编排与自动出报告（1 个根脚本 + 6 个 `sls/` 文件）

| 文件 | 一句话白话职责 |
| :--- | :--- |
| [`run_pusch_sls.py`](../run_pusch_sls.py) | 根目录命令行启动脚本，把终端命令转交给统一 CLI 入口。 |
| [`sls/__main__.py`](../sls/__main__.py) | 支持直接通过 `python -m sls ...` 启动命令行仿真。 |
| [`sls/__init__.py`](../sls/__init__.py) | 顶层包门面，统一导出常用配置类、运行函数、报告与码本工具。 |
| [`sls/api.py`](../sls/api.py) | 负责配置校验（`SimulationConfig`）、5 套内置预设、CLI 参数解析、多任务并发编排及同 SRS 工况的探路缓存复用。 |
| [`sls/engine.py`](../sls/engine.py) | 主仿真发动机：串联每颗随机种子的信道生成、逐时隙推进、6/7 上下文 OLLA（单符号 `solo1..4`/`mu1`/`mu2`，双符号增加 `mu3`）、代码版本指纹与断点续跑校验。 |
| [`sls/result_io.py`](../sls/result_io.py) | 校验结果文件格式、隔离参数不同的实验目录，并在文件原子替换失败时按逆序恢复旧文件。 |
| [`sls/reporting.py`](../sls/reporting.py) | 汇总吞吐量分位数、做 4 模式配对自助法置信区间检验、导出 CSV/JSON 并自动绘制 CDF 曲线图。 |

### 5.2 物理信道、无线网络与 3GPP 标准导频/码本（8 个 `sls/` 文件）

| 文件 | 一句话白话职责 |
| :--- | :--- |
| [`sls/config.py`](../sls/config.py) | 存放基站数量、带宽、功控、子带划分等全网基础物理常量与配置结构体。 |
| [`sls/r19_array.py`](../sls/r19_array.py) | 按每扇区接收端口数（`32R / 64R / 128R / 256R`）选择双极化阵面，校验仿真配置与报告中的阵面一致性。 |
| [`sls/r19_channel.py`](../sls/r19_channel.py) | 基于 Sionna 搭建 6.7 GHz UMa 7 站 21 扇区网络，完成小区关联、定时提前与 4 组近似信道构建。 |
| [`sls/r19_exact.py`](../sls/r19_exact.py) | 精确逐路径信道引擎：按可分离射线结构存储多径参数，按需合成逐 RE 波束域 DM-RS 与全跳 SRS 信号。 |
| [`sls/r19_dmrs.py`](../sls/r19_dmrs.py) | 按 3GPP TS 38.211 生成单/双符号 Type-1 DM-RS 导频序列、+3 dB 功率提升与 3 时域分层网格。 |
| [`sls/r19_srs_pilots.py`](../sls/r19_srs_pilots.py) | 按 3GPP TS 38.211 排布 Comb-2 4 端口 5 跳 SRS 探路信号，并提供时延插值滤波器与重叠噪声建模。 |
| [`sls/r19_ul_codebook.py`](../sls/r19_ul_codebook.py) | 完整实现 3GPP TS 38.211 4 端口 62 档上行码本（TPMI）及商用终端单功放功率约束（`mode1`）。 |
| [`sls/r19_enhanced_mu_policy.py`](../sls/r19_enhanced_mu_policy.py) | 面向 Rel-18/19 增强型 Type-2 DM-RS（最多 6 部手机 / 24 端口）的独立控制信令端口分配与校验工具（非主流程运行期依赖）。 |

### 5.3 导频估计、抗干扰接收与链路译码查表（9 个 `sls/` 文件 + 4 份校准表）

| 文件 | 一句话白话职责 |
| :--- | :--- |
| [`sls/r19_srs.py`](../sls/r19_srs.py) | 负责手机定期发 SRS 探路，用波束域经验贝叶斯方法去噪估计信道，并算出每部手机的发信预编码。 |
| [`sls/r19_mu_radio.py`](../sls/r19_mu_radio.py) | 整时隙物理层总管：组装同频共享手机与邻区干扰，投影到 16 维波束空间后交给接收机解调，并定时触发只读审计。 |
| [`sls/r19_mu_irc.py`](../sls/r19_mu_irc.py) | 接收机核心：用局部 3-PRB 导频估出信道与外部干扰协方差（支持 `flat` / `linear`），求解联合 MMSE-IRC 权重与后验 SINR。 |
| [`sls/r19_receiver.py`](../sls/r19_receiver.py) | 负责开环发射功控、热噪声归一化、SVD/码本预编码切换、SRS 延迟发布队列以及同 SRS 工况的报告缓存复用。 |
| [`sls/r19_soft_qam.py`](../sls/r19_soft_qam.py) | 软判决解调翻译器：把信道估计误差导致的星座点失配损失，准确折算为对标 Sionna 译码器的等效 SINR。 |
| [`sls/r19_link.py`](../sls/r19_link.py) | 链路层抽象（`BandLink`）：计算传输块大小（区分 156 / 144 RE/PRB）、用 EESM 汇总整段带宽 SINR 并查出 BLER 与推荐 MCS。 |
| [`sls/r19_low_mcs.py`](../sls/r19_low_mcs.py) | 加载极低速率档位（MCS 0–2）在 156 与 144 RE/PRB 下的实测校准表，避免弱信号区误块率算偏。 |
| [`sls/pusch_bler_table.py`](../sls/pusch_bler_table.py) | 整合 Sionna 5G 码表与大码块校准锚点，区分短码（BG2）与长码（BG1）并处理高信噪比尾部外推。 |
| [`sls/pusch_low_lookup.py`](../sls/pusch_low_lookup.py) | 按有效资源数与空间层数选取码块或传输块的实测误块率曲线。 |
| `sls/data/*.json` | 4 份实测 AWGN 校准表：[13-PRB 单/双符号多秩上行授权与留出 CRC 表](../sls/data/r19_edge_awgn.json)、单/双符号低阶 MCS 表（[`low_mcs_awgn.json`](../sls/data/low_mcs_awgn.json) · [`low_mcs_awgn_144.json`](../sls/data/low_mcs_awgn_144.json)）及通用大码块锚点表（[`pusch_cb_awgn.json`](../sls/data/pusch_cb_awgn.json)）。 |

### 5.4 因果干扰记忆、排班调度、重传与业务流量（9 个 `sls/` 文件）

| 文件 | 一句话白话职责 |
| :--- | :--- |
| [`sls/r19_causal_covariance.py`](../sls/r19_causal_covariance.py) | 维护各扇区全阵列公共波束下的“历史干扰账本”，冻结查询并双精度求解候选 16×16 预测干扰协方差。 |
| [`sls/r19_mu_prediction.py`](../sls/r19_mu_prediction.py) | 调度前的多用户预测器：挑出 8 个最佳接收方向，结合多普勒老化（$`J_0^2`$）和估计误差预测各候选组合的 SINR。 |
| [`sls/r19_pair_scheduler.py`](../sls/r19_pair_scheduler.py) | 单符号 DM-RS 排班调度器：先预留到期重传，再按比例公平贪心选出单发或最多 2 部手机配对方案。 |
| [`sls/r19_fd_occ_scheduler.py`](../sls/r19_fd_occ_scheduler.py) | 双符号 DM-RS 排班调度器：利用正交导频支持单频段最多 4 部手机共享（含 3+1 层共享、末 5 人 `3+2` 防孤立拆批与 `(1, 1)` 互补梳齿分配）。 |
| [`sls/r19_pf_admission.py`](../sls/r19_pf_admission.py) | 调度准入“安检门”：筛掉不达标的高阶候选，靠周期兜底探针防止边缘手机饿死，必要时触发单流抢救（`rank1_rescue`）。 |
| [`sls/link_adapt.py`](../sls/link_adapt.py) | 基础单上下文 `OuterLoop`、上行链路自适应（`LinkAdapter`）与误块率查表封装（实际 6/7 上下文 OLLA 状态机位于 [`sls/engine.py`](../sls/engine.py)）。 |
| [`sls/harq.py`](../sls/harq.py) | 4 进程异步重传管理员：追踪每个失败传输块，重传时按频段/层/3 时域分层叠加能量（Chase 合并）。 |
| [`sls/traffic.py`](../sls/traffic.py) | 模拟手机待发数据缓存：支持满载极限压测的 Full-Buffer，以及 3GPP FTP Model 3 突发文件上传业务（严格比特守恒）。 |
| [`sls/tdd_traffic.py`](../sls/tdd_traffic.py) | 管理 `DDDSU` 上下行日历与业务到达时钟，确保全网 21 个扇区步调严格同步。 |

### 5.5 零反馈物理体检与运行期诊断（3 个 `sls/` 文件）

| 文件 | 一句话白话职责 |
| :--- | :--- |
| [`sls/r19_mu_reference.py`](../sls/r19_mu_reference.py) | 只读阶梯体检：定期核对“全阵列理想上限 ≥ 16 维波束域理想参考 ≥ 16 维 ICE”，验证波束压缩无异常。 |
| [`sls/r19_mu_oracle.py`](../sls/r19_mu_oracle.py) | 只读容量体检：定期核对实际接收速率不超过理论 $`\log\det`$ 容量上界，并校验预编码矩阵合法性。 |
| [`sls/r19_feedback_trace.py`](../sls/r19_feedback_trace.py) | 运行期“黑匣子”：记录预测 SINR 偏差、OLLA 余量轨迹与配对比例，便于事后定位调度与估计表现。 |

### 5.6 独立标定与专题研究脚本（2 个 `tools/` 脚本）

| 文件 | 一句话白话职责 |
| :--- | :--- |
| [`tools/calibrate_r19_edge_bler.py`](../tools/calibrate_r19_edge_bler.py) | 13-PRB 单/双符号多秩 AWGN 传输块实测标定脚本，生成并留出验证 [`sls/data/r19_edge_awgn.json`](../sls/data/r19_edge_awgn.json)。 |
| [`tools/run_r19_ftp3_study.py`](../tools/run_r19_ftp3_study.py) | 面向 6.7 GHz UMa 256R×4T 高保真模式的 6 组 3GPP FTP Model 3 突发业务 + Full-Buffer 同撒点配对研究脚本（20 s 稳态测量、排空随访窗、`UPT`/时延与 PRB/MU 资源利用率统计，支持 `--replot-only` 离线重绘）。 |

<details>
<summary>展开查看五层模块依赖关系图（与图 2 五层架构一一对应）</summary>

```mermaid
flowchart TD
    subgraph L5["Tier 5 · 入口、并发编排与报告层"]
        CLI["run_pusch_sls.py / sls.__main__ / tools/run_r19_ftp3_study.py"]
        API["sls/api.py（SimulationConfig / PRESETS / 并发编排）"]
        ENG["sls/engine.py（simulate / 6/7 上下文 OLLA / 断点续跑）"]
        RPT["sls/reporting.py / sls/result_io.py（ECDF / 配对自助法 / 原子落盘）"]
    end

    subgraph L4["Tier 4 · 因果状态、预测与 MAC 闭环层"]
        TDD["tdd_traffic.py / traffic.py / config.py（DDDSU / 业务缓存）"]
        COV["r19_causal_covariance.py（全阵列因果干扰账本与白化）"]
        PRED["r19_mu_prediction.py（多用户 SINR 预测与多普勒老化）"]
        SCHED["r19_pair_scheduler.py / r19_fd_occ_scheduler.py / r19_pf_admission.py"]
        OLLA["engine.py（6/7 上下文 OLLA）/ link_adapt.py / harq.py（Chase HARQ）"]
    end

    subgraph L3["Tier 3 · 导频估计、联合接收与链路抽象层"]
        SRS["r19_srs.py（SRS 探路估计与预编码）"]
        RX["r19_mu_radio.py / r19_mu_irc.py / r19_receiver.py（16D 联合 MMSE-IRC）"]
        SOFT["r19_soft_qam.py（失配 BICM APP 软判决 QAM）"]
        LINK["r19_link.py / r19_low_mcs.py / pusch_bler_table.py / pusch_low_lookup.py"]
        DATA["sls/data/*.json（4 份 MCS 0–28 校准真值表）"]
    end

    subgraph L2["Tier 2 · 物理信道与 3GPP 标准导频/码本层"]
        CH["r19_channel.py / r19_exact.py / r19_array.py（6.7 GHz UMa 32R–256R × 4T）"]
        DMRS["r19_dmrs.py（TS 38.211/212 Type-1 单/双符号 DM-RS）"]
        SRSP["r19_srs_pilots.py / r19_ul_codebook.py（SRS 导频与 4T TPMI 码本）"]
        EMUP["r19_enhanced_mu_policy.py（独立 Rel-18/19 Type-2 端口工具，非运行期依赖）"]
    end

    subgraph L1["Tier 1 · 零反馈物理体检与诊断层（只读侧路）"]
        REF["r19_mu_reference.py（全阵列 ≥ 16D Oracle ≥ ICE）"]
        ORA["r19_mu_oracle.py（速率 ≤ 固定预编码 ≤ 最优容量上界）"]
        TRC["r19_feedback_trace.py（SINR 偏差与 OLLA 轨迹）"]
    end

    CLI --> API --> ENG
    ENG --> RPT
    ENG --> TDD
    ENG --> CH
    CH --> SRS
    SRSP --> SRS
    SRS --> PRED
    COV --> PRED
    PRED --> SCHED
    OLLA --> SCHED
    TDD --> SCHED
    SCHED --> RX
    CH --> RX
    DMRS --> RX
    SRSP --> RX
    RX --> SOFT --> LINK
    DATA --> LINK
    LINK --> OLLA
    RX --> COV
    RX -. "零反馈体检" .-> REF
    RX -. "零反馈体检" .-> ORA
    LINK -. "诊断轨迹" .-> TRC
```

</details>

---

## 6. 常见定制与二次开发指南

如果你想基于本仿真器开展自己的算法实验或参数扫描，可以按需求直接定位入口，无需通读全部代码：

| 你想做什么定制？ | 优先查看的文件 / 入口 | 改法与注意事项 |
| :--- | :--- | :--- |
| **调网络规模、阵列、功控、导频、码本或预设** | [`sls/api.py`](../sls/api.py)（`SimulationConfig` / `PRESETS`）· [CLI & API 手册](api_and_cli.md) | 无需改源码，直接通过命令行参数或 `preset_config(...)` 覆盖配置即可。 |
| **替换或改进调度器、配对与准入策略** | [`sls/r19_pair_scheduler.py`](../sls/r19_pair_scheduler.py) · [`sls/r19_fd_occ_scheduler.py`](../sls/r19_fd_occ_scheduler.py) · [`sls/r19_pf_admission.py`](../sls/r19_pf_admission.py) | 调度器只能读取 `MatchedPrediction` 与冻结后的 `CausalMuCovariance`，严禁直接访问真实信道。 |
| **修改信道估计、干扰协方差或接收机算法** | [`sls/r19_srs.py`](../sls/r19_srs.py) · [`sls/r19_mu_irc.py`](../sls/r19_mu_irc.py) · [`sls/r19_mu_radio.py`](../sls/r19_mu_radio.py) | 若调整 `R_uu` 或联合均衡形式，建议同步核对 [`r19_mu_prediction.py`](../sls/r19_mu_prediction.py) 的预测一致性，并观察运行期容量上界审计是否全通过。 |
| **接入自定义上行码本或预编码算法** | [`sls/r19_ul_codebook.py`](../sls/r19_ul_codebook.py) · [`sls/r19_receiver.py`](../sls/r19_receiver.py) | 新预编码矩阵需满足端口功率与半酉（或合法功率缩放）约束，确保通过 `check_mu_oracle` 校验。 |
| **更换链路级 BLER 校准表或重做 AWGN 标定** | [`sls/r19_link.py`](../sls/r19_link.py) · `sls/data/*.json` · [`tools/calibrate_r19_edge_bler.py`](../tools/calibrate_r19_edge_bler.py) | 单符号（156 RE/PRB）与双符号（144 RE/PRB）查找表严格分开维护；改动校准表后旧缓存会自动失效重算。 |
| **扩展上行业务模型或做 FTP Model 3 负载扫描** | [`sls/traffic.py`](../sls/traffic.py) · [`sls/tdd_traffic.py`](../sls/tdd_traffic.py) · [`tools/run_r19_ftp3_study.py`](../tools/run_r19_ftp3_study.py) | 新增业务源需与 `HarqManager` 严格保持“载荷预留 → ACK 确认交付 / HARQ 耗尽释放”的比特守恒；批量配对扫测多组 `(file_bytes, λ)` 突发业务可直接基于 `tools/run_r19_ftp3_study.py` 扩展。 |

### 改代码后的 3 步开发校验清单

修改核心算法或新增实验脚本后，建议按以下三步完成自检再跑大规模正式实验：

1. **守住因果防线**：新增调度器或预测逻辑只能读取冻结后的 `CausalMuCovariance` 与延迟发布的 `MatchedPrediction`，严禁直接访问当前时隙真实信道，并保持业务源与 `HarqManager` 的比特守恒。
2. **跑通回归测试与冒烟验证**：在仓库根目录执行 `pytest` 核验物理不变量与端到端回归套件，再运行 `python run_pusch_sls.py --preset smoke --output results/dev_smoke` 验证落盘与图表输出正常。
3. **核查只读体检与缓存隔离**：确认运行期 `check_mu_reference` / `check_mu_oracle` 无异常告警；不同参数实验写入独立 `--output` 目录（改动核心源码或校准表后，`simulation_hash` 会自动使旧缓存失效重算，无需担心混入旧版本数据）。

---

## 7. 公平复现与断点续跑机制

- **4 种模式严格共用同一批手机位置与信道**：在 `--csi-sweep` 四模式对照（`ICE/ICE`、`ICE/RCE`、`RCE/ICE`、`RCE/RCE`）中，同一个随机种子会生成唯一的 64 位十六进制物理撒点指纹 `drop_fingerprint_sha256`（记录每部手机的坐标、归属扇区、路损和速度），确保 4 组结果对比完全公平。
- **串行与并发结果一致、缓存互通**：无论单进程串行还是通过 `--workers` 启用并发运行，每颗种子产出的结果完全一致；中途调整并发数接着跑，已完成的种子结果可直接复用。
- **按种子增量落盘与严格指纹核验**：相同配置下，每跑完一颗种子即独立落盘，续跑时自动核对参数签名、`simulation_hash` 代码版本指纹与文件完整性；若配置发生变化，程序会先在临时目录跑完新批次，全部成功后再更新目标目录。
- **报告原子替换与失败自动回滚**：4 模式对照会先在暂存区生成全部子报告与汇总报告，再逐文件原子替换；若替换中途发生 I/O 异常，[`sls/result_io.py`](../sls/result_io.py) 会按逆序恢复已更新的旧文件。完整校验规则与目录结构详见 [CLI & API 手册](api_and_cli.md)。

---

[← 返回首页](../README.md) · [物理模型 →](physical_models.md) · [CLI & API →](api_and_cli.md)
