[← 返回首页](../README.md) · **系统架构** · [物理模型](physical_models.md) · [CLI & API](api_and_cli.md)

# 系统架构与模块设计（5 分钟看懂全局）

这份文档帮你快速弄明白 `nr-pusch-sls-sionna` 内部是怎么运转的、每半毫秒到底发生了什么、数据如何在各层模块之间流转、每个代码文件分别负责哪一块，以及如果你想定制或扩展仿真功能该从哪里下手。

**目录**：[1. 一句话看懂整个系统](#1-一句话看懂整个系统) · [2. 一个上行时隙里到底发生了什么？（4 步大白话流程）](#2-一个上行时隙里到底发生了什么4-步大白话流程) · [3. 系统数据流与五层模块架构](#3-系统数据流与五层模块架构) · [4. 严防“偷看答案”的三大因果铁律](#4-严防偷看答案的三大因果铁律) · [5. 代码模块地图（文件 → 白话职责）](#5-代码模块地图文件--白话职责) · [6. 常见定制与二次开发指南](#6-常见定制与二次开发指南) · [7. 公平复现与断点续跑机制](#7-公平复现与断点续跑机制)

---

## 1. 一句话看懂整个系统

`nr-pusch-sls-sionna` 是一个 **5G 手机上传数据（上行 PUSCH）的“虚拟城市网络”仿真器**：它在电脑里搭建出 7 座基站、21 个扇区（每扇区可选 32R、64R、128R 或 256R、覆盖 100 MHz 带宽）和最多 210 部 4 天线手机，按每半毫秒（1 个时隙）真实模拟信号在楼宇间的多径反射、手机探路、基站排班、多天线联合收信与出错重传。

它的核心目标是公平测出**“假设基站完美知道信道（理想估计 ICE）”与“只能靠真实导频去猜信道（真实估计 RCE）”之间到底差多少吞吐量**，同时支持从经典理论基线（宽带 SVD + 单符号 DM-RS）一键切换到贴近商用 5G 终端的高保真模式（3GPP 4T 码本 + 双符号 DM-RS + 抗色散干扰估计）。底层张量计算既支持在 NVIDIA CUDA GPU 上运行，也完整兼容纯 CPU 环境。

<p align="center">
  <img src="assets/simulation_scenario.png" alt="5G NR Rel-19 上行多站多用户仿真场景示意图" width="100%" /><br />
  <em>图 1：多站多用户仿真场景与信号/干扰结构总览 — 7 站 21 扇区六边形环绕拓扑中同时建模目标上行 MU-MIMO 波束、站内同扇区复用干扰、站内异扇区泄漏与站外跨站同频干扰。</em>
</p>

---

## 2. 一个上行时隙里到底发生了什么？（4 步大白话流程）

现实中的 5G 网络按固定的收发节拍运行。本仿真器采用 5G 经典的 **`DDDSU` 5 时隙循环**（每 1 个时隙 = `0.5 ms`，5 个时隙 = `2.5 ms`）：
- 前 3 个时隙 `D` 是基站往下发（本上行仿真跳过）；
- 第 4 个时隙 `S`（特殊时隙，`slot % 5 == 3`）的末尾留给手机发**探路信号**；
- 第 5 个时隙 `U`（上行时隙，`slot % 5 == 4`）用来正式**上传用户数据**。

你可以把每一次上传过程想象成 **4 步流水线**：

1. **探路（SRS 信道探测）**
   在特殊时隙 `S` 的最后一个符号，手机定期发出已知的“探路信号”（上行探测参考信号，SRS），基站据此摸清每部手机从哪个方向来、信号有多强、最适合同时发几层数据（1–4 层，即空间秩 Rank）。为了贴近真实基站的处理延迟，这份探路报告会被放进“延迟发布队列”，至少等 **6 个时隙** 后调度器才能看到。
2. **排班（MU-MIMO 调度器）**
   到了上行时隙 `U`，基站先冻结“历史干扰账本”和已到期的探路报告，再按**比例公平（PF）**原则给全扇区手机排班：决定这一毫秒把 5 个频段分别分给哪几部手机、要不要让多部手机挤在同一个频段同时发（单符号 DMRS 最多 2 部手机配对，双符号 DMRS 最多 4 部手机共享），并结合信道老化预测与外环余量（OLLA）决定每部手机用多快的编码速率（MCS 0–28）。
3. **收信拆包（物理层联合接收）**
   手机按排班把业务数据和“解调参考信号（DMRS）”一起发向基站。基站从接收阵列中选出 **8 个波束方向，每个方向保留两个极化，共 16 维**，先用 DMRS 估计每个手机当前的有效信道和来自周边小区的干扰形态（干扰协方差 `R_uu`），再通过**联合抗干扰接收机（MMSE-IRC）**把混在一起的多个手机信号分开，换算成贴合真实译码器的软判决等效信噪比（SINR）与误块率（BLER）。
4. **记账与重传（HARQ 与吞吐统计）**
   根据误块率判定每个数据包是否成功：收对了就把有效比特计入该手机的吞吐量；收错了就把数据包放进 **4 进程异步重传队列（HARQ）**，等下次重传时把新旧两次能量叠加（Chase 合并）以提高成功率。同时把成功/失败回执（ACK/NACK）反馈给外环速率控制（OLLA）微调下次的余量，并在解调完成后把本时隙测到的干扰写回历史账本，供未来时隙参考。

---

## 3. 系统数据流与五层模块架构

对每一个随机种子，仿真器先搭建一次三维城市网络和多径射线信道，随后在 `DDDSU` 帧日历驱动下逐时隙推进“探路 → 排班 → 收信拆包 → 记账与重传”闭环：

```mermaid
flowchart TD
    subgraph INIT["初始化（每个随机种子只建一次）"]
        DROP["搭建 7 站 21 扇区与多径射线信道（Sionna TR 38.901）"]
        ASSOC["完成最强参考功率小区关联、定时提前与开环功控初始化"]
        DROP --> ASSOC
    end

    subgraph S1["第 1 步：探路（特殊时隙 S）"]
        SRS_RX["5 跳 Comb-2 4 端口 SRS 导频观测与 波束去噪估计"]
        SRS_Q["延迟发布队列（至少间隔 6 时隙后调度器才可见）"]
        SRS_RX --> SRS_Q
    end

    subgraph S2["第 2 步：排班（上行时隙 U · 调度前）"]
        COV_SNAP["冻结 全阵列历史干扰账本并提取候选 16x16 干扰协方差"]
        PRED["结合多普勒老化预测单用户（1-4 层）与多用户共享 SINR"]
        SCH["比例公平排班（1-4 UE 共享）+ 6/7 上下文 OLLA 选 MCS + 预留重传"]
        COV_SNAP --> PRED
        SRS_Q --> PRED
        PRED --> SCH
    end

    subgraph S3["第 3 步：收信拆包（上行时隙 U · 物理接收）"]
        PHY["精确逐路径射线合成与 16 维波束域投影"]
        IRC["局部 3-PRB DMRS 信道估计 + 分层 Ruu 估计 + 联合 MMSE-IRC"]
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

<p align="center">
  <img src="assets/architecture_overview.svg" alt="五层解耦架构与 TDD DDDSU 因果流水线" width="100%" /><br />
  <em>图 2：五层解耦架构总览（左）与 TDD <code>DDDSU</code> 因果时隙执行流水线（右）。</em>
</p>

<details>
<summary>展开查看单时隙严格因果时序图（TDD DDDSU 逐步交互）</summary>

```mermaid
sequenceDiagram
    participant CLK as "Radio Calendar (DDDSU)"
    participant SRS as "r19_srs (SRS 探路)"
    participant COV as "CausalMuCovariance (历史干扰账本)"
    participant PRED as "MatchedPrediction (多用户预测)"
    participant SCH as "Scheduler + HARQ/OLLA (排班与重传)"
    participant PHY as "MU-IRC Receiver + BandLink (物理接收)"
    participant AUD as "Counterfactual Audits (只读校验)"

    Note over CLK,SRS: 特殊时隙 S (slot % 5 == 3, symbol 13)
    CLK->>SRS: 触发错峰 5 跳 Comb-2 4 端口 SRS 探路
    SRS-->>SRS: 全跳 LS + 波束经验贝叶斯估计 + 预编码器
    SRS->>SRS: 进入延迟发布队列 (release_slot >= slot + 6)

    Note over CLK,AUD: 上行时隙 U (slot % 5 == 4)
    CLK->>COV: snapshot(slot) 冻结历史干扰（严格要求 slot > 上次观测）
    SRS->>PRED: publish() 发布已到期的探路报告
    CLK->>PRED: advance(slot) 按 J0^2 量化表计算信道多普勒老化
    PRED->>SCH: 评估单用户 (Rank 1..4) 与多用户共享 (1..4 UE) 预测 SINR
    SCH->>SCH: 先预留到期 HARQ 重传，再贪心 PF 排班并结合 6/7 上下文 OLLA 选 MCS
    SCH->>PHY: 下发本时隙排班授权（频段、层数、MCS、DMRS 端口）
    PHY->>PHY: 16 维波束域 + 逐 RE DMRS 合成 + 分层 Ledoit-Wolf Ruu + 联合 MMSE-IRC
    PHY->>PHY: 3 时域分层数据接收 -> 软判决等效 SINR -> EESM -> BLER 与 Chase 合并
    PHY->>SCH: 回报 ACK/NACK（2 个上行时隙后生效）
    PHY->>COV: observe(slot, Ruu_hat - I)（仅在 PUSCH 解码后写入）
    opt "每 160 时隙抽检一次 (slot % 160 == 4)"
        PHY-->>AUD: 对照全阵列与 16 维接收结果并检查容量上界（零反馈）
    end
```

</details>

---

## 4. 严防“偷看答案”的三大因果铁律

系统级仿真最怕不小心用到“未来信息”或“上帝视角真实信道”，导致分数虚高。本平台在代码架构层面写死了三条不可违背的红线：

> [!IMPORTANT]
> **三大零泄露因果铁律（代码强制校验）**
> 1. **探路报告必须延迟发布**：手机在特殊时隙 `S` 发出的 SRS 探测结果，至少延迟 **6 个时隙** 后才会交给调度器（例如 S3 测完最早给 U9 排班用），调度器永远拿不到当前时隙的真实无线信道。
> 2. **干扰账本严格先冻结、后写入**：`CausalMuCovariance.snapshot(slot)` 会强制检查 `slot > 上次观测时隙`；当前上行时隙实测到的外部干扰 `R_uu`，只能在 PUSCH 数据解调全部完成后，才能通过 `observe(slot, ...)` 写入历史。
> 3. **物理边界体检完全只读**：[`r19_mu_reference.py`](../sls/r19_mu_reference.py) 和 [`r19_mu_oracle.py`](../sls/r19_mu_oracle.py) 每隔 160 个时隙会给接收机做一次“开卷体检”（验证性能不超过理论容量上限），但它们的结果**绝对不会**传回调度器、预编码器或 OLLA 状态机。

---

## 5. 代码模块地图（文件 → 白话职责）

整个仓库的 `sls/` 核心代码共 **35 个 Python 文件**、1 个根目录启动脚本、1 个标定脚本（[`tools/calibrate_r19_edge_bler.py`](../tools/calibrate_r19_edge_bler.py)）和 **4 份**误块率校准数据表。按职责分成 5 组，每一行用一句大白话讲清它是干什么的：

### 5.1 入口、并发编排与自动出报告（7 个文件）

| 文件 | 一句话白话职责 |
| :--- | :--- |
| [`run_pusch_sls.py`](../run_pusch_sls.py) | 根目录命令行启动脚本，把终端命令转交给统一 CLI 入口。 |
| [`sls/__main__.py`](../sls/__main__.py) | 让你可以直接用 `python -m sls ...` 启动命令行仿真。 |
| [`sls/__init__.py`](../sls/__init__.py) | 顶层包的“总门面”，把常用的配置类、运行函数、报告和码本工具统一导出。 |
| [`sls/api.py`](../sls/api.py) | 管配置检查（`SimulationConfig`）、5 套内置预设、CLI 参数解析、多任务并发执行以及同 SRS 工况的探路结果复用。 |
| [`sls/engine.py`](../sls/engine.py) | 主仿真发动机：串联每个随机种子的信道生成、逐时隙推进、6/7 上下文外环速率控制（OLLA，单符号 `solo1..4`/`mu1`/`mu2`，双符号增加 `mu3`）、代码版本哈希计算和断点续跑校验。 |
| [`sls/result_io.py`](../sls/result_io.py) | 检查结果文件的数据格式，隔离参数不同的实验，并在文件替换失败时恢复原文件。 |
| [`sls/reporting.py`](../sls/reporting.py) | 跑完后自动算吞吐量分位数、做 4 模式配对置信区间检验、保存 CSV/JSON 并画出 CDF 曲线图。 |

### 5.2 物理信道、无线网络与 3GPP 标准导频/码本（8 个文件）

| 文件 | 一句话白话职责 |
| :--- | :--- |
| [`sls/config.py`](../sls/config.py) | 存放基站数量、带宽、功控、子带划分等全网基础物理常量与配置结构体。 |
| [`sls/r19_array.py`](../sls/r19_array.py) | 根据每扇区的接收端口总数选择双极化阵面，检查仿真配置和报告中的阵面是否一致。 |
| [`sls/r19_channel.py`](../sls/r19_channel.py) | 用 Sionna 搭出 6.7 GHz 城市宏蜂窝 7 站 21 扇区网络，算好接入关系、定时差和 4 组近似信道。 |
| [`sls/r19_exact.py`](../sls/r19_exact.py) | 精确逐路径信道引擎：按可分离射线结构存储多径参数，按需合成逐 RE 波束域 DMRS 与全跳 SRS 信号。 |
| [`sls/r19_dmrs.py`](../sls/r19_dmrs.py) | 按 3GPP TS 38.211 标准生成单/双符号解调参考信号（DMRS）导频序列、+3 dB 功率提升与时域分层网格。 |
| [`sls/r19_srs_pilots.py`](../sls/r19_srs_pilots.py) | 按 3GPP TS 38.211 标准排布 Comb-2 4 端口 5 跳探路信号（SRS），并提供时延插值滤波器与重叠噪声建模。 |
| [`sls/r19_ul_codebook.py`](../sls/r19_ul_codebook.py) | 完整实现 3GPP TS 38.211 4 端口 62 档上行码本（TPMI），以及真实手机的单功放功率限制（`mode1`）。 |
| [`sls/r19_enhanced_mu_policy.py`](../sls/r19_enhanced_mu_policy.py) | 面向 Rel-18/19 增强型 Type-2 DMRS（最多 6 部手机 / 24 端口）的独立控制信令端口分配与校验工具。 |

### 5.3 导频估计、抗干扰接收与链路译码查表（9 个文件 + 4 份校准表）

| 文件 | 一句话白话职责 |
| :--- | :--- |
| [`sls/r19_srs.py`](../sls/r19_srs.py) | 负责手机定期发 SRS 探路，用 波束域经验贝叶斯方法去噪估计信道，并算出每部手机的发信预编码。 |
| [`sls/r19_mu_radio.py`](../sls/r19_mu_radio.py) | 整时隙物理层总管：把同频段共享手机和邻区干扰组装起来，投影到 16 维波束空间再交给接收机解调。 |
| [`sls/r19_mu_irc.py`](../sls/r19_mu_irc.py) | 接收机“心脏”：用局部 3-PRB 导频估出信道和外部干扰协方差（支持 `flat`/`linear`），算出联合 MMSE-IRC 权重和真实 SINR。 |
| [`sls/r19_receiver.py`](../sls/r19_receiver.py) | 管手机开环发射功率控制、热噪声归一化、SVD/码本预编码切换，以及多模式间的 SRS 报告缓存上下文。 |
| [`sls/r19_soft_qam.py`](../sls/r19_soft_qam.py) | 软判决解调翻译器：把信道估计误差带来的“认错星座点”损失，准确折算成对标 Sionna 译码器的等效 SINR。 |
| [`sls/r19_link.py`](../sls/r19_link.py) | 链路层抽象（`BandLink`）：算传输块大小（支持 156/144 RE/PRB）、用 EESM 汇总整段带宽信噪比并查出误块率与推荐 MCS。 |
| [`sls/r19_low_mcs.py`](../sls/r19_low_mcs.py) | 专门加载极低速率档位（MCS 0–2）在 156 和 144 RE/PRB 下的实测校准表，避免弱信号区误块率算偏。 |
| [`sls/pusch_bler_table.py`](../sls/pusch_bler_table.py) | 统一整合 Sionna 5G 码表和大码块校准锚点，区分短码（BG2）与长码（BG1）并处理高信噪比尾部外推。 |
| [`sls/pusch_low_lookup.py`](../sls/pusch_low_lookup.py) | 按有效资源数和层数选取码块或传输块的实测误块率。 |
| `sls/data/*.json` | 共 4 份实测校准表：[13-PRB 单/双符号多秩上行授权曲线与留出 CRC 计数](../sls/data/r19_edge_awgn.json)、单/双符号低阶 MCS 表（[`low_mcs_awgn.json`](../sls/data/low_mcs_awgn.json) · [`low_mcs_awgn_144.json`](../sls/data/low_mcs_awgn_144.json)）及通用大码块锚点表（[`pusch_cb_awgn.json`](../sls/data/pusch_cb_awgn.json)）。 |

### 5.4 因果干扰记忆、排班调度、重传与业务流量（9 个文件）

| 文件 | 一句话白话职责 |
| :--- | :--- |
| [`sls/r19_causal_covariance.py`](../sls/r19_causal_covariance.py) | 维护各扇区全阵列公共波束下的“历史干扰账本”，按需查询并双精度求解候选 16×16 预测干扰协方差。 |
| [`sls/r19_mu_prediction.py`](../sls/r19_mu_prediction.py) | 调度前的“算命先生”：挑出 8 个最佳接收方向，结合多普勒老化（$`J_0^2`$）和估计误差预测各种配对组合的 SINR。 |
| [`sls/r19_pair_scheduler.py`](../sls/r19_pair_scheduler.py) | 单符号 DMRS 场景的排班调度器：先安排到期重传，再按比例公平贪心选出单发或双手机配对方案。 |
| [`sls/r19_fd_occ_scheduler.py`](../sls/r19_fd_occ_scheduler.py) | 双符号 DMRS 场景的排班调度器：利用正交导频支持单频段最多 4 部手机同时发（含 3+1 层共享、末 5 人 `3+2` 防孤立拆批与 `(1,1)` 互补梳齿分配）。 |
| [`sls/r19_pf_admission.py`](../sls/r19_pf_admission.py) | 调度“安检门”：筛掉信号太差的候选档位，同时靠周期兜底探针防止边缘手机饿死，必要时降到单流抢救（`rank1_rescue`）。 |
| [`sls/link_adapt.py`](../sls/link_adapt.py) | 基础单上下文 `OuterLoop`、上行链路自适应（`LinkAdapter`）与误块率查表封装（实际 6/7 上下文 OLLA 状态机位于 [`sls/engine.py`](../sls/engine.py)，双符号增加 `mu3`）。 |
| [`sls/harq.py`](../sls/harq.py) | 4 进程异步重传管理员：记录每个没收对的数据包，重传时按频段/层/时域分层叠加能量（Chase 合并）。 |
| [`sls/traffic.py`](../sls/traffic.py) | 模拟手机待发数据缓存：支持一直有数可发的 Full-Buffer，以及一阵一阵上传文件的 3GPP FTP3 突发业务。 |
| [`sls/tdd_traffic.py`](../sls/tdd_traffic.py) | 管 `DDDSU` 上下行日历和业务到达时钟，确保全网 21 个扇区步调一致。 |

### 5.5 零反馈物理体检与运行期诊断（3 个文件）

| 文件 | 一句话白话职责 |
| :--- | :--- |
| [`sls/r19_mu_reference.py`](../sls/r19_mu_reference.py) | 只读阶梯体检：定期核对“全阵列理想上限 $`\ge`$ 16 维波束域理想参考 $`\ge`$ 16 维 ICE”，确保波束压缩没出怪象。 |
| [`sls/r19_mu_oracle.py`](../sls/r19_mu_oracle.py) | 只读容量体检：定期核对实际接收速率不超过理论 $`\log\det`$ 容量上界，并检查预编码矩阵是否合法正交。 |
| [`sls/r19_feedback_trace.py`](../sls/r19_feedback_trace.py) | 运行期“黑匣子”：记录预测 SINR 偏差、OLLA 余量曲线和配对比例，方便事后排查调度与估计表现。 |

<details>
<summary>展开查看完整模块依赖关系图（给开发与二次扩展参考）</summary>

```mermaid
flowchart TD
    subgraph L5["5. 入口、并发引擎与报告层"]
        CLI["run_pusch_sls.py / sls.__main__"]
        API["sls/api.py (SimulationConfig / PRESETS / 并发编排)"]
        ENG["sls/engine.py (simulate / 6/7 上下文 OLLA / 断点续跑)"]
        RPT["sls/reporting.py (ECDF / 配对自助法 / JSON / CSV / PNG)"]
    end

    subgraph L3["3. 因果状态、预测与 MAC 闭环层"]
        TDD["tdd_traffic.py / traffic.py / config.py (DDDSU / 业务缓存)"]
        COV["r19_causal_covariance.py (全阵列因果干扰账本与白化)"]
        PRED["r19_mu_prediction.py (多用户 SINR 预测与多普勒老化)"]
        SCHED["r19_pair_scheduler.py / r19_fd_occ_scheduler.py / r19_pf_admission.py"]
        OLLA["engine.py (6/7 上下文 OLLA) / link_adapt.py / harq.py (Chase HARQ)"]
    end

    subgraph L2["2. 导频估计、接收机与链路抽象层"]
        SRS["r19_srs.py (SRS 探路估计与预编码)"]
        RX["r19_mu_radio.py / r19_mu_irc.py / r19_receiver.py (16D 联合 MMSE-IRC)"]
        SOFT["r19_soft_qam.py (失配 BICM APP 软判决 QAM)"]
        LINK["r19_link.py / r19_low_mcs.py / pusch_bler_table.py / pusch_low_lookup.py"]
        DATA["sls/data/*.json (4 份 MCS 0-28 校准真值表)"]
    end

    subgraph L1["1. 物理信道与标准导频/码本层"]
        CH["r19_channel.py / r19_exact.py (6.7 GHz UMa 双极化阵列 × 4T 精确信道)"]
        DMRS["r19_dmrs.py (TS 38.211/212 Type-1 单/双符号 DMRS)"]
        EMUP["r19_enhanced_mu_policy.py (独立 Rel-18/19 Type-2 端口策略工具，非运行期依赖)"]
        SRSP["r19_srs_pilots.py / r19_ul_codebook.py (SRS 导频与 4 端口 TPMI 码本)"]
    end

    subgraph L4["4. 零反馈体检与诊断层"]
        REF["r19_mu_reference.py (全阵列 ≥ 16D Oracle ≥ ICE)"]
        ORA["r19_mu_oracle.py (速率 ≤ 固定预编码 ≤ 最优容量上界)"]
        TRC["r19_feedback_trace.py (SINR 误差与 OLLA 轨迹)"]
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

如果你想基于本仿真器做自己的算法实验或参数扫描，可以按需求直接定位入口，不必通读全部代码：

| 你想做什么定制？ | 优先查看的文件 / 入口 | 改法与注意事项 |
| :--- | :--- | :--- |
| **调网络规模、功控、导频、码本或业务配置** | [`sls/api.py`](../sls/api.py)（`SimulationConfig` / `PRESETS`）· [CLI & API 手册](api_and_cli.md) | 无需改源码，直接通过命令行参数或 `preset_config(...)` 覆盖配置即可。 |
| **替换或改进调度器、配对与准入策略** | [`sls/r19_pair_scheduler.py`](../sls/r19_pair_scheduler.py) · [`sls/r19_fd_occ_scheduler.py`](../sls/r19_fd_occ_scheduler.py) · [`sls/r19_pf_admission.py`](../sls/r19_pf_admission.py) | 调度器只能读取 `MatchedPrediction` 与冻结后的 `CausalMuCovariance`，严禁直接访问真实信道。 |
| **修改信道估计、干扰协方差或接收机算法** | [`sls/r19_srs.py`](../sls/r19_srs.py) · [`sls/r19_mu_irc.py`](../sls/r19_mu_irc.py) · [`sls/r19_mu_radio.py`](../sls/r19_mu_radio.py) | 若调整 `R_uu` 或联合均衡形式，建议同步核对 `r19_mu_prediction.py` 的预测一致性，并观察运行期容量上界审计是否仍全通过。 |
| **接入自定义上行码本或预编码算法** | [`sls/r19_ul_codebook.py`](../sls/r19_ul_codebook.py) · [`sls/r19_receiver.py`](../sls/r19_receiver.py) | 新的预编码矩阵需满足端口功率与半酉（或合法功率缩放）约束，确保通过 `check_mu_oracle` 校验。 |
| **更换链路级 BLER 校准表或扩展业务模型** | [`sls/r19_link.py`](../sls/r19_link.py) · `sls/data/*.json` · [`sls/traffic.py`](../sls/traffic.py) | 单符号（156 RE/PRB）与双符号（144 RE/PRB）查找表严格分开维护；新增业务源需与 `HarqManager` 保持载荷预留与确认交付的比特守恒。 |

> [!TIP]
> 改动核心模块后，建议在仓库根目录运行 `pytest` 核验物理不变量与端到端回归测试。由于 `simulation_hash` 会自动对核心源码与校准表计算指纹，改动代码后旧实验目录的 `--resume` 缓存会自动失效重算，无需担心混入旧版本数据。

---

## 7. 公平复现与断点续跑机制

- **4 种模式严格共用同一批手机位置与信道**：在 `--csi-sweep` 四模式对照（`ICE/ICE`、`ICE/RCE`、`RCE/ICE`、`RCE/RCE`）中，同一个随机种子会生成唯一的 64 位十六进制物理撒点指纹 `drop_fingerprint_sha256`（记录每部手机的坐标、归属扇区、路损和速度），确保 4 组数据的对比完全公平。
- **串行与并发结果一致、缓存互通**：无论单进程串行还是通过 `--workers` 启用并发运行，生成的每个种子结果都保持一致；中途调整并发数接着跑，之前跑完的种子也能直接复用。
- **按种子保存进度。** 相同配置下，已完成的种子会单独保存，续跑时核对参数、程序版本和文件内容。配置变化时，先单独计算整批新结果，成功后再更新已有目录。
- **报告写入失败时恢复旧文件。** 四组对比会先生成各组和总报告，再逐个替换文件。替换出错时，程序会尝试按相反顺序恢复已更新的文件。具体处理方法见[断点续跑说明](api_and_cli.md)。

---

[← 返回首页](../README.md) · [物理模型 →](physical_models.md) · [CLI & API →](api_and_cli.md)
