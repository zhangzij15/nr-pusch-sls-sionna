[← 返回首页](../README.md) · **系统架构** · [物理模型](physical_models.md) · [性能优化](performance_guide.md) · [CLI & API](api_and_cli.md)

# 系统架构与模块设计（5 分钟看懂全局）

这份文档帮你快速弄明白 `nr-pusch-sls-sionna` 内部是怎么运转的、每半毫秒到底发生了什么、CPU 和显卡（GPU）现在是怎么分工的，以及每个代码文件分别负责哪一块。

**目录**：[1. 一句话看懂整个系统](#1-一句话看懂整个系统) · [2. 一个上行时隙里到底发生了什么？（4 步大白话流程）](#2-一个上行时隙里到底发生了什么4-步大白话流程) · [3. 系统数据流与 CPU / GPU 分工](#3-系统数据流与-cpu--gpu-分工) · [4. 为什么 8 GB 显卡现在能稳稳双进程并行？](#4-为什么-8-gb-显卡现在能稳稳双进程并行) · [5. 严防“偷看答案”的三大因果铁律](#5-严防偷看答案的三大因果铁律) · [6. 代码模块地图（文件 → 白话职责）](#6-代码模块地图文件--白话职责) · [7. 公平复现与断点续跑机制](#7-公平复现与断点续跑机制)

---

## 1. 一句话看懂整个系统

`nr-pusch-sls-sionna` 是一个 **5G 手机上传数据（上行 PUSCH）的“虚拟城市网络”仿真器**：它在电脑里搭建出 7 座基站、21 个扇区（每扇区 256 根接收天线、覆盖 100 MHz 带宽）和最多 210 部 4 天线手机，按每半毫秒（1 个时隙）真实模拟信号在楼宇间的多径反射、手机探路、基站排班、256 根天线联合收信与出错重传，核心目标是公平测出**“假设基站完美知道信道（理想估计 ICE）”与“只能靠真实导频去猜信道（真实估计 RCE）”之间到底差多少吞吐量**。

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
   手机按排班把业务数据和“解调参考信号（DMRS）”一起发向基站。基站把 256 根天线收到的混合信号先压缩到最关键的 **16 个波束方向**（减少噪声与计算量，保留绝大部分能量），先用 DMRS 估计每个手机当前的有效信道和来自周边小区的干扰形态（干扰协方差 `R_uu`），再通过**联合抗干扰接收机（MMSE-IRC）**把混在一起的多个手机信号分开，换算成贴合真实译码器的软判决等效信噪比（SINR）与误块率（BLER）。
4. **记账与重传（HARQ 与吞吐统计）**
   根据误块率判定每个数据包是否成功：收对了就把有效比特计入该手机的吞吐量；收错了就把数据包放进 **4 进程异步重传队列（HARQ）**，等下次重传时把新旧两次能量叠加（Chase 合并）以提高成功率。同时把成功/失败回执（ACK/NACK）反馈给外环速率控制（OLLA）微调下次的余量，并在解调完成后把本时隙测到的干扰写回历史账本，供未来时隙参考。

---

## 3. 系统数据流与 CPU / GPU 分工

经过 Phase 1 与 Phase 2 性能优化后，系统把**“适合大批量并行算术的活”交给 GPU**，把**“分支多、逻辑细、需要高精度双精度矩阵求解的活”交给 CPU**，两头各司其职、几乎不互相干等：

```mermaid
flowchart TD
    subgraph INIT["初始化（每个随机种子只算一次）"]
        DROP["搭建 21 扇区 210 手机场景与多径射线（Sionna）"]
        RAM["冷信道大表常驻系统锁页内存（RAM，按需切片传显卡）"]
        DROP --> RAM
    end

    subgraph S1["第 1 步：探路（特殊时隙 S）"]
        SRS_GPU["GPU：5 跳 SRS 导频观测合成与 128 维波束估计"]
        SRS_Q["CPU：延迟发布队列（至少间隔 6 时隙才可见）"]
        SRS_GPU --> SRS_Q
    end

    subgraph S2["第 2 步：排班（上行时隙 U · 调度前）"]
        COV_CPU["CPU：冻结历史干扰账本与双精度 16x16 矩阵白化"]
        PRED_CPU["CPU：结合多普勒老化预测单用户与多用户 SINR"]
        SCH_CPU["CPU：比例公平排班（1-4 UE 共享）+ OLLA 选 MCS + 预留重传"]
        COV_CPU --> PRED_CPU
        SRS_Q --> PRED_CPU
        PRED_CPU --> SCH_CPU
    end

    subgraph S3["第 3 步：收信拆包（上行时隙 U · 物理接收）"]
        PHY_GPU["GPU：精确逐路径射线合成与 16 维波束域投影"]
        IRC_GPU["GPU：局部 3-PRB DMRS 信道估计 + Ruu 估计 + 联合 MMSE-IRC"]
        SOFT_GPU["GPU：失配软判决 QAM 映射 → EESM 有效 SINR → 误块率 BLER"]
        SCH_CPU --> PHY_GPU
        RAM -. "按需 DMA 切片" .-> PHY_GPU
        PHY_GPU --> IRC_GPU --> SOFT_GPU
    end

    subgraph S4["第 4 步：记账与重传（上行时隙 U · 解码后）"]
        HARQ_CPU["CPU：判定成功计入吞吐量 / 失败进 HARQ 重传队列"]
        OLLA_CPU["CPU：延迟 2 个上行时隙回报 ACK/NACK 更新 OLLA"]
        UPD_CPU["CPU：将本时隙实测干扰写回历史干扰账本"]
        AUDIT["只读体检：每 160 时隙做反事实物理边界校验（绝不回流）"]
        SOFT_GPU --> HARQ_CPU
        HARQ_CPU --> OLLA_CPU
        OLLA_CPU -. "影响未来排班" .-> SCH_CPU
        IRC_GPU -. "仅解码后写入" .-> UPD_CPU
        UPD_CPU -. "供未来时隙参考" .-> COV_CPU
        IRC_GPU -. "零反馈抽检" .-> AUDIT
    end

    RAM -. "按需 DMA 切片" .-> SRS_GPU
```

<p align="center">
  <img src="assets/architecture_overview.svg" alt="五层解耦架构与 TDD DDDSU 因果流水线" width="100%" /><br />
  <em>图 1：五层解耦架构总览（左）与 TDD <code>DDDSU</code> 因果时隙执行流水线（右）。</em>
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
    SRS-->>SRS: 全跳 LS + 128 维波束经验贝叶斯估计 + 预编码器
    SRS->>SRS: 进入延迟发布队列 (release_slot >= slot + 6)

    Note over CLK,AUD: 上行时隙 U (slot % 5 == 4)
    CLK->>COV: snapshot(slot) 冻结历史干扰（严格要求 slot > 上次观测）
    SRS->>PRED: publish() 发布已到期的探路报告
    CLK->>PRED: advance(slot) 按 J0^2 量化表计算信道多普勒老化
    PRED->>SCH: 评估单用户 (Rank 1..4) 与多用户共享 (1..4 UE) 预测 SINR
    SCH->>SCH: 先预留到期 HARQ 重传，再贪心 PF 排班并结合 6 上下文 OLLA 选 MCS
    SCH->>PHY: 下发本时隙排班授权（频段、层数、MCS、DMRS 端口）
    PHY->>PHY: 16 维波束域 + 逐 RE DMRS 合成 + 分层 Ledoit-Wolf Ruu + 联合 MMSE-IRC
    PHY->>PHY: 3 时域分层数据接收 -> 软判决等效 SINR -> EESM -> BLER 与 Chase 合并
    PHY->>SCH: 回报 ACK/NACK（2 个上行时隙后生效）
    PHY->>COV: observe(slot, Ruu_hat - I)（仅在 PUSCH 解码后写入）
    opt "每 160 时隙抽检一次 (slot % 160 == 4)"
        PHY-->>AUD: 校验 256R/16D 阶梯与容量上界（零反馈）
    end
```

</details>

---

## 4. 为什么 8 GB 显卡现在能稳稳双进程并行？

以前跑 210 部手机的满配仿真，单进程就要吃掉 **4.7 GB** 显存，8 GB 笔记本显卡别说双进程并行，连单进程都很容易顶满显存掉速。经过两轮工程优化后，现在单进程显存降到了约 **1.1 GB**，而且单进程速度提升了约 **6.4 倍**，8 GB 显卡可以稳稳开 `--parallel-backend process --workers 2` 双进程并行。核心靠这三招：

1. **大体积“冷数据”放进系统内存，显卡只留“热工作区”**：21 扇区 × 210 手机的全射线空间导向表（`_steer_cpu`）与直射路径表（`_direct_cpu`）体积极大，但每个时隙只用到其中一小部分。`R19ExactChannel` 通过 `_PinnedOffloadProxy` 把这些冷表常驻在系统锁页内存（pinned RAM）里，每时隙按需把切片异步传给显卡，单个进程显存直接省下 75%（降到 ~1.1 GB）。
2. **CPU 和 GPU 分工明确，同步等待锐减 97%**：消费级游戏卡双精度算得慢，而多核桌面 CPU 的双精度很快。系统把 16×16 双精度协方差分解/白化、多用户预测缓存和排班逻辑搬回 CPU 并行执行，让 GPU 专心跑单精度大矩阵；每个上行时隙的 CPU-GPU 同步次数从 1,171 次降到 38 次，显存带宽与计算单元都不再空转。
3. **跨模式复用 SRS 探路结果 + 初始化错峰排队**：在跑 4 模式对比时，只改 DMRS 设定（如 `ICE/ICE` 与 `ICE/RCE`）的两种模式探路过程一模一样，`sls/api.py` 会通过 `srs_report_cache` 测一次用两次；开启多进程并行时，进程池还会用初始化锁（`_WORKER_INIT_LOCK`）让两个进程错峰搭建 Sionna 信道，彻底避开初始化瞬间的显存尖峰。

> 想了解这轮提速的完整原理、优化前后实测对比表以及不同显卡的推荐参数，请直接阅读 [性能优化通俗解读与提速指南](performance_guide.md)。

---

## 5. 严防“偷看答案”的三大因果铁律

系统级仿真最怕不小心用到“未来信息”或“上帝视角真实信道”，导致分数虚高。本平台在代码架构层面写死了三条不可违背的红线：

> [!IMPORTANT]
> **三大零泄露因果铁律（代码强制校验）**
> 1. **探路报告必须延迟发布**：手机在特殊时隙 `S` 发出的 SRS 探测结果，至少延迟 **6 个时隙** 后才会交给调度器（例如 S3 测完最早给 U9 排班用），调度器永远拿不到当前时隙的真实无线信道。
> 2. **干扰账本严格先冻结、后写入**：`CausalMuCovariance.snapshot(slot)` 会强制检查 `slot > 上次观测时隙`；当前上行时隙实测到的外部干扰 `R_uu`，只能在 PUSCH 数据解调全部完成后，才能通过 `observe(slot, ...)` 写入历史。
> 3. **物理边界体检完全只读**：[`r19_mu_reference.py`](../sls/r19_mu_reference.py) 和 [`r19_mu_oracle.py`](../sls/r19_mu_oracle.py) 每隔 160 个时隙会给接收机做一次“开卷体检”（验证性能不超过理论容量上限），但它们的结果**绝对不会**传回调度器、预编码器或 OLLA 状态机。

---

## 6. 代码模块地图（文件 → 白话职责）

整个仓库的 `sls/` 核心代码共 **33 个 Python 文件**、1 个根目录启动脚本和 5 份误块率校准数据表。按职责分成 5 组，每一行用一句大白话讲清它是干什么的：

### 6.1 入口、并发调度与自动出报告（6 个文件）

| 文件 | 一句话白话职责 |
| :--- | :--- |
| [`run_pusch_sls.py`](../run_pusch_sls.py) | 根目录命令行启动脚本，把终端命令转交给统一 CLI 入口。 |
| [`sls/__main__.py`](../sls/__main__.py) | 让你可以直接用 `python -m sls ...` 启动命令行仿真。 |
| [`sls/__init__.py`](../sls/__init__.py) | 顶层包的“总门面”，把常用的配置类、运行函数、报告和码本工具统一导出。 |
| [`sls/api.py`](../sls/api.py) | 管配置检查（`SimulationConfig`）、5 套内置预设、CLI 参数解析、多进程/多线程并发执行以及 SRS 探路缓存复用。 |
| [`sls/engine.py`](../sls/engine.py) | 主仿真发动机：串联每个随机种子的信道生成、逐时隙推进、代码版本哈希计算和断点续跑校验。 |
| [`sls/reporting.py`](../sls/reporting.py) | 跑完后自动算吞吐量分位数、做 4 模式配对置信区间检验、保存 CSV/JSON 并画出 CDF 曲线图。 |

### 6.2 物理信道、无线网络与 3GPP 标准导频/码本（7 个文件）

| 文件 | 一句话白话职责 |
| :--- | :--- |
| [`sls/config.py`](../sls/config.py) | 存放基站数量、带宽、功控、子带划分等全网基础物理常量与配置结构体。 |
| [`sls/r19_channel.py`](../sls/r19_channel.py) | 用 Sionna 搭出 6.7 GHz 城市宏蜂窝 7 站 21 扇区 256 天线网络，算好接入关系、定时差和 4 组近似信道。 |
| [`sls/r19_exact.py`](../sls/r19_exact.py) | 精确逐路径信道引擎：把庞大的射线表存在系统锁页内存省显存，并在显卡上按需合成波束域 DMRS 与 SRS 信号。 |
| [`sls/r19_dmrs.py`](../sls/r19_dmrs.py) | 按 3GPP TS 38.211 标准生成单/双符号解调参考信号（DMRS）导频序列、+3 dB 功率提升与时域分层网格。 |
| [`sls/r19_srs_pilots.py`](../sls/r19_srs_pilots.py) | 按 3GPP TS 38.211 标准排布 Comb-2 4 端口 5 跳探路信号（SRS），并提供时延插值滤波器与重叠噪声建模。 |
| [`sls/r19_ul_codebook.py`](../sls/r19_ul_codebook.py) | 完整实现 3GPP TS 38.211 4 端口 62 档上行码本（TPMI），以及真实手机的单功放功率限制（`mode1`）。 |
| [`sls/r19_enhanced_mu_policy.py`](../sls/r19_enhanced_mu_policy.py) | 面向 Rel-18/19 增强型 Type-2 DMRS（最多 6 部手机 / 24 端口）的独立控制信令端口分配与校验工具。 |

### 6.3 导频估计、抗干扰接收与链路译码查表（9 个文件 + 5 份校准表）

| 文件 | 一句话白话职责 |
| :--- | :--- |
| [`sls/r19_srs.py`](../sls/r19_srs.py) | 负责手机定期发 SRS 探路，用 128 维波束域经验贝叶斯方法去噪估计信道，并算出每部手机的发信预编码。 |
| [`sls/r19_mu_radio.py`](../sls/r19_mu_radio.py) | 整时隙物理层总管：把同频段共享手机和邻区干扰组装起来，投影到 16 维波束空间再交给接收机解调。 |
| [`sls/r19_mu_irc.py`](../sls/r19_mu_irc.py) | 接收机“心脏”：用局部 3-PRB 导频估出信道和外部干扰协方差（支持 `flat`/`linear`），算出联合 MMSE-IRC 权重和真实 SINR。 |
| [`sls/r19_receiver.py`](../sls/r19_receiver.py) | 管手机开环发射功率控制、热噪声归一化、SVD/码本预编码切换，以及多模式间的 SRS 报告缓存上下文。 |
| [`sls/r19_soft_qam.py`](../sls/r19_soft_qam.py) | 软判决解调翻译器：把信道估计误差带来的“认错星座点”损失，准确折算成对标 Sionna 译码器的等效 SINR。 |
| [`sls/r19_link.py`](../sls/r19_link.py) | 链路层抽象（`BandLink`）：算传输块大小（支持 156/144 RE/PRB）、用 EESM 汇总整段带宽信噪比并查出误块率与推荐 MCS。 |
| [`sls/r19_low_mcs.py`](../sls/r19_low_mcs.py) | 专门加载极低速率档位（MCS 0–2）在 156 和 144 RE/PRB 下的实测校准表，避免弱信号区误块率算偏。 |
| [`sls/pusch_bler_table.py`](../sls/pusch_bler_table.py) | 统一整合 Sionna 5G 码表和大码块校准锚点，区分短码（BG2）与长码（BG1）并处理高信噪比尾部外推。 |
| [`sls/pusch_low_lookup.py`](../sls/pusch_low_lookup.py) | 低速率校准网格与特定 13-PRB 授权（MCS 4/14/19）拟合曲线的底层查表助手。 |
| `sls/data/*.json`（5 份文件） | 离线跑 Sionna 真实 LDPC 译码校准好的 5 张 AWGN 误块率真值表：[`low_mcs_awgn.json`](../sls/data/low_mcs_awgn.json)、[`low_mcs_awgn_144.json`](../sls/data/low_mcs_awgn_144.json)、[`pusch_cb_awgn.json`](../sls/data/pusch_cb_awgn.json)、[`r19_grant_awgn.json`](../sls/data/r19_grant_awgn.json)、[`r19_grant_awgn_144.json`](../sls/data/r19_grant_awgn_144.json)。 |

### 6.4 因果干扰记忆、排班调度、重传与业务流量（9 个文件）

| 文件 | 一句话白话职责 |
| :--- | :--- |
| [`sls/r19_causal_covariance.py`](../sls/r19_causal_covariance.py) | 维护全扇区 256 维公共波束下的“历史干扰账本”，并在 CPU 上并行完成高精度 16×16 矩阵分解与白化。 |
| [`sls/r19_mu_prediction.py`](../sls/r19_mu_prediction.py) | 调度前的“算命先生”：挑出 8 个最佳接收方向，结合多普勒老化（$`J_0^2`$）和估计误差预测各种配对组合的 SINR。 |
| [`sls/r19_pair_scheduler.py`](../sls/r19_pair_scheduler.py) | 单符号 DMRS 场景的排班调度器：先安排到期重传，再按比例公平贪心选出单发或双手机配对方案。 |
| [`sls/r19_fd_occ_scheduler.py`](../sls/r19_fd_occ_scheduler.py) | 双符号 DMRS 场景的排班调度器：利用正交导频支持单频段最多 4 部手机同时发（及单手机 3/4 层传输）。 |
| [`sls/r19_pf_admission.py`](../sls/r19_pf_admission.py) | 调度“安检门”：筛掉信号太差的候选档位，同时靠周期兜底探针防止边缘手机饿死，必要时降到单流抢救（`rank1_rescue`）。 |
| [`sls/link_adapt.py`](../sls/link_adapt.py) | 6 套独立场景的外环速率调节器（OLLA：`solo1..4`、`mu1`、`mu2`），根据历史成功/失败自动微调速率余量。 |
| [`sls/harq.py`](../sls/harq.py) | 4 进程异步重传管理员：记录每个没收对的数据包，重传时按频段/层/时域分层叠加能量（Chase 合并）。 |
| [`sls/traffic.py`](../sls/traffic.py) | 模拟手机待发数据缓存：支持一直有数可发的 Full-Buffer，以及一阵一阵上传文件的 3GPP FTP3 突发业务。 |
| [`sls/tdd_traffic.py`](../sls/tdd_traffic.py) | 管 `DDDSU` 上下行日历和业务到达时钟，确保全网 21 个扇区步调一致。 |

### 6.5 零反馈物理体检与运行期诊断（3 个文件）

| 文件 | 一句话白话职责 |
| :--- | :--- |
| [`sls/r19_mu_reference.py`](../sls/r19_mu_reference.py) | 只读阶梯体检：定期核对“256 天线全阵列理想上限 $`\ge`$ 16 维波束域理想参考 $`\ge`$ 16 维 ICE”，确保波束压缩没出怪象。 |
| [`sls/r19_mu_oracle.py`](../sls/r19_mu_oracle.py) | 只读容量体检：定期核对实际接收速率不超过理论 $`\log\det`$ 容量上界，并检查预编码矩阵是否合法正交。 |
| [`sls/r19_feedback_trace.py`](../sls/r19_feedback_trace.py) | 运行期“黑匣子”：记录预测 SINR 偏差、OLLA 余量曲线和配对比例，方便事后排查调度与估计表现。 |

<details>
<summary>展开查看完整模块依赖关系图（给开发与二次扩展参考）</summary>

```mermaid
flowchart TD
    subgraph L5["5. 入口、并发引擎与报告层"]
        CLI["run_pusch_sls.py / sls.__main__"]
        API["sls/api.py (SimulationConfig / PRESETS / 并发编排)"]
        ENG["sls/engine.py (simulate / draw_channel / 断点续跑)"]
        RPT["sls/reporting.py (ECDF / 配对自助法 / JSON / CSV / PNG)"]
    end

    subgraph L3["3. 因果状态、预测与 MAC 闭环层"]
        TDD["tdd_traffic.py / traffic.py / config.py (DDDSU / 业务缓存)"]
        COV["r19_causal_covariance.py (256D 因果干扰账本与 CPU 白化)"]
        PRED["r19_mu_prediction.py (多用户 SINR 预测与多普勒老化)"]
        SCHED["r19_pair_scheduler.py / r19_fd_occ_scheduler.py / r19_pf_admission.py"]
        OLLA["link_adapt.py / harq.py (6 上下文 OLLA + Chase HARQ)"]
    end

    subgraph L2["2. 导频估计、接收机与链路抽象层"]
        SRS["r19_srs.py (SRS 探路估计与预编码)"]
        RX["r19_mu_radio.py / r19_mu_irc.py / r19_receiver.py (16D 联合 MMSE-IRC)"]
        SOFT["r19_soft_qam.py (失配 BICM APP 软判决 QAM)"]
        LINK["r19_link.py / r19_low_mcs.py / pusch_bler_table.py / pusch_low_lookup.py"]
        DATA["sls/data/*.json (5 份 MCS 0-28 校准真值表)"]
    end

    subgraph L1["1. 物理信道与标准导频/码本层"]
        CH["r19_channel.py / r19_exact.py (6.7 GHz UMa 256Rx4T 信道 + RAM 冷表)"]
        DMRS["r19_dmrs.py / r19_enhanced_mu_policy.py (TS 38.211/212 DMRS)"]
        SRSP["r19_srs_pilots.py / r19_ul_codebook.py (SRS 导频与 4 端口 TPMI 码本)"]
    end

    subgraph L4["4. 零反馈体检与诊断层"]
        REF["r19_mu_reference.py (256R ≥ 16D Oracle ≥ ICE)"]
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

## 7. 公平复现与断点续跑机制

- **4 种模式严格共用同一批手机位置与信道**：在 `--csi-sweep` 四模式对照（`ICE/ICE`、`ICE/RCE`、`RCE/ICE`、`RCE/RCE`）中，同一个随机种子会生成唯一的 64 位物理撒点指纹 `drop_fingerprint_sha256`（记录每部手机的坐标、归属扇区、路损和速度），确保 4 组数据的对比完全公平。
- **串行与并行逐比特一致、缓存 100% 互通**：无论你用 `--workers 1` 串行、多线程还是 `--parallel-backend process --workers 2` 双进程并行，生成的每个种子结果都完全一致；中途调整并发数接着跑，之前跑完的种子也能直接复用。
- **原子落盘 + 双重防脏缓存**：每跑完 1 个种子，程序会先写入临时文件再一次性替换成 `seeds/seed_<N>.json`（绝不留下半截坏文件）。启用 `--resume` 时会自动比对**代码与依赖指纹**（`simulation_sha256`，涵盖核心源码、校准表与 `torch`/`sionna`/`numpy`/`scipy` 版本）和**文件内容指纹**（`payload_sha256`），一旦改过代码、换过参数或文件受损，系统会自动拒用旧缓存并重算该种子。

---

[← 返回首页](../README.md) · [物理模型 →](physical_models.md) · [性能优化 →](performance_guide.md) · [CLI & API →](api_and_cli.md)
