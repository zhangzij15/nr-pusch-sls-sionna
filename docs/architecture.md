[← 返回首页](../README.md) · **系统架构** · [物理模型](physical_models.md) · [CLI & API](api_and_cli.md) · [实验基准](benchmarks.md)

# 系统架构与模块设计

本文说明 `nr-pusch-sls-sionna` 的 **TDD `DDDSU` 四步因果流水线**、**五层模块架构**、**零泄露防线**、**全仓模块地图**与**二次开发入口**。

**目录**：[1. 系统与建模边界](#1-系统与建模边界) · [2. TDD DDDSU 四步流水线](#2-tdd-dddsu-四步流水线) · [3. 五层解耦架构与时序](#3-五层解耦架构与时序) · [4. 三大零泄露因果铁律](#4-三大零泄露因果铁律) · [5. 核心模块地图](#5-核心模块地图) · [6. 二次开发与复现机制](#6-二次开发与复现机制)

---

## 1. 系统与建模边界

系统在 6.7 GHz UMa 7 站 21 扇区（`32R/64R/128R/256R × 4T`，100 MHz / 273 PRB 分为 5 子带 `(65, 65, 65, 65, 13)`，最多 210 UE）上逐时隙运行，默认优先使用 CUDA GPU，同时兼容 CPU。

| 层次 | 覆盖内容 |
| :--- | :--- |
| **精确显式建模** | TR 38.901 多径射线信道；Comb-2 4 端口 5 跳 SRS 与单/双符号 Type-1 DM-RS；3GPP 4T 62-TPMI 码本与 `mode1`；16D 波束域联合 MMSE-IRC 与 `flat`/`linear` 残差 `R_uu`；因果干扰账本、1–4 UE PF 调度、6/7 上下文 OLLA、4 进程 Chase HARQ、Full Buffer / FTP3 队列。 |
| **实测校准抽象** | LDPC 译码采用“失配 APP 软判决 QAM → 3 时域分层 EESM → AWGN 实测校准表（`sls/data/*.json`）”求 BLER；接收阵列经 2D DFT 压缩至 16D 波束域，并每 160 时隙以只读审计核验压缩损耗。 |
| **建模范围之外** | 下行时隙 `D` 的 PDSCH/PDCCH 传输与反馈误码（ACK/NACK 为 2 上行时隙确定性时延）；高层协议栈（RLC/PDCP/RRC）；射频模拟非理想损伤。 |

---

## 2. TDD `DDDSU` 四步流水线

帧周期固定为 5 时隙（`30 kHz` SCS，`0.5 ms`/slot，`2.5 ms`/周期）：`D`（`slot % 5 ∈ {0, 1, 2}`）仅推进业务到达时钟；`S`（`slot % 5 == 3`）末符号发射 SRS；`U`（`slot % 5 == 4`）完成调度、接收与反馈闭环。

| 阶段 | 时机 | 核心动作与关键约束 |
| :--- | :--- | :--- |
| **1. SRS 探测** | 特殊时隙 `S` | 终端发送 4 端口 Comb-2 5 跳 SRS；基站波束域经验贝叶斯去噪并计算 SVD/TPMI 预编码，结果进入延迟队列（**至少 ≥ 6 时隙后**才向调度器发布）。 |
| **2. 因果预测与调度** | 上行时隙 `U`（调度前） | 冻结全阵列历史干扰账本并发布到期 SRS；结合 $J_0^2$ 多普勒老化预测单用户（1–4 层）与多用户共享（单符号 ≤2 UE，双符号 FD-OCC ≤4 UE）SINR；先预留到期 HARQ 重传，再按 PF 效用与 6/7 上下文 OLLA 选 MCS 0–28。 |
| **3. 16D 联合接收** | 上行时隙 `U`（物理接收） | 按选定的 8 方向双极化（16D）逐路径合成目标与全网同频干扰；局部 3-PRB 导频估计信道与 `R_uu`（`flat`/`linear`），求解联合 MMSE-IRC，再经失配软判决 QAM → 3 分层 EESM → 查表得 BLER。 |
| **4. 记账、重传与写回** | 上行时隙 `U`（解码后） | 成功比特计入吞吐量，NACK 进入 4 进程异步 Chase HARQ；ACK/NACK 延迟 2 个上行机会更新 OLLA；实测超额干扰 `R_uu - I` 仅在解码结束后写回历史账本。 |

---

## 3. 五层解耦架构与时序

<p align="center">
  <img src="assets/architecture_overview.svg" alt="五层解耦架构与 TDD DDDSU 因果流水线" width="100%" /><br />
  <em>图 1：五层解耦架构总览（左）与 TDD <code>DDDSU</code> 因果时隙执行流水线（右）。</em>
</p>

<details>
<summary>展开查看单时隙严格因果时序图（Mermaid Sequence）</summary>

```mermaid
sequenceDiagram
    participant CLK as Radio Calendar · DDDSU
    participant SRS as r19_srs · SRS 探测
    participant COV as CausalMuCovariance · 干扰账本
    participant PRED as MatchedPrediction · MU 预测
    participant SCH as Scheduler + HARQ/OLLA · 调度重传
    participant PHY as MU-IRC + BandLink · 物理接收
    participant AUD as Counterfactual Audits · 只读校验

    Note over CLK,SRS: 特殊时隙 S（slot % 5 == 3，符号 13）
    CLK->>SRS: 触发错峰 5 跳 Comb-2 4 端口 SRS 探测
    SRS-->>SRS: 全跳 LS + 波束经验贝叶斯去噪 + 预编码器
    SRS->>SRS: 写入延迟发布队列（release_slot >= slot + 6）

    Note over CLK,AUD: 上行时隙 U（slot % 5 == 4）
    CLK->>COV: snapshot(slot) 冻结历史干扰（强制 slot > 上次观测）
    SRS->>PRED: publish() 发布已到期探路报告
    CLK->>PRED: advance(slot) 按 J0^2 量化表更新多普勒老化
    PRED->>SCH: 输出单用户（Rank 1..4）与共享（1..4 UE）预测 SINR
    SCH->>SCH: 预留到期 HARQ 重传 + PF 排班 + 6/7 上下文 OLLA 选 MCS
    SCH->>PHY: 下发授权（频段、层数、MCS、DM-RS 端口）
    PHY->>PHY: 16D 波束域 + 逐 RE DM-RS + Ledoit-Wolf Ruu + 联合 MMSE-IRC
    PHY->>PHY: 3 分层数据接收 → 软判决 SINR → EESM → BLER / Chase 合并
    PHY->>SCH: 回报 ACK/NACK（2 上行时隙后生效）
    PHY->>COV: observe(slot, Ruu_hat - I)（仅解码后写回）
    opt 每 160 时隙抽检一次（slot % 160 == 4）
        PHY-->>AUD: 校验全阵列 >= 16D Oracle >= ICE 与容量上界（零反馈）
    end
```

</details>

<details>
<summary>展开查看五层模块依赖关系图（Mermaid Flowchart）</summary>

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
        SRS["r19_srs.py（SRS 探测估计与预编码）"]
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
        REF["r19_mu_reference.py（全阵列 >= 16D Oracle >= ICE）"]
        ORA["r19_mu_oracle.py（速率 <= 固定预编码 <= 最优容量上界）"]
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

## 4. 三大零泄露因果铁律

| 因果防线 | 强制校验模块 | 运行期保障机制 |
| :--- | :--- | :--- |
| **SRS 延迟发布（≥ 6 时隙）** | [`sls/r19_receiver.py`](../sls/r19_receiver.py) | `pilot_ls` 模式强制 `delay >= 6` 且探测落在 `S` 时隙（`slot % 5 == 3`），仅在 `next_sound + delay <= calendar_slot` 时发布。 |
| **干扰先冻结、解码后写回** | [`sls/r19_causal_covariance.py`](../sls/r19_causal_covariance.py) | `snapshot(slot)` 强制读取时隙严格晚于上次观测（否则抛 `ValueError`）；`observe()` 仅在 PUSCH 解码结束后单调递增写入。 |
| **只读反事实体检（零反馈）** | [`sls/r19_mu_radio.py`](../sls/r19_mu_radio.py) · [`sls/r19_mu_reference.py`](../sls/r19_mu_reference.py) · [`sls/r19_mu_oracle.py`](../sls/r19_mu_oracle.py) | 每 160 时隙旁路核验“全阵列 ≥ 16D Oracle ≥ ICE”与 Weyl/Fan 容量上界，结果绝不回流至调度或 OLLA。 |

---

## 5. 核心模块地图

仓库由 **35 个 `sls/` 模块**、**1 个根入口**（[`run_pusch_sls.py`](../run_pusch_sls.py)）、**2 个工具脚本**（`tools/`）与 **4 份 AWGN 校准表**（`sls/data/*.json`）组成：

| 分层 | 模块文件 | 核心职责 |
| :--- | :--- | :--- |
| **入口与编排** | [`run_pusch_sls.py`](../run_pusch_sls.py) · [`sls/__main__.py`](../sls/__main__.py) · [`sls/__init__.py`](../sls/__init__.py) | CLI 启动入口与 36 个顶层公开 API 门面导出 |
| **配置与引擎** | [`sls/api.py`](../sls/api.py) · [`sls/engine.py`](../sls/engine.py) · [`sls/result_io.py`](../sls/result_io.py) · [`sls/reporting.py`](../sls/reporting.py) | `SimulationConfig`/5 套预设/并发编排；主仿真循环、6/7 上下文 OLLA 与断点签名；原子落盘/回滚；配对自助法与自动出图 |
| **信道与导频** | [`sls/config.py`](../sls/config.py) · [`sls/r19_array.py`](../sls/r19_array.py) · [`sls/r19_channel.py`](../sls/r19_channel.py) · [`sls/r19_exact.py`](../sls/r19_exact.py) | 基础常量、32R–256R 阵面校验、Sionna UMa 拓扑与精确可分离逐路径射线合成 |
| **3GPP 导频/码本** | [`sls/r19_dmrs.py`](../sls/r19_dmrs.py) · [`sls/r19_srs_pilots.py`](../sls/r19_srs_pilots.py) · [`sls/r19_ul_codebook.py`](../sls/r19_ul_codebook.py) · [`sls/r19_enhanced_mu_policy.py`](../sls/r19_enhanced_mu_policy.py) | 单/双符号 Type-1 DM-RS、5 跳 Comb-2 SRS、62-TPMI 4T 码本（`mode1`）与独立 Rel-18/19 Type-2 端口校验工具 |
| **估计与接收** | [`sls/r19_srs.py`](../sls/r19_srs.py) · [`sls/r19_receiver.py`](../sls/r19_receiver.py) · [`sls/r19_mu_radio.py`](../sls/r19_mu_radio.py) · [`sls/r19_mu_irc.py`](../sls/r19_mu_irc.py) | 经验贝叶斯 SRS 估计、开环功控与延迟队列、16D 联合 MMSE-IRC 与 `flat`/`linear` `R_uu` |
| **软判决与链路** | [`sls/r19_soft_qam.py`](../sls/r19_soft_qam.py) · [`sls/r19_link.py`](../sls/r19_link.py) · [`sls/r19_low_mcs.py`](../sls/r19_low_mcs.py) · [`sls/pusch_bler_table.py`](../sls/pusch_bler_table.py) · [`sls/pusch_low_lookup.py`](../sls/pusch_low_lookup.py) | 失配 APP 软判决 QAM、156/144-RE TBS/EESM 与 4 份 AWGN 校准表（[`r19_edge_awgn.json`](../sls/data/r19_edge_awgn.json)、[`low_mcs_awgn.json`](../sls/data/low_mcs_awgn.json)、[`low_mcs_awgn_144.json`](../sls/data/low_mcs_awgn_144.json)、[`pusch_cb_awgn.json`](../sls/data/pusch_cb_awgn.json)） |
| **预测与调度** | [`sls/r19_causal_covariance.py`](../sls/r19_causal_covariance.py) · [`sls/r19_mu_prediction.py`](../sls/r19_mu_prediction.py) · [`sls/r19_pair_scheduler.py`](../sls/r19_pair_scheduler.py) · [`sls/r19_fd_occ_scheduler.py`](../sls/r19_fd_occ_scheduler.py) · [`sls/r19_pf_admission.py`](../sls/r19_pf_admission.py) | 因果干扰账本、$J_0^2$ 多普勒老化预测、单/双符号 1–4 UE PF 调度、兜底探针与 `rank1_rescue` |
| **HARQ 与业务** | [`sls/link_adapt.py`](../sls/link_adapt.py) · [`sls/harq.py`](../sls/harq.py) · [`sls/traffic.py`](../sls/traffic.py) · [`sls/tdd_traffic.py`](../sls/tdd_traffic.py) | 基础链路自适应与 OLLA、4 进程 Chase HARQ、Full Buffer / FTP3 比特守恒队列与 `DDDSU` 日历 |
| **只读体检** | [`sls/r19_mu_reference.py`](../sls/r19_mu_reference.py) · [`sls/r19_mu_oracle.py`](../sls/r19_mu_oracle.py) · [`sls/r19_feedback_trace.py`](../sls/r19_feedback_trace.py) | 全阵列/16D 阶梯校验、$\log\det$ 容量上界校验与 OLLA/预测轨迹诊断 |
| **标定与专题工具** | [`tools/calibrate_r19_edge_bler.py`](../tools/calibrate_r19_edge_bler.py) · [`tools/run_r19_ftp3_study.py`](../tools/run_r19_ftp3_study.py) | 13-PRB AWGN 标定与 6 组配对 FTP Model 3 20 s 稳态评估（含 RU 统计与 `--replot-only`） |

---

## 6. 二次开发与复现机制

### 常见定制入口

| 定制目标 | 优先入口 | 注意事项 |
| :--- | :--- | :--- |
| 调规模、阵面、功控或预设 | [`sls/api.py`](../sls/api.py) · [CLI & API 手册](api_and_cli.md) | 无需改源码，通过 CLI 或 `preset_config(...)` 覆盖即可 |
| 改进调度、配对或准入 | [`sls/r19_pair_scheduler.py`](../sls/r19_pair_scheduler.py) · [`sls/r19_fd_occ_scheduler.py`](../sls/r19_fd_occ_scheduler.py) · [`sls/r19_pf_admission.py`](../sls/r19_pf_admission.py) | 严禁读取当前时隙真实信道，仅使用冻结后的 `CausalMuCovariance` 与 `MatchedPrediction` |
| 修改估计、`R_uu` 或码本 | [`sls/r19_srs.py`](../sls/r19_srs.py) · [`sls/r19_mu_irc.py`](../sls/r19_mu_irc.py) · [`sls/r19_ul_codebook.py`](../sls/r19_ul_codebook.py) | 同步核对 [`sls/r19_mu_prediction.py`](../sls/r19_mu_prediction.py) 一致性及 `check_mu_oracle` 合法性 |
| 扩展业务源或重做标定 | [`sls/traffic.py`](../sls/traffic.py) · [`tools/run_r19_ftp3_study.py`](../tools/run_r19_ftp3_study.py) · [`tools/calibrate_r19_edge_bler.py`](../tools/calibrate_r19_edge_bler.py) | 与 `HarqManager` 保持载荷预留/确认比特守恒；156/144-RE 校准表严格分离 |

### 改代码后的 3 步校验与复现保障

1. **守住因果与比特守恒** → 2. **运行 `pytest` 与 `--preset smoke`** → 3. **确认只读审计零告警并隔离 `--output`**。
- **公平复现与安全续跑**：`--csi-sweep` 通过 64 位物理撒点指纹 `drop_fingerprint_sha256` 保证 4 工况同撒点；串行/并发结果逐比特一致；每种子独立原子落盘，续跑校验 `simulation_hash` 与 `payload_sha256`；报告替换异常时由 [`sls/result_io.py`](../sls/result_io.py) 自动逆序回滚。

---

[← 返回首页](../README.md) · [物理模型 →](physical_models.md) · [CLI & API →](api_and_cli.md) · [实验基准 →](benchmarks.md)
