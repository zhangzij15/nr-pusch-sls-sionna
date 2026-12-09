[← 返回首页](../README.md) · **系统架构** · [物理模型](physical_models.md) · [CLI & API](api_and_cli.md)

# 系统架构与模块设计

`nr-pusch-sls-sionna` 采用严格的分层与因果解耦设计：**物理层多径信道与导频合成 → 导频估计、16D 波束域联合 MMSE-IRC 与链路抽象 → 因果协方差、多用户预测与 MAC 闭环 → 零反馈反事实物理校验 → 引擎、API 与自动化报告**。各层通过确定性张量契约隔离，杜绝同槽信息泄露，确保跨 CSI 条件的成对仿真比特级可复现。

**目录**：[1. 分层架构总览](#1-分层架构总览) · [2. TDD `DDDSU` 因果时序与单时隙数据流](#2-tdd-dddsu-因果时序与单时隙数据流) · [3. 核心模块职责清单](#3-核心模块职责清单) · [4. 确定性复现、代码指纹与原子断点续跑](#4-确定性复现代码指纹与原子断点续跑)

---

## 1. 分层架构总览

<p align="center">
  <img src="assets/architecture_overview.svg" alt="系统分层架构与 TDD 因果时序" width="100%" /><br />
  <em>图 1：五层解耦架构总览（左）与 TDD <code>DDDSU</code> 因果时隙执行流水线（右）。</em>
</p>

系统自顶向下划分为五个职责清晰的层次：

1. **用户接口、引擎与报告层**：由 [`run_pusch_sls.py`](../run_pusch_sls.py)、[`sls/api.py`](../sls/api.py)、[`sls/engine.py`](../sls/engine.py) 与 [`sls/reporting.py`](../sls/reporting.py) 组成，负责配置校验、预设管理、多工况成对编排、原子断点续跑与统计绘图。
2. **因果状态、预测与 MAC 闭环层**：维护 256D 公共 DFT 坐标下的历史干扰协方差、基于 $`J_0^2`$ 多普勒老化的接收机匹配多用户 SINR 预测（支持 1–2 UE 与 1–4 UE 组合及按秩 TPMI 预编码）、单/双 UE 配对 PF 调度器与双符号 FD-OCC 1–4 UE 调度器、6 上下文独立 OLLA 与 4 进程异步 Chase HARQ。
3. **导频估计、接收机与链路抽象层**：执行物理 SRS 128 维波束域经验贝叶斯估计、宽带 SVD 特征预编码或 3GPP TS 38.211 4 端口 TPMI 码本预编码（含 TS 38.213 `mode1` 单 PA 功率缩放）、16D 半酉接收波束域分层 Ledoit-Wolf `R_uu`（支持 `flat` 与色散线性斜率正交补 `linear`）及联合 MMSE-IRC 解调、失配 BICM APP 软判决 QAM 映射以及 NR Table 1 MCS 0–28（覆盖 156/144 RE/PRB 校准表）EESM/BLER 查表。
4. **精确多径信道与 3GPP 导频层**：通过 `R19ExactChannel` 实现可分离空间导向矢量与精确逐路径多普勒/时延合成，按 TS 38.211 生成 Type-1 单/双符号 DM-RS 与 Comb-2 4 端口 5 跳 Zadoff-Chu SRS，并附带 Rel-18/19 Enhanced Type-2（24 端口 / 6 UE）DCI 端口分配策略模块。
5. **零反馈物理边界校验层**：每隔 160 slots 对实际多用户共享授权执行只读反事实校验，验证 256R / 16D 参考阶梯与基于 Weyl/Fan 优超的固定/最优预编码器 $`\log\det`$ 容量上界。

<details>
<summary>展开查看模块间交互式 Mermaid 依赖图</summary>

```mermaid
flowchart TD
    subgraph L5["5. 用户接口、引擎与报告层"]
        CLI["run_pusch_sls.py / sls.__main__"]
        API["sls/api.py (SimulationConfig / PRESETS / run_simulation / run_csi_sweep)"]
        ENG["sls/engine.py (simulate / draw_channel / resumable_seed)"]
        RPT["sls/reporting.py (ECDF / Paired Bootstrap / JSON / CSV / PNG)"]
    end

    subgraph L3["3. 因果状态、预测与 MAC 闭环层"]
        TDD["tdd_traffic.py / traffic.py (DDDSU / FullBuffer / FTP3)"]
        COV["r19_causal_covariance.py (256D DFT Causal Ruu History)"]
        PRED["r19_mu_prediction.py (MatchedPrediction + J0^2 Aging)"]
        SCHED["r19_pair_scheduler.py / r19_pf_admission.py (Solo & MU Pair PF)"]
        OLLA["link_adapt.py / harq.py (6-Context OLLA + Chase HARQ)"]
    end

    subgraph L2["2. 导频估计、接收机与链路抽象层"]
        SRS["r19_srs.py (Full-Hop LS + 128-Beam Empirical Bayes + Eigen-Precoder)"]
        RX["r19_mu_radio.py / r19_mu_irc.py / r19_receiver.py (16D Beamspace Joint MMSE-IRC)"]
        SOFT["r19_soft_qam.py (Mismatched BICM APP Soft-QAM)"]
        LINK["r19_link.py / r19_low_mcs.py / pusch_bler_table.py / pusch_low_lookup.py"]
        DATA["sls/data/*.json (Calibrated MCS 0-28 AWGN LUTs)"]
    end

    subgraph L1["1. 物理信道与标准导频层"]
        CH["r19_channel.py / r19_exact.py (6.7 GHz UMa 256Rx4T Exact Ray Bank)"]
        DMRS["r19_dmrs.py (TS 38.211 Type-1 DMRS + 3-Stratum Data Grid)"]
        SRSP["r19_srs_pilots.py (TS 38.211 Comb-2 4-Port 5-Hop ZC SRS)"]
    end

    subgraph L4["4. 零反馈诊断与物理边界校验层"]
        REF["r19_mu_reference.py (256R >= 16D Oracle >= ICE)"]
        ORA["r19_mu_oracle.py (Rx Rate <= Fixed <= Optimal Log-Det)"]
        TRC["r19_feedback_trace.py (SINR Error & OLLA Trace)"]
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
    RX --> SOFT --> LINK
    DATA --> LINK
    LINK --> OLLA
    RX --> COV
    RX -. "zero-feedback audit" .-> REF
    RX -. "zero-feedback audit" .-> ORA
    LINK -. "diagnostics" .-> TRC
```

</details>

---

## 2. TDD `DDDSU` 因果时序与单时隙数据流

仿真时钟沿 5 时隙（$`2.5\ \text{ms}`$）的 `DDDSU` 周期推进：

- **特殊时隙 S（`slot % 5 == 3`）**：在最后一个 OFDM 符号（symbol 13）按错峰与双梳齿计划触发物理 SRS 探测；估计结果进入延迟发布队列，至少经 **6 个时隙** 处理延迟（例如 S3 探测最早供 U9 授权使用）后才对调度器可见。
- **上行时隙 U（`slot % 5 == 4`）**：严格遵循 **冻结因果状态 → 调度决策 → 物理接收与链路译码 → 更新因果历史与延迟反馈** 的单向顺序。

```mermaid
sequenceDiagram
    participant CLK as "Radio Calendar (DDDSU)"
    participant SRS as "r19_srs (SRS Sounding)"
    participant COV as "CausalMuCovariance"
    participant PRED as "MatchedPrediction"
    participant SCH as "PairScheduler + HARQ/OLLA"
    participant PHY as "MU-IRC Receiver + BandLink"
    participant AUD as "Counterfactual Audits"

    Note over CLK,SRS: Special Slot S (slot % 5 == 3, symbol 13)
    CLK->>SRS: Trigger staggered 5-hop Comb-2 4-port SRS
    SRS-->>SRS: Full-hop LS + 128-beam Empirical Bayes + Eigen-Precoder
    SRS->>SRS: Enqueue report (release_slot >= slot + 6)

    Note over CLK,AUD: Uplink Slot U (slot % 5 == 4)
    CLK->>COV: snapshot(slot) [strictly slot > last_observed_slot]
    SRS->>PRED: publish() released SRS reports + frozen covariance
    CLK->>PRED: advance(slot) [J0^2 quantized Doppler aging]
    PRED->>SCH: Evaluate solo (rank 1..4) & pair ((1,1)..(2,2)) SINR
    SCH->>SCH: Reserve due HARQ retries + greedy PF band assignment + 6-context OLLA MCS
    SCH->>PHY: Scheduled grants (bands, ranks, MCS, DMRS ports)
    PHY->>PHY: 16D beamspace + exact per-RE DMRS + 24-DoF stratified LW Ruu + Joint MMSE-IRC
    PHY->>PHY: 3-stratum data (sym 3,7,11) -> soft_decision_sinr -> EESM -> BLER & Chase HARQ
    PHY->>SCH: Enqueue ACK/NACK feedback (HARQ/OLLA RTT = 2 UL slots)
    PHY->>COV: observe(slot, Ruu_hat - I) [strictly post-PUSCH]
    opt "Every 160 slots (slot % 160 == 4)"
        PHY-->>AUD: check_mu_reference & check_mu_oracle (zero feedback)
    end
```

> [!IMPORTANT]
> **三大零泄露因果不变量（架构级强制执行）**
> 1. **SRS 延迟发布**：物理 SRS 报告在探测后至少间隔 `6` slots 才发布给 `MatchedPrediction`，调度器无法读取当前时隙的真实无线信道。
> 2. **干扰协方差严格因果冻结**：`CausalMuCovariance.snapshot(slot)` 显式校验 `slot > _last_slot`；当前 U 时隙测得的 24 自由度 DM-RS 残差 `R_uu` 仅在 PUSCH 解调完成后由 `observe(slot, ...)` 写入历史。
> 3. **反事实校验零反馈**：[`r19_mu_reference.py`](../sls/r19_mu_reference.py) 与 [`r19_mu_oracle.py`](../sls/r19_mu_oracle.py) 仅在解码后只读审计物理边界，其输出绝不回流至调度器、预编码器或 OLLA 状态机。

---

## 3. 核心模块职责清单

### 3.1 入口、引擎与报告层

| 模块 | 核心职责 |
| :--- | :--- |
| [`run_pusch_sls.py`](../run_pusch_sls.py) | 独立命令行入口，支持预设选择、单模式仿真、4 条件成对 CSI 扫描、断点续跑与仅重绘报告 |
| [`sls/__init__.py`](../sls/__init__.py) | 包级顶层公开接口导出（配置、执行、统计、报告与 3GPP UL 码本接口） |
| [`sls/__main__.py`](../sls/__main__.py) | 支持 `python -m sls ...` 模块方式直接调用 CLI |
| [`sls/api.py`](../sls/api.py) | 类型安全的 `SimulationConfig` 配置校验、5 套内置预设（含 `high_fidelity`）及高层执行接口 |
| [`sls/engine.py`](../sls/engine.py) | 端到端 R19 主仿真循环、信道撒点与指纹（`draw_channel` / `drop_fingerprint`）、资源编排（`allocate` / `allocate_mu`）、代码指纹哈希（`simulation_hash`）与原子断点续跑（`resumable_seed`） |
| [`sls/reporting.py`](../sls/reporting.py) | 单模式与 4 条件成对扫描统计汇总、任意种子数成对自助法置信区间、ECDF CSV/JSON 输出、出版级 CDF 绘图与 `verify_saved_ecdf` 校验 |

### 3.2 物理信道与标准导频层

| 模块 | 核心职责 |
| :--- | :--- |
| [`sls/r19_channel.py`](../sls/r19_channel.py) | 6.7 GHz UMa 7 站 21 扇区 256R×4T 拓扑与 Sionna 信道实例构建、接入判决、环绕定时差、`R19Channel`（4 组多普勒加速近似） |
| [`sls/r19_exact.py`](../sls/r19_exact.py) | `R19ExactChannel`：精确逐路径空间导向矢量与琼斯场存储、可分离 2D FFT 波束域变换、逐 RE DM-RS 合成（`beamspace_dmrs`）与全跳 SRS 线性缩并（`srs_projected_links`） |
| [`sls/r19_dmrs.py`](../sls/r19_dmrs.py) | TS 38.211 Type-1 单/双符号 DM-RS Gold QPSK + FD-OCC / TD-OCC 导频生成、+3.01 dB 功率提升、`(0,1,4,5)` 宽秩端口映射与 13/12 符号 3 时域分层布局 |
| [`sls/r19_srs_pilots.py`](../sls/r19_srs_pilots.py) | TS 38.211 Comb-2 4 端口 5 跳 Zadoff-Chu SRS 资源规划（含末跳 3-PRB 重叠）、时延受限核插值滤波器、零空间探针及重叠相关噪声根 |
| [`sls/r19_ul_codebook.py`](../sls/r19_ul_codebook.py) | TS 38.211 §6.3.1.5 完整 62 个 4 端口无变换预编码 UL TPMI 码本（Tables 6.3.1.5-3/-5/-6/-7）、3 档 `codebookSubset` 与 TS 38.213 §7.1.1 `full`/`mode1` 功率缩放 |
| [`sls/r19_enhanced_mu_policy.py`](../sls/r19_enhanced_mu_policy.py) | Rel-18/19 Enhanced Type-2 DM-RS（TS 38.212 Tables 7.3.1.1.2-62..65，最高 6 UE / 24 端口）独立 DCI 端口分配与校验工具 |

### 3.3 导频估计、接收机与链路抽象层

| 模块 | 核心职责 |
| :--- | :--- |
| [`sls/r19_srs.py`](../sls/r19_srs.py) | 物理 SRS 探测调度（`PhysicalSrs`）、128 维波束域经验贝叶斯 EM 维纳估计、宽带特征预编码器及固定 NMSE 对比基线 |
| [`sls/r19_mu_irc.py`](../sls/r19_mu_irc.py) | 局部 3-PRB 分层复数 Ledoit-Wolf 残差 `R_uu` 估计（支持 `flat` `24×sym` DoF 与色散线性斜率正交补 `linear` `12×sym` DoF）、噪声自适应曲率平滑 DMRS 信道估计、双精度联合 MMSE-IRC 权值求解与有效 SINR 评分 |
| [`sls/r19_mu_radio.py`](../sls/r19_mu_radio.py) | 多用户/单用户混合授权打包（严格校验 TS 38.212 1/2 符号端口合法性）、跨小区干扰信道组装、16D 接收波束投影与整时隙 3 分层物理层接收驱动 |
| [`sls/r19_receiver.py`](../sls/r19_receiver.py) | 开环功率控制（$`P_0, \alpha, P_{\max}`$）、每 PRB 热噪声归一化、SVD/TPMI 预编码与单/多用户公共接收状态封装 |
| [`sls/r19_soft_qam.py`](../sls/r19_soft_qam.py) | 失配 BICM APP 软判决 QAM 映射（`soft_decision_sinr`，对齐 Sionna BP `llr_max = 20.0`），结合 Gauss-Hermite 与分段 Gauss-Legendre 求积反演等效 SINR |
| [`sls/r19_link.py`](../sls/r19_link.py) | `BandLink`：NR Table 1 CP-OFDM 传输块尺寸（支持 156/144 RE/PRB）、双精度防下溢 EESM 聚合、多码块 BLER 计算与 MCS 选择 |
| [`sls/r19_low_mcs.py`](../sls/r19_low_mcs.py) | MCS 0–2 低阶 BG2/QPSK AWGN 校准表加载（156/144 RE/PRB 严格分表）与精确多码块误块率合成 |
| [`sls/pusch_bler_table.py`](../sls/pusch_bler_table.py) | Sionna Table 1 与校准大码块锚点（$`K'=3840/4096/8448`$ 及 MCS 3 接缝）统一 BLER 表、BG2/BG1 严格分界与高 SNR 对数线性尾外推 |
| [`sls/pusch_low_lookup.py`](../sls/pusch_low_lookup.py) | 底层低 MCS 校准网格与 13-PRB 特定授权（MCS 4/14/19）逻辑斯蒂拟合检索辅助 |
| `sls/data/*.json`（5 份校准文件） | [`low_mcs_awgn.json`](../sls/data/low_mcs_awgn.json) · [`low_mcs_awgn_144.json`](../sls/data/low_mcs_awgn_144.json) · [`pusch_cb_awgn.json`](../sls/data/pusch_cb_awgn.json) · [`r19_grant_awgn.json`](../sls/data/r19_grant_awgn.json) · [`r19_grant_awgn_144.json`](../sls/data/r19_grant_awgn_144.json) |

### 3.4 因果状态、调度、HARQ 与反事实校验层

| 模块 | 核心职责 |
| :--- | :--- |
| [`sls/r19_causal_covariance.py`](../sls/r19_causal_covariance.py) | `CausalMuCovariance` 与 `FrozenMuCovariance`：256 维公共 DFT 坐标指数衰减残差协方差历史、成对曝光收缩与保对角 PSD 投影 |
| [`sls/r19_mu_prediction.py`](../sls/r19_mu_prediction.py) | 确定性 8 方向选择（`select_directions` / `group_directions`）与 `MatchedPrediction`（接收机匹配联合 MMSE 预判 + $`J_0^2`$ 多普勒老化 + RCE 失配保守方差） |
| [`sls/r19_pair_scheduler.py`](../sls/r19_pair_scheduler.py) | 单符号 DM-RS 扇区逐子带单用户/双用户配对贪心 PF 调度器、HARQ 重传预留及增量配对收益评估 |
| [`sls/r19_fd_occ_scheduler.py`](../sls/r19_fd_occ_scheduler.py) | 双符号 DM-RS FD-OCC 多用户 PF 调度器（支持单子带 1–4 UE 共享 `{0..3}` 端口及单用户 Rank 3/4 TD-OCC `(0,1,4)/(0,1,4,5)` 授权） |
| [`sls/r19_pf_admission.py`](../sls/r19_pf_admission.py) | 候选 UE 准入过滤、最低 MCS 兜底、防饿死周期探针（`floor_probe_ms`）与单流抢救（`rank1_rescue`）逻辑 |
| [`sls/link_adapt.py`](../sls/link_adapt.py) | 6 上下文独立 OLLA 状态机（`solo1..4`, `mu1`, `mu2`）与延迟 ACK/NACK 反馈队列 |
| [`sls/harq.py`](../sls/harq.py) | 4 进程异步停等 HARQ 管理器、每 `(freq, layer, stratum)` 线性 Chase 合并与单调条件重传 BLER 结算 |
| [`sls/traffic.py`](../sls/traffic.py) · [`sls/tdd_traffic.py`](../sls/tdd_traffic.py) · [`sls/config.py`](../sls/config.py) | Full-Buffer 与 3GPP FTP3 业务缓存（载荷预留/确认/释放）、`DDDSU` TDD 帧日历及基础网络参数常量 |
| [`sls/r19_mu_reference.py`](../sls/r19_mu_reference.py) | 零反馈反事实阶梯审计：验证 256R 全阵列理想参考 $`\ge`$ 16D 波束域理想参考 $`\ge`$ 16D ICE |
| [`sls/r19_mu_oracle.py`](../sls/r19_mu_oracle.py) | 零反馈容量上界审计：验证接收机和速率 $`\le`$ 固定预编码器 $`\log\det`$ $`\le`$ 迭代注水最优预编码器 $`\log\det`$ 及预编码器半酉性 |
| [`sls/r19_feedback_trace.py`](../sls/r19_feedback_trace.py) | 预测 SINR 误差（MAE / 偏置）、OLLA 轨迹与调度配对率运行期诊断记录 |

---

## 4. 确定性复现、代码指纹与原子断点续跑

- **成对实验共享物理撒点与原生共享信道并行（`--workers`）**：在 4 条件扫描（`ICE/ICE`、`ICE/RCE`、`RCE/ICE`、`RCE/RCE`）中，同一个 `seed` 通过 `draw_channel` 仅生成一次网络拓扑与多径信道快照，并输出 64 位十六进制 `drop_fingerprint_sha256`（涵盖 UE 坐标、服务扇区、路径损耗与速度）。当启用 `--workers 2..4` 时，[`sls/api.py`](../sls/api.py) 为只读信道安装线程局部 `home(slot)` 缓存并在主线程预热全部只读 LUT（波束域变换、DMRS 导频投影、软判决 QAM 节点与 3GPP 码本），在共享默认 CUDA Stream 上重叠 CPU 调度与 GPU 计算——既避免多 Stream 显存池翻倍，又与串行 `--workers 1` 保持**逐比特完全一致**且 100% 互通缓存。
- **原子持久化与断点恢复**：单种子结果均经 `save_json()` 先写入同目录临时文件再执行原子替换（严格禁用 `NaN` / `Infinity`），支持长时 GPU/CPU 作业在任意种子边界安全中断并无损续跑。

> [!NOTE]
> **双重 SHA-256 缓存安全屏障（`simulation_sha256` + `seed_payload_sha256`）**
> 每次执行均对 `sls/engine.py`、全部启用的核心 `sls/` 模块源码、对应 RE/PRB 校准 `sls/data/*.json`、Sionna 内置 `PDSCH_table1.json` 以及 `sionna`/`torch`/`numpy`/`scipy` 版本号计算 `simulation_sha256`，并对每个种子的 JSON 内容计算 `payload_sha256`。启用 `--resume` 时，只要代码、依赖版本、配置参数或文件内容存在任何差异，系统都会自动拒绝复用过期缓存并重新仿真该种子。

---

[← 返回首页](../README.md) · [物理模型 →](physical_models.md)
