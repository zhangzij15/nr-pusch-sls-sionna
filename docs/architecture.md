# 系统架构与模块设计

`nr-pusch-sls-sionna` 是一个面向 3GPP Release 19（6.7 GHz UMa、256R×4T）上行 PUSCH 的端到端系统级仿真器（SLS）。整体架构采用严格的分层与因果解耦设计：**物理层传播与导频合成、16 维波束域联合 MMSE-IRC 接收机、失配软判决链路抽象、因果预测与配对调度闭环、反事实物理校验**之间通过清晰的数据契约连接，杜绝信息泄露（oracle leakage）并确保跨条件成对实验比特级可复现。

---

## 1. 分层架构总览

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

---

## 2. TDD `DDDSU` 因果时序与单时隙数据流

系统按 5 时隙（$2.5\ \text{ms}$）的 `DDDSU` TDD 帧结构逐时隙推进：
- **特殊时隙 S（`slot % 5 == 3`）**：按错峰与双梳齿计划触发物理 SRS 探测；估计结果写入延迟发布队列，至少经过 **6 个时隙**（如 S3 探测最早作用于 U9）方才对调度器可见。
- **上行时隙 U（`slot % 5 == 4`）**：严格按“先冻结因果状态 → 调度决策 → 物理接收与译码 → 写入因果历史与延迟反馈”顺序执行，杜绝同槽穿越。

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

---

## 3. 核心模块职责清单

### 3.1 入口、引擎与报告层

| 文件 | 核心职责 |
| --- | --- |
| `run_pusch_sls.py` | 统一命令行入口，支持预设选择、单模式仿真、4 条件成对 CSI 扫描、断点续跑与仅重绘报告 |
| `sls/__init__.py` | 包级顶层公开接口导出（`SimulationConfig`, `PRESETS`, `preset_config`, `run_simulation`, `run_csi_sweep` 等） |
| `sls/__main__.py` | 支持 `python -m sls ...` 模块方式直接调用 CLI |
| `sls/api.py` | 类型安全的 `SimulationConfig` 配置校验、4 套内置预设（`smoke` / `quick` / `outdoor_4mode` / `mixed_210ue`）及高层执行接口 |
| `sls/engine.py` | 端到端 R19 主仿真循环、信道撒点与指纹（`draw_channel` / `drop_fingerprint`）、单用户与多用户资源编排（`allocate` / `allocate_mu`）、代码指纹哈希（`simulation_hash`）与原子种子持久化（`resumable_seed`） |
| `sls/reporting.py` | 单模式与 4 条件成对扫描统计汇总、任意种子数成对自助法（paired bootstrap）置信区间、ECDF CSV/JSON 输出、出版级 CDF 绘图与一致性自校验 |

### 3.2 物理信道与标准导频层

| 文件 | 核心职责 |
| --- | --- |
| `sls/r19_channel.py` | 6.7 GHz UMa 7 站 21 扇区 256R×4T 拓扑与 Sionna 信道实例构建、接入判决、环绕定时差、`R19Channel`（4 组多普勒近似） |
| `sls/r19_exact.py` | `R19ExactChannel`：精确逐路径空间导向矢量与琼斯场存储、可分离 2D FFT 波束域变换、逐 RE DM-RS 合成（`beamspace_dmrs`）与全跳 SRS 线性缩并（`srs_projected_links`） |
| `sls/r19_dmrs.py` | TS 38.211 Type-1 单符号 DM-RS Gold QPSK + FD-OCC 导频生成、+3 dB 功率提升、最小二乘投影表与 3 时域分层常量 |
| `sls/r19_srs_pilots.py` | TS 38.211 Comb-2 4 端口 5 跳 Zadoff-Chu SRS 资源规划（含末跳 3-PRB 重叠）、时延受限核插值滤波器、零空间探针及重叠相关噪声根 |

### 3.3 导频估计、接收机与链路抽象层

| 文件 | 核心职责 |
| --- | --- |
| `sls/r19_srs.py` | 物理 SRS 探测调度（`PhysicalSrs`）、128 维波束域经验贝叶斯 EM 维纳估计、宽带特征预编码器及固定 NMSE 对比基线 |
| `sls/r19_mu_irc.py` | 局部 3-PRB 24 自由度分层复数 Ledoit-Wolf 残差 `R_uu` 估计、噪声自适应曲率平滑 DMRS 信道估计、双精度联合 MMSE-IRC 权值求解与有效 SINR 评分 |
| `sls/r19_mu_radio.py` | 多用户/单用户混合授权打包、跨小区干扰信道组装、16D 接收波束投影与整时隙 3 分层物理层接收驱动 |
| `sls/r19_receiver.py` | 功率控制计算（`P_0, α, P_max`）、开环每 PRB 信噪比缩放、单用户 16D 波束域接收机及公共接收状态封装 |
| `sls/r19_soft_qam.py` | 失配 BICM APP 软判决 QAM 映射（`soft_decision_sinr`，对齐 Sionna BP `llr_max = 20.0`），结合 Gauss-Hermite 与分段 Gauss-Legendre 高精度求积反演等效 SINR |
| `sls/r19_link.py` | `BandLink`：NR Table 1 CP-OFDM 传输块尺寸（TBS）、双精度防下溢 EESM 聚合、多码块 BLER 计算与 MCS 选择 |
| `sls/r19_low_mcs.py` | MCS 0–2 低阶 BG2/QPSK AWGN 校准表加载与精确多码块误块率合成 |
| `sls/pusch_bler_table.py` | Sionna Table 1 与校准大码块锚点（$K'=3840/4096/8448$ 及 MCS 3 接缝）的统一 BLER 表接口、BG2/BG1 严格分界与高 SNR 对数线性尾外推 |
| `sls/pusch_low_lookup.py` | 底层低 MCS 校准网格与 13-PRB 特定授权（MCS 4/14/19）逻辑斯蒂拟合检索辅助 |
| `sls/data/*.json` | 3 份经链路级 AWGN 仿真校准的只读查找表：`low_mcs_awgn.json`、`pusch_cb_awgn.json`、`r19_grant_awgn.json` |

### 3.4 因果状态、调度、HARQ 与反事实校验层

| 文件 | 核心职责 |
| --- | --- |
| `sls/r19_causal_covariance.py` | `CausalMuCovariance` 与 `FrozenMuCovariance`：256 维公共 DFT 坐标指数衰减残差协方差历史、成对曝光收缩与保对角 PSD 投影 |
| `sls/r19_mu_prediction.py` | 确定性 8 方向选择（`select_directions` / `group_directions`）与 `MatchedPrediction`（接收机匹配联合 MMSE 预判 + $J_0^2$ 多普勒老化 + RCE 失配保守方差） |
| `sls/r19_pair_scheduler.py` | 扇区逐子带单用户/双用户配对贪心 PF 调度器、HARQ 重传预留及重传-新传增量配对收益评估 |
| `sls/r19_pf_admission.py` | 候选 UE 准入过滤、最低 MCS 兜底、防饿死周期探针（`floor_probe_ms`）与单流抢救（`rank1_rescue`）逻辑 |
| `sls/link_adapt.py` | 6 上下文独立 OLLA 状态机（`solo1..4`, `mu1`, `mu2`）与延迟 ACK/NACK 反馈队列 |
| `sls/harq.py` | 4 进程异步停等 HARQ 管理器、每 `(freq, layer, stratum)` 线性 Chase 合并与单调条件重传 BLER 结算 |
| `sls/traffic.py` / `sls/tdd_traffic.py` / `sls/config.py` | Full-Buffer 与 3GPP FTP3 业务缓存管理（载荷预留/确认/释放）、`DDDSU` TDD 帧日历及基础网络参数常量 |
| `sls/r19_mu_reference.py` | 零反馈反事实阶梯审计：验证 256R 全阵列理想参考 $\ge$ 16D 波束域理想参考 $\ge$ 16D ICE |
| `sls/r19_mu_oracle.py` | 零反馈容量上界审计：验证接收机和速率 $\le$ 固定预编码器 $\log\det$ $\le$ 迭代注水最优预编码器 $\log\det$ 及预编码器半酉性 |
| `sls/r19_feedback_trace.py` | 预测 SINR 误差（MAE/偏置）、OLLA 轨迹与调度配对率运行期诊断记录 |

---

## 4. 确定性复现、代码指纹与原子断点续跑

1. **成对实验共享信道撒点**：在 4 条件扫描（`ICE/ICE`、`ICE/RCE`、`RCE/ICE`、`RCE/RCE`）中，同一个 `seed` 通过 `draw_channel` 仅生成一次网络拓扑与多径信道快照，并记录 `drop_fingerprint`（UE 坐标、服务扇区、路径损耗与速度的加密摘要）。四种 CSI 模式在完全相同的物理撒点与独立隔离的接收机噪声流上并行对照，从而支持高精度成对统计检验（paired bootstrap）。
2. **代码与配置双指纹校验（`simulation_sha256` + `seed_payload_sha256`）**：每次运行均对 `sls/engine.py` 及全部核心 `sls/` 模块源码计算 `simulation_sha256`，并对每个种子的结果字典计算内容摘要 `seed_payload_sha256`。启用 `--resume` 时，系统严格核验已有 `seeds/seed_<N>.json` 的配置参数、种子编号与代码指纹；任何不一致都会显式拒绝复用或重新计算，防止混用过期缓存。
3. **原子落盘与零残留**：单种子结果通过临时文件写入后原子替换至目标 JSON，支持长时多核/GPU 作业在任意种子边界安全中断并无损续跑。
