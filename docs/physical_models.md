[← 返回首页](../README.md) · [系统架构](architecture.md) · **物理模型** · [CLI & API](api_and_cli.md)

# 物理层与系统级数学模型说明书

本文档系统阐述 `nr-pusch-sls-sionna` 6.7 GHz 上行 PUSCH 3GPP Release 19 系统级仿真器（SLS）的物理建模、信号处理算法、链路级抽象与因果调度闭环。文中所有符号、张量维度与数值常数均严格对齐 [`sls/`](../sls) 核心源码。

## 阅读导引与核心术语大白话速查表

> [!TIP]
> **怎么读这份文档？**
> - **只想快速看懂物理直觉**：花 2 分钟扫完下方的**大白话速查表**，然后顺着全文绿色 **`Tip（通俗理解）`** 卡片往下读，不看公式也能串起整套物理闭环。
> - **核对 3GPP 协议细节与论文公式**：直接查看正文公式推导、参数表与数值细节折叠栏——两套视角严格对应同一份源码。

| 核心术语 | 一句话大白话 | 在系统中的关键作用 |
| :--- | :--- | :--- |
| **可选基站阵面 × 4T 无线信道**（16 维波束空间压缩） | 手机信号在楼宇间反射成多条射线，但能量集中在少数来波方向；基站用 2D FFT 挑出最关键的 **8 个方向 × 2 极化 = 16 维**波束空间。 | 每扇区支持 **32R / 64R / 128R / 256R**、终端 4T；保留绝大多数目标能量，同时大幅压缩后续矩阵估计维度与噪声。 |
| **SRS vs DM-RS** | **SRS** 是手机定期做的“全频段体检”，**DM-RS** 是随每个数据包附带的“实时校准尺”。 | SRS 帮基站提前摸清方向、强弱与建议层数；DM-RS 负责在收包瞬间对齐实时信道并估算同频干扰。 |
| **ICE vs RCE** | **ICE** 是零误差的“上帝视角”，**RCE** 是靠带噪、受邻区碰撞导频现场估测的现实模式。 | 同物理撒点对照两者，可精准拆解“探路（SRS）误差”与“解调（DM-RS）误差”各自的吞吐量代价。 |
| **MMSE-IRC 联合接收机** | 嘈杂会场里的专业定向调音师：在 16 维波束空间里拆清本小区信号，并朝干扰方向主动“挖零陷”。 | 在同一频段内联合解耦本小区 **1–4 部手机**（单符号 ≤2 UE、双符号 ≤4 UE）的多路数据流，同时压制外小区同频干扰。 |
| **$`\mathbf{R}_{uu}`$ 干扰协方差估计**（`flat` vs `linear`） | 从 DM-RS 残差里估算干扰方向与强度；`flat` 假设单 PRB 内信道平坦，`linear` 额外扣掉一次频域斜率。 | 在强多径（强色散）下，`linear` 避免把自家信号的频域弯曲误当成外来干扰，大幅提升干扰协方差精度。 |
| **码本预编码**（Rel-19 TPMI vs 理想 SVD） | **理想 SVD** 像连续“无级变速”；商用 Rel-19 **码本 TPMI** 从 3GPP 固定表格选离散挡位。 | 支持 `partialAndNonCoherent` 等相干子集与 `mode1` 单功放限幅规则（停用端口按比例降总功率），贴近真实 5G 终端。 |
| **软判决 LLR 失配映射** | 高阶 16/64-QAM 星座很密，信道估偏一点就会让比特“判反还很自信”，不能只看简单能量比。 | 精确量化信道幅相/方差失配与译码器 ±20 限幅下的软信息损失，避免低估真实译码代价。 |
| **EESM、BLER 查表、OLLA 与 HARQ** | **EESM** 按短板折算整包等效信噪比，**BLER 表**查出错率，**OLLA** 像“刹车/油门”，**HARQ** 把错包叠起来重传。 | OLLA 将首传误块率稳在 ~10%，4 进程 Chase HARQ 线性叠加历次软判决 SINR，兼顾吞吐与可靠性。 |

## 关键系统参数速查卡

| 维度 | 核心规格 | 维度 | 核心规格 |
| :--- | :--- | :--- | :--- |
| **载波与帧结构** | $`6.7\ \text{GHz}`$ UMa · $`30\ \text{kHz}`$ SCS · `DDDSU`（$`0.5\ \text{ms}`$/slot） | **接收机架构** | 16D 半酉波束域联合 MMSE-IRC + 24-DoF 残差 $`\widehat{\mathbf{R}}_{uu}`$ |
| **带宽与子带** | $`100\ \text{MHz}`$ / $`273\ \text{PRB}`$ · 5 子带 `(65,65,65,65,13)` | **SRS 探测** | Comb-2 · 4 端口 · 5 跳全带 · 波束域经验贝叶斯去噪 |
| **蜂窝与阵列** | 7 站 21 扇区（$`\text{ISD}=500\ \text{m}`$）· 双极化，默认 `256R × 4T` | **链路与解码** | 失配 APP 软判决 QAM · 3 分层 EESM · NR Table 1 MCS 0–28 |
| **功率控制** | TS 38.213 开环功控（$`P_0=-96\ \text{dBm},\ \alpha=0.8,\ P_{\max}=17\ \text{dBm}`$） | **MAC 闭环** | 4 进程 Chase HARQ · 分场景 OLLA · 因果配对 PF 调度 |

<details>
<summary>展开查看核心数学符号与源码对照表</summary>

| 数学符号 | 物理含义与单位 | 对应源码变量 / 核心模块 |
| :--- | :--- | :--- |
| $`N_{\mathrm{rx}},\ D = N_{\mathrm{rx}}/2`$ | 每扇区接收端口总数（32 / 64 / 128 / 256）与空间方向数 | `num_rx_ant` · [`r19_array.py`](../sls/r19_array.py) (`rx_panel`) |
| $`\mathbf{H}_{c,u}(f, t)`$ | 扇区 $`c`$ 到终端 $`u`$ 在频点 $`f`$、时刻 $`t`$ 的 $`N_{\mathrm{rx}} \times 4`$ 复信道 | `R19ExactChannel` · [`r19_exact.py`](../sls/r19_exact.py) |
| $`\tau_{c,u}`$ | 非服务扇区相对服务扇区的 3D 几何传播时延差（$`\text{s}`$） | [`r19_exact.py`](../sls/r19_exact.py) · [`r19_channel.py`](../sls/r19_channel.py) |
| $`P_{\text{tx}},\ N_0`$ | UE 总发射功率（$`\text{dBm}`$）与单 PRB 热噪声底（$`\text{W}`$） | [`r19_receiver.py`](../sls/r19_receiver.py) · [`r19_mu_prediction.py`](../sls/r19_mu_prediction.py) (`prb_w_over_noise`) |
| $`\widehat{\mathbf{H}}_{\text{SRS}},\ \mathbf{G}_{u,b}`$ | 经验贝叶斯去噪后 SRS 信道估计与 $`4 \times 4`$ 宽带格拉姆矩阵 | `estimate_sounding` · [`r19_srs.py`](../sls/r19_srs.py) |
| $`\mathbf{W}_{u,b,r}`$ | 3GPP TS 38.211 4 端口 UL 码本预编码矩阵（含 `mode1` 缩放） | `candidate_tpmis` / `raw_codebook_matrices` · [`r19_ul_codebook.py`](../sls/r19_ul_codebook.py) |
| $`\widehat{\mathbf{R}}_{uu}`$ | 16D 波束域残差干扰加噪声协方差估计（`flat` / `linear`） | `covariance_from_snapshots` · [`r19_mu_irc.py`](../sls/r19_mu_irc.py) |
| $`\mathbf{W},\ g_l,\ \hat{g}_l,\ I_l,\ \hat{\sigma}_l^2`$ | 联合 MMSE-IRC 合并矩阵、真实/假设复增益与扰动功率 | `joint_weights` / `data_sinr` · [`r19_mu_irc.py`](../sls/r19_mu_irc.py) |
| $`\mathcal{L},\ \text{SINR}_{\text{eff}},\ \gamma_{\text{eff}}`$ | 失配软判决比特损失、等效软 SINR 与三层 EESM 整包 SINR | `soft_decision_sinr` · [`r19_soft_qam.py`](../sls/r19_soft_qam.py) · [`r19_link.py`](../sls/r19_link.py) |
| $`\rho_u(\Delta t)`$ | 量化至 $`1/16`$ 步长的 $`J_0^2`$ 多普勒时间相关老化权重 | `MatchedPrediction` · [`r19_mu_prediction.py`](../sls/r19_mu_prediction.py) |
| $`U,\ \text{UPT}`$ | 多用户联合 PF 调度效用得分与突发文件用户感知吞吐率（$`\text{Mbps}`$） | [`r19_pair_scheduler.py`](../sls/r19_pair_scheduler.py) · [`traffic.py`](../sls/traffic.py) (`file_upt_mbps`) |

</details>

## 目录

- [阅读导引与核心术语大白话速查表](#阅读导引与核心术语大白话速查表)
- [关键系统参数速查卡](#关键系统参数速查卡)
- [1. 网络拓扑、6.7 GHz UMa 信道与开环功率控制](#1-网络拓扑67-ghz-uma-信道与开环功率控制) — 蜂窝与 32R–256R 阵面 · 10 点频域网格 · 逐路径射线信道 · TS 38.213 开环功控
- [2. 物理层跳频 SRS 探测与经验贝叶斯估计](#2-物理层跳频-srs-探测与经验贝叶斯估计) — 4 端口 Comb-2 5 跳 · 时延受限 LS 与零空间探针 · 经验贝叶斯去噪 · 62-TPMI 商用码本与 `mode1`
- [3. Type-1 DM-RS、16 维波束域与联合 MMSE-IRC 接收机](#3-type-1-dm-rs16-维波束域与联合-mmse-irc-接收机) — 单/双符号 DM-RS · 16D 半酉波束选择 · `flat`/`linear` 残差 $`\widehat{\mathbf{R}}_{uu}`$ · 3-PRB 曲率平滑 · MMSE-IRC 与容量审计
- [4. 失配软判决 QAM、整时隙三层聚合与链路级抽象](#4-失配软判决-qam整时隙三层聚合与链路级抽象) — 失配 BICM APP 软判决 · 3 时域分层 EESM · NR Table 1 查表 · 4 进程 Chase HARQ
- [5. 因果干扰协方差与接收机匹配多用户预测](#5-因果干扰协方差与接收机匹配多用户预测) — 公共 DFT 因果干扰历史 · 零前视屏障 · $`J_0^2`$ 多普勒老化多用户 SINR 预测
- [6. 多上下文 OLLA、配对 PF 调度与上行业务模型](#6-多上下文-olla配对-pf-调度与上行业务模型) — 6/7 上下文 OLLA · `PairScheduler`/`FDOCCScheduler` · Full Buffer 与 20 s FTP Model 3 稳态研究
- [附录：3GPP 协议条款与实现对照表](#附录3gpp-协议条款与实现对照表) — TR 38.901 · TS 38.211 / 38.212 / 38.213 / 38.214 · TR 36.872 逐项索引

---

## 1. 网络拓扑、6.7 GHz UMa 信道与开环功率控制

**源码对应**：[`config.py`](../sls/config.py) · [`r19_array.py`](../sls/r19_array.py) · [`r19_channel.py`](../sls/r19_channel.py) · [`r19_exact.py`](../sls/r19_exact.py) · [`r19_receiver.py`](../sls/r19_receiver.py)

> [!TIP]
> **本章导读（通俗理解）**：这一章相当于搭起整套仿真的“虚拟城市考场”。系统在 6.7 GHz 频段建起 7 座基站、21 个扇区的城市楼群，为每个扇区配置统一规格的双极化接收阵列，并按现实比例把手机撒进室内和室外。随后逐条算出多径射线如何到达基站、手机接入哪个扇区以及该开多大发射功率，为后续探测、调度和接收提供最底层的物理舞台。

### 1.1 蜂窝布局、天线阵列与干扰拓扑

<p align="center">
  <img src="assets/simulation_scenario.png" alt="5G NR Rel-19 6.7 GHz UMa 多站多用户上行仿真场景示意图" width="100%" /><br />
  <em>图 1：6.7 GHz UMa 7 站 21 扇区六边形环绕拓扑与上行干扰结构示意图 — 完整呈现目标上行 MU-MIMO 波束、站内同扇区干扰、站内异扇区干扰与站外上行同频干扰。</em>
</p>

每个上行时隙中，服务扇区的接收阵列同时面临三类物理上行干扰，均在逐路径射线信道中显式合成并由第 3 节的 16D 联合 MMSE-IRC 接收机统一处理：

- **站内同扇区干扰（Intra-cell MU-MIMO）**：同一服务扇区、同一调度子带内并行的 2–4 部手机之间的多用户空间复用干扰，通过实时估计的联合等效信道在 MMSE-IRC 中显式解耦；
- **站内异扇区干扰（Intra-site Inter-sector）**：同一基站其余两个 120° 扇区的上行终端经阵元方向图旁瓣与楼宇散射泄漏至服务扇区；
- **站外上行同频干扰（Inter-site Co-channel）**：周边 6 座邻站（及六边形环绕边界）同频发射的上行终端携跨站传播时延差 $`\tau_{c,u}`$ 到达服务基站，与同站异扇区干扰共同汇入实测残差干扰协方差 $`\widehat{\mathbf{R}}_{uu}`$ 并被空间零陷抑制。

| 参数 | 配置值 | 物理说明 |
| :--- | :--- | :--- |
| 载波频率 $`f_c`$ | $`6.7\ \text{GHz}`$ | 上行载波中心频率（FR3 upper 6 GHz） |
| 子载波间隔（SCS） | $`30\ \text{kHz}`$（$`\mu = 1`$） | 1 PRB = 12 子载波 = $`360\ \text{kHz}`$；1 slot = $`0.5\ \text{ms}`$ = 14 OFDM 符号 |
| 系统带宽与子带 | $`100\ \text{MHz}`$ / $`273\ \text{PRB}`$ | 5 个调度子带 `BANDS = (65, 65, 65, 65, 13)` PRB（单 UE 授权 $`\le 65\ \text{PRB} = 23.4\ \text{MHz}`$） |
| 网络拓扑 | 7 基站 / 21 扇区（`num_rings=1`） | 站间距 $`\text{ISD}=500\ \text{m}`$，启用六边形环绕（wraparound） |
| 基站接收阵列（默认） | `PanelArray(16, 8, "dual", "cross", "38.901", fc)` | 2 极化 × 8 列 × 16 行 = 256 端口，站高 $`25\ \text{m}`$，机械下倾角 $`4^\circ`$ |
| 终端发射阵列 | `HandheldUTArray`（`omni`，`cross`，位置 `(1, 5)`） | 4 端口（双极化），随机均匀方位角，零俯仰/滚转角 |
| 传播信道模型 | 3GPP TR 38.901 v19.2 UMa | 支持混合室内外（80% 室内 $`3\ \text{km/h}`$ 含 20% 高损 / 80% 低损 + 20% 室外 $`30\ \text{km/h}`$）与纯室外（可选 80% $`3\ \text{km/h}`$ + 20% $`30\ \text{km/h}`$） |
| TDD 帧结构 | `DDDSU`（周期 5 slots = $`2.5\ \text{ms}`$） | `slot % 5 == 3` 为特殊时隙 S（承载 SRS）；`slot % 5 == 4` 为上行时隙 U（承载 PUSCH） |

**阵面定义（[`r19_array.py`](../sls/r19_array.py)）**

`num_rx_ant` 将每扇区接收端口总数 $`N_{\mathrm{rx}}`$ 映射为 Sionna 双极化阵面的 `(行, 列, 极化)` 规格，对应可选空间方向数为 $`D = N_{\mathrm{rx}} / 2`$（以下行列组合为本项目的配置选择；调整行列排布会同步改变阵面的物理孔径与俯仰/方位方向分辨率）：

| 阵面档位（`num_rx_ant`） | 阵面几何（行 × 列 × 极化） | 空间方向数 $`D = N_{\mathrm{rx}} / 2`$ | 联合接收波束域维度 |
| :--- | :---: | ---: | :---: |
| **32R** | `4 × 4 × 2` | 16 | 8 方向 × 2 极化 = 16D |
| **64R** | `8 × 4 × 2` | 32 | 8 方向 × 2 极化 = 16D |
| **128R** | `8 × 8 × 2` | 64 | 8 方向 × 2 极化 = 16D |
| **256R（默认）** | `16 × 8 × 2` | 128 | 8 方向 × 2 极化 = 16D |

### 1.2 频率采样网格、小区关联与上行定时提前

> [!TIP]
> **通俗理解**：100 MHz 宽带里共有 273 个 PRB，逐点全算开销太大，因此仿真把 5 个调度子带各一分为二，选出 10 个“代表频点”高效刻画全带频选起伏。同时还原两件真实蜂窝网必然发生的事：手机总挑长时接收功率最强的扇区接入（导致忙闲扇区用户数自然不均），且只对自己的服务基站做时间对齐——飘到邻区的信号会因距离差带着到达时延。

**1. 10 点半带频率采样网格**

每个调度子带 $`b \in \{0, 1, 2, 3, 4\}`$ 二等分为两个半带（宽度 `FREQUENCIES = (32, 33, 32, 33, 32, 33, 32, 33, 6, 7)` PRB），形成共 10 个代表频率采样点；每个半带取居中偏下的公共资源块（CRB）作为代表 PRB：

$$
p_f = \operatorname{cumsum}(w)_f - w_f + \left\lfloor \frac{w_f - 1}{2} \right\rfloor, \qquad f_{\text{center}, f} = \left(p_f + \frac{1}{2} - \frac{273}{2}\right) \times 360\ \text{kHz}
$$

**2. 最强长时参考功率关联（Association）**

每个 UE 对全部 21 个扇区计算阵元平均非相干参考功率（漫散射路径能量之和叠加直射径能量），并选择 $`G_{c, u}`$ 最大的扇区作为服务扇区，由此自然产生各扇区接入 UE 数不均（允许存在空扇区）：

$$
G_{c, u} = \sum_{r} \overline{\lvert h_{c,u,r} \rvert^2} + \overline{\lvert h^{\text{LOS}}_{c,u} \rvert^2}
$$

**3. 服务站定时提前（TA）与跨站几何时延**

假设每个 UE 上行定时对齐至服务扇区首达径；对任意非服务扇区 $`c`$，保留六边形环绕几何传播时延差并在对应频点施加精确相位因子 $`e^{-j 2\pi f \tau_{c, u}}`$，保证宽带多扇区干扰相干性与 DM-RS / SRS 频域相位演化完全一致：

$$
\tau_{c, u} = \frac{d_{\text{3D}}(c, u) - d_{\text{3D}}(c_{\text{serv}}(u), u)}{c_0}
$$

### 1.3 精确逐路径信道分解（`R19ExactChannel` vs `R19Channel`）

> [!TIP]
> **通俗理解**：手机发出的电波在城市楼宇间经墙面和地面反复弹射，形成几十上百条“多径射线”，每条射线的来波角度、极化响应、飞行时延和移动多普勒频移各不相同。如果直接展开全部接收端口 × 全部频点的完整信道张量，显存与算力开销极高；下面公式把每条射线拆成“空间方向 × 极化矩阵 × 时频复相位”的可分离乘积，并允许直接投影到波束空间，在不损失物理精度的前提下高效计算任意时刻、任意频点的精确 $`N_{\mathrm{rx}} \times 4`$ 信道矩阵。

`R19ExactChannel`（`channel_model="exact"`）将每条 $`(c, u)`$ 链路的漫散射多径严格分解为可分离空间导向矢量、参考端口 Jones 极化响应、独立路径多普勒角频率与路径时延：

$$
\mathbf{H}_{c,u}(f, t) = \sum_{r=1}^{R} \underbrace{\mathbf{a}_{c,u,r}}_{\in \mathbb{C}^{D}} \otimes \underbrace{\mathbf{J}_{c,u,r}}_{\in \mathbb{C}^{2 \times 4}} e^{j(\omega_{c,u,r} t - 2\pi f \tau_{c,u,r})} + \mathbf{H}^{\text{LOS}}_{c,u} e^{j(\omega^{\text{LOS}}_{c,u} t - 2\pi f \tau^{\text{LOS}}_{c,u})}
$$

基站端口按 `[2 个极化, 列, 行]` 排布，同一极化下行索引变化最快。基站 2D 正交 DFT 波束空间变换直接作用于 $`D`$ 维导向矢量 $`\mathbf{a}_{c,u,r}`$ 的行列分离 1D FFT，在保持与阵元域数值等价的同时，避免物化庞大的 `[link, tone, num_rx_ant, 4]` 中间张量：

- **`beamspace_dmrs`**：在 DM-RS 符号（单符号 `symbol=2`、双符号融合 `symbol=(2, 3)`，亦支持单独 `symbol=3`）对每个导频 RE 分别计算全路径复相位，忠实保留跨站几何时延引发的 PRB 内频选相位滚转。
- **`srs_projected_links`**：沿全跳频率音直接与接收端投影矩阵作线性缩并，高效完成全带宽物理 SRS 接收。
- **`R19Channel`（`channel_model="four-group"`）**：保留全部服务链路与直射径的逐路径多普勒，仅将非服务漫散射路径多普勒按功率加权聚类为 4 组以加速大尺度扫参。

### 1.4 3GPP TS 38.213 上行开环功率控制

> [!TIP]
> **通俗理解**：离基站很近的手机如果全功率“大喊”，不仅白白耗电、制造强邻区干扰，还会把小区边缘手机微弱的信号彻底盖住。开环功率控制就像手机的“自动音量调节”：路损越大就按比例加大功率，离得近就自动收小，同时绝不超过硬件上限（17 dBm）。下面两个公式分别给出总发射功率与单 PRB 热噪声底，供接收机统一归一化到“热噪声方差为 1”的无量纲尺度。

在 $`30\ \text{kHz}`$ 参数集（$`\mu = 1`$）下，分配带宽为 $`M`$ 个 PRB 时，UE 所需总发射功率为（默认工作点 $`P_0 = -96\ \text{dBm}`$、$`\alpha = 0.8`$、$`P_{\max} = 17\ \text{dBm}`$）：

$$
P_{\text{tx}}(\text{dBm}) = \min\Big(P_{\max},\enspace P_0 + 10\log_{10}(2^\mu M) + \alpha \cdot \text{PL}\Big)
$$

单 PRB 热噪声功率为：

$$
N_0 = 360\ \text{kHz} \times 10^{(-174 + \text{NF} - 30)/10}, \qquad \text{NF} = 5\ \text{dB}
$$

- **PUSCH 功率分配**：$`P_{\text{tx}}`$ 在已分配的 $`M`$ 个 PRB 与激活数据流数（$`\text{rank} \in \{1,2,3,4\}`$）间均分；接收机内部统一归一化至单数据 RE 热噪声方差为 $`1`$ 的无量纲单位（`prb_w_over_noise`）。
- **SRS 功率分配**：沿用相同的 $`(P_0, \alpha, P_{\max})`$ 规则，代入实际跳频探测带宽 $`M_{\text{SRS}}`$ 计算总功率，并均分至 4 端口 × 6 RE/PRB × $`M_{\text{SRS}}`$ 个探测 RE。

---

## 2. 物理层跳频 SRS 探测与经验贝叶斯估计

**源码对应**：[`r19_srs_pilots.py`](../sls/r19_srs_pilots.py) · [`r19_srs.py`](../sls/r19_srs.py) · [`r19_receiver.py`](../sls/r19_receiver.py) · [`r19_ul_codebook.py`](../sls/r19_ul_codebook.py)

> [!TIP]
> **本章导读（通俗理解）**：基站要想提前给手机安排频段、传输层数和发射方向，必须先摸清每部手机当前的无线路况。这一章完整模拟 5G 手机定期发“探路信号”（SRS）的闭环：手机分 5 跳轮流扫遍全带宽，基站收到混着热噪声与外小区碰撞的探测波形后，先消除端口串扰并探出底噪干扰，再在波束域降噪还原信道，最后挑出最适合手机 4 根天线的预编码矩阵（理想 SVD 或 3GPP Rel-19 标准码本）。

### 2.1 TS 38.211 4 端口 Comb-2 5 跳资源规划

> [!TIP]
> **通俗理解**：全网多达 210 部手机不可能同时占满 100 MHz 发探路信号，否则会撞成一团。按照 3GPP 标准，每部手机分 5 次跳频轮流扫描全带，每次采用像梳子齿一样隔一插一的频点排布（Comb-2），不同小区用各自专属的“暗号序列”（Zadoff-Chu 序列），手机自己的 4 根天线则靠循环相位错开彼此区分。

当 `srs_model="pilot_ls"` 且 `srs_csi="rce"` 时，仿真严格遵循 3GPP TS 38.211 v19.2 §§5.2.2 与 6.4.1.4 合成多小区物理探测信号：

| 规划维度 | 协议与实现规格 |
| :--- | :--- |
| **时频位置** | 占用特殊时隙 S 的最后一个 OFDM 符号（symbol `13`，中心时间偏移 `SRS_SYMBOL_CENTER = 13.5 / 14`），Comb-2（音间距 $`\Delta f_{\text{SRS}} = 60\ \text{kHz}`$，每 PRB 6 个音） |
| **5 跳全带规划** | 273 PRB 对应 $`C_{\text{SRS}} = (17, 17, 17, 17, 5)`$（$`B_{\text{SRS}} = 0`$）；起始 CRB `(0, 64, 128, 192, 253)`，宽度 `(64, 64, 64, 64, 20)` PRB，无盲区覆盖 0–272 全部 PRB |
| **4 端口循环移位** | 同一 UE 的 4 发射端口共享同一梳齿，采用等间隔循环移位 $`\{0, 2, 4, 6\}`$（相位因子 $`e^{j \frac{\pi}{2}(n \bmod 4) p},\ p \in \{0,1,2,3\}`$）；同扇区同子带的另一 UE 分配至互补梳齿 |
| **周期错峰与发布时延** | 单跳探测周期 160 slots（$`80\ \text{ms}`$），5 跳全带扫描 $`400\ \text{ms}`$；按 `group = (cell % 3 + replica // 2) % n_special` 与 `comb = (cell + replica) % 2` 错峰调度；报告至少经 6 slots 发布时延生效（如 S3 探测最早作用于 U9 PUSCH），ICE 与 RCE 严格共享探测时序与报告龄期 |

各小区按物理小区 ID（$`\text{PCI} \in \{0,\dots,20\}`$）生成无跳变 Zadoff-Chu 基础序列（$`N_{\text{ZC}}`$ 为小于 $`6 M_{\text{SRS}}`$ 的最大素数）：

$$
u = \text{PCI} \bmod 30, \qquad q = \left\lfloor \frac{N_{\text{ZC}}(u+1)}{31} + \frac{1}{2} \right\rfloor, \qquad \bar{r}_u(n) = e^{-j \pi \frac{q m(m+1)}{N_{\text{ZC}}}}, \quad m = n \bmod N_{\text{ZC}}
$$

> [!NOTE]
> **边缘 3-PRB 跨跳重叠与相关热噪声**：第 5 跳（CRB 253–272）与第 4 跳（CRB 192–255）共享 3 个物理 PRB（CRB 253–255）。`PilotSounding.observe` 不仅在重叠 RE 上精确叠加来自第 4/5 跳的跨跳导频干扰，还通过 `overlapping_noise_roots` 计算满足精确互协方差的 Cholesky 噪声分解根，避免将共享物理 RE 上的热噪声错误建模为相互独立。

### 2.2 全跳时延受限最小二乘投影与零空间干扰探针

> [!TIP]
> **通俗理解**：手机 4 根天线的循环移位探测信号在频点上互相错位，直接硬解会产生端口间串扰；同时基站必须知道每个方向混进了多少热噪声和外小区导频污染。本节利用“无线多径时延不会超过保护窗”的物理约束构造频域核函数：一方面把错开的频点平滑对齐到同一中心频率、无串扰地解出原始信道，另一方面把理论上绝不该含自家信号的“零空间”分量当作探针，量出各方向的干扰加噪声功率。

在 $`n \bmod 4`$ 的 4 个子音网格（相邻子音间隔 $`240\ \text{kHz}`$，时延模糊窗 $`4.167\ \mu\text{s}`$）上，4 端口循环移位相位矩阵为常数。`full_hop_filters` 构造时延受限频域核函数：

$$
K(\Delta n) = \operatorname{sinc}(\Delta n \thinspace \Delta f_{\text{SRS}} \tau_{\text{sup}}) \thinspace e^{-j \pi \Delta n \thinspace \Delta f_{\text{SRS}} \tau_{\text{sup}}}
$$

其中当 $`M_{\text{SRS}} \ge 20`$ 时取 $`\tau_{\text{sup}} = \frac{0.75}{240\ \text{kHz}} = 3.125\ \mu\text{s}`$，更窄带宽取正常循环前缀时长 $`\tau_{\text{CP}} = 2.34375\ \mu\text{s}`$。核投影同步完成两项任务：

1. **无串扰信号子空间插值**：将 4 个错位子网格精确插值至每个半带完全相同的目标物理中心频率，再对 4 端口循环移位码矩阵求逆，消除频偏错位导致的端口间串扰。
2. **近零时延干扰探针**：利用核矩阵的近零特征模式，在每方向无偏观测未建模的跨小区导频污染与热噪声功率（下限钳位至热噪声底 $`1`$）。

### 2.3 波束域经验贝叶斯去噪与宽带预编码器

> [!TIP]
> **通俗理解**：刚解出来的全阵列原始信道估计往往布满噪声毛刺（尤其是穿墙的室内弱信号手机）。基站先用二维傅里叶变换把观测按来波角度排成 $`D`$ 个方向，像“智能修图降噪”一样用经验贝叶斯判断哪些方向真有信号、哪些方向纯属底噪，将纯噪声方向压暗后再还原，得到干净得多的估计信道 $`\widehat{\mathbf{H}}_{\text{SRS}}`$；随后通过子带格拉姆矩阵特征分解，输出手机最省力的宽带 SVD 发射预编码矩阵。

波束域经验贝叶斯去噪分三步执行：

1. **2D 正交 DFT 变换**：将全跳投影后的全阵列原始最小二乘观测变换至 $`D`$ 维角度波束域，每波束聚合 2 极化 × 4 端口 = 8 个复样本；
2. **经验贝叶斯后验收缩**：以混合先验拟合各方向潜信噪比分布，并对弱噪方向施加后验维纳收缩；
3. **逆变换还原**：经 `ifft2` 返回阵元空间，得到去噪估计信道 $`\widehat{\mathbf{H}}_{\text{SRS}}`$。

在每个调度子带 $`b`$，按两个半带 PRB 宽度加权累积宽带格拉姆（Gram）矩阵：

$$
\mathbf{G}_{u,b} = \sum_{f \in b} w_f \thinspace \widehat{\mathbf{H}}_{u,f}^{\mathsf{H}} \widehat{\mathbf{H}}_{u,f} \in \mathbb{C}^{4 \times 4}
$$

对其特征分解并按特征值降序排列构成 4 维发射预编码基 $`\mathbf{V}_{u,b}`$；当实际调度秩为 $`r \in \{1,2,3,4\}`$ 时，截取前 $`r`$ 列构成半酉预编码矩阵（满足 $`\mathbf{V}^{\mathsf{H}}\mathbf{V} = \mathbf{I}_r`$）。

### 2.4 3GPP TS 38.211 4 端口 UL 码本预编码与 TS 38.213 功率缩放（`precoding="codebook"`）

> [!TIP]
> **通俗理解**：理想 SVD 像“无级变速”，假设手机 4 根天线能输出任意连续幅相权重；但商用 5G 手机受硬件相干能力与功放电路限制，只能从 3GPP 规定的 62 个离散挡位（TPMI）里选码字，而且在 `mode1` 模式下只要有天线端口闲着，总发射功率就必须按启用端口比例往下压。本节把这套离散码本和真实功放限幅规则完整接入仿真。

在四端口、关闭变换预编码条件下，3GPP TS 38.211 §6.3.1.5 为 1、2、3、4 层分别定义了 **28、22、7、5 个**原始离散预编码矩阵（合计 **62-TPMI**）。实际可选 TPMI 编号取决于终端的天线相干能力（`codebook_subset`）与满功率模式（`full_power_mode`），见 [3GPP TS 38.212 表 7.3.1.1.2-2、-2B](https://www.etsi.org/deliver/etsi_ts/138200_138299/138212/19.02.00_60/ts_138212v190200p.pdf#page=170) 与 [`sls/r19_ul_codebook.py`](../sls/r19_ul_codebook.py)：

| 平台配置（最大四层） | 单层可选 TPMI | 双层 | 三层 | 四层 |
| :--- | :--- | :--- | :--- | :--- |
| `partialAndNonCoherent`、`mode1`（高保真预设） | 0–15 | 0–13 | 0–2 | 0–2 |
| `nonCoherent`、`mode1` | 0–3、13 | 0–6 | 0、1 | 0 |
| `partialAndNonCoherent`、`full` | 0–11 | 0–13 | 0–2 | 0–2 |
| `nonCoherent`、`full` | 0–3 | 0–5 | 0 | 0 |
| `fullyAndPartialAndNonCoherent`、`full` | 0–27 | 0–21 | 0–6 | 0–4 |

**功率缩放与每子带码字选择（[3GPP TS 38.213 §7.1.1](https://www.etsi.org/deliver/etsi_ts/138200_138299/138213/19.02.00_60/ts_138213v190200p.pdf#page=27)）**

- **`full` 模式**：无论 TPMI 启用几根端口，均使用当次开环功控给出的全部目标发射功率。
- **`mode1` 模式（单功放限幅）**：按当前 TPMI 实际启用的非零发射端口数比例缩放总功率——例如当目标功率为 $`17\ \text{dBm}`$ 时，启用 **1 / 2 / 3 / 4 个端口**对应的实际总发射功率分别约为 **`10.98` / `13.99` / `15.75` / `17.00 dBm`**；新生成的种子文件会分别记录首传的目标功率、实际发射功率以及两种触顶次数。
- **宽带容量选码与上界对齐**：在 `codebook` 模式下，每个 UE 在每个子带对 4 个候选秩分别选择最大化宽带加权容量的 TPMI 矩阵 $`\mathbf{W}_{u,b,r}`$；`MatchedPrediction`、物理接收机以及反事实参考/容量上界校验均按实际调度秩严格对齐（`check_mu_oracle` 采用 Weyl/Fan 乘性优超上界严格覆盖 Rank-3 部分相干 TPMI 1/2 及 `mode1` 缩放）。

<details>
<summary>展开查看 SRS 核谱截断与经验贝叶斯 EM 数值细节</summary>

- **信号/零空间截断门限**（[`r19_srs_pilots.py`](../sls/r19_srs_pilots.py) `_frequency_basis`）：保留 $`\lambda_k \gt 10^{-4} \lambda_{\max}`$ 的主特征模式用于最小二乘插值；每个子网格最多保留 3 个 $`\lambda_k \lt 10^{-8} \lambda_{\max}`$ 的近零模式（共最多 $`4 \times 3 = 12`$ 维残差探针）用于逐方向扰动功率估计。
- **34 分量 EM 混合网格**（[`r19_srs.py`](../sls/r19_srs.py) `estimate_sounding`）：先验网格由 1 个池化一阶矩点 $`\max(\overline{\text{ratio}}-1, 0)`$、1 个零信噪比点及 32 个覆盖 $`[2^{-8},\; 2\cdot\text{ratio}_{\max}]`$ 的对数等距点组成；运行 12 步 EM 更新后验权重并计算收缩系数。
- **全方差后验不确定度**：除条件均值下的维纳误差项 $`w \cdot \sigma^2`$ 外，同步累加混合权重方差项 $`\text{power} \cdot \operatorname{Var}_{\text{post}}(s \mid y)`$，完整刻画方向信噪比不确定性。

</details>

---

## 3. Type-1 DM-RS、16 维波束域与联合 MMSE-IRC 接收机

**源码对应**：[`r19_dmrs.py`](../sls/r19_dmrs.py) · [`r19_mu_irc.py`](../sls/r19_mu_irc.py) · [`r19_mu_radio.py`](../sls/r19_mu_radio.py) · [`r19_mu_reference.py`](../sls/r19_mu_reference.py) · [`r19_mu_oracle.py`](../sls/r19_mu_oracle.py)

> [!TIP]
> **本章导读（通俗理解）**：SRS 只是“提前探路”，到了真正收数据包（PUSCH）的这一毫秒，无线信道和同频干扰都已实时变化。这一章完整刻画基站的“现场拆包”流水线：先把阵列信号聚焦成最关键的 16 维波束空间，再利用随包附带的 DM-RS 校准导频量出当下干扰协方差与实时信道，最后通过联合 MMSE-IRC 抗干扰接收机把同频混在一起的多路数据流干净分离。

### 3.1 TS 38.211 Type-1 单/双符号 DM-RS 与多用户端口映射

> [!TIP]
> **通俗理解**：一个上行时隙共有 14 个 OFDM 符号，基站拿出 1 个（默认单符号）或 2 个（双符号）符号专门摆放 DM-RS 校准导频，其余符号用来装数据。双符号模式导频翻倍、测信道和抗干扰更准且最多可支持 4 部手机同频拼车，代价是数据有效载荷从 156 降到 144 RE/PRB。

| 参数 | 单符号（`dmrs_symbols=1`，默认） | 双符号（`dmrs_symbols=2`，FD-OCC 和 TD-OCC） |
| :--- | :--- | :--- |
| 时频开销 | Symbol `2`，13 数据符号（`156 RE/PRB`） | Symbols `2, 3`，12 数据符号（`144 RE/PRB`） |
| 导频 RE 与功率 | 每端口每 PRB 6 RE，+3.01 dB 功率提升（2 无数据 CDM 组） | 每端口每 PRB 12 RE，+3.01 dB 功率提升（2 无数据 CDM 组） |
| 合法端口集合（TS 38.212） | Solo `0..r-1`；双用户配对分占 `{0,1}` 与 `{2,3}`（Rank 2 强制单 CDM 偶对） | 每扇区、子带、时隙最多 4 个 UE、合计 4 层，可用端口 `0–7`。例如：单层重传已占 0、2 时，双层用户可用 4、5；三层用户用 0、1、4 时，另一用户可用 2（见[端口分配表](https://www.etsi.org/deliver/etsi_ts/138200_138299/138212/19.02.00_60/ts_138212v190200p.pdf#page=192)） |
| 数据 3 分层符号与权重 | `(3, 7, 11)`，权重 `(5, 4, 4)/13` | `(4, 7, 11)`，权重 `(4, 4, 4)/12` |
| 链路校准数据 | 156 数据 RE/PRB 的低阶 MCS 和授权实测曲线 | 144 数据 RE/PRB 的低阶 MCS 和授权实测曲线；码率选择和 ACK/NACK 严格使用同一资源配置 |

对于每个半带代表 PRB $`p_f`$，仿真在局部 3-PRB 窗口 $`\{p_f - 1, p_f, p_f + 1\}`$ 上，通过 `beamspace_dmrs` 合成小区内全部激活层与全部同频异小区干扰层的精确逐 RE 导频接收矩阵，再叠加独立标准复高斯热噪声。

### 3.2 16 维半酉接收波束域构造

> [!TIP]
> **通俗理解**：直接拿全阵列估算 $`N_{\mathrm{rx}} \times N_{\mathrm{rx}}`$ 干扰协方差矩阵时，导频样本远远不够，估计结果会充满噪声。由于手机信号高度集中在少数来波角度，基站参考最新 SRS 角度能量图，给每位服务用户最强的 4 个方向额外加分，挑出总分最高的 8 个方向 × 2 极化构成 16 维半酉接收空间——既保住绝大部分目标信号，又让热噪声继续各向独立，大幅降低抗干扰估计难度。

每个被占用的 `(sector, band)` 组从基站 2D 正交 DFT 变换后的 $`D`$ 个方向 × 2 极化中，确定性选取 8 个方向构成 16 维半酉接收子空间（满足 $`\mathbf{W}_{\text{beam}}^{\mathsf{H}} \mathbf{W}_{\text{beam}} = \mathbf{I}_{16}`$，严格保持热噪声白化）：

- **步骤 1（每用户主方向标记）**：每个服务 UE 依据最新发布的 SRS 归一化角度能量 $`\mathbf{p}_u \in \mathbb{R}^{D}`$，标记能量最强的 4 个方向集合 $`\mathcal{T}_u`$。
- **步骤 2（多用户聚合评分）**：对同一扇区子带内共调度的 **1–4 部服务 UE** 集合 $`\mathcal{U}`$（单符号 DM-RS 最多 2 部，双符号最多 4 部），累加各用户归一化方向能量，并对前 4 强方向并集 $`\bigcup_{u \in \mathcal{U}} \mathcal{T}_u`$ 施加一次 $`+3`$ 加分：

$$
s_d = \sum_{u \in \mathcal{U}} p_{u, d} + 3 \cdot \mathbb{I}\!\left(d \in \bigcup_{u \in \mathcal{U}} \mathcal{T}_u\right)
$$

- **步骤 3（确定性截断与极化拼接）**：按 `argsort(-s, kind="stable")` 取前 8 个方向，沿两极化拼接为 16 维接收端口（极化 0 的 8 方向在前，极化 1 的 8 方向在后）。

### 3.3 24 自由度分层残差协方差估计（ICE 与 RCE 共享）

> [!TIP]
> **通俗理解**：要压制同频外小区干扰，基站必须先估算“干扰加噪声在 16 个波束上的协方差矩阵 $`\widehat{\mathbf{R}}_{uu}`$”，但绝不能把自家手机信号混进去（否则接收机会把自家信号也当干扰一起压死）。本节先把本地导频分量正交剔除，在相邻 3 个 PRB 上攒出 24 份纯净残差样本，再用分层 Ledoit-Wolf 收缩抚平有限样本波动并以热噪声下界托底，输出数值稳健的 16 × 16 协方差矩阵。

**1. 双梳齿完备正交补残差投影（24 自由度）**

为防止本小区信号泄露污染 $`\widehat{\mathbf{R}}_{uu}`$ 并避免与信道估计复用热噪声，接收机在局部 3-PRB 窗口的每个梳齿上构造本小区全部 4 个 DM-RS 端口（含未激活端口）的完备正交补空间：

- 对梳齿 $`c \in \{0, 1\}`$ 的 6 个 RE，对本地 2 端口导频矩阵 $`\mathbf{X}_c \in \mathbb{C}^{2 \times 6}`$ 作 QR 分解，取后 4 列正交基 $`\mathbf{Q}_{c,\perp} \in \mathbb{C}^{6 \times 4}`$（满足 $`\mathbf{X}_c \mathbf{Q}_{c,\perp} = \mathbf{0}`$ 且 $`\mathbf{Q}_{c,\perp}^{\mathsf{H}}\mathbf{Q}_{c,\perp} = \mathbf{I}_4`$）。
- 将接收导频投影至双梳齿 8 维正交补空间，跨 3 个局部 PRB 汇聚得 $`3 \times 8 = 24`$ 个残差样本（$`N = 24`$，按梳齿划分为 `strata = 2` 个等权子层，每层 12 样本），其热噪声与中心 PRB 的 LS 估计完全正交。

**2. 分层有限样本复数 Ledoit-Wolf 收缩与热噪声托底**

在 `covariance_from_snapshots(..., strata=2)` 中，记总体样本协方差 $`\mathbf{S} = \frac{1}{N}\sum_{k=1}^{N}\mathbf{z}_k\mathbf{z}_k^{\mathsf{H}}`$、均值对角功率 $`\bar{\sigma}^2 = \frac{1}{d}\operatorname{tr}(\mathbf{S})`$（$`d = 16`$）、各向异性 $`A = \lVert \mathbf{S} - \bar{\sigma}^2\mathbf{I} \rVert_F^2`$。在每个梳齿子层 $`g \in \{1, 2\}`$ 内部独立估计采样方差，避免邻区 1/2 流异构干扰在双梳齿间形成的确定性功率差被误判为随机方差：

$$
\widehat{V} = \frac{1}{2(12 - 1)} \sum_{g=1}^{2} \max\left(0,\enspace \left(1 - \frac{1}{d}\right) \frac{1}{12}\sum_{k \in g} \lVert \mathbf{z}_k \rVert_2^4 - \lVert \mathbf{S}_g - \bar{\sigma}_g^2 \mathbf{I} \rVert_F^2\right)
$$

计算收缩权重 $`\rho = \operatorname{clip}(\widehat{V}/A, 0, 1)`$，再结合已知单位热噪声下界施加特征值底约束，严格保证 $`\lambda_{\min}(\widehat{\mathbf{R}}_{uu}) \ge 1`$：

$$
\widehat{\mathbf{R}}_{uu} = (1 - \rho)\mathbf{S} + \lambda_{\text{load}}\mathbf{I}_{16}, \qquad \lambda_{\text{load}} \ge \max\big(\rho \max(\bar{\sigma}^2, 1),\enspace 1 - (1-\rho)\lambda_{\min}(\mathbf{S})\big)
$$

> [!IMPORTANT]
> **DM-RS ICE 与 RCE 的严格单一变量隔离**：两种模式共享**完全一致**的 24 自由度导频残差协方差估计 $`\widehat{\mathbf{R}}_{uu}`$。二者的唯一物理差异在于：ICE 在构建联合均衡器时使用本小区激活层的真实信道 $`\mathbf{H}_{\text{true}}`$，而 RCE 使用下文经 3-PRB 曲率自适应平滑后的估计信道 $`\widehat{\mathbf{H}}_{\text{DMRS}}`$。

### 3.3b 色散信道线性斜率正交补残差协方差（`ruu_mode="linear"`）

> [!TIP]
> **通俗理解**：默认的 `flat` 模式假设自家手机在单个 PRB（360 kHz）内的信道完全水平不变。但在高楼林立的城市强多径（强色散）环境里，信道在单 PRB 内部就会明显倾斜，导致一部分自家信号漏进残差里被错当成外来干扰；启用 `linear` 模式后，投影时把“水平分量 + 一次线性斜率”一并扣除（去趋势），虽牺牲一半残差自由度，却能把强多径下的自信号泄露中位压低约 18–19 dB，输出干净得多的无偏干扰协方差。

- **正交补基与自由度对照**：
  - **`ruu_mode="flat"`（默认）**：每梳齿 6 个 RE 上仅投影去除本地 2 个平坦端口码 $`[x_0, x_1]`$，剩余 $`4 \times 2 \times 3 \times N_{\text{sym}} = 24 N_{\text{sym}}`$ 自由度；在强色散多径 NLOS 信道下，单 PRB（$`360\ \text{kHz}`$）内的一阶频域相位斜率会向平坦零空间泄露期望信号。
  - **`ruu_mode="linear"`**：每梳齿、每 DM-RS 符号上同时对本地平坦分量与一次频域斜率 $`[x_0, x_1, \Delta f \odot x_0, \Delta f \odot x_1]`$（$`\Delta f = [-2.5,-1.5,-0.5,0.5,1.5,2.5]`$）作完备 QR 正交补，保留 $`2 \times 2 \times 3 \times N_{\text{sym}} = 12 N_{\text{sym}}`$ 维无偏残差快照（仍保持 `strata = 2` 分层 Ledoit-Wolf 收缩）。

| 实测评估指标（6.7 GHz UMa 强色散链路） | `ruu_mode="linear"` 相对 `flat` 的增益 |
| :--- | :--- |
| 自信号泄露中位数抑制 | 整体压低 **18.0–18.7 dB**（Rank-1 达 **18.71 dB**，Rank-2 为 **18.28 dB**） |
| 多小区开环 PUSCH 协方差平均 NMSE | 降低 **4.16–5.54×**（NLOS 链路降低 **4.82–6.20×**） |
| $`10\ \text{dB}`$ SNR 单小区色散信道中位 NMSE | 降低 **16.0–23.0×** |

### 3.4 噪声自适应 3-PRB 曲率平滑信道估计（DM-RS RCE）

> [!TIP]
> **通俗理解**：在真实估计模式（RCE）下，只用中间 1 个 PRB 的少量导频估信道容易被噪声带偏；但如果无脑拿左右邻居直接做平均，遇到随频率剧烈起伏的信道又会把真实特征抹糊。本节的两个公式先量出中间 PRB 相对左右邻居的“弯曲程度”（二阶曲率），再拿它和噪声功率比大小——信道越平、噪声越大就越靠拢 3-PRB 平均（最多降噪 4.77 dB），信道起伏越猛就越忠实保留中心原值。

在局部 3-PRB（左 $`\widehat{\mathbf{H}}_L`$、中 $`\widehat{\mathbf{H}}_C`$、右 $`\widehat{\mathbf{H}}_R`$）的最小二乘估计上，构造中心相对邻域的二阶频域曲率：

$$
\mathbf{\Delta} = \widehat{\mathbf{H}}_C - \frac{1}{2}(\widehat{\mathbf{H}}_L + \widehat{\mathbf{H}}_R)
$$

利用同梳齿正交补空间测得的平均扰动总功率 $`\widehat{P}_{\perp, c}`$，按前置 DM-RS 符号数 $`N_{\text{sym}} \in \{1, 2\}`$（`dmrs_symbols`）计算每端口曲率噪声能量 $`\widehat{E}_{\text{noise}, p} = \frac{1.5}{12\,N_{\text{sym}}} \cdot \widehat{P}_{\perp, c(p)}`$ 与自适应收缩系数：

$$
\eta_p = \min\left(1,\enspace \frac{\widehat{E}_{\text{noise}, p}}{\lVert \mathbf{\Delta}_{:, p} \rVert_2^2}\right), \qquad \widehat{\mathbf{H}}_{\text{DMRS}, :, p} = \widehat{\mathbf{H}}_{C, :, p} - \frac{2}{3} \eta_p \mathbf{\Delta}_{:, p}
$$

- **频域平坦极限（$`\eta_p \to 1`$）**：退化为 3-PRB 等权平均，获得最大 $`4.77\ \text{dB}`$ 降噪增益；
- **强频选极限（$`\eta_p \to 0`$）**：忠实保留中心 PRB 响应，避免频域过平滑拖尾。

### 3.5 联合 MMSE-IRC 权值与反事实物理上界校验

> [!TIP]
> **通俗理解**：备齐本小区信道和干扰协方差后，基站即可合成“多用户拆包滤镜”——联合 MMSE-IRC 合并矩阵 $`\mathbf{W}`$，在放大目标数据流的同时压低同小区其他层和外小区干扰。随后的两组公式分别给出均衡后的**真实物理增益与干扰** $`(g_l, I_l)`$ 以及**解调器以为的增益与扰动方差** $`(\hat{g}_l, \hat{\sigma}_l^2)`$（两者偏差直接送入第 4 章算软判决失配损耗）；仿真还会每隔 160 时隙自动做信息论容量上界体检，防止代码违背物理定律。

在双精度（`complex128`）下对服务扇区全部激活层（同一频带合计最多 4 层）求解联合 MMSE-IRC 合并矩阵（ICE 取 $`\widetilde{\mathbf{H}} = \mathbf{H}_{\text{true}}`$，RCE 取 $`\widetilde{\mathbf{H}} = \widehat{\mathbf{H}}_{\text{DMRS}}`$）：

$$
\mathbf{W} = \widehat{\mathbf{R}}_{uu}^{-1}\widetilde{\mathbf{H}} \left(\widetilde{\mathbf{H}}^{\mathsf{H}}\widehat{\mathbf{R}}_{uu}^{-1}\widetilde{\mathbf{H}} + \mathbf{I}_L\right)^{-1}
$$

在任意数据符号采样时刻，均衡输出分为**真实物理响应**与**解调器假设响应**两组量：

- **真实有效信道与真实干扰加噪声功率**：

$$
\mathbf{T} = \mathbf{W}^{\mathsf{H}}\mathbf{H}_{\text{true}}, \qquad g_l = T_{l,l}, \qquad I_l = \lVert \mathbf{w}_l \rVert_2^2 + \lVert \mathbf{w}_l^{\mathsf{H}}\mathbf{H}_{\text{ext}} \rVert_2^2 + \sum_{k \neq l} \lvert T_{l,k} \rvert^2
$$

- **解调器假设复增益与假设扰动方差**：

$$
\widehat{\mathbf{T}} = \mathbf{W}^{\mathsf{H}}\widetilde{\mathbf{H}}, \qquad \hat{g}_l = \widehat{T}_{l,l}, \qquad \hat{\sigma}_l^2 = \mathbf{w}_l^{\mathsf{H}}\widehat{\mathbf{R}}_{uu}\mathbf{w}_l + \sum_{k \neq l} \lvert \widehat{T}_{l,k} \rvert^2
$$

**周期性零反馈物理不变量审计（每隔 160 slots，`slot % 160 == 4`）**

- **`check_mu_reference`**：检验 `全阵列真协方差` $`\ge`$ `16D 真协方差` $`\ge`$ `16D 估计协方差 ICE`（容差 $`0.05\ \text{dB}`$）。
- **`check_mu_oracle`**：检验 `联合线性接收机和速率` $`\le`$ `固定预编码器 log-det 互信息` $`\le`$ `注水最优预编码器 log-det 容量上界`（容差 $`10^{-3}\ \text{bit/s/Hz}`$），并检验预编码器半酉误差 $`\le 10^{-5}`$。

---

## 4. 失配软判决 QAM、整时隙三层聚合与链路级抽象

**源码对应**：[`r19_soft_qam.py`](../sls/r19_soft_qam.py) · [`r19_link.py`](../sls/r19_link.py) · [`pusch_bler_table.py`](../sls/pusch_bler_table.py) · [`pusch_low_lookup.py`](../sls/pusch_low_lookup.py) · [`r19_low_mcs.py`](../sls/r19_low_mcs.py) · [`harq.py`](../sls/harq.py)

> [!TIP]
> **本章导读（通俗理解）**：在几百部手机的系统级仿真里，逐比特跑真实 LDPC 译码太耗时，但用粗糙公式又会掩盖真实的解调损失。这一章建立高保真“链路抽象桥梁”：先把信道估计失配和移动频偏折算成准确的软判决等效信噪比，再把跨频点、跨时间、跨数据层的信噪比聚合成整包得分，最后通过实测校准的误块率（BLER）查表与 HARQ Chase 合并判定数据包是成功（ACK）还是重传（NACK）。

### 4.1 失配 BICM APP 软解调等效 SINR（`soft_decision_sinr`）

> [!TIP]
> **通俗理解**：当基站把信道幅相估偏、或者手机高速移动引起相位旋转时，接收机看到的 QAM 星座点会整体歪斜或缩水。对格点极密的 16-QAM / 64-QAM 来说，一点歪斜就能让解调器把本该是 0 的比特自信地判成 1。下面公式精确算出这种失配加上译码器软信息限幅（±20）下的每比特平均信息损失 $`\mathcal{L}`$，再反查成理想无失配信道下的等效软判决信噪比 $`\text{SINR}_{\text{eff}}`$。

[`sls/r19_soft_qam.py`](../sls/r19_soft_qam.py) 利用方形 Gray 映射 $`2^{2m}`$-QAM（QPSK / 16QAM / 64QAM）沿实部、虚部正交分解与原点对称性，将每比特失配条件 LLR 统一映射至一维 PAM 轴，精确计算对齐 Sionna BP 译码器限幅阈值（`DECODER_LLR_MAX = 20.0`）的软判决广义互信息损失：

$$
\mathcal{L}(g_l, \hat{g}_l, I_l, \hat{\sigma}_l^2, Q_m) = \mathbb{E}_{x, z}\left[\log\left(1 + \exp\big(-\operatorname{clip}(\tilde{L}_b(y), -20, +20)\big)\right)\right]
$$

最终将 $`\mathcal{L}`$ 沿 $`[-100, +60]\ \text{dB}`$（步长 $`0.05\ \text{dB}`$）的理想匹配 AWGN 比特损失单调曲线反演为等效软判决 $`\text{SINR}_{\text{eff}}`$，并以其相干信干噪比 $`\lvert g_l \rvert^2 / I_l`$ 为上界。在无失配极限（$`g_l = \hat{g}_l,\ I_l = \hat{\sigma}_l^2`$）下，映射严格还原经典线性 SINR。

> [!NOTE]
> **为何不能使用朴素线性公式 $`\lvert g_l \rvert^2 / I_l`$？** 在 DM-RS RCE 或 $`30\ \text{km/h}`$ 时隙内多普勒旋转下，解调器假设复增益 $`\hat{g}_l`$ 与真实有效增益 $`g_l`$ 存在幅相失配，且假设噪声方差 $`\hat{\sigma}_l^2`$ 与真实扰动功率 $`I_l`$ 不一致。对于 16QAM / 64QAM，幅相偏移会使星座点跨越错误判决边界并引发过度自信的 LLR 错标；朴素相干 SINR 会系统性低估这一译码损失。

### 4.2 整时隙三时域分层与双精度 EESM 聚合

> [!TIP]
> **通俗理解**：一个数据包横跨多个频率块、空间流以及整时隙的 13 个（单符号 DM-RS）或 12 个（双符号 DM-RS）数据符号——车速快时，离 DM-RS 导频越靠后的符号相位漂移越重。直接算术平均会掩盖“一颗差频点或尾段漂移拖垮整包”的短板效应；因此本节先按距导频远近分成 3 个时间层，再用 EESM 指数加权汇总成单个整包等效信噪比 $`\gamma_{\text{eff}}`$。

为在单/双符号 DM-RS 基础上准确刻画 $`30\ \text{km/h}`$ 移动终端在单时隙全部数据符号间的多普勒相位漂移，仿真通过 `slot_data_layout(dmrs_symbols)` 将数据符号划分为 3 个固定时域分层：

- **单符号 DM-RS（symbol 2，13 个数据符号）**：代表符号 `SLOT_DATA_SYMBOLS = (3, 7, 11)`，对应符号区间 `{0, 1, 3, 4, 5}`、`{6, 7, 8, 9}`、`{10, 11, 12, 13}`，精确权重 `SLOT_DATA_WEIGHTS = (5/13, 4/13, 4/13)`；
- **双符号 DM-RS（symbols 2, 3，12 个数据符号）**：代表符号 `DOUBLE_SLOT_DATA_SYMBOLS = (4, 7, 11)`，对应符号区间 `{0, 1, 4, 5}`、`{6, 7, 8, 9}`、`{10, 11, 12, 13}`，精确权重 `DOUBLE_SLOT_DATA_WEIGHTS = (4/12, 4/12, 4/12)`（即等权 $`1/3`$）。

对跨越 2 个半带频率采样（半带权重 $`w_f / (w_1 + w_2)`$）、$`r`$ 个空间流（均权 $`1/r`$）与 3 个时域分层的传输块，执行双精度有效指数信干噪比映射（EESM）：

$$
\gamma_{\text{eff}} = -\beta \ln\left(\sum_{f, l, s} \alpha_{f,l,s} \exp\left(-\frac{\gamma_{f,l,s}}{\beta}\right)\right)
$$

通过指数平移项 $`\mu_0 = \max(0, \min(\gamma/\beta) - 500)`$ 彻底消除高 SNR 数值下溢，并将结果截断至 $`[10^{-3}, 10^6]`$（$`[-30, +60]\ \text{dB}`$）。

### 4.3 NR Table 1 MCS 0–28 查找表与 4 进程 Chase HARQ

> [!TIP]
> **通俗理解**：算出整包等效信噪比后，仿真像查“分数线对照表”一样，按当前 MCS（0–28）与码块大小查出出错概率（BLER）。万一首传失败，基站不会白扔旧信号，而是用 4 进程 HARQ 让手机重发，把历次收到的软判决信噪比线性叠加（Chase 合并），再按单调条件概率判定本次重传是否过关。

`BandLink` 遵循 3GPP TS 38.214 Table 5.1.3.1-1（CP-OFDM PUSCH，每 PRB 有效数据 RE 数 $`N_{\text{RE}}^{\text{PRB}} = 156`$（单符号）或 144（双符号），4 层以内单码字传输）：

| MCS 范围 | 物理校准数据源 | 关键实现机制 |
| :--- | :--- | :--- |
| **MCS 0–2** | [`sls/data/low_mcs_awgn.json`](../sls/data/low_mcs_awgn.json)（156 RE）· [`sls/data/low_mcs_awgn_144.json`](../sls/data/low_mcs_awgn_144.json)（144 RE） | 专用 BG2 + QPSK 链路级 AWGN 校准表（单/双符号严格隔离）；$`\beta = (1.60, 1.61, 1.63)`$；按实际码块分段 $`(K', E)`$ 与 `log1p`/`expm1` 合成多码块 TB BLER |
| **MCS 3–28** | Sionna Table 1 + [`sls/data/pusch_cb_awgn.json`](../sls/data/pusch_cb_awgn.json) | 补充 $`K' = 3840/4096/8448`$ 大码块及 MCS 3 接缝校准锚点；严格在 $`K'=3840`$ 区分 BG2/BG1；$`20\ \text{dB}`$ 以上采用对数线性尾部外推 |
| **13 PRB 子带** | [PUSCH 实测曲线及独立 CRC 验证](../sls/data/r19_edge_awgn.json) · [Sionna 校准脚本](../tools/calibrate_r19_edge_bler.py) | 共 76 条实测曲线（156/144 RE 各 38 条），覆盖单层 MCS 3–28、双层 MCS 3–7/9/28、三层 MCS 3/4/28 与四层 MCS 3/28（补齐全部 13-PRB 多秩 BG2 与 `effR > 948/1024` MCS-28 授权）；宽度、层数、传输块大小和编码比特数须严格匹配 |

**HARQ 与同分层 Chase 合并（`HarqManager`）**

- **进程规格**：每 UE 维护 **4 个异步停等进程**，最大传输次数 **4 次**，往返时延（RTT）为 **2 个上行时隙（$`5\ \text{ms}`$）**。
- **同配置合并**：重传严格保留原始子带、秩、MCS 与 DM-RS 端口组，在每个 `(freq, layer, stratum)` 分量上线性累加历次符号 SINR，近似重复发送同一 RV0 码字后先合并接收符号、再进行软解调的接收机：

$$
\gamma^{(m)}_{f,l,s} = \sum_{k=1}^{m} \gamma_{f,l,s}^{(k)}
$$

- **单调条件误块率**：为保证第 $`m`$ 次重传与前 $`(m-1)`$ 次失败事件满足单调条件概率，第 $`m`$ 次条件误块率计算为：

$$
P_{\text{err}}^{(m)} = \frac{\min\big(P_{\text{BLER}}(\gamma^{(m)}),\enspace P_{\text{cum}}^{(m-1)}\big)}{P_{\text{cum}}^{(m-1)}}
$$

<details>
<summary>展开查看软判决 QAM 三区自适应数值求积与 BG2/BG1 接缝细节</summary>

- **三区自适应求积（[`r19_soft_qam.py`](../sls/r19_soft_qam.py)）**：
  1. **平滑区（LLR 斜率 $`\le 4`$）**：20 点 Gauss-Hermite 正交求积；
  2. **陡峭区（LLR 斜率 $`\gt 4`$）**：围绕判决门限与 $`\pm 20`$ 限幅拐点的分段 Gauss-Legendre 求积（`_sharp_rule`），结合对数域尾部积分避免下溢；
  3. **极弱信号区（$`\lt -100\ \text{dB}`$）**：中心化比特损失函数的一阶线性渐近反演，保持弱尾光滑连续。
- **BG2 / BG1 码块长度接缝（[`pusch_bler_table.py`](../sls/pusch_bler_table.py)）**：严格按照 TS 38.212 规则依据码块大小 $`K' \le 3840`$ 与码率判定 LDPC Base Graph，并在 24-PRB Rank-1 MCS 7（$`K'=3864`$）等接缝处精确切换至 BG1 曲线，避免跨基图插值误差。

</details>

---

## 5. 因果干扰协方差与接收机匹配多用户预测

**源码对应**：[`r19_causal_covariance.py`](../sls/r19_causal_covariance.py) · [`r19_mu_prediction.py`](../sls/r19_mu_prediction.py)

> [!TIP]
> **本章导读（通俗理解）**：现实中的基站在决定“下一毫秒让谁发、用多快网速”时并没有预知未来的水晶球，只能依赖过去已经收到的信息。这一章打造严守时间因果律的调度预测大脑：一方面按方向记住过去各频段的干扰历史，另一方面结合最新 SRS 信道与手机车速造成的老化折扣，提前推演各种单用户/多用户（1–4 部）候选组合的预期信噪比。

### 5.1 全阵列公共 DFT 坐标下的因果干扰历史（`CausalMuCovariance`）

> [!TIP]
> **通俗理解**：每次真实收包后，基站只观测到了当时选中的 8 个波束方向上的干扰，但下一时隙可能换了别的手机、要看完全不同的 8 个方向。为了把过往经验存下来供任意候选组合复用，本节把每次测到的 16 维超额干扰映射回统一的 $`N_{\mathrm{rx}}`$ 维公共方向坐标系，按 80 ms 半衰期慢慢遗忘旧记忆；调度前先冻结历史，再按候选组合的 8 个方向取出并做贝叶斯平滑与半正定修正。

每次 PUSCH 物理接收完成后，接收机将当前 16 维波束域估计出的超额干扰协方差 $`\widehat{\mathbf{R}}_{uu} - \mathbf{I}_{16}`$ 按本次选中的 8 个方向映射回该 `(sector, band)` 对应的 $`N_{\mathrm{rx}} \times N_{\mathrm{rx}}`$ 公共 DFT 端口坐标系，并以半衰期 `half_life_slots = 160`（$`80\ \text{ms}`$）指数衰减累积成对协方差统计量与成对曝光权重 $`m_{i,j}`$。

> [!IMPORTANT]
> **严格零前视因果屏障**：调度器绝对禁止读取当前时隙的物理信道或 DM-RS 干扰。每上行时隙开始前调用 `snapshot(slot)` 冻结历史协方差，并强制断言 `slot > _last_slot`；当前时隙的实测 $`\widehat{\mathbf{R}}_{uu}`$ 仅在物理接收完成后才通过 `observe()` 写入历史。

当候选调度组合查询任意 8 个接收方向对应的 $`16 \times 16`$ 预测协方差时：

1. **按曝光量贝叶斯收缩**：对每对端口按实际成对曝光量执行收缩 $`\mathbf{E}_{i,j} / (1 + m_{i,j})`$，对角功率向同扇区同子带平均超额功率收缩（含 1 观测热噪声先验）；
2. **双精度 PSD 投影与托底**：在双精度下执行半正定（PSD）特征投影并按比例还原拟合对角功率，最后叠加单位热噪声矩阵 $`\mathbf{I}_{16}`$。

### 5.2 接收机匹配多用户 SINR 预测与 $`J_0^2`$ 多普勒老化（`MatchedPrediction`）

> [!TIP]
> **通俗理解**：SRS 探路结果隔几十毫秒才更新一次，如果手机正以 30 km/h 移动，拿到调度决策时无线信道早就变老走样了。下面的贝塞尔函数公式根据车速与报告龄期算出信道相关性权重 $`\rho_u(\Delta t)`$，再按与物理接收机完全一致的波束选择与联合 MMSE 算法，输出 1–4 部 UE 候选组合的预期信噪比（提前扣掉 RCE 估计失配和高速移动老化损失）。

- **双周期 SRS 波束响应缓存**：每当某 UE 的 SRS 报告因果发布时，`MatchedPrediction` 缓存其经当前宽带预编码器左乘后的 $`D`$ 个方向波束响应，同时保留上一探测周期历史信道在**当前**预编码器下的对照响应。
- **各向同性散射 $`J_0^2`$ 老化权重**：对移动速度 $`v_u`$（最大多普勒 $`f_{D,u} = v_u f_c / c_0`$），在当前 PUSCH 符号中心相对上次 SRS 探测的龄期 $`\Delta t`$ 内，计算功率时间相关系数并量化至 $`1/16`$ 步长（减少无效缓存刷新）：

$$
\rho_u(\Delta t) = \frac{\operatorname{round}\big(16 \cdot J_0^2(2\pi f_{D,u}\Delta t)\big)}{16}
$$

- **候选组合范围**：单用户支持 1–4 层；单符号调度额外评估双用户配对；双符号调度还评估 `(3, 1)` 三层加单层以及 3–4 用户合计不超过 4 层的全部正交组合。
- **接收机匹配三步预测流程**：
  1. **一致波束与协方差查询**：按与物理接收机完全一致的 `select_directions` 规则选出 8 个方向并查冻结因果协方差；
  2. **白化联合 MMSE 求解**：经双精度 Cholesky 白化求解联合 MMSE 预测 SINR；在 `dmrs_csi="rce"` 模式下额外计入单 PRB 最小二乘估计失配保守方差 $`\frac{L}{12\,N_{\text{sym}}}\mathbf{w}_l^{\mathsf{H}}\widehat{\mathbf{R}}_{uu}\mathbf{w}_l`$（其中 $`N_{\text{sym}} \in \{1, 2\}`$ 为前置 DM-RS 符号数 `dmrs_symbols`）；
  3. **多普勒老化插值**：结合最新与历史两套状态，按 $`\rho_u(\Delta t)`$ 对每层 $`\log(1+\text{SINR})`$ 加权插值，提前感知高速移动带来的信道老化损失。

---

## 6. 多上下文 OLLA、配对 PF 调度与上行业务模型

**源码对应**：[`r19_pair_scheduler.py`](../sls/r19_pair_scheduler.py) · [`r19_fd_occ_scheduler.py`](../sls/r19_fd_occ_scheduler.py) · [`r19_pf_admission.py`](../sls/r19_pf_admission.py) · [`link_adapt.py`](../sls/link_adapt.py) · [`r19_feedback_trace.py`](../sls/r19_feedback_trace.py) · [`traffic.py`](../sls/traffic.py) · [`tdd_traffic.py`](../sls/tdd_traffic.py) · [`engine.py`](../sls/engine.py)

> [!TIP]
> **本章导读（通俗理解）**：预测器算出了各方案的预期表现，这一章就是负责拍板的“总调度中心”。它把三大实用机制连成完整闭环：靠 ACK/NACK 自动微调保守程度的外环速率闭环（OLLA）、兼顾全网速度与边缘用户公平性的联合配对调度器（PF），以及模拟满负荷压测或突发文件上传的上行业务模型。

### 6.1 按单用户和多用户分别调整 MCS

> [!TIP]
> **通俗理解**：手机独占频带和跟别人“拼车”发数据时，面临的干扰波动完全不一样——如果只用一套外环偏置，拼车偶尔出错就会把单发也一起拖保守。因此仿真给每部手机按“单发几层 / 拼车占几层”拆出 6 套（单符号）或 7 套（双符号）独立外环偏置，各记各的账、互不串扰；万一某部弱信号手机被压得选不出 MCS，还设有定时低阶探针帮它重新爬回轨道。

每个 UE 为四种单用户层数各维护一个独立 OLLA 偏置，共享频带时再按本 UE 占用层数独立维护：单符号配置共 **6 个上下文**，双符号配置因允许三层用户与单层用户共享而扩展至 **7 个上下文**。只有收到对应上下文首传的 ACK/NACK 反馈后才更新该偏置：

| 上下文标签 | 对应授权形态 | 闭环核心参数 |
| :--- | :--- | :--- |
| `solo1`, `solo2`, `solo3`, `solo4` | 单用户独占子带，秩 $`r \in \{1,2,3,4\}`$ | 目标初传 BLER $`10\%`$；NACK 步长 $`\Delta_{\text{down}} = 0.9\ \text{dB}`$；ACK 步长 $`\Delta_{\text{up}} = 0.1\ \text{dB}`$ |
| `mu1`、`mu2`、`mu3`（仅双符号） | 共享子带，本 UE 分别占 1、2、3 层 | 限幅 $`[-20, +20]\ \text{dB}`$；与 HARQ 同步经 2 上行时隙（$`5\ \text{ms}`$）反馈延迟生效 |

- **防饿死兜底探针（Floor Probe）**：当某 UE 在 OLLA 偏置修正后所有 MCS 均不满足目标 BLER、但未偏置最低 MCS 可行时，按 `floor_probe_ms = 400`（800 slots）周期触发低阶恢复探测；若探针成功收到 ACK，立即解除退避允许连续恢复。

### 6.2 联合配对比例公平调度（`PairScheduler`）

> [!TIP]
> **通俗理解**：基站分频段面临一个经典两难——只照顾信号最好的近处手机，远处手机会“饿死”；但如果死板平均分配，全网总吞吐量又会暴跌。比例公平（PF）公式用“预计交付比特数 ÷ 历史平均速率”打分，既鼓励高效传输，又给长期没轮到的弱信号手机加权；调度器把单发、多用户拼车乃至重传协同放上同一个擂台，挑总效用最高的方案。

每个扇区在每个上行时隙逐子带执行贪心 PF 效用最大化，以预测期望交付比特数与指数平滑平均吞吐量历史（衰减因子 $`\beta_{\text{PF}} = 0.95`$，下限 $`1`$）之比作为联合度量：

$$
U = \sum_{u \in \text{grant}} \frac{\mathbb{E}[\text{delivered bits}_u]}{\bar{R}_u}
$$

- **单符号调度（`PairScheduler`）**：候选空间同时覆盖全部就绪 UE 的单用户 4 档秩以及两两配对的 4 档秩组合。
- **双符号调度（`FDOCCScheduler`）**：每个频带按单用户优先级将全部候选人分组（每组至多 4 人；尾批余 1 时将末 5 人拆为 3+2 以避免孤立单人），在组内搜索正交端口组合，并优先将解锁的 `(1, 1)` 双用户分配到互不重叠的 DM-RS 梳齿 `(0, 2)`；调度器评估全部批次，跨批次组合不在搜索范围内。
- **单符号 HARQ 重传协同配对**：到期重传优先预留原始子带与端口组，若其秩 $`\le 2`$ 则允许与一名新传 UE 复用正交 DM-RS 端口组，并通过增量条件交付概率 $`(P_{\text{solo}} - P_{\text{paired}}) / P_{\text{prev}}`$ 精确评估配对引入的额外干扰代价（仅在总增量 PF 效用严格为正时准入新伙伴）。
- **低信噪比单流抢救（Rank-1 Rescue）**：在单用户预筛路径中，当优选高秩无法通过 OLLA 准入时自动回退检验秩 1 的正常准入与兜底探测，显著降低小区边缘用户零吞吐概率。

### 6.3 上行业务模型

> [!TIP]
> **通俗理解**：为了同时回答“网络满载极限能跑多快”和“日常突发传文件卡不卡”两个问题，仿真内置两种截然不同的数据源：满缓存让每部手机一直有发不完的数据包，用来压测峰值容量与空间复用上限；FTP Model 3 则让手机按泊松过程随机突发上传文件，并严格核对每个字节从排队、重传到签收的完整守恒。

| 业务模型 | 核心机制与协议依据 | 典型评估目标与指标 |
| :--- | :--- | :--- |
| **满缓存业务（`FullBufferSource`）** | 每部 UE 持续拥有无限待发比特，任意新鲜授权均可满载填充 | 评估饱和负载下的系统容量包络、MU-MIMO 空间复用上限与 UE 日历吞吐率 CDF |
| **3GPP TR 36.872 FTP Model 3（`FTP3Traffic`）** | 每 UE 独立泊松到达（默认到达率 $`0.2\ \text{file/s}`$、单文件 $`500{,}000\ \text{bytes}`$），严格遵循“载荷预留 → ACK 确认交付 / HARQ 耗尽释放回队列”语义与 `HarqManager` 联动，实现精确比特守恒 | 评估有限缓存竞争下的队列完成率、文件完成时延 CDF、用户感知吞吐率（UPT）及各级资源利用率（RU） |

**20 s 长窗稳态 FTP Model 3 对照与核心指标（[`tools/run_r19_ftp3_study.py`](../tools/run_r19_ftp3_study.py)）**

- **配对长窗与排空随访设计**：可在完全相同的物理无线信道撒点上，对多组典型 $`(\text{file\_bytes},\ \lambda)`$ 突发业务（如 50 kB / 0.5 MB / 2 MB 轻中重载）与 Full Buffer 满缓存上界进行配对评估。标准稳态研究对 FTP3 采用 **4 s 预热 + 20 s 正式测量 + 4 s 稳态排空随访窗**（Full Buffer 参照采用 4 s + 4 s），避免低到达率下的“零到达 UE”与大文件测量窗末尾右删失偏差。
- **3GPP 突发文件用户感知吞吐率（UPT）**：对测量窗内到达的队列样本，追踪其自到达时刻 $`t_{\text{arr}}`$ 至完整签收时刻 $`t_{\text{done}}`$ 的完成时延并统计 UPT 与完成时延 CDF：

$$
\text{UPT} = \frac{\text{file\_bits}}{t_{\text{done}} - t_{\text{arr}}}
$$

- **PRB / MU 资源利用率（RU）统计口径**：同步输出全网 **PRB RU 率**（已占用 PRB-时隙占全网总上行 PRB-时隙之比）、**子带时隙 RU 率**（占用子带时隙占比）、**MU-MIMO 复用率**（多用户共享占用子带时隙占比）以及 **1 / 2 / 3 / 4 UE 占用占比**，完整刻画从轻载突发到饱和负载的空频资源演化规律。

---

## 附录：3GPP 协议条款与实现对照表

| 3GPP 规范与条款 | 建模物理 / 协议特性 | 本文档章节 | 核心源码模块 |
| :--- | :--- | :--- | :--- |
| **TR 38.901 v19.2** | 6.7 GHz UMa 7 站 21 扇区六边形环绕拓扑、双极化阵列方向图、混合室内外/纯室外多径射线与多普勒 | [§1 网络拓扑与信道](#1-网络拓扑67-ghz-uma-信道与开环功率控制) | [`r19_channel.py`](../sls/r19_channel.py) · [`r19_exact.py`](../sls/r19_exact.py) |
| **TS 38.211 v19.2 §§5.2.2, 6.4.1.4** | 4 端口 Comb-2、5 跳全带 Zadoff-Chu SRS 序列与循环移位资源规划 | [§2 SRS 探测](#2-物理层跳频-srs-探测与经验贝叶斯估计) | [`r19_srs_pilots.py`](../sls/r19_srs_pilots.py) · [`r19_srs.py`](../sls/r19_srs.py) |
| **TS 38.211 §6.3.1.5** | 4 端口无变换预编码 UL 离散码本（1–4 层共 62-TPMI 原始矩阵） | [§2 码本预编码](#2-物理层跳频-srs-探测与经验贝叶斯估计) | [`r19_ul_codebook.py`](../sls/r19_ul_codebook.py) |
| **TS 38.211 / TS 38.212** | Type-1 单/双符号 DM-RS（FD-OCC / TD-OCC、端口 `0–7`、1–4 UE 正交复用）与 LDPC BG1/BG2 分段规则（$`K'\le 3840`$） | [§3 DM-RS 与接收机](#3-type-1-dm-rs16-维波束域与联合-mmse-irc-接收机) · [§4 链路抽象](#4-失配软判决-qam整时隙三层聚合与链路级抽象) | [`r19_dmrs.py`](../sls/r19_dmrs.py) · [`r19_fd_occ_scheduler.py`](../sls/r19_fd_occ_scheduler.py) · [`pusch_bler_table.py`](../sls/pusch_bler_table.py) |
| **TS 38.212 表 7.3.1.1.2-2 / -2B** | 终端天线相干能力子集（`partialAndNonCoherent` / `nonCoherent` / `fullyAndPartialAndNonCoherent`）与 `full` / `mode1` 合法 TPMI 集合 | [§2 码本预编码](#2-物理层跳频-srs-探测与经验贝叶斯估计) | [`r19_ul_codebook.py`](../sls/r19_ul_codebook.py) |
| **TS 38.213 §7.1.1** | 上行开环功控（$`P_0, \alpha, P_{\max}`$）与 4 端口 `mode1` 单功放按激活端口数比例功率缩放 | [§1 开环功控](#1-网络拓扑67-ghz-uma-信道与开环功率控制) · [§2 码本预编码](#2-物理层跳频-srs-探测与经验贝叶斯估计) | [`r19_receiver.py`](../sls/r19_receiver.py) · [`r19_ul_codebook.py`](../sls/r19_ul_codebook.py) |
| **TS 38.214 Table 5.1.3.1-1** | CP-OFDM PUSCH Table 1 MCS 0–28（单/双符号 156/144 数据 RE/PRB、4 层以内单码字） | [§4 链路级抽象](#4-失配软判决-qam整时隙三层聚合与链路级抽象) | [`r19_link.py`](../sls/r19_link.py) · [`pusch_bler_table.py`](../sls/pusch_bler_table.py) |
| **TR 36.872** | FTP Model 3 每 UE 独立泊松突发到达、严格比特守恒交付与用户感知吞吐率（UPT）统计 | [§6 上行业务模型](#6-多上下文-olla配对-pf-调度与上行业务模型) | [`traffic.py`](../sls/traffic.py) · [`run_r19_ftp3_study.py`](../tools/run_r19_ftp3_study.py) |

---

[← 系统架构](architecture.md) · [返回首页](../README.md) · [CLI & API 手册 →](api_and_cli.md)
