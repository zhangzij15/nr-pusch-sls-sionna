[← 返回首页](../README.md) · [系统架构](architecture.md) · **物理模型** · [CLI & API](api_and_cli.md)

# 物理层与系统级数学模型说明书

本文档系统阐述 `nr-pusch-sls-sionna` 6.7 GHz 上行 PUSCH 3GPP Release 19 系统级仿真器（SLS）的物理建模、信号处理算法、链路级抽象与因果调度闭环。文中所有符号、张量维度与数值常数均严格对齐 [`sls/`](../sls) 核心源码。

## 关键系统参数速查卡

| 维度 | 核心规格 | 维度 | 核心规格 |
| --- | --- | --- | --- |
| **载波与帧结构** | $`6.7\ \text{GHz}`$ UMa · $`30\ \text{kHz}`$ SCS · `DDDSU`（$`0.5\ \text{ms}`$/slot） | **接收机架构** | 16D 半酉波束域联合 MMSE-IRC + 24-DoF 残差 $`\widehat{\mathbf{R}}_{uu}`$ |
| **带宽与子带** | $`100\ \text{MHz}`$ / $`273\ \text{PRB}`$ · 5 子带 `(65,65,65,65,13)` | **SRS 探测** | Comb-2 · 4 端口 · 5 跳全带 · 128 波束经验贝叶斯去噪 |
| **蜂窝与阵列** | 7 站 21 扇区（$`\text{ISD}=500\ \text{m}`$）· `256R × 4T` 双极化 | **链路与解码** | 失配 APP 软判决 QAM · 3 分层 EESM · NR Table 1 MCS 0–28 |
| **功率控制** | TS 38.213 开环功控（$`P_0=-96\ \text{dBm},\ \alpha=0.8,\ P_{\max}=17\ \text{dBm}`$） | **MAC 闭环** | 4 进程 Chase HARQ · 6 上下文 OLLA · 因果配对 PF 调度 |

## 目录

- [1. 网络拓扑、6.7 GHz UMa 信道与开环功率控制](#1-网络拓扑67-ghz-uma-信道与开环功率控制)
- [2. 物理层跳频 SRS 探测与经验贝叶斯估计](#2-物理层跳频-srs-探测与经验贝叶斯估计)
- [3. Type-1 DM-RS、16 维波束域与联合 MMSE-IRC 接收机](#3-type-1-dm-rs16-维波束域与联合-mmse-irc-接收机)
- [4. 失配软判决 QAM、整时隙三层聚合与链路级抽象](#4-失配软判决-qam整时隙三层聚合与链路级抽象)
- [5. 因果干扰协方差与接收机匹配多用户预测](#5-因果干扰协方差与接收机匹配多用户预测)
- [6. 多上下文 OLLA、配对 PF 调度与上行业务模型](#6-多上下文-olla配对-pf-调度与上行业务模型)

---

## 1. 网络拓扑、6.7 GHz UMa 信道与开环功率控制

> **源码对应**：[`config.py`](../sls/config.py) · [`r19_channel.py`](../sls/r19_channel.py) · [`r19_exact.py`](../sls/r19_exact.py) · [`r19_receiver.py`](../sls/r19_receiver.py)

### 1.1 蜂窝布局与天线阵列

| 参数 | 配置值 | 物理说明 |
| --- | --- | --- |
| 载波频率 $`f_c`$ | $`6.7\ \text{GHz}`$ | 上行载波中心频率（FR3 upper 6 GHz） |
| 子载波间隔（SCS） | $`30\ \text{kHz}`$（$`\mu = 1`$） | 1 PRB = 12 子载波 = $`360\ \text{kHz}`$；1 slot = $`0.5\ \text{ms}`$ = 14 OFDM 符号 |
| 系统带宽与子带 | $`100\ \text{MHz}`$ / $`273\ \text{PRB}`$ | 5 个调度子带 `BANDS = (65, 65, 65, 65, 13)` PRB（单 UE 授权 $`\le 65\ \text{PRB} = 23.4\ \text{MHz}`$） |
| 网络拓扑 | 7 基站 / 21 扇区（`num_rings=1`） | 站间距 $`\text{ISD}=500\ \text{m}`$，启用六边形环绕（wraparound） |
| 基站接收阵列 | `PanelArray(16, 8, "dual", "cross", "38.901")` | $`2\ \text{极化} \times 8\ \text{列} \times 16\ \text{行} = 256\ \text{端口}`$，站高 $`25\ \text{m}`$，机械下倾角 $`4^\circ`$ |
| 终端发射阵列 | `HandheldUTArray`（`omni`，`cross`，位置 `(1, 5)`） | 4 端口（双极化），随机均匀方位角，零俯仰/滚转角 |
| 传播信道模型 | 3GPP TR 38.901 v19.2 UMa | 支持混合室内外（80% 室内 $`3\ \text{km/h}`$ 含 20% 高损 / 80% 低损 + 20% 室外 $`30\ \text{km/h}`$）与纯室外（可选 80% $`3\ \text{km/h}`$ + 20% $`30\ \text{km/h}`$） |
| TDD 帧结构 | `DDDSU`（周期 5 slots = $`2.5\ \text{ms}`$） | `slot % 5 == 3` 为特殊时隙 S（承载 SRS）；`slot % 5 == 4` 为上行时隙 U（承载 PUSCH） |

### 1.2 频率采样网格、小区关联与上行定时提前

每个调度子带 $`b \in \{0, 1, 2, 3, 4\}`$ 均二等分为两个半带（宽度 `FREQUENCIES = (32, 33, 32, 33, 32, 33, 32, 33, 6, 7)` PRB），形成共 10 个代表频率采样点。每个半带取居中偏下的公共资源块（CRB）作为代表 PRB：

$$
p_f = \operatorname{cumsum}(w)_f - w_f + \left\lfloor \frac{w_f - 1}{2} \right\rfloor, \qquad f_{\text{center}, f} = \left(p_f + \frac{1}{2} - \frac{273}{2}\right) \times 360\ \text{kHz}
$$

- **最强长时参考功率关联（Association）**：每个 UE 对 21 个扇区计算阵元平均非相干参考功率（漫散射路径能量之和叠加直射径能量）：

$$
G_{c, u} = \sum_{r} \overline{\lvert h_{c,u,r} \rvert^2} + \overline{\lvert h^{\text{LOS}}_{c,u} \rvert^2}
$$

  选择 $`G_{c, u}`$ 最大的扇区作为服务扇区，由此自然产生各扇区接入 UE 数不均（允许存在空扇区）。
- **服务站定时提前（TA）与跨站几何时延**：假设每个 UE 上行定时对齐至服务扇区首达径；对任意非服务扇区 $`c`$，保留六边形环绕几何传播时延差：

$$
\tau_{c, u} = \frac{d_{\text{3D}}(c, u) - d_{\text{3D}}(c_{\text{serv}}(u), u)}{c_0}
$$

  并在对应频率点施加精确相位因子 $`e^{-j 2\pi f \tau_{c, u}}`$，保证宽带多扇区干扰相干性与 DM-RS / SRS 频域相位演化完全一致。

### 1.3 精确逐路径信道分解（`R19ExactChannel` vs `R19Channel`）

`R19ExactChannel`（`channel_model="exact"`）将每条 $`(c, u)`$ 链路的漫散射多径严格分解为可分离空间导向矢量、参考端口 Jones 极化响应、独立路径多普勒角频率与路径时延：

$$
\mathbf{H}_{c,u}(f, t) = \sum_{r=1}^{R} \underbrace{\mathbf{a}_{c,u,r}}_{\in \mathbb{C}^{128}} \otimes \underbrace{\mathbf{J}_{c,u,r}}_{\in \mathbb{C}^{2 \times 4}} e^{j(\omega_{c,u,r} t - 2\pi f \tau_{c,u,r})} + \mathbf{H}^{\text{LOS}}_{c,u} e^{j(\omega^{\text{LOS}}_{c,u} t - 2\pi f \tau^{\text{LOS}}_{c,u})}
$$

其中基站 256 端口按“极化优先”（`[2 pol, 8 col, 16 row]`）排布。基站 2D 正交 DFT 波束空间变换直接作用于 128 维导向矢量 $`\mathbf{a}_{c,u,r}`$ 的行列分离 1D FFT，在保持与阵元域数值等价的同时避免物化庞大的 `[link, tone, 256, 4]` 中间张量：

- **`beamspace_dmrs`**：在 DM-RS 符号（symbol 2）对每个导频 RE 分别计算全路径复相位，忠实保留跨站几何时延引发的 PRB 内频选相位滚转。
- **`srs_projected_links`**：沿全跳频率音直接与接收端投影矩阵作线性缩并，高效完成全带宽物理 SRS 接收。
- **`R19Channel`（`channel_model="four-group"`）**：保留全部服务链路与直射径的逐路径多普勒，仅将非服务漫散射路径多普勒按功率加权聚类为 4 组以加速大尺度扫参。

### 1.4 3GPP TS 38.213 上行开环功率控制

在 $`30\ \text{kHz}`$ 参数集（$`\mu = 1`$）下，分配带宽为 $`M`$ 个 PRB 时，UE 所需总发射功率为：

$$
P_{\text{tx}}(\text{dBm}) = \min\Big(P_{\max},\enspace P_0 + 10\log_{10}(2^\mu M) + \alpha \cdot \text{PL}\Big)
$$

默认工作点为 $`P_0 = -96\ \text{dBm}`$、$`\alpha = 0.8`$、$`P_{\max} = 17\ \text{dBm}`$。单 PRB 热噪声功率为：

$$
N_0 = 360\ \text{kHz} \times 10^{(-174 + \text{NF} - 30)/10}, \qquad \text{NF} = 5\ \text{dB}
$$

- **PUSCH 功率分配**：$`P_{\text{tx}}`$ 在已分配的 $`M`$ 个 PRB 与激活数据流数（$`\text{rank} \in \{1,2,3,4\}`$）间均分；接收机内部统一归一化至单数据 RE 热噪声方差为 $`1`$ 的无量纲单位（`prb_w_over_noise`）。
- **SRS 功率分配**：沿用相同的 $`(P_0, \alpha, P_{\max})`$ 规则，代入实际跳频探测带宽 $`M_{\text{SRS}}`$ 计算总功率，并均分至 $`4\ \text{端口} \times 6\ \text{RE/PRB} \times M_{\text{SRS}}`$ 个探测 RE。

---

## 2. 物理层跳频 SRS 探测与经验贝叶斯估计

> **源码对应**：[`r19_srs_pilots.py`](../sls/r19_srs_pilots.py) · [`r19_srs.py`](../sls/r19_srs.py) · [`r19_receiver.py`](../sls/r19_receiver.py)

### 2.1 TS 38.211 4 端口 Comb-2 5 跳资源规划

当 `srs_model="pilot_ls"` 且 `srs_csi="rce"` 时，仿真严格遵循 3GPP TS 38.211 v19.2 §§5.2.2 与 6.4.1.4 合成多小区物理探测信号：

- **时频位置**：占用特殊时隙 S 的最后一个 OFDM 符号（symbol 13，中心时间偏移 `SRS_SYMBOL_CENTER = 13.5 / 14`），采用 Comb-2（音间距 $`\Delta f_{\text{SRS}} = 60\ \text{kHz}`$，每 PRB 6 个音）。
- **5 跳全带规划**：273 PRB 对应 $`C_{\text{SRS}} = (17, 17, 17, 17, 5)`$（$`B_{\text{SRS}}=0`$），起始 CRB 为 `(0, 64, 128, 192, 253)`，宽度为 `(64, 64, 64, 64, 20)` PRB，无盲区覆盖 0–272 全部 PRB。
- **Zadoff-Chu 基础序列与循环移位**：按物理小区 ID（$`\text{PCI} \in \{0,\dots,20\}`$）生成无跳变基准序列（$`N_{\text{ZC}}`$ 为小于 $`6 M_{\text{SRS}}`$ 的最大素数）：

$$
u = \text{PCI} \bmod 30, \qquad q = \left\lfloor \frac{N_{\text{ZC}}(u+1)}{31} + \frac{1}{2} \right\rfloor, \qquad \bar{r}_u(n) = e^{-j \pi \frac{q m(m+1)}{N_{\text{ZC}}}}, \quad m = n \bmod N_{\text{ZC}}
$$

  UE 的 4 个发射端口共享同一梳齿并采用等间隔循环移位 $`\{0, 2, 4, 6\}`$（相位因子 $`e^{j \frac{\pi}{2}(n \bmod 4) p},\ p \in \{0,1,2,3\}`$）；同扇区同子带的另一 UE 分配至互补梳齿。
- **周期错峰与报告发布时延**：单 UE 单跳探测周期为 160 slots（$`80\ \text{ms}`$），5 跳完整扫描需 $`400\ \text{ms}`$。不同扇区与同扇区多组用户按 `group = (cell % 3 + replica // 2) % n_special` 与 `comb = (cell + replica) % 2` 错峰调度。探测报告至少经 6 slots 发布时延后生效（例如 S3 探测最早作用于 U9 PUSCH），ICE 与 RCE 严格共享同一探测时序与报告龄期。

> [!NOTE]
> **边缘 3-PRB 跨跳重叠与相关热噪声**：第 5 跳（CRB 253–272）与第 4 跳（CRB 192–255）共享 3 个物理 PRB（CRB 253–255）。`PilotSounding.observe` 不仅在重叠 RE 上精确叠加来自第 4/5 跳的跨跳导频干扰，还通过 `overlapping_noise_roots` 计算满足精确互协方差的 Cholesky 噪声分解根，避免将共享物理 RE 上的热噪声错误建模为相互独立。

### 2.2 全跳时延受限最小二乘投影与零空间干扰探针

在 $`n \bmod 4`$ 的 4 个子音网格（相邻子音间隔 $`240\ \text{kHz}`$，时延模糊窗 $`4.167\ \mu\text{s}`$）上，4 端口循环移位相位矩阵为常数。`full_hop_filters` 构造时延受限频域核函数：

$$
K(\Delta n) = \operatorname{sinc}(\Delta n \thinspace \Delta f_{\text{SRS}} \tau_{\text{sup}}) \thinspace e^{-j \pi \Delta n \thinspace \Delta f_{\text{SRS}} \tau_{\text{sup}}}
$$

其中当 $`M_{\text{SRS}} \ge 20`$ 时取 $`\tau_{\text{sup}} = \frac{0.75}{240\ \text{kHz}} = 3.125\ \mu\text{s}`$，更窄带宽取正常循环前缀时长 $`\tau_{\text{CP}} = 2.34375\ \mu\text{s}`$。

1. **无串扰信号子空间插值**：将 4 个错位子网格精确插值至每个半带完全相同的目标物理中心频率，再对 4 端口循环移位码矩阵求逆，消除频偏错位导致的端口间串扰。
2. **近零时延干扰探针**：利用核矩阵的近零特征模式，在每方向无偏观测未建模的跨小区导频污染与热噪声功率（下限钳位至热噪声底 $`1`$）。

### 2.3 128 维波束域经验贝叶斯去噪与宽带预编码器

对全跳投影后的 256 端口原始最小二乘观测作 2D 正交 DFT 变换至 128 维角度波束域（每波束聚合 $`2\ \text{极化} \times 4\ \text{端口} = 8`$ 个复样本），通过经验贝叶斯（Empirical Bayes）混合先验拟合各方向潜信噪比分布并施加后验维纳收缩，最后经 `ifft2` 返回 256 端口空间得到去噪估计 $`\widehat{\mathbf{H}}_{\text{SRS}}`$。

在每个调度子带 $`b`$，按两个半带 PRB 宽度加权累积宽带格拉姆（Gram）矩阵：

$$
\mathbf{G}_{u,b} = \sum_{f \in b} w_f \thinspace \widehat{\mathbf{H}}_{u,f}^{\mathsf{H}} \widehat{\mathbf{H}}_{u,f} \in \mathbb{C}^{4 \times 4}
$$

对其特征分解并按特征值降序排列构成 4 维发射预编码基 $`\mathbf{V}_{u,b}`$；当实际调度秩为 $`r \in \{1,2,3,4\}`$ 时，截取前 $`r`$ 列构成半酉预编码矩阵（满足 $`\mathbf{V}^{\mathsf{H}}\mathbf{V} = \mathbf{I}_r`$）。

### 2.4 3GPP TS 38.211 4 端口 UL 码本预编码与 TS 38.213 功率缩放（`precoding="codebook"`）

除连续宽带 SVD 特征预编码外，[`sls/r19_ul_codebook.py`](../sls/r19_ul_codebook.py) 完整逐字实现了 **3GPP TS 38.211 v19.2 §6.3.1.5** 无变换预编码 4 天线端口全部 **62 个 TPMI 预编码矩阵**（与 Sionna `PUSCHConfig.precoding_matrix` 最大误差 `0.0`）：

- **码本规模与 `codebookSubset` 划分**：
  - Rank 1（Table 6.3.1.5-3）：28 个 TPMI（`0..3` 非相干、`4..11` 部分相干、`12..27` 全相干）；
  - Rank 2（Table 6.3.1.5-5）：22 个 TPMI（`0..5` 非相干、`6..13` 部分相干、`14..21` 全相干）；
  - Rank 3（Table 6.3.1.5-6）：7 个 TPMI（`0` 非相干、`1..2` 部分相干、`3..6` 全相干）；
  - Rank 4（Table 6.3.1.5-7）：5 个 TPMI（`0` 非相干、`1..2` 部分相干、`3..4` 全相干）。
- **TS 38.213 §7.1.1 单 PA 功率缩放（`full_power_mode`）**：记 TPMI 矩阵的非零发射端口数为 $`\rho \in \{1,2,3,4\}`$：
  - `full_power_mode="full"`：全端口总功率恒等于 $`P_{\text{PUSCH}}`$（理想全功率 / `fullpowerMode2`）；
  - `full_power_mode="mode1"`：严格按 TS 38.213 §7.1.1 施加单 PA 限幅比例 $`\rho/4`$（对应 $`\rho = 1,2,3,4`$ 分别回退 $`-6.02 / -3.01 / -1.25 / 0\ \text{dB}`$）。
- 在 `codebook` 模式下，每个 UE 在每个子带对 4 个候选秩分别选择最大化宽带加权容量的 TPMI 矩阵 $`\mathbf{W}_{u,b,r}`$，`MatchedPrediction` 与物理接收机、反事实参考/容量上界校验均按实际调度秩严格对齐（`check_mu_oracle` 采用 Weyl/Fan 乘性优超上界严格覆盖 Rank-3 部分相干 TPMI 1/2 及 `mode1` 缩放）。

<details>
<summary>展开查看 SRS 核谱截断与经验贝叶斯 EM 数值细节</summary>

- **信号/零空间截断门限**（[`r19_srs_pilots.py`](../sls/r19_srs_pilots.py) `_frequency_basis`）：保留 $`\lambda_k \gt 10^{-4} \lambda_{\max}`$ 的主特征模式用于最小二乘插值；每个子网格最多保留 3 个 $`\lambda_k \lt 10^{-8} \lambda_{\max}`$ 的近零模式（共最多 $`4 \times 3 = 12`$ 维残差探针）用于逐方向扰动功率估计。
- **34 分量 EM 混合网格**（[`r19_srs.py`](../sls/r19_srs.py) `estimate_sounding`）：先验网格由 1 个池化一阶矩点 $`\max(\overline{\text{ratio}}-1, 0)`$、1 个零信噪比点及 32 个覆盖 $`[2^{-8},\; 2\cdot\text{ratio}_{\max}]`$ 的对数等距点组成；运行 12 步 EM 更新后验权重并计算收缩系数。
- **全方差后验不确定度**：除条件均值下的维纳误差项 $`w \cdot \sigma^2`$ 外，同步累加混合权重方差项 $`\text{power} \cdot \operatorname{Var}_{\text{post}}(s \mid y)`$，完整刻画方向信噪比不确定性。

</details>

---

## 3. Type-1 DM-RS、16 维波束域与联合 MMSE-IRC 接收机

> **源码对应**：[`r19_dmrs.py`](../sls/r19_dmrs.py) · [`r19_mu_irc.py`](../sls/r19_mu_irc.py) · [`r19_mu_radio.py`](../sls/r19_mu_radio.py) · [`r19_mu_reference.py`](../sls/r19_mu_reference.py) · [`r19_mu_oracle.py`](../sls/r19_mu_oracle.py)

### 3.1 TS 38.211 Type-1 单/双符号 DM-RS 与多用户端口映射

| 参数 | 单符号（`dmrs_symbols=1`，默认） | 双符号（`dmrs_symbols=2`，FD-OCC） |
| --- | --- | --- |
| 时频开销 | Symbol `2`，13 数据符号（`156 RE/PRB`） | Symbols `2, 3`，12 数据符号（`144 RE/PRB`） |
| 导频 RE 与功率 | 每端口每 PRB 6 RE，+3.01 dB 功率提升（2 无数据 CDM 组） | 每端口每 PRB 12 RE，+3.01 dB 功率提升（2 无数据 CDM 组） |
| 合法端口集合（TS 38.212） | Solo `0..r-1`；双用户配对分占 `{0,1}` 与 `{2,3}`（Rank 2 强制单 CDM 偶对） | 共享 MU（1–4 UE，总层数 $`\le 4`$）分配 `{0..3}`；Solo Rank 3/4 使用 TD-OCC 宽集合 `(0,1,4)` / `(0,1,4,5)`（Table 7.3.1.1.2-14/-15 Value 1） |
| 数据 3 分层符号与权重 | `(3, 7, 11)`，权重 `(5, 4, 4)/13` | `(4, 7, 11)`，权重 `(4, 4, 4)/12` |
| 校准链路查找表 | `r19_grant_awgn.json` + `low_mcs_awgn.json` | 专用实测 `r19_grant_awgn_144.json` + `low_mcs_awgn_144.json`（全覆盖 24 种 MCS 0–2 授权及 MCS 4/14/19） |

对于每个半带代表 PRB $`p_f`$，仿真在局部 3-PRB 窗口 $`\{p_f - 1, p_f, p_f + 1\}`$ 上，通过 `beamspace_dmrs` 合成小区内全部激活层与全部同频异小区干扰层的精确逐 RE 导频接收矩阵，再叠加独立标准复高斯热噪声。

### 3.3b 色散信道线性斜率正交补残差协方差（`ruu_mode="linear"`）

默认 `ruu_mode="flat"` 在每个梳齿 6 个 RE 上仅投影去除本地 2 个平坦端口码 $`[x_0, x_1]`$（剩余 $`4 \times 2 \times 3 \times N_{\text{sym}} = 24 N_{\text{sym}}`$ 自由度）。在强色散多径 NLOS 信道下，单 PRB（$`360\ \text{kHz}`$）内的一阶频域相位斜率会向平坦零空间泄露期望信号。启用 **`ruu_mode="linear"`** 后，接收机在每个梳齿、每个 DM-RS 符号上同时对本地平坦分量与一次频域斜率 $`[x_0, x_1, \Delta f \odot x_0, \Delta f \odot x_1]`$（$`\Delta f = [-2.5,-1.5,-0.5,0.5,1.5,2.5]`$）作完备 QR 正交补，保留 $`2 \times 2 \times 3 \times N_{\text{sym}} = 12 N_{\text{sym}}`$ 维无偏残差快照（仍保持 `strata = 2` 分层 Ledoit-Wolf 收缩），可将强色散 UMa 链路的自信号泄露中位数抑制约 $`18.8\ \text{dB}`$，协方差 NMSE 降低 $`17\text{–}35\times`$。

### 3.2 16 维半酉接收波束域构造

每个被占用的 `(sector, band)` 组从基站 256 端口（2D 正交 DFT 变换后的 128 角度方向 $`\times`$ 2 极化）确定性选取 8 个方向构成 16 维半酉接收子空间（满足 $`\mathbf{W}_{\text{beam}}^{\mathsf{H}} \mathbf{W}_{\text{beam}} = \mathbf{I}_{16}`$，严格保持热噪声白化）：

1. 每个服务 UE 依据其最新发布的 SRS 归一化角度能量 $`\mathbf{p}_u \in \mathbb{R}^{128}`$，标记最强的 4 个方向集合 $`\mathcal{T}_u`$。
2. 单用户时方向得分为 $`s_d = p_{u,d} + 3 \cdot \mathbb{I}(d \in \mathcal{T}_u)`$；双用户配对 $`(u_1, u_2)`$ 时将双方能量相加并对并集 $`\mathcal{T}_{u_1} \cup \mathcal{T}_{u_2}`$ 施加一次 $`+3`$ 加分：

$$
s_d = p_{u_1, d} + p_{u_2, d} + 3 \cdot \mathbb{I}(d \in \mathcal{T}_{u_1} \cup \mathcal{T}_{u_2})
$$

3. 按 `argsort(-s, kind="stable")` 取前 8 个方向，沿两极化拼接为 16 维接收端口（极化 0 的 8 方向在前，极化 1 的 8 方向在后）。

### 3.3 24 自由度分层残差协方差估计（ICE 与 RCE 共享）

为防止本小区信号泄露污染 $`\widehat{\mathbf{R}}_{uu}`$ 并避免与信道估计复用热噪声，接收机在局部 3-PRB 窗口的每个梳齿上构造本小区全部 4 个 DM-RS 端口（含未激活端口）的完备正交补空间：

- 对梳齿 $`c \in \{0, 1\}`$ 的 6 个 RE，对本地 2 端口导频矩阵 $`\mathbf{X}_c \in \mathbb{C}^{2 \times 6}`$ 作 QR 分解，取后 4 列正交基 $`\mathbf{Q}_{c,\perp} \in \mathbb{C}^{6 \times 4}`$（满足 $`\mathbf{X}_c \mathbf{Q}_{c,\perp} = \mathbf{0}`$ 且 $`\mathbf{Q}_{c,\perp}^{\mathsf{H}}\mathbf{Q}_{c,\perp} = \mathbf{I}_4`$）。
- 将接收导频投影至双梳齿 8 维正交补空间，跨 3 个局部 PRB 汇聚得 $`3 \times 8 = 24`$ 个残差样本（$`N=24`$，按梳齿划分为 `strata = 2` 个等权子层，每层 $`12`$ 样本），其热噪声与中心 PRB 的 LS 估计完全正交。
- **分层有限样本复数 Ledoit-Wolf 收缩**（`covariance_from_snapshots(..., strata=2)`）：令总体样本协方差 $`\mathbf{S} = \frac{1}{N}\sum_{k=1}^{N}\mathbf{z}_k\mathbf{z}_k^{\mathsf{H}}`$、均值对角功率 $`\bar{\sigma}^2 = \frac{1}{d}\operatorname{tr}(\mathbf{S})`$（$`d=16`$）、各向异性 $`A = \lVert \mathbf{S} - \bar{\sigma}^2\mathbf{I} \rVert_F^2`$。在每个梳齿子层 $`g \in \{1, 2\}`$ 内部独立估计采样方差，避免邻区 1/2 流异构干扰在双梳齿间形成确定性功率差被误判为方差：

$$
\widehat{V} = \frac{1}{2(12 - 1)} \sum_{g=1}^{2} \max\left(0,\enspace \left(1 - \frac{1}{d}\right) \frac{1}{12}\sum_{k \in g} \lVert \mathbf{z}_k \rVert_2^4 - \lVert \mathbf{S}_g - \bar{\sigma}_g^2 \mathbf{I} \rVert_F^2\right)
$$

  收缩权重 $`\rho = \operatorname{clip}(\widehat{V}/A, 0, 1)`$，再结合已知单位热噪声下界施加特征值底约束，确保 $`\lambda_{\min}(\widehat{\mathbf{R}}_{uu}) \ge 1`$：

$$
\widehat{\mathbf{R}}_{uu} = (1 - \rho)\mathbf{S} + \lambda_{\text{load}}\mathbf{I}_{16}, \qquad \lambda_{\text{load}} \ge \max\big(\rho \max(\bar{\sigma}^2, 1),\enspace 1 - (1-\rho)\lambda_{\min}(\mathbf{S})\big)
$$

> [!IMPORTANT]
> **DM-RS ICE 与 RCE 的严格单一变量隔离**：两种模式共享**完全一致**的 24 自由度导频残差协方差估计 $`\widehat{\mathbf{R}}_{uu}`$。二者的唯一物理差异在于：ICE 在构建联合均衡器时使用本小区激活层的真实信道 $`\mathbf{H}_{\text{true}}`$，而 RCE 使用下文经 3-PRB 曲率自适应平滑后的估计信道 $`\widehat{\mathbf{H}}_{\text{DMRS}}`$。

### 3.4 噪声自适应 3-PRB 曲率平滑信道估计（DM-RS RCE）

在局部 3-PRB（左 $`\widehat{\mathbf{H}}_L`$、中 $`\widehat{\mathbf{H}}_C`$、右 $`\widehat{\mathbf{H}}_R`$）的最小二乘估计上，构造中心相对邻域的二阶频域曲率：

$$
\mathbf{\Delta} = \widehat{\mathbf{H}}_C - \frac{1}{2}(\widehat{\mathbf{H}}_L + \widehat{\mathbf{H}}_R)
$$

利用同梳齿正交补空间测得的平均扰动总功率 $`\widehat{P}_{\perp, c}`$，对每端口计算曲率噪声能量 $`\widehat{E}_{\text{noise}, p} = 1.5 \cdot \frac{1}{12} \cdot \widehat{P}_{\perp, c(p)}`$ 与自适应收缩系数：

$$
\eta_p = \min\left(1,\enspace \frac{\widehat{E}_{\text{noise}, p}}{\lVert \mathbf{\Delta}_{:, p} \rVert_2^2}\right), \qquad \widehat{\mathbf{H}}_{\text{DMRS}, :, p} = \widehat{\mathbf{H}}_{C, :, p} - \frac{2}{3} \eta_p \mathbf{\Delta}_{:, p}
$$

当信道频域平坦时 $`\eta_p \to 1`$，退化为 3-PRB 等权平均（降噪 $`4.77\ \text{dB}`$）；当信道强频选时 $`\eta_p \to 0`$，忠实保留中心 PRB 响应而不产生频域拖尾。

### 3.5 联合 MMSE-IRC 权值与反事实物理上界校验

在双精度（`complex128`）下对服务扇区全部激活层（单用户或双用户合计最多 4 层）求解联合 MMSE-IRC 合并矩阵：

$$
\mathbf{W} = \widehat{\mathbf{R}}_{uu}^{-1}\widetilde{\mathbf{H}} \left(\widetilde{\mathbf{H}}^{\mathsf{H}}\widehat{\mathbf{R}}_{uu}^{-1}\widetilde{\mathbf{H}} + \mathbf{I}_L\right)^{-1}
$$

其中 ICE 取 $`\widetilde{\mathbf{H}} = \mathbf{H}_{\text{true}}`$，RCE 取 $`\widetilde{\mathbf{H}} = \widehat{\mathbf{H}}_{\text{DMRS}}`$。在任意数据符号采样时刻，均衡输出的真实有效信道、真实干扰加噪声功率、解调器假设增益与假设扰动方差分别为：

$$
\mathbf{T} = \mathbf{W}^{\mathsf{H}}\mathbf{H}_{\text{true}}, \qquad g_l = T_{l,l}, \qquad I_l = \lVert \mathbf{w}_l \rVert_2^2 + \lVert \mathbf{w}_l^{\mathsf{H}}\mathbf{H}_{\text{ext}} \rVert_2^2 + \sum_{k \neq l} \lvert T_{l,k} \rvert^2
$$

$$
\widehat{\mathbf{T}} = \mathbf{W}^{\mathsf{H}}\widetilde{\mathbf{H}}, \qquad \hat{g}_l = \widehat{T}_{l,l}, \qquad \hat{\sigma}_l^2 = \mathbf{w}_l^{\mathsf{H}}\widehat{\mathbf{R}}_{uu}\mathbf{w}_l + \sum_{k \neq l} \lvert \widehat{T}_{l,k} \rvert^2
$$

仿真每隔 160 slots（`slot % 160 == 4`）自动对在网配对授权执行零反馈物理不变量审计：
- **`check_mu_reference`**：检验 `256R 真协方差` $`\ge`$ `16D 真协方差` $`\ge`$ `16D 估计协方差 ICE`（容差 $`0.05\ \text{dB}`$）。
- **`check_mu_oracle`**：检验 `联合线性接收机和速率` $`\le`$ `固定预编码器 log-det 互信息` $`\le`$ `注水最优预编码器 log-det 容量上界`（容差 $`10^{-3}\ \text{bit/s/Hz}`$），并检验预编码器半酉误差 $`\le 10^{-5}`$。

---

## 4. 失配软判决 QAM、整时隙三层聚合与链路级抽象

> **源码对应**：[`r19_soft_qam.py`](../sls/r19_soft_qam.py) · [`r19_link.py`](../sls/r19_link.py) · [`pusch_bler_table.py`](../sls/pusch_bler_table.py) · [`pusch_low_lookup.py`](../sls/pusch_low_lookup.py) · [`r19_low_mcs.py`](../sls/r19_low_mcs.py) · [`harq.py`](../sls/harq.py)

### 4.1 失配 BICM APP 软解调等效 SINR（`soft_decision_sinr`）

> [!TIP]
> **为何不能使用朴素线性公式 $`\lvert g_l \rvert^2 / I_l`$？** 在 DM-RS RCE 或 $`30\ \text{km/h}`$ 时隙内多普勒旋转下，解调器假设复增益 $`\hat{g}_l`$ 与真实有效增益 $`g_l`$ 存在幅相失配，且假设噪声方差 $`\hat{\sigma}_l^2`$ 与真实扰动功率 $`I_l`$ 不一致。对于 16QAM / 64QAM，幅相偏移会使星座点跨越错误判决边界并引发过度自信的 LLR 错标；朴素相干 SINR 会系统性低估这一译码损失。

[`sls/r19_soft_qam.py`](../sls/r19_soft_qam.py) 利用方形 Gray 映射 $`2^{2m}`$-QAM（QPSK / 16QAM / 64QAM）沿实部、虚部正交分解与原点对称性，将每比特失配条件 LLR 统一映射至一维 PAM 轴，精确计算对齐 Sionna BP 译码器限幅阈值（`DECODER_LLR_MAX = 20.0`）的软判决广义互信息损失：

$$
\mathcal{L}(g_l, \hat{g}_l, I_l, \hat{\sigma}_l^2, Q_m) = \mathbb{E}_{x, z}\left[\log\left(1 + \exp\big(-\operatorname{clip}(\tilde{L}_b(y), -20, +20)\big)\right)\right]
$$

最终将 $`\mathcal{L}`$ 沿 $`[-100, +60]\ \text{dB}`$（步长 $`0.05\ \text{dB}`$）的理想匹配 AWGN 比特损失单调曲线反演为等效软判决 $`\text{SINR}_{\text{eff}}`$，并以其相干信干噪比 $`\lvert g_l \rvert^2 / I_l`$ 为上界。在无失配极限（$`g_l = \hat{g}_l,\ I_l = \hat{\sigma}_l^2`$）下，映射严格还原经典线性 SINR。

### 4.2 整时隙三时域分层与双精度 EESM 聚合

为在单符号 DM-RS（symbol 2）基础上准确刻画 $`30\ \text{km/h}`$ 移动终端在单时隙 13 个数据符号间的多普勒相位漂移，仿真将全部 13 个数据符号划分为 3 个固定时域分层：

- **代表数据符号**：`SLOT_DATA_SYMBOLS = (3, 7, 11)`；
- **对应符号区间**：`{0, 1, 3, 4, 5}`、`{6, 7, 8, 9}`、`{10, 11, 12, 13}`；
- **精确符号权重**：`SLOT_DATA_WEIGHTS = (5/13, 4/13, 4/13)`。

对跨越 2 个半带频率采样（半带权重 $`w_f / (w_1 + w_2)`$）、$`r`$ 个空间流（均权 $`1/r`$）与 3 个时域分层的传输块，执行双精度有效指数信干噪比映射（EESM）：

$$
\gamma_{\text{eff}} = -\beta \ln\left(\sum_{f, l, s} \alpha_{f,l,s} \exp\left(-\frac{\gamma_{f,l,s}}{\beta}\right)\right)
$$

通过指数平移项 $`\mu_0 = \max(0, \min(\gamma/\beta) - 500)`$ 彻底消除高 SNR 数值下溢，并将结果截断至 $`[10^{-3}, 10^6]`$（$`[-30, +60]\ \text{dB}`$）。

### 4.3 NR Table 1 MCS 0–28 查找表与 4 进程 Chase HARQ

`BandLink` 遵循 3GPP TS 38.214 Table 5.1.3.1-1（CP-OFDM PUSCH，每 PRB 有效数据 RE 数 $`N_{\text{RE}}^{\text{PRB}} = 13 \times 12 = 156`$，4 层以内单码字传输）：

| MCS 范围 | 物理校准数据源 | 关键实现机制 |
| --- | --- | --- |
| **MCS 0–2** | [`sls/data/low_mcs_awgn.json`](../sls/data/low_mcs_awgn.json) | 专用 BG2 + QPSK 链路级 AWGN 校准表；$`\beta = (1.60, 1.61, 1.63)`$；按实际码块分段 $`(K', E)`$ 与 `log1p`/`expm1` 合成多码块 TB BLER |
| **MCS 3–28** | Sionna Table 1 + [`sls/data/pusch_cb_awgn.json`](../sls/data/pusch_cb_awgn.json) | 补充 $`K' = 3840/4096/8448`$ 大码块及 MCS 3 接缝校准锚点；严格在 $`K'=3840`$ 区分 BG2/BG1；$`20\ \text{dB}`$ 以上采用对数线性尾部外推 |
| **13-PRB 边缘子带** | [`sls/data/r19_grant_awgn.json`](../sls/data/r19_grant_awgn.json) | 对 MCS 4、14、19 的 13-PRB 单流授权提供精确逻辑斯蒂拟合；自动屏蔽不可编码极高码率（`encodable_code_rate`） |

**HARQ 与同分层 Chase 合并（`HarqManager`）**：每 UE 维护 4 个异步停等进程，最大传输次数 4 次，往返时延（RTT）为 2 个上行时隙（$`5\ \text{ms}`$）。重传严格保留原始子带、秩、MCS 与 DM-RS 端口组，在每个 `(freq, layer, stratum)` 分量上线性累加历次软判决等效 SINR：

$$
\gamma^{(m)}_{f,l,s} = \sum_{k=1}^{m} \gamma_{f,l,s}^{(k)}
$$

为保证第 $`m`$ 次重传与前 $`(m-1)`$ 次失败事件满足单调条件概率，第 $`m`$ 次条件误块率计算为：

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

> **源码对应**：[`r19_causal_covariance.py`](../sls/r19_causal_covariance.py) · [`r19_mu_prediction.py`](../sls/r19_mu_prediction.py)

### 5.1 256 维公共 DFT 坐标下的因果干扰历史（`CausalMuCovariance`）

每次 PUSCH 物理接收完成后，接收机将当前 16 维波束域估计出的超额干扰协方差 $`\widehat{\mathbf{R}}_{uu} - \mathbf{I}_{16}`$ 按本次选中的 8 个方向映射回该 `(sector, band)` 对应的 $`256 \times 256`$ 公共 DFT 端口坐标系，并以半衰期 `half_life_slots = 160`（$`80\ \text{ms}`$）指数衰减累积成对协方差统计量与成对曝光权重 $`m_{i,j}`$。

> [!IMPORTANT]
> **严格零前视因果屏障**：调度器绝对禁止读取当前时隙的物理信道或 DM-RS 干扰。每上行时隙开始前调用 `snapshot(slot)` 冻结历史协方差，并强制断言 `slot > _last_slot`；当前时隙的实测 $`\widehat{\mathbf{R}}_{uu}`$ 仅在物理接收完成后才通过 `observe()` 写入历史。

当候选调度组合查询任意 8 个接收方向对应的 $`16 \times 16`$ 预测协方差时：
1. 对每对端口按其实际成对曝光量执行贝叶斯收缩 $`\mathbf{E}_{i,j} / (1 + m_{i,j})`$，对角功率向同扇区同子带平均超额功率收缩（含 1 观测热噪声先验）；
2. 在 CPU 双精度下执行半正定（PSD）特征投影并按比例还原拟合对角功率，最后叠加单位热噪声矩阵 $`\mathbf{I}_{16}`$。

### 5.2 接收机匹配多用户 SINR 预测与 $`J_0^2`$ 多普勒老化（`MatchedPrediction`）

每当某 UE 的 SRS 报告因果发布时，`MatchedPrediction` 缓存其经当前宽带预编码器左乘后的 128 方向波束响应（同时保留上一探测周期历史信道在**当前**预编码器下的对照响应）。对移动速度 $`v_u`$（最大多普勒 $`f_{D,u} = v_u f_c / c_0`$），在当前 PUSCH 符号中心相对上次 SRS 探测的龄期 $`\Delta t`$ 内，计算各向同性散射功率时间相关系数并量化至 $`1/16`$ 步长（减少无效缓存刷新）：

$$
\rho_u(\Delta t) = \frac{\operatorname{round}\big(16 \cdot J_0^2(2\pi f_{D,u}\Delta t)\big)}{16}
$$

对任意单用户候选（秩 $`1\dots 4`$）或双用户配对候选（秩组合 $`(1,1),(1,2),(2,1),(2,2)`$）：
1. 按与物理接收机完全一致的 `select_directions` 规则选出 8 方向并查冻结因果协方差；
2. 经双精度 Cholesky 白化求解联合 MMSE 预测 SINR；在 `dmrs_csi="rce"` 模式下额外计入单 PRB 最小二乘估计失配保守方差 $`\frac{L}{12}\mathbf{w}_l^{\mathsf{H}}\widehat{\mathbf{R}}_{uu}\mathbf{w}_l`$；
3. 结合最新与历史两套状态按 $`\rho_u(\Delta t)`$ 对每层 $`\log(1+\text{SINR})`$ 加权插值，提前感知高速移动带来的信道老化损失。

---

## 6. 多上下文 OLLA、配对 PF 调度与上行业务模型

> **源码对应**：[`r19_pair_scheduler.py`](../sls/r19_pair_scheduler.py) · [`r19_pf_admission.py`](../sls/r19_pf_admission.py) · [`link_adapt.py`](../sls/link_adapt.py) · [`r19_feedback_trace.py`](../sls/r19_feedback_trace.py) · [`traffic.py`](../sls/traffic.py) · [`tdd_traffic.py`](../sls/tdd_traffic.py) · [`engine.py`](../sls/engine.py)

### 6.1 6 上下文独立 OLLA 外环链路自适应

为防止单用户多流与双用户配对之间的残余系统偏差互相污染，仿真为每个 UE 维护 **6 个相互独立的 OLLA 偏置闭环**：

| 上下文标签 | 对应授权形态 | 闭环核心参数 |
| --- | --- | --- |
| `solo1`, `solo2`, `solo3`, `solo4` | 单用户独占子带，秩 $`r \in \{1,2,3,4\}`$ | 目标初传 BLER $`10\%`$；NACK 步长 $`\Delta_{\text{down}} = 0.9\ \text{dB}`$；ACK 步长 $`\Delta_{\text{up}} = 0.1\ \text{dB}`$ |
| `mu1`, `mu2` | 双用户共享子带，本 UE 秩 $`r \in \{1,2\}`$ | 限幅 $`[-20, +20]\ \text{dB}`$；与 HARQ 同步经 2 上行时隙（$`5\ \text{ms}`$）反馈延迟生效 |

- **防饿死兜底探针（Floor Probe）**：当某 UE 在 OLLA 偏置修正后所有 MCS 均不满足目标 BLER、但未偏置最低 MCS 可行时，按 `floor_probe_ms = 400`（800 slots）周期触发低阶恢复探测；若探针成功收到 ACK，立即解除退避允许连续恢复。

### 6.2 联合配对比例公平调度（`PairScheduler`）

每个扇区在每个上行时隙逐子带执行贪心 PF 效用最大化。候选空间同时覆盖所有就绪 UE 的单用户 4 档秩以及两两配对的 4 档秩组合，以预测期望交付比特数与指数平滑平均吞吐量历史（衰减因子 $`\beta_{\text{PF}} = 0.95`$，下限 $`1`$）之比作为联合度量：

$$
U = \sum_{u \in \text{grant}} \frac{\mathbb{E}[\text{delivered bits}_u]}{\bar{R}_u}
$$

- **HARQ 重传协同配对**：到期重传优先预留原始子带与端口组，若其秩 $`\le 2`$ 则允许与一名新传 UE 复用正交 DM-RS 端口组，并通过增量条件交付概率 $`(P_{\text{solo}} - P_{\text{paired}}) / P_{\text{prev}}`$ 精确评估配对引入的额外干扰代价（仅在总增量 PF 效用严格为正时准入新伙伴）。
- **低信噪比单流抢救（Rank-1 Rescue）**：在单用户预筛路径中，当优选高秩无法通过 OLLA 准入时自动回退检验秩 1 的正常准入与兜底探测，显著降低小区边缘用户零吞吐概率。

### 6.3 上行业务模型

- **满缓存业务（`FullBufferSource`）**：每个 UE 持续有无限待发比特，用于评估饱和负载下的系统容量、MU-MIMO 配对效率与全网 UE 吞吐量 CDF。
- **3GPP TR 36.872 FTP Model 3（`FTP3Traffic`）**：每 UE 独立泊松到达（默认到达率 $`0.2\ \text{file/s}`$、单文件 $`500{,}000\ \text{bytes}`$），严格按“载荷预留 → ACK 确认交付 / HARQ 耗尽释放回队列”语义与 `HarqManager` 联动，实现精确比特守恒。

---

[← 系统架构](architecture.md) · [返回首页](../README.md) · [CLI & API 手册 →](api_and_cli.md)
