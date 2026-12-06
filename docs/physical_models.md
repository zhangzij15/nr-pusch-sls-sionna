# 物理层与系统级数学模型说明书

本文档精确描述 `nr-pusch-sls-sionna` 6.7 GHz 上行 PUSCH 3GPP Release 19 系统级仿真器（SLS）的核心物理模型、信号处理算法与链路抽象公式。所有符号、维度与常数均严格对应 `sls/` 源码实现。

---

## 1. 网络拓扑、6.7 GHz UMa 信道与开环功率控制

### 1.1 蜂窝布局与天线阵列

| 参数 | 配置值 | 说明 |
| --- | --- | --- |
| 载波频率 $f_c$ | $6.7\ \text{GHz}$ | 上行载波中心频率（FR3 upper 6 GHz） |
| 子载波间隔（SCS） | $30\ \text{kHz}$（$\mu = 1$） | 1 PRB = 12 子载波 = $360\ \text{kHz}$；1 slot = $0.5\ \text{ms}$ = 14 OFDM 符号 |
| 系统带宽 | $100\ \text{MHz}$ / $273\ \text{PRB}$ | 5 个调度子带 `BANDS = (65, 65, 65, 65, 13)` PRB（单 UE 授权不超过 $65\ \text{PRB} = 23.4\ \text{MHz} \le 25\ \text{MHz}$） |
| 网络拓扑 | 7 基站 / 21 扇区（`num_rings=1`） | 站间距 $\text{ISD}=500\ \text{m}$，启用六边形环绕（wraparound） |
| 基站接收阵列 | `PanelArray(16, 8, "dual", "cross", "38.901")` | $2\ \text{极化} \times 8\ \text{列} \times 16\ \text{行} = 256\ \text{端口}$，站高 $25\ \text{m}$，机械下倾角 $4^\circ$ |
| 终端发射阵列 | `HandheldUTArray`（`omni`，`cross`，位置 `(1, 5)`） | 4 端口（双极化），随机均匀方位角，零俯仰/滚转角 |
| 信道模型 | 3GPP TR 38.901 v19.2 UMa | 支持混合室内外（80% 室内 $3\ \text{km/h}$ 含 20% O2I 高损 / 80% O2I 低损 + 20% 室外 $30\ \text{km/h}$）及纯室外模式（可选 80% $3\ \text{km/h}$ + 20% $30\ \text{km/h}$ 混合速率） |
| TDD 帧结构 | `DDDSU`（周期 5 slots = $2.5\ \text{ms}$） | `slot % 5 == 3` 为特殊时隙 S（承载 SRS）；`slot % 5 == 4` 为上行时隙 U（承载 PUSCH） |

### 1.2 频率采样网格、接入判决与上行定时提前

每个调度子带 $b \in \{0, 1, 2, 3, 4\}$ 均被二等分（宽度为 `FREQUENCIES = (32, 33, 32, 33, 32, 33, 32, 33, 6, 7)` PRB），形成共 10 个半带频率采样点。每个半带取其居中偏下的公共资源块（CRB）作为代表 PRB：

$$p_f = \text{cumsum}(w)_f - w_f + \left\lfloor \frac{w_f - 1}{2} \right\rfloor, \qquad f_{\text{center}, f} = \left(p_f + \frac{1}{2} - \frac{273}{2}\right) \times 360\ \text{kHz}$$

- **小区关联（Association）**：每个 UE 对 21 个扇区计算阵元平均非相干长时参考功率（漫散射路径能量之和加直射径能量）：
  $$G_{c, u} = \sum_{r} \overline{|h_{c,u,r}|^2} + \overline{|h^{\text{LOS}}_{c,u}|^2}$$
  选择 $G_{c, u}$ 最大的扇区作为服务扇区，由此自然形成各扇区 UE 数量非均匀分布（可能存在空扇区）。
- **定时提前（TA）与跨站几何时延**：假设每个 UE 已对齐至服务基站首达径定时；对任意非服务扇区 $c$，保留环绕几何传播时延差：
  $$\tau_{c, u} = \frac{d_{\text{3D}}(c, u) - d_{\text{3D}}(c_{\text{serv}}(u), u)}{c_0}$$
  并在对应频率点施加精确相位因子 $e^{-j 2\pi f \tau_{c, u}}$，保证宽带多扇区干扰相干特性与 DM-RS / SRS 频域相位演化一致。

### 1.3 精确多径信道分解（`R19ExactChannel` vs `R19Channel`）

`R19ExactChannel`（`channel_time="exact"`）将每个 $(c, u)$ 链路的漫散射多径严格分解为可分离空间导向矢量、参考端口琼斯（Jones）极化响应、独立路径多普勒频移与路径时延：

$$\mathbf{H}_{c,u}(f, t) = \sum_{r=1}^{R} \underbrace{\mathbf{a}_{c,u,r}}_{\in \mathbb{C}^{128}} \otimes \underbrace{\mathbf{J}_{c,u,r}}_{\in \mathbb{C}^{2 \times 4}} e^{j(\omega_{c,u,r} t - 2\pi f \tau_{c,u,r})} + \mathbf{H}^{\text{LOS}}_{c,u} e^{j(\omega^{\text{LOS}}_{c,u} t - 2\pi f \tau^{\text{LOS}}_{c,u})}$$

其中 256 端口以“极化优先”（`[2 pol, 8 col, 16 row]`）排布。基站 2D 正交 DFT 波束空间变换仅作用于 128 维空间导向矢量 $\mathbf{a}_{c,u,r}$ 的行列分离 1D FFT，在保持与阵元域完全比特等价的同时，避免了在完整网格上展开 `[link, tone, 256, 4]` 张量：

- `beamspace_dmrs`：在 DM-RS 符号（symbol 2）对每个子载波（RE）分别计算精确多径相位，保留大跨站时延下的 PRB 内频选相位滚转。
- `srs_projected_links`：沿全跳频率音直接与接收端投影矩阵做线性缩并，无需显式物化全阵列频域张量。
- `R19Channel`（`channel_time="four-group"`）：保留全部服务链路与直射径的精确多普勒，仅将非服务漫散射路径的多普勒按功率加权聚类为 4 个质心桶以加速大尺度扫参。

### 1.4 3GPP TS 38.213 上行开环功率控制

在 $30\ \text{kHz}$ 参数集（$\mu = 1$）下，分配带宽为 $M$ 个 PRB 时，UE 所需总发射功率为：

$$P_{\text{tx}}(\text{dBm}) = \min\!\Big(P_{\max},\; P_0 + 10\log_{10}(2^\mu M) + \alpha \cdot \text{PL}\Big)$$

默认工作点为 $P_0 = -96\ \text{dBm}$、$\alpha = 0.8$、$P_{\max} = 17\ \text{dBm}$。单 PRB 热噪声功率为：

$$N_0 = 360\ \text{kHz} \times 10^{(-174 + \text{NF} - 30)/10}, \qquad \text{NF} = 5\ \text{dB}$$

- **PUSCH 功率分配**：$P_{\text{tx}}$ 在已分配的 $M$ 个 PRB 与激活数据流数（$\text{rank} \in \{1,2,3,4\}$）之间均分；仿真中信道矩阵均归一化至单数据 RE 热噪声方差为 1 的无量纲单位（`prb_w_over_noise`）。
- **SRS 功率分配**：共享相同的 $(P_0, \alpha, P_{\max})$ 规则，但以实际跳频探测带宽 $M_{\text{SRS}}$ 代入计算总功率，并均分至 $4\ \text{端口} \times 6\ \text{RE/PRB} \times M_{\text{SRS}}$ 个探测 RE。

---

## 2. 物理层 SRS 探测与经验贝叶斯信道估计

### 2.1 TS 38.211 4 端口 Comb-2 跳频 SRS 资源规划

当 `srs_model="pilot_ls"` 且 `srs_csi="rce"` 时，仿真严格按 3GPP TS 38.211 v19.2 §§5.2.2 与 6.4.1.4 合成物理探测信号：

- **时频位置**：占用特殊时隙 S 的最后一个 OFDM 符号（symbol 13，中心时间偏移 `SRS_SYMBOL_CENTER = 13.5 / 14`），采用 Comb-2（载波间隔 $\Delta f_{\text{SRS}} = 60\ \text{kHz}$，每 PRB 6 个音）。
- **5 跳全带宽扫描**：273 PRB 采用 $C_{\text{SRS}} = (17, 17, 17, 17, 5)$（$B_{\text{SRS}}=0$），对应起始 CRB 为 `(0, 64, 128, 192, 253)`，探测宽度为 `(64, 64, 64, 64, 20)` PRB。末跳（CRB 253–272）与第 4 跳（CRB 192–255）存在 **3 PRB 重叠**（CRB 253–255）；仿真器通过精确跨跳干扰叠加与 `overlapping_noise_roots` 计算两跳间的相关热噪声根，避免噪声独立性假设偏差。
- **序列与端口复用**：以小区物理 ID（$\text{PCI} \in \{0,\dots,20\}$）生成无跳变 Zadoff-Chu 基础序列：
  $$u = \text{PCI} \bmod 30, \qquad q = \left\lfloor \frac{N_{\text{ZC}}(u+1)}{31} + \frac{1}{2} \right\rfloor, \qquad \bar{r}_u(n) = e^{-j \pi \frac{q m(m+1)}{N_{\text{ZC}}}}, \quad m = n \bmod N_{\text{ZC}}$$
  其中 $N_{\text{ZC}}$ 为小于 $6 M_{\text{SRS}}$ 的最大素数。UE 的 4 个发射端口复用同一梳齿（comb），采用等间隔循环移位 $\{0, 2, 4, 6\}$（对应相位因子 $e^{j \frac{\pi}{2}(n \bmod 4) p},\; p \in \{0,1,2,3\}$）。同扇区同跳频的另一 UE 分配至互补梳齿。
- **时域周期与错峰复用**：单 UE 单跳探测周期为 160 slots（$80\ \text{ms}$），完成全部 5 跳需 $400\ \text{ms}$。不同扇区与同扇区多组用户按 `group = (cell % 3 + replica // 2) % n_special` 与 `comb = (cell + replica) % 2` 错峰正交调度。SRS 测量报告经最小处理时延（6 slots，如 S3 探测最早作用于 U9 PUSCH）后因果发布。

### 2.2 全跳时延受限最小二乘投影与零空间干扰探针

在 $n \bmod 4$ 的 4 个子音网格（相邻子音间隔 $240\ \text{kHz}$，模糊时延窗 $1 / 240\ \text{kHz} = 4.167\ \mu\text{s}$）上，4 端口循环移位相位矩阵为常数。`full_hop_filters` 构造时延受限频域核函数：

$$K(\Delta n) = \operatorname{sinc}(\Delta n \, \Delta f_{\text{SRS}} \tau_{\text{sup}}) \, e^{-j \pi \Delta n \, \Delta f_{\text{SRS}} \tau_{\text{sup}}}$$

其中对于 $M_{\text{SRS}} \ge 20$ 取 $\tau_{\text{sup}} = \frac{0.75}{240\ \text{kHz}} = 3.125\ \mu\text{s}$，对于更窄带宽取正常循环前缀时长 $\tau_{\text{CP}} = 2.34375\ \mu\text{s}$。对该核矩阵作特征分解：

1. **信号子空间插值**：保留满足 $\lambda_k > 10^{-4} \lambda_{\max}$ 的主特征模式，将 4 个错位子网格精确插值到每个半带完全相同的目标物理频率点，再对 4 端口循环移位码矩阵求逆，彻底消除频率错位引起的端口间串扰。
2. **近零时延干扰探针**：在每个子网格上最多选取 3 个满足 $\lambda_k < 10^{-8} \lambda_{\max}$ 的近零时延模式（共最多 $4 \times 3 = 12$ 个探针），用于逐方向无偏观测未建模的跨小区干扰与噪声功率（下限钳位为已知热噪声底 $1$）。

### 2.3 128 维波束域经验贝叶斯（Empirical Bayes）维纳收缩与宽带预编码器

对全跳投影后的 256 端口原始最小二乘观测做 2D 正交 DFT 变换至 128 维角度波束域（每波束聚合 $2\ \text{极化} \times 4\ \text{端口} = 8$ 个复样本）：

1. 在 34 分量先验信噪比混合网格上（包含池化矩估计点、零分量及 $32$ 个从 $2^{-8}$ 到 $2 \cdot \text{ratio}_{\max}$ 对数等距网格点）运行 12 步期望最大化（EM）算法，拟合各角度波束的先验信号功率分布。
2. 计算后验维纳（Wiener）收缩权重并输出去噪信道估计 $\widehat{\mathbf{H}}_{\text{SRS}}$，同时由全方差公式（law of total variance）输出后验估计误差方差，最后经 2D 正交逆 FFT（`ifft2`）返回 256 端口空间。
3. **宽带特征预编码器**：在每个调度子带 $b$，按两个半带宽度加权累积信道格拉姆（Gram）矩阵：
   $$\mathbf{G}_{u,b} = \sum_{f \in b} w_f \, \widehat{\mathbf{H}}_{u,f}^{\mathsf{H}} \widehat{\mathbf{H}}_{u,f} \in \mathbb{C}^{4 \times 4}$$
   对其作特征分解并将按特征值降序排列的特征向量作为 4 维发射预编码基 $\mathbf{V}_{u,b}$；当激活秩为 $r \in \{1,2,3,4\}$ 时，截取前 $r$ 列构成半酉预编码矩阵（满足 $\mathbf{V}^{\mathsf{H}}\mathbf{V} = \mathbf{I}_r$）。

---

## 3. Type-1 PUSCH DM-RS、16 维波束域与联合 MMSE-IRC 接收机

### 3.1 TS 38.211 Type-1 单符号 DM-RS 与多用户端口映射

| 参数 | 配置值 | 物理含义 |
| --- | --- | --- |
| DM-RS 配置 | Type 1，Type A，单符号（symbol 2） | CP-OFDM 正常 CP，每 PRB 占用 1 个符号，剩余 13 个符号用于数据 |
| CDM 组配置 | 2 个无数据 CDM 组（`num_cdm_groups_without_data = 2`） | 梳齿 0（$\delta=0$）承载端口 $\{0, 1\}$；梳齿 1（$\delta=1$）承载端口 $\{2, 3\}$ |
| 功率抬升 | $+3.01\ \text{dB}$（`DMRS_POWER_RATIO = 2.0`） | TS 38.214 Table 6.2.2-1；空梳齿不发数据，满足单 OFDM 符号总功率守恒 |
| 序列与正交掩码 | Gold QPSK（$n_{\text{SCID}}=0$，$N_{\text{ID}}=\text{PCI}$）+ FD-OCC | 端口 $0/2$ 用 $[+1,+1]$，端口 $1/3$ 用 $[+1,-1]$；CRB 0 起编址，每端口每 PRB 6 个导频 RE |
| 单 PRB LS 噪声方差 | $\sigma_{\text{LS}}^2 = \frac{1}{6 \times 2} = \frac{1}{12}$ | 归一化数据 RE 热噪声单位下，单 PRB 最小二乘估计噪声方差 |
| 多用户端口分配 | 单用户用端口 $0 \dots r-1$；双用户配对分占 $\{0,1\}$ 与 $\{2,3\}$ | 配对双方各支持 1 或 2 流，天然占据正交 CDM 组 |

对于每个半带代表 PRB $p_f$，仿真在局部 3 PRB 窗口 $\{p_f - 1, p_f, p_f + 1\}$ 上，利用 `beamspace_dmrs` 对小区内全部激活层与全部跨小区干扰层（均在各自实际调度的子带与端口上叠加）合成精确逐 RE 的无噪导频接收矩阵，再叠加独立标准复高斯热噪声。

### 3.2 16 维半酉接收波束域构造

每个被占用的 `(sector, band)` 组从基站 256 端口（2D 正交 DFT 变换后的 128 个角度方向 $\times$ 2 极化）中确定性地选取 8 个方向构成 16 维半酉接收空间（满足 $\mathbf{W}_{\text{beam}}^{\mathsf{H}} \mathbf{W}_{\text{beam}} = \mathbf{I}_{16}$，严格保持热噪声各向同性白化特性）：

1. 每个待服务 UE 基于其最新发布的 SRS 角度能量分布 $\mathbf{p}_u \in \mathbb{R}^{128}$，标记能量最高的 4 个方向（集合 $\mathcal{T}_u$）。
2. 单用户时方向得分为 $s_d = p_{u,d} + 3 \cdot \mathbb{I}(d \in \mathcal{T}_u)$；双用户配对 $(u_1, u_2)$ 时将双方归一化方向能量相加，对并集 $\mathcal{T}_{u_1} \cup \mathcal{T}_{u_2}$ 中的每个方向施加一次 $+3$ 加分：
   $$s_d = p_{u_1, d} + p_{u_2, d} + 3 \cdot \mathbb{I}(d \in \mathcal{T}_{u_1} \cup \mathcal{T}_{u_2})$$
3. 按 `argsort(-s, kind="stable")` 选取前 8 个方向，沿两个极化拼接为 16 维接收端口（极化 0 的 8 个方向在前，极化 1 的 8 个方向在后）。

### 3.3 24 自由度分层残差协方差估计（ICE 与 RCE 共享）

为确保估计出的干扰加噪声协方差 $\widehat{\mathbf{R}}_{uu}$ 既不受本小区信号泄露污染，又不因热噪声复用产生自抵消偏差，接收机在局部 3 PRB 窗口的每个梳齿上构造本小区全部 4 个 DM-RS 端口（含未激活端口）的完备正交补空间：

- 对梳齿 $c \in \{0, 1\}$ 的 6 个 RE，对本小区 2 个本地端口导频矩阵 $\mathbf{X}_{c} \in \mathbb{C}^{2 \times 6}$ 做完全 QR 分解，取后 4 列正交基 $\mathbf{Q}_{c,\perp} \in \mathbb{C}^{6 \times 4}$，满足 $\mathbf{X}_c \mathbf{Q}_{c,\perp} = \mathbf{0}$ 且 $\mathbf{Q}_{c,\perp}^{\mathsf{H}}\mathbf{Q}_{c,\perp} = \mathbf{I}_4$。
- 将接收导频 $\mathbf{Y} \in \mathbb{C}^{16 \times 12}$ 投影至两个梳齿的 8 维正交补空间，在 3 个局部 PRB 上汇聚得到 $3 \times 8 = 24$ 个残差样本（$N = 24$，按梳齿分为 `strata = 2` 个等权子层，每层 $12$ 个样本）。该残差空间与中心 PRB 的最小二乘信道估计热噪声完全正交。
- **分层有限样本复数 Ledoit-Wolf 收缩**（`covariance_from_snapshots(..., strata=2)`）：
  令总体样本协方差 $\mathbf{S} = \frac{1}{N}\sum_{k=1}^{N}\mathbf{z}_k\mathbf{z}_k^{\mathsf{H}}$、均值对角功率 $\bar{\sigma}^2 = \frac{1}{d}\operatorname{tr}(\mathbf{S})$（$d=16$）、各向异性 $A = \|\mathbf{S} - \bar{\sigma}^2\mathbf{I}\|_F^2$。在每个梳齿子层 $g \in \{1, 2\}$ 内部独立估计去迹外积采样方差，避免 1/2 层异构邻区干扰在不同梳齿间造成确定性功率差被误判为采样方差：
  $$\widehat{V} = \frac{1}{2(12 - 1)} \sum_{g=1}^{2} \max\!\left(0,\; \left(1 - \frac{1}{d}\right) \frac{1}{12}\sum_{k \in g} \|\mathbf{z}_k\|_2^4 - \|\mathbf{S}_g - \bar{\sigma}_g^2 \mathbf{I}\|_F^2\right)$$
  收缩权重 $\rho = \operatorname{clip}\!\left(\widehat{V} / A,\; 0,\; 1\right)$。随后结合已知单位热噪声下界，对需要抬升的样本施加特征值底约束，使最终估计满足 $\lambda_{\min}(\widehat{\mathbf{R}}_{uu}) \ge 1$：
  $$\widehat{\mathbf{R}}_{uu} = (1 - \rho)\mathbf{S} + \lambda_{\text{load}}\mathbf{I}_{16}, \qquad \lambda_{\text{load}} \ge \max\!\big(\rho \max(\bar{\sigma}^2, 1),\; 1 - (1-\rho)\lambda_{\min}(\mathbf{S})\big)$$

> **重要设计原则**：**DM-RS ICE 与 DM-RS RCE 使用完全相同的 24 自由度导频残差协方差估计 $\widehat{\mathbf{R}}_{uu}$**。二者的唯一物理差异在于：ICE 使用本小区激活层的真实信道 $\mathbf{H}_{\text{true}}$，而 RCE 使用下文自适应平滑后的估计信道 $\widehat{\mathbf{H}}_{\text{DMRS}}$。

### 3.4 噪声自适应 3-PRB 曲率平滑信道估计（DM-RS RCE）

在局部 3 PRB（左 $\widehat{\mathbf{H}}_L$、中 $\widehat{\mathbf{H}}_C$、右 $\widehat{\mathbf{H}}_R$）的最小二乘估计上，构造中心相对邻域的二阶频域曲率：

$$\mathbf{\Delta} = \widehat{\mathbf{H}}_C - \frac{1}{2}(\widehat{\mathbf{H}}_L + \widehat{\mathbf{H}}_R)$$

由于 $\mathbf{\Delta}$ 包含的噪声方差为单 PRB 最小二乘噪声方差的 $1.5$ 倍，利用同梳齿正交补空间测得的平均噪声加干扰总功率 $\widehat{P}_{\perp, c}$，对每个端口计算估计噪声能量 $\widehat{E}_{\text{noise}, p} = 1.5 \cdot \frac{1}{12} \cdot \widehat{P}_{\perp, c(p)}$ 与自适应平滑系数：

$$\eta_p = \min\!\left(1,\; \frac{\widehat{E}_{\text{noise}, p}}{\|\mathbf{\Delta}_{:, p}\|_2^2}\right), \qquad \widehat{\mathbf{H}}_{\text{DMRS}, :, p} = \widehat{\mathbf{H}}_{C, :, p} - \frac{2}{3} \eta_p \mathbf{\Delta}_{:, p}$$

当信道频域平坦（$\|\mathbf{\Delta}\|_2^2 \le \widehat{E}_{\text{noise}}$）时，$\eta_p = 1$，退化为 3 PRB 等权平均（降噪 $4.77\ \text{dB}$）；当信道强频选时，$\eta_p \to 0$，忠实保留中心 PRB 响应而不引入频域拖尾失真。

### 3.5 联合 MMSE-IRC 权值与反事实物理上界校验

在双精度浮点（`complex128`）下求解服务扇区全部激活层（单用户最多 4 层，双用户配对最多 4 层）的联合 MMSE-IRC 合并矩阵：

$$\mathbf{W} = \widehat{\mathbf{R}}_{uu}^{-1}\widetilde{\mathbf{H}} \left(\widetilde{\mathbf{H}}^{\mathsf{H}}\widehat{\mathbf{R}}_{uu}^{-1}\widetilde{\mathbf{H}} + \mathbf{I}_L\right)^{-1}$$

其中 ICE 取 $\widetilde{\mathbf{H}} = \mathbf{H}_{\text{true}}$，RCE 取 $\widetilde{\mathbf{H}} = \widehat{\mathbf{H}}_{\text{DMRS}}$。对任意物理数据采样时刻，均衡后的真实有效信道、真实干扰加噪声功率、解调器假设增益与解调器假设干扰方差分别为：

$$\mathbf{T} = \mathbf{W}^{\mathsf{H}}\mathbf{H}_{\text{true}}, \qquad g_l = T_{l,l}, \qquad I_l = \|\mathbf{w}_l\|_2^2 + \|\mathbf{w}_l^{\mathsf{H}}\mathbf{H}_{\text{ext}}\|_2^2 + \sum_{k \neq l} |T_{l,k}|^2$$

$$\widehat{\mathbf{T}} = \mathbf{W}^{\mathsf{H}}\widetilde{\mathbf{H}}, \qquad \hat{g}_l = \widehat{T}_{l,l}, \qquad \hat{\sigma}_l^2 = \mathbf{w}_l^{\mathsf{H}}\widehat{\mathbf{R}}_{uu}\mathbf{w}_l + \sum_{k \neq l} |\widehat{T}_{l,k}|^2$$

此外，在仿真运行中每隔 160 slots（`slot % 160 == 4`）对已配对授权执行零反馈的反事实物理不变量抽检：
- **`check_mu_reference`**：校验全阵列 256R 理想协方差参考 $\ge$ 16D 波束域理想协方差参考 $\ge$ 16D 波束域 ICE（容差 $0.05\ \text{dB}$）。
- **`check_mu_oracle`**：校验联合接收机和速率 $\le$ 固定预编码器 $\log\det$ 互信息 $\le$ 迭代注水最优预编码器 $\log\det$ 容量上界（容差 $10^{-3}\ \text{bit/s/Hz}$），并检验预编码器半酉误差 $\le 10^{-5}$。

---

## 4. 失配软判决 QAM、整时隙三层聚合与链路级抽象

### 4.1 失配 BICM APP 软解调等效 SINR（`soft_decision_sinr`）

在 RCE 或时变信道下，均衡输出真实复增益 $g_l$ 与解调器假设增益 $\hat{g}_l$ 之间存在幅度与相位失配，同时解调器使用的等效噪声方差 $\hat{\sigma}_l^2$ 也与真实干扰方差 $I_l$ 不同。若直接套用经典相干公式 $|g_l|^2 / I_l$，将完全忽略高阶 QAM 星座缩放/旋转与 LLR 标度失配造成的译码损失。

`sls/r19_soft_qam.py` 利用方形 Gray 映射 $2^{2m}$-QAM（QPSK / 16QAM / 64QAM）沿实部与虚部正交分解且关于原点对称的性质，将每比特失配条件对数似然比（LLR）统一映射到一维 PAM 轴上计算精确的广义互信息软判决比特损失（严格对齐 Sionna BP 译码器限幅阈值 `DECODER_LLR_MAX = 20.0`）：

$$\mathcal{L}(g_l, \hat{g}_l, I_l, \hat{\sigma}_l^2, Q_m) = \mathbb{E}_{x, z}\!\left[\log\!\left(1 + \exp\!\big(-\operatorname{clip}(\tilde{L}_b(y), -20, +20)\big)\right)\right]$$

数值求积按 LLR 斜率自适应切换三种高精度积分器：
- **平滑区**（斜率 $\le 4$）：20 点 Gauss-Hermite 正交求积；
- **陡峭区**（斜率 $> 4$）：围绕判决门限与 $\pm 20$ 限幅拐点的分段 Gauss-Legendre 求积（`_sharp_rule`），结合对数域尾部积分避免下溢；
- **极低信噪比区**（$< -100\ \text{dB}$）：中心化损失函数的一阶线性渐近反演。

最终将 $\mathcal{L}$ 沿 $[-100, +60]\ \text{dB}$（步长 $0.05\ \text{dB}$）的理想匹配 AWGN 比特损失单调曲线反演为等效软判决 $\text{SINR}_{\text{eff}}$，并以其相干信干噪比 $|g_l|^2 / I_l$ 为上界。在无失配极限（$g_l = \hat{g}_l,\; I_l = \hat{\sigma}_l^2$）下，该映射严格还原经典线性 SINR。

### 4.2 整时隙三时域分层与 EESM 聚合

为在单符号 DM-RS（symbol 2）基础上忠实刻画 $30\ \text{km/h}$ 移动速度下的时隙内多普勒信道老化（channel aging），13 个数据 OFDM 符号被划分为 3 个时域分层：

- 代表数据符号：`SLOT_DATA_SYMBOLS = (3, 7, 11)`；
- 对应覆盖区间：`{0,1,3,4,5}`、`{6,7,8,9}`、`{10,11,12,13}`；
- 精确符号权重：`SLOT_DATA_WEIGHTS = (5/13, 4/13, 4/13)`。

对一个跨越 2 个半带频率采样（半带权重 $w_f / (w_1 + w_2)$）、$r$ 个空间流（均权 $1/r$）与 3 个时域分层（权重 `5/13, 4/13, 4/13`）的传输块，采用双精度有效指数信干噪比映射（EESM）合并为单一等效 AWGN 信噪比：

$$\gamma_{\text{eff}} = -\beta \ln\!\left(\sum_{f, l, s} \alpha_{f,l,s} \exp\!\left(-\frac{\gamma_{f,l,s}}{\beta}\right)\right)$$

实现中通过指数平移项 $\mu_0 = \max(0, \min(\gamma/\beta) - 500)$ 彻底消除极高 SNR 时的下溢，并将结果截断于 $[10^{-3}, 10^6]$（即 $[-30, +60]\ \text{dB}$）。

### 4.3 NR Table 1 MCS 0–28 BLER 查找表与 Chase HARQ

`BandLink` 遵循 3GPP TS 38.214 Table 5.1.3.1-1（CP-OFDM PUSCH，QPSK/16QAM/64QAM，每 PRB 有效数据 RE 数 $N_{\text{RE}}^{\text{PRB}} = 13 \times 12 = 156$，4 层以内单码字传输）：

| MCS 范围 | 物理校准数据源 | 关键实现细节 |
| --- | --- | --- |
| MCS 0–2 | `sls/data/low_mcs_awgn.json` | 专用 BG2 + QPSK 链路级 AWGN 校准表；EESM 因子 $\beta = (1.60, 1.61, 1.63)$；按实际码块分段 $(K', E)$ 与 `log1p`/`expm1` 精确合成多码块 TB BLER |
| MCS 3–28 | Sionna Table 1 + `sls/data/pusch_cb_awgn.json` | 补充 $K' = 3840 / 4096 / 8448$ 大码块及 MCS 3 接缝（$1048/2536$）校准锚点；严格在 $K' = 3840$ 处区分 BG2/BG1；$20\ \text{dB}$ 以上采用对数线性尾部外推 |
| 13-PRB 边缘子带校验 | `sls/data/r19_grant_awgn.json` | 对 MCS 4、14、19 的 13-PRB 单流授权提供精确逻辑斯蒂拟合；对不可编码极高码率（`encodable_code_rate`）屏蔽为不可用 |

**HARQ 与 Chase 合并（`HarqManager`）**：每 UE 配置 4 个异步停等（stop-and-wait）进程，最大传输次数 4 次，往返时延（RTT）为 2 个上行时隙（$5\ \text{ms}$）。重传保留原始子带、秩、MCS 与 DM-RS 端口组，在每个 `(freq, layer, stratum)` 分量上线性累加历次传输的软判决有效 SINR：

$$\gamma^{(m)}_{f,l,s} = \sum_{k=1}^{m} \gamma_{f,l,s}^{(k)}$$

为保证第 $m$ 次重传与前 $(m-1)$ 次失败事件在统计上满足单调条件概率，第 $m$ 次条件误块率计算为：

$$P_{\text{err}}^{(m)} = \frac{\min\!\big(P_{\text{BLER}}(\gamma^{(m)}),\; P_{\text{cum}}^{(m-1)}\big)}{P_{\text{cum}}^{(m-1)}}$$

---

## 5. 因果干扰协方差、接收机匹配多用户预测与调度闭环

### 5.1 256 维公共 DFT 坐标下的因果干扰协方差历史（`CausalMuCovariance`）

调度器严格禁止读取当前时隙的物理信道或 DM-RS 干扰。每次 PUSCH 接收完成后，接收机将当前 16 维波束域估计的超额干扰协方差 $\widehat{\mathbf{R}}_{uu} - \mathbf{I}_{16}$ 按所选 8 个方向映射回该 `(sector, band)` 对应的 $256 \times 256$ 公共 DFT 端口坐标系，并以半衰期 `half_life_slots = 160`（$80\ \text{ms}$）指数衰减累积统计量与成对观测权重 $m_{i,j}$。

在每个上行时隙开始前，调用 `snapshot(slot)` 冻结当前时刻之前的历史协方差（强制约束 `slot > _last_slot`）。当候选调度组合查询任意 8 个接收方向对应的 $16 \times 16$ 预测协方差时：
1. 对每对端口按其实际成对曝光量做贝叶斯收缩 $\mathbf{E}_{i,j} / (1 + m_{i,j})$，对角功率向同扇区同子带平均超额功率收缩（1 观测热先验）；
2. 在 CPU 双精度下执行半正定（PSD）特征投影并保持拟合对角功率不变，最后叠加单位热噪声矩阵 $\mathbf{I}_{16}$。

### 5.2 接收机匹配的多用户 SINR 预测与 $J_0^2$ 多普勒老化（`MatchedPrediction`）

每当某 UE 的 SRS 报告因果发布时，`MatchedPrediction` 缓存其经当前宽带预编码器左乘后的 128 方向波束响应（及上一周期历史信道在**当前**预编码器下的对照响应）。对任意移动速度 $v_u$（对应最大多普勒 $f_{D,u} = \frac{v_u f_c}{c_0}$），在当前 PUSCH 符号中心时间相对上次 SRS 探测的时间间隔 $\Delta t$ 内，计算各向同性散射功率时间相关系数并量化至 $1/16$ 步长（避免无效刷新调度缓存）：

$$\rho_u(\Delta t) = \frac{\operatorname{round}\!\big(16 \cdot J_0^2(2\pi f_{D,u}\Delta t)\big)}{16}$$

对任意单用户候选（秩 $1\dots 4$）或双用户配对候选（秩组合 $(1,1),(1,2),(2,1),(2,2)$），先按与物理接收机完全一致的 `select_directions` 规则选出 8 方向，再查冻结的因果协方差做 Cholesky 白化，在双精度下求解联合 MMSE 预测 SINR：
- 在 `dmrs_csi="rce"` 模式下，额外计入单 PRB 最小二乘信道估计失配保守方差 $\frac{L}{12}\mathbf{w}_l^{\mathsf{H}}\widehat{\mathbf{R}}_{uu}\mathbf{w}_l$；
- 结合最新与历史两套状态按时间相关度 $\rho_u(\Delta t)$ 对每层 $\log(1+\text{SINR})$ 插值，预测当前时隙因移动导致的信道老化损失。

### 5.3 多上下文 OLLA、配对 PF 调度与业务模型

- **6 上下文独立 OLLA（外环链路自适应）**：为每个 UE 维护 6 个相互独立的 SINR 偏置闭环，分别对应 `solo1, solo2, solo3, solo4, mu1, mu2`，防止单用户与多用户配对的残余系统偏差互相污染。默认目标初传 BLER 为 $10\%$，步长为 $\Delta_{\text{down}} = 0.9\ \text{dB}$、$\Delta_{\text{up}} = \Delta_{\text{down}} \frac{\text{BLER}_{\text{target}}}{1 - \text{BLER}_{\text{target}}} = 0.1\ \text{dB}$，限幅 $[-20, +20]\ \text{dB}$，并经由与 HARQ 一致的 2 上行时隙（$5\ \text{ms}$）反馈延迟生效。若链路跌落至最低 MCS 门限以下，启动防饿死探针定时器（`floor_probe_ms = 400`，即 800 个时隙），收到 ACK 后立即允许连续恢复探测。
- **配对比例公平调度（`PairScheduler`）**：每扇区逐子带执行贪心 PF 效用最大化。候选集涵盖所有就绪 UE 的单用户 4 档秩以及两两配对的 4 档秩组合，以预测期望交付比特数除以指数平滑平均吞吐量历史（衰减因子 $\beta_{\text{PF}} = 0.95$，下限 $1$）作为调度度量：
  $$U = \sum_{u \in \text{grant}} \frac{\mathbb{E}[\text{delivered bits}_u]}{\bar{R}_u}$$
  到期的 HARQ 重传优先预留原频带与端口组，但允许与一名新传 UE 复用正交 DM-RS 端口组，并通过增量条件交付概率 $(P_{\text{solo}} - P_{\text{paired}}) / P_{\text{prev}}$ 精确评估配对引入的额外干扰代价。
- **上行业务模型**：支持满缓存（`FullBufferSource`，用于饱和吞吐量与 CDF 基准）以及 3GPP TR 36.872 FTP Model 3（`FTP3Traffic`，泊松到达，$500\ \text{kB}$ 文件，按严格载荷预留/确认/释放语义与 HARQ 进程联动）。
