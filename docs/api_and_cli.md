[← 返回首页](../README.md) · [系统架构](architecture.md) · [物理模型](physical_models.md) · **CLI & API**

# CLI 与 Python API 实用手册

这份手册面向日常跑实验与二次开发的读者，按 **实战操作（How-To，第 1–3 节）** 与 **完整参考与排障（Reference，第 4–7 节）** 两层组织：先给出环境安装、可复制实验脚本、FTP Model 3 20 s 专题脚本、核心开关与预设对照，再提供全部 49 个 CLI 参数、Python 编程接口、输出目录/Schema 规范与常见报错排障。所有参数名、默认值与字段均严格对齐 [`sls/api.py`](../sls/api.py)、[`sls/reporting.py`](../sls/reporting.py)、[`sls/engine.py`](../sls/engine.py)、[`sls/result_io.py`](../sls/result_io.py) 与 [`tools/run_r19_ftp3_study.py`](../tools/run_r19_ftp3_study.py)。

- **实战操作（How-To）**：[1. 安装与常用命令速查](#1-安装与常用命令速查)（含 [FTP3 20 s 专题脚本](#13-ftp-model-3-20-s-稳态专题脚本含-ru-与离线重绘)） · [2. 核心开关白话解释](#2-核心开关白话解释) · [3. 内置预设对照表](#3-内置预设对照表)
- **完整参考（Reference）**：[4. 完整 CLI 参数手册（49 项）](#4-完整-cli-参数手册49-项) · [5. Python 编程接口](#5-python-编程接口) · [6. 输出目录、断点续跑与导出数据格式](#6-输出目录断点续跑与导出数据格式) · [7. 常见问题与排障速查](#7-常见问题与排障速查)

---

## 1. 安装与常用命令速查

### 1.1 环境安装与启动方式

运行环境要求（对齐 [`pyproject.toml`](../pyproject.toml)）：**Python >= 3.11**、**PyTorch >= 2.9.1**、**Sionna >= 2.2**（以及 NumPy >= 2.2.6、SciPy >= 1.15.3、Matplotlib >= 3.10.8）。建议先按本机硬件安装对应的 PyTorch（CUDA 或 CPU 版本均可），再在仓库根目录执行可编辑安装：

```bash
pip install -e ".[dev]"
```

安装完成后，以下三种命令行入口完全等价（均调用 `sls.api:cli_main`）：

```bash
python run_pusch_sls.py [OPTIONS]
python -m sls [OPTIONS]
pusch-sls [OPTIONS]          # 执行 pip install -e . 安装后可用
```

### 1.2 常用实验命令（直接复制就能跑）

#### 快速验证与趋势试跑

```bash
# 1) 冒烟验证（1 种子、42 UE、10 + 20 时隙，检查环境是否装好）
python run_pusch_sls.py --preset smoke --output results/smoke_demo

# 2) 试跑 64R 阵面（每扇区 8 行 × 4 列 × 2 极化 = 64 端口）
python run_pusch_sls.py --preset smoke --num-rx-ant 64

# 3) 小规模快速 4 工况 CSI 对比（2 种子、84 UE、200 + 400 时隙，看趋势）
python run_pusch_sls.py --preset quick --csi-sweep --output results/quick_4mode

# 4) 单种子高保真全网 4 工况抽查（1 种子、210 UE、双符号 DMRS + 3GPP 4T 码本）
python run_pusch_sls.py --preset high_fidelity --seeds 1 --csi-sweep --output results/hifi_1seed
```

> 冒烟验证成功标志：`results/smoke_demo/` 下会生成 `configuration.json`、`seeds/seed_42.json`、`summary.json`、`ue_thp_ecdf.csv`、`ue_thp_cdf.png`、`README.md` 共 6 项产物，且终端退出码为 `0`。

#### 常见对照实验配方（多阵面扫描 / SVD vs 3GPP 码本）

```bash
# 5) 批量对比 32R / 64R / 128R / 256R 四档接收阵面（固定种子、分目录独立保存）
for ant in 32 64 128 256; do
  python run_pusch_sls.py --preset quick --num-rx-ant "$ant" --csi-sweep --output "results/array_${ant}r"
done

# 6) 相同物理撒点上对比“理论 SVD + 单符号 DMRS” vs “3GPP 4T 码本 mode1 + 双符号 DMRS + linear R_uu”
python run_pusch_sls.py --preset quick --csi-sweep --output results/cmp_svd_dmrs1
python run_pusch_sls.py --preset quick --dmrs-symbols 2 --ruu-mode linear \
  --precoding codebook --codebook-subset partialAndNonCoherent --full-power-mode mode1 \
  --csi-sweep --output results/cmp_cb_dmrs2
```

#### 复现 10 种子正式基准（4 工况成对扫描）

```bash
# 7) 复现 10 种子经典 SVD 基线（210 UE、单符号 DMRS + 宽带 SVD + flat R_uu）
python run_pusch_sls.py --preset outdoor_4mode --csi-sweep --workers 2 --output results/outdoor_4mode_full --resume

# 8) 复现 10 种子高保真 4 工况对照（210 UE、双符号 DMRS + 3GPP 码本 mode1 + linear R_uu）
python run_pusch_sls.py --preset high_fidelity --seeds 10 --csi-sweep --workers 2 --output results/hifi_4mode_10seed --resume
```

> [!TIP]
> `high_fidelity` 预设默认仅跑 `2` 颗种子（`42..43`），方便快速试跑；如需完整 10 种子正式实验，在命令中追加 `--seeds 10` 即可。

#### 自定义单工况、仅重绘报告与日常运维

```bash
# 9) 自定义功控并在纯 CPU 上跑单工况（以 quick 为基础改 P0 = -100 dBm）
python run_pusch_sls.py --preset quick --srs-csi rce --dmrs-csi rce --p0-dbm -100 --device cpu --output results/custom_p0

# 10) 不重跑仿真，仅从已有 seeds/*.json 重新汇总统计、重绘 CDF 图与报告
python run_pusch_sls.py --report-only --output results/outdoor_4mode_full

# 11) 打印全部 5 套内置预设的参数摘要后退出
python run_pusch_sls.py --list-presets
```

- **中断后断点续跑**：直接重新执行原命令即可。`--resume` 默认开启，程序会自动校验并跳过已完成且指纹一致的种子，仅补跑剩余部分。
- **评估 6 组 FTP Model 3 20 s 突发业务与 RU**：请直接查看下方 [1.3 节](#13-ftp-model-3-20-s-稳态专题脚本含-ru-与离线重绘)。

### 1.3 FTP Model 3 20 s 稳态专题脚本（含 RU 与离线重绘）

主入口 `run_pusch_sls.py --no-only-full` 适合顺带运行一组默认 FTP3（`0.5 MB`、`λ = 0.2/s/UE`）；若需在同一批物理无线信道撒点上系统对比 **6 组 3GPP 典型突发负载**并导出**文件 UPT / 时延 CDF、资源利用率（RU）明细与稳态漂移核验**，请直接使用独立专题脚本 [`tools/run_r19_ftp3_study.py`](../tools/run_r19_ftp3_study.py)。

脚本默认基于旗舰高保真配置运行（`256R × 4T`、`210` 室外混速 UE、双符号 Type-1 DM-RS、`linear` `R_uu`、3GPP 4T 码本 `partialAndNonCoherent / mode1`、`SRS RCE / DMRS RCE`），默认时间窗为 **`4 s` 预热 + `20 s` 正式测量 + `4 s` 稳态排空随访**（`8000 + 40000 + 8000` slots，其中 `full_buffer` 无随访窗），并自动按显存/CPU 调优并发数与 LPT 负载均衡。

```bash
# 1) 标准 20 s 稳态配对实验（Full Buffer 单独设为 8000 slots = 4 s 以节省算力）
python tools/run_r19_ftp3_study.py --device cuda:0 --full-buffer-measure-slots 8000 --output results/ftp3_study_20s

# 2) 自定义阵面、多种子或仅跑指定业务子集
python tools/run_r19_ftp3_study.py --device cuda:0 --num-rx-ant 64 --seeds 2 \
  --profiles ftp3_std_low ftp3_std_med full_buffer --output results/ftp3_64r_subset

# 3) 不重跑仿真，仅从已保存的 profiles/*.json 离线重绘图表、更新 RU 指标与 Markdown 报告
python tools/run_r19_ftp3_study.py --replot-only --output results/ftp3_study_20s
```

**内置 6 组配对业务配置（同种子共享同一物理撒点与 SRS 信道实现）**：

| Profile 键名 | 文件大小 | 到达率 $\lambda$ (`/s/UE`) | 名义提供负载（单 UE · 21 扇区系统） | 场景定位 |
| :--- | ---: | ---: | ---: | :--- |
| `ftp3_small_low` | `50 kB` | `5.0` | `2.0 Mbps` · `420 Mbps` | 小包高频轻载（约 13.5% 负载，传感/轻交互） |
| `ftp3_std_low` | `500 kB` | `0.5` | `2.0 Mbps` · `420 Mbps` | 3GPP 标准轻载（与上组同均值、突发粒度大 10×） |
| `ftp3_std_med` | `500 kB` | `1.5` | `6.0 Mbps` · `1,260 Mbps` | 3GPP 标准中载（约 40.5% 负载，中等竞争） |
| `ftp3_large_med` | `2 MB` | `0.5` | `8.0 Mbps` · `1,680 Mbps` | 大文件强突发（单包 16 Mbit，约 54.0% 负载） |
| `ftp3_std_high` | `500 kB` | `3.0` | `12.0 Mbps` · `2,520 Mbps` | 临近饱和重载（约 81.0% 负载，边缘排队明显） |
| `full_buffer` | `∞` | `∞` | 满缓存饱和上界 | 全员每时隙有数据的极限容量参照 |

- **常用专题脚本参数**：
  - **时间窗控制**：`--warmup-slots`（默认 `8000` = `4 s`）、`--measure-slots`（默认 `40000` = `20 s`）、`--followup-slots`（默认 `8000` = `4 s`，仅用于 FTP3 排空收尾）、`--full-buffer-measure-slots`（默认 `None`，未指定时沿用 `--measure-slots`）。
  - **网络与物理层**：`--output`（必填）、`--device`（默认 `cuda:0`）、`--first-seed`（`42`）、`--seeds`（`1`）、`--num-rx-ant`（`32/64/128/256`，默认 `256`）、`--users-per-sector`（`10`）、`--p0-dbm`（`-96.0`）、`--alpha`（`0.8`）、`--srs-csi` / `--dmrs-csi`（均默认 `rce`）、`--dmrs-symbols`（`2`）、`--precoding`（`codebook`）、`--codebook-subset`（`partialAndNonCoherent`）、`--full-power-mode`（`mode1`）、`--ruu-mode`（`linear`）、`--floor-probe-ms`（`400.0`）。
  - **并行、筛选与离线重绘**：`--workers` / `--torch-threads`（默认按显存与 CPU 自动调优）、`--profiles`（默认全 6 组）、`--replot-only`（离线重绘并刷新 `summary.json`、`ftp3_thp_cdf.png`、`ftp3_dashboard.png` 与 `README.md`）。
- **专题输出产物（含 RU 与稳态指标）**：
  - **图表与报告**：`ftp3_thp_cdf.png`（1×2 并排 UE 日历吞吐 + 文件 UPT CDF）、`ftp3_dashboard.png`（2×2 综合仪表板，含文件完成时延对数 CDF 与名义/实测吞吐 + PRB 利用率柱状图）、`README.md`（自动生成 3 张中文对照表）。
  - **原始与 ECDF 数据**：`profiles/<profile>_seed<N>.json`、`ecdf_ue_goodput.csv`、`ecdf_file_upt.csv`、`summary.json`。
  - **RU（资源利用率）与稳态核验字段**：在 `summary.json` 与 `README.md` 中同步输出 PRB RU 率（`prb_utilization`）、子带时隙 RU 率（`band_utilization`）、MU-MIMO 复用率（`mu_shared_ratio`）、1/2/3/4 UE 占用占比（`mu_group_pct`）、每占用子带均 UE 数与均空分层数（`avg_ues_per_occupied_band` / `avg_layers_per_occupied_band`）、平均活跃 UE（`mean_active_ues`），以及前后半窗吞吐漂移（`half_window_drift_pct`）与零到达核验（`zero_arrival_ues` / `zero_rate_with_arrivals_ues`）。

### 1.4 运行设备与多路并行建议

- **自动选择计算设备（`--device auto`）**：默认优先使用可用 NVIDIA CUDA GPU（规范化为 `cuda:0`），无 GPU 时自动回退到 CPU；也可显式指定 `--device cpu`、`--device cuda` 或 `--device cuda:<编号>`。
- **多路并行（`--workers 1..4`）**：运行多种子或 `--csi-sweep` 时，可设置 `--workers 2..4` 并发加速（8 GB 显存 GPU 建议设 `--workers 2`）。默认 `--parallel-backend auto` 会在 CUDA 上采用 `spawn` 多进程（`process`）、在 CPU 上采用多线程（`thread`），无论并发度如何，统计结果与单路完全一致。
- **长实验保底**：多轮全网实验建议保留默认的 `--resume`，中断后重跑同一命令即可自动续接。

---

## 2. 核心开关白话解释

主命令行共有 49 个参数，但日常最常调整的是下面这 **8 组核心开关**。先理清每组开关的物理含义与选型建议，其余精细参数可按需查阅 [第 4 节](#4-完整-cli-参数手册49-项)。

| 核心开关 | 常用可选值（默认） | 一句话白话作用 | 怎么选？ |
| :--- | :--- | :--- | :--- |
| `--num-rx-ant` | `32` / `64` / `128` / **`256`** | 每扇区基站接收端口总数（已含双极化）；手机端固定 4T。 | 默认 `256`（256R）。对比不同阵面时固定种子并分开目录保存。 |
| `--srs-csi` / `--dmrs-csi` | `ice` / **`rce`** | `ice` = 理想已知信道（零误差上界）；`rce` = 真实导频估计（含噪声与邻区干扰）。`--srs-csi` 管“探路排班”，`--dmrs-csi` 管“收包解调”。 | 一次性测齐 4 种组合直接传 `--csi-sweep`；单测某一种时分别指定。 |
| `--dmrs-symbols` | **`1`** / `2` | 每时隙放置 1 个或 2 个前置 DMRS 符号。`1` 符号留 `156 RE/PRB` 传数据（同频最多 **2 UE**）；`2` 符号留 `144 RE/PRB`，但正交端口翻倍（同频最多 **4 UE**）且干扰估计样本翻倍。 | 经典基线用 `1`；高负荷高保真场景用 `2`（`high_fidelity` 默认 `2`）。 |
| `--ruu-mode` | **`flat`** / `linear` | 基站从 DMRS 残差估算外部干扰协方差 `R_uu` 时的去自信号模型。`flat` 假设子载波间信道平坦；`linear` 额外扣除频域线性斜坡，防止频选衰落把自家信号误当干扰。 | 经典基线用 `flat`；高保真宽带色散场景选 `linear`（`high_fidelity` 默认 `linear`）。 |
| `--precoding` | **`svd`** / `codebook` | 手机 4 天线预编码方式。`svd` 为理想连续特征预编码；`codebook` 为 3GPP 4 端口 62 档离散码本（可配 `--codebook-subset` 与 `--full-power-mode mode1` 模拟商用终端天线相干能力与单功放限幅）。 | 理论基线用 `svd`；模拟商用 5G 终端用 `codebook`（`high_fidelity` 默认 `codebook` + `partialAndNonCoherent` + `mode1`）。 |
| `--only-full` / `--no-only-full` | **`--only-full`** / `--no-only-full` | 业务流量模式：`--only-full` 仅跑满队列（Full-Buffer）极限容量；`--no-only-full` 额外附跑一组默认 3GPP FTP3 突发业务。 | 容量基准保持默认；系统评估多档突发负载与 RU 请用 [1.3 节 FTP3 专题脚本](#13-ftp-model-3-20-s-稳态专题脚本含-ru-与离线重绘)。 |
| `--device` / `--workers` / `--parallel-backend` | **`auto`** · **`1`** (`1..4`) · **`auto`** | 控制计算设备与并发方式：`--device auto` 自动选 GPU/CPU，`--workers` 控并发路数，`--parallel-backend auto` 按设备自动选多进程或多线程。 | 冒烟或单种子保持默认；多种子或 `--csi-sweep` 设 `--workers 2..4`。 |
| `--resume` / `--report-only` | **`--resume`** · `--report-only` | `--resume` 自动校验并跳过已完成种子；`--report-only` 跳过仿真，仅基于已有种子重出图表、CSV 与报告。 | 长实验保持 `--resume`；修改绘图或仅需补报告时加 `--report-only`。 |

---

## 3. 内置预设对照表

不传 `--preset` 时，CLI 以 `SimulationConfig()` 默认配置为起点；传入 `--preset <名称>` 后，先加载对应预设，再用命令行显式指定的其他参数覆写个别字段。5 套预设默认均采用 **`256R × 4T`**、`max_power_dbm = 17.0 dBm`、`noise_figure_db = 5.0 dB`、`min_mcs = 0`。

| 预设名 | 规模（种子 · 总 UE） | 预热 / 测量时隙（时长） | 场景与业务 | 核心物理层配置 | 功控 `(P0, α)` · 选秩 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `smoke` | `1`（`42`）<br>`2` UE/扇区（`42` UE） | `10 / 20`<br>（`5 ms / 10 ms`） | 纯室外 `3/30 km/h`<br>Full-Buffer | `mu_irc=True` · `pilot_ls` · `nr_ls`<br>`dmrs=1` (`156 RE`) · `svd` · `flat` | `(-96 dBm, 0.8)`<br>`capacity` | 安装后快速确认环境可运行 |
| `quick` | `2`（`42..43`）<br>`4` UE/扇区（`84` UE） | `200 / 400`<br>（`0.1 s / 0.2 s`） | 纯室外 `3/30 km/h`<br>Full-Buffer | `mu_irc=True` · `pilot_ls` · `nr_ls`<br>`dmrs=1` (`156 RE`) · `svd` · `flat` | `(-96 dBm, 0.8)`<br>`capacity` | 调参后快速查看 4 工况趋势 |
| `outdoor_4mode` | `10`（`42..51`）<br>`10` UE/扇区（`210` UE） | `8000 / 8000`<br>（`4.0 s / 4.0 s`） | 纯室外 `3/30 km/h`<br>Full-Buffer | `mu_irc=True` · `pilot_ls` · `nr_ls`<br>`dmrs=1` (`156 RE`) · `svd` · `flat` | `(-96 dBm, 0.8)`<br>`capacity` | 完整 10 种子经典 SVD 基准 |
| `high_fidelity` | `2`（`42..43`）<br>`10` UE/扇区（`210` UE） | `8000 / 8000`<br>（`4.0 s / 4.0 s`） | 纯室外 `3/30 km/h`<br>Full-Buffer | `mu_irc=True` · `pilot_ls` · `nr_ls`<br>`dmrs=2` (`144 RE`) · `linear`<br>`codebook` (`partialAndNonCoherent / mode1`) | `(-96 dBm, 0.8)`<br>`capacity` | 高保真对照（双符号 FD-OCC + 线性 `R_uu` + 3GPP 码本；正式跑加 `--seeds 10`） |
| `mixed_210ue` | `10`（`42..51`）<br>`10` UE/扇区（`210` UE） | `800 / 5000`<br>（`0.4 s / 2.5 s`） | 80% 室内 / 20% 室外<br>Full-Buffer + FTP3 | `mu_irc=False` · `fixed_nmse` · `nr_ls`<br>`single_user`（`srs=rce / dmrs=ice`）<br>`pf_admission=False` · `rank1_rescue=False` | `(-102 dBm, 0.9)`<br>`headroom` | 室内外混合 + 突发文件单用户对照 |

> [!NOTE]
> **诊断窗口与探针门控差异**：`smoke` 与 `mixed_210ue` 默认关闭诊断轨迹与探针门控（`trace_slots=0`、`floor_probe_ms=None`）；`quick`、`outdoor_4mode`、`high_fidelity` 默认开启 `floor_probe_ms=400.0 ms`，诊断窗口分别为 `200` / `2000` / `2000` 时隙。除 `mixed_210ue` 外，其余 4 套预设单模式默认均为 `srs_csi="rce"`、`dmrs_csi="rce"`。

---

## 4. 完整 CLI 参数手册（49 项）

下面 5 张表收录 [`sls/api.py`](../sls/api.py) `build_arg_parser()` 定义的全部 **49 个**命令行开关（42 组参数定义，其中 7 组为 `--flag` / `--no-flag` 成对布尔开关，合计 `42 + 7 = 49` 项）。“默认值”列给出未选预设时 `SimulationConfig()` 或解析器的默认行为。

### 4.1 预设与扫描模式（5 项）

| 参数 | 类型 / 可选值 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--preset` | `{smoke, quick, outdoor_4mode, high_fidelity, mixed_210ue}` | `None` | 加载指定内置预设作为起点；未指定时使用 `SimulationConfig()` 默认值 |
| `--list-presets` | 开关 | `False` | 打印全部内置预设的参数摘要后直接退出 |
| `--csi-sweep` | 开关 | `False` | 在完全相同的物理信道撒点上一次性跑完 4 种 `(SRS ICE/RCE) × (DMRS ICE/RCE)` 组合并生成对照报告 |
| `--srs-csi` | `{ice, rce}` | `rce` | 单模式下探路（SRS）使用理想信道（`ice`）还是真实估计（`rce`） |
| `--dmrs-csi` | `{ice, rce}` | `rce` | 单模式下解调（DMRS）使用理想信道（`ice`）还是真实估计（`rce`） |

### 4.2 物理模型与接收机（12 项）

| 参数 | 类型 / 可选值 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--srs-model` | `{pilot_ls, fixed_nmse}` | `pilot_ls` | SRS 估计模型：TS 38.211 物理导频估计含邻区污染，或固定 `-15 dB` 误差抽象（`fixed_nmse`） |
| `--dmrs-model` | `{nr_ls, legacy_ls}` | `nr_ls` | DMRS 估计模型：TS 38.211 Type-1 真实导频估计，或旧版高斯投影近似（`legacy_ls`） |
| `--dmrs-symbols` | `{1, 2}` | `1` | 前置 Type-1 DMRS 符号数：`1`（`156 RE/PRB`，最多 2 UE 配对）或 `2`（`144 RE/PRB`，FD-OCC 最多 4 UE 共享） |
| `--precoding` | `{svd, codebook}` | `svd` | 手机发射预编码：宽带连续 SVD 特征基，或 3GPP TS 38.211 4 端口 62 档 TPMI 离散码本（`codebook`） |
| `--codebook-subset` | `{fullyAndPartialAndNonCoherent, partialAndNonCoherent, nonCoherent}` | `fullyAndPartialAndNonCoherent` | TS 38.331 手机天线相干能力子集（设为非默认值须配合 `--precoding codebook`） |
| `--full-power-mode` | `{full, mode1}` | `full` | TS 38.213 §7.1.1 功放限幅模式：`full`（理想总功率）或 `mode1`（$\rho/4$ 单功放限幅；须同时配合 `--precoding codebook` 与非全相干子集 `nonCoherent` 或 `partialAndNonCoherent`） |
| `--ruu-mode` | `{flat, linear}` | `flat` | 干扰协方差估计零空间：`flat`（平坦模型，`24×sym` 自由度）或 `linear`（消除频域线性斜坡，`12×sym` 自由度，抑制宽带色散泄漏） |
| `--mu-irc` / `--no-mu-irc` | 布尔开关对 | `True` | 开启或关闭 16 维波束域联合 MMSE-IRC 接收机与同扇区多用户复用 |
| `--mu-prediction` | `{receiver, single_user}` | `receiver` | 调度前 SINR 预测方式：接收机匹配多用户联合预测（含因果 `R_uu` 与多普勒老化），或旧版单用户预测（`single_user`） |
| `--rank-policy` | `{capacity, goodput, headroom}` | `capacity` | 空间流数（Rank 1–4）选择策略；开启 `--mu-irc` 时须为 `capacity` |
| `--channel-model` | `{exact, four-group}` | `exact` | 精确逐路径多普勒信道 `R19ExactChannel`，或非服务路径 4 组多普勒聚类近似（`four-group`） |

### 4.3 调度、准入与场景（14 项）

| 参数 | 类型 / 可选值 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--pf-admission` / `--no-pf-admission` | 布尔开关对 | `True` | 开启或关闭调度前的候选 MCS 准入过滤（避免给信道极差的候选白白分配资源） |
| `--rank1-rescue` / `--no-rank1-rescue` | 布尔开关对 | `True` | 开启或关闭弱信号单流抢救机制（多流发不动时回退到 1 层保连通；依赖 `--pf-admission`） |
| `--outdoor-only` / `--no-outdoor-only` | 布尔开关对 | `True` | 纯室外无穿墙损耗场景（`True`），或 80% 室内 / 20% 室外混合场景（`False`） |
| `--outdoor-mixed-speeds` / `--no-outdoor-mixed-speeds` | 布尔开关对 | `True` | 纯室外场景下是否按 80% 步行 `3 km/h` + 20% 车速 `30 km/h` 混合分配移动速度（依赖 `--outdoor-only`） |
| `--only-full` / `--no-only-full` | 布尔开关对 | `True` | 仅运行 Full-Buffer 满队列业务（`True`），或同时运行 Full-Buffer + 3GPP FTP3 突发文件业务（`False`） |
| `--min-mcs` | `{0, 3}` | `0` | 允许调度使用的最低 NR Table 1 编码速率档位（默认覆盖 `0–28` 全部档位） |
| `--floor-probe-ms` | `float`（`[0, 1e9]` ms） | `400.0` | 防止边缘手机长期饿死的最低速率探针周期，单位 ms |
| `--no-floor-probe` | 开关 | `False` | 关闭探针周期门控（将 `floor_probe_ms` 置为 `None`；不可与 `--floor-probe-ms` 同时传入） |
| `--trace-slots` | `int`（`>= 0`） | `2000` | 诊断轨迹记录的时隙长度，传 `0` 关闭；非零时与 `warmup_slots` 均须为 TDD 周期 `5` 的倍数 |

### 4.4 规模、随机种子与功控（10 项）

| 参数 | 类型 / 可选值 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--num-rx-ant` | `{32, 64, 128, 256}` | `256` | 每扇区接收端口数（含双极化：32R=`4×4×2`、64R=`8×4×2`、128R=`8×8×2`、256R=`16×8×2`）；详见[物理模型](physical_models.md) |
| `--users-per-sector` | `int`（`>= 1`） | `10` | 每扇区平均手机数（21 扇区全网总手机数 = `21 × users_per_sector`） |
| `--first-seed` | `int`（`uint64`） | `42` | 起始随机种子编号（非负整数，且 `first_seed + seeds <= 2^64`） |
| `--seeds` | `int`（`>= 1`） | `1` | 连续仿真的独立随机种子个数 |
| `--warmup-slots` | `int`（`>= 0`） | `8000` | 正式统计前的预热时隙数（`1 slot = 0.5 ms`，默认 `4.0 s`） |
| `--measure-slots` | `int`（`>= 1`） | `8000` | 正式统计吞吐量的测量时隙数（对应 `SimulationConfig.measurement_slots`，默认 `4.0 s`） |
| `--p0-dbm` | `float`（`[-200, 40]` dBm） | `-96.0` | 上行开环功率控制目标接收功率 $P_0$，单位 dBm |
| `--alpha` | `float`（`[0, 1]`） | `0.8` | 开环路径损耗补偿系数 $\alpha$ |
| `--max-power-dbm` | `float`（`[-40, 60]` dBm） | `17.0` | 手机最大总发射功率上限 $P_{\max}$，单位 dBm |
| `--noise-figure-db` | `float`（`[0, 50]` dB） | `5.0` | 基站接收机噪声系数 NF，单位 dB |

### 4.5 设备、并发、输出与断点续跑（8 项）

| 参数 | 类型 / 可选值 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--device` | `str` | `auto` | 计算设备：`auto`（有 CUDA 选 `cuda:0`，否则 `cpu`）、`cpu`、`cuda`（规范化为 `cuda:0`）或 `cuda:<编号>` |
| `--workers` | `int`（`1..4`） | `1` | `--csi-sweep` 或多种子运行时的并发路数（8 GB 显存 GPU 建议设 `2`） |
| `--parallel-backend` | `{auto, process, thread}` | `auto` | `--workers > 1` 时的并发后端：`auto` 在 CUDA 上用 `process`（spawn）、在 CPU 上用 `thread` |
| `--torch-threads` | `int`（`>= 1`） | `None` | 手动指定每个 worker 的 PyTorch CPU 线程数（未传时按设备与并发数自动分配） |
| `--output` | `path` | `None` | 结果保存目录；不传时自动在 `results/` 下按预设、物理配置、阵面后缀与模式命名 |
| `--resume` / `--no-resume` | 布尔开关对 | `True` | 自动校验并复用输出目录中已完成的 `seeds/seed_<N>.json`（切换 `--workers` 或 `--parallel-backend` 后缓存仍兼容） |
| `--report-only` | 开关 | `False` | 不运行仿真，仅从 `--output` 已有的种子 JSON 重新生成图表、CSV、JSON 与 Markdown 报告（必须配合 `--output`） |

> [!TIP]
> **CLI 自动联动保护**（详见 [`sls/api.py`](../sls/api.py) `cli_main`）：当命令行覆写会破坏物理模型依赖时，程序会自动对齐未显式传入的关联开关，减少配置报错：
> - 显式传 `--channel-model four-group` 且未指定 `--mu-irc` / `--srs-model` → 自动退回 `mu_irc=False` 与 `srs_model=fixed_nmse`（并联动重置 `mu_prediction=single_user`、`ruu_mode=flat`、`dmrs_symbols=1`）；
> - 显式传 `--no-pf-admission`、`--no-rank1-rescue`、`--dmrs-model legacy_ls` 或 `--rank-policy goodput|headroom` 且未指定冲突开关 → 自动联动关闭不兼容的 `rank1_rescue` / `mu_irc`（并对齐 `single_user` / `flat` / `dmrs_symbols=1`）；
> - 显式传 `--no-mu-irc` 且未指定 `--mu-prediction` / `--ruu-mode` / `--dmrs-symbols` → 自动设为 `single_user` / `flat` / `1`；
> - 显式传 `--srs-model fixed_nmse`（或 `--mu-prediction single_user`）且未指定关联开关 → 自动对齐 `mu_prediction=single_user` 与 `dmrs_symbols=1`；
> - 显式传 `--precoding svd`（或 `--codebook-subset fullyAndPartialAndNonCoherent` 且未指定 `--full-power-mode`）→ 自动重置关联码本子集 / `full_power_mode=full`；显式传非全相干 `--codebook-subset` 且未指定 `--precoding` → 自动切换 `precoding=codebook`；
> - 显式传 `--no-outdoor-only` 且未指定 `--outdoor-mixed-speeds` → 自动设为 `False`。

---

## 5. Python 编程接口

> **源码位置**：[`sls/__init__.py`](../sls/__init__.py) · [`sls/api.py`](../sls/api.py) · [`sls/reporting.py`](../sls/reporting.py) · [`sls/engine.py`](../sls/engine.py) · [`sls/r19_ul_codebook.py`](../sls/r19_ul_codebook.py)

直接在 Python 中 `from sls import ...` 即可调用配置、单工况/四工况仿真、统计汇总、图表导出以及 3GPP 4 端口码本工具。

### 5.1 `SimulationConfig` 配置类与校验规则

`SimulationConfig` 是不可变配置对象（`@dataclass(frozen=True)`），提供以下常用属性与方法：

- `cfg.num_rx_ant -> int`：每扇区基站接收端口数（`32` / `64` / `128` / `256`），例如 `preset_config("smoke", num_rx_ant=64)`；
- `cfg.only_full -> bool`：是否仅运行 `("full_buffer",)`；
- `cfg.seed_range -> range`：待仿真的连续种子区间 `range(first_seed, first_seed + seeds)`；
- `cfg.probe_slots -> int | None`：将 `floor_probe_ms` 按 `ceil(floor_probe_ms / 0.5)` 换算为时隙数（`None` 表示关闭）；
- `cfg.network_config() -> SimConfig`：生成底层网络常量结构体（按 `dmrs_symbols` 自动计算 `re_per_prb = 12 × (14 - dmrs_symbols)`）。

> [!IMPORTANT]
> **`SimulationConfig.__post_init__` 强校验规则**（防止拼接不兼容的物理模型）：
> - `device` 自动经 `resolve_device()` 规范化（`auto` → `cuda:0`/`cpu`；裸 `cuda` → `cuda:0`；支持 `cpu` 与 `cuda:<idx>`，且校验索引范围）；
> - `traffic_modes` 只能为 `("full_buffer",)` 或 `("full_buffer", "ftp3")`（调用 `preset_config()` 时也支持 `only_full=bool` 快捷参数，不可与 `traffic_modes` 同传）；
> - `outdoor_mixed_speeds=True` 要求 `outdoor_only=True`；`rank1_rescue=True` 要求 `pf_admission=True`；
> - `srs_model="pilot_ls"` 要求 `channel_model="exact"`；
> - `mu_irc=True` 要求 `channel_model="exact"`、`dmrs_model="nr_ls"`、`rank_policy="capacity"`、`pf_admission=True`、`rank1_rescue=True`；
> - `mu_prediction="receiver"` 要求 `mu_irc=True` 且 `srs_model="pilot_ls"`；`dmrs_symbols=2` 要求 `mu_prediction="receiver"`；
> - 非默认的 `codebook_subset` 或 `full_power_mode` 要求 `precoding="codebook"`；其中 `mode1` 仅支持 `partialAndNonCoherent` 或 `nonCoherent` 两种非全相干子集（拒绝默认的 `fullyAndPartialAndNonCoherent`）；
> - `ruu_mode="linear"` 要求 `mu_irc=True`；
> - `trace_slots > 0` 时，`trace_slots` 和 `warmup_slots` 均须为 TDD 周期 `5` 的整数倍。

<details>
<summary>展开查看 <code>SimulationConfig</code> 全部 32 个字段、默认值与 CLI 对应关系</summary>

| 类别 | 字段名 | 类型 | 默认值 | 对应 CLI 参数 |
| :--- | :--- | :--- | :--- | :--- |
| 种子与时长 | `first_seed` | `int` | `42` | `--first-seed` |
| 种子与时长 | `seeds` | `int` | `1` | `--seeds` |
| 种子与时长 | `warmup_slots` | `int` | `8000` | `--warmup-slots` |
| 种子与时长 | `measurement_slots` | `int` | `8000` | `--measure-slots` |
| 种子与时长 | `trace_slots` | `int` | `2000` | `--trace-slots` |
| 设备与网络 | `device` | `str` | `"auto"` | `--device` |
| 设备与网络 | `channel_model` | `str` | `"exact"` | `--channel-model` |
| 设备与网络 | `num_rx_ant` | `int` | `256` | `--num-rx-ant` |
| 设备与网络 | `users_per_sector` | `int` | `10` | `--users-per-sector` |
| 场景与业务 | `traffic_modes` | `tuple[str, ...]` | `("full_buffer",)` | `--only-full` / `--no-only-full` |
| 场景与业务 | `outdoor_only` | `bool` | `True` | `--outdoor-only` / `--no-outdoor-only` |
| 场景与业务 | `outdoor_mixed_speeds` | `bool` | `True` | `--outdoor-mixed-speeds` / `--no-outdoor-mixed-speeds` |
| 功控与射频 | `p0_dbm` | `float` | `-96.0` | `--p0-dbm` |
| 功控与射频 | `alpha` | `float` | `0.8` | `--alpha` |
| 功控与射频 | `max_power_dbm` | `float` | `17.0` | `--max-power-dbm` |
| 功控与射频 | `noise_figure_db` | `float` | `5.0` | `--noise-figure-db` |
| CSI 与导频 | `srs_csi` | `str` | `"rce"` | `--srs-csi` |
| CSI 与导频 | `dmrs_csi` | `str` | `"rce"` | `--dmrs-csi` |
| CSI 与导频 | `srs_model` | `str` | `"pilot_ls"` | `--srs-model` |
| CSI 与导频 | `dmrs_model` | `str` | `"nr_ls"` | `--dmrs-model` |
| CSI 与导频 | `dmrs_symbols` | `int` | `1` | `--dmrs-symbols` |
| 接收机与预编码 | `mu_irc` | `bool` | `True` | `--mu-irc` / `--no-mu-irc` |
| 接收机与预编码 | `mu_prediction` | `str` | `"receiver"` | `--mu-prediction` |
| 接收机与预编码 | `ruu_mode` | `str` | `"flat"` | `--ruu-mode` |
| 接收机与预编码 | `precoding` | `str` | `"svd"` | `--precoding` |
| 接收机与预编码 | `codebook_subset` | `str` | `"fullyAndPartialAndNonCoherent"` | `--codebook-subset` |
| 接收机与预编码 | `full_power_mode` | `str` | `"full"` | `--full-power-mode` |
| 调度与链路 | `rank_policy` | `str` | `"capacity"` | `--rank-policy` |
| 调度与链路 | `pf_admission` | `bool` | `True` | `--pf-admission` / `--no-pf-admission` |
| 调度与链路 | `rank1_rescue` | `bool` | `True` | `--rank1-rescue` / `--no-rank1-rescue` |
| 调度与链路 | `min_mcs` | `int` | `0` | `--min-mcs` |
| 调度与链路 | `floor_probe_ms` | `float \| None` | `400.0` | `--floor-probe-ms` / `--no-floor-probe` |

</details>

### 5.2 顶层公开导出清单（36 个符号）

| 符号 / 函数签名 | 所在模块 | 用途与返回值 |
| :--- | :--- | :--- |
| `SimulationConfig` · `PRESETS` · `preset_config(name, **overrides)` | [`sls/api.py`](../sls/api.py) | 不可变配置类与 5 套内置预设；`preset_config` 支持按字段名覆写，也接受 `only_full=bool` 快捷参数 |
| `resolve_device(device)` | [`sls/api.py`](../sls/api.py) | 规范化 `auto` / `cpu` / `cuda` / `cuda:<idx>` 设备字符串 |
| `run_simulation(config, output_dir=None, *, resume=True, generate_report=True, verbose=True, workers=1, torch_threads=None, parallel_backend="auto")` | [`sls/api.py`](../sls/api.py) | 运行单一 `(srs_csi, dmrs_csi)` 工况；`output_dir=None` 时纯内存运行不写盘（双业务同样附加 `summary["ftp3"]`）；返回 `{"configuration", "records", "summary", ["output_dir"]}` |
| `run_csi_sweep(config, output_dir, *, resume=True, generate_report=True, verbose=True, workers=1, torch_threads=None, parallel_backend="auto")` | [`sls/api.py`](../sls/api.py) | 在相同物理撒点上运行全 4 种 CSI 组合并生成 4 个子目录和总对照报告；返回 `{"output_dir", "modes", "records", "summary"}` |
| `cli_main(argv=None)` | [`sls/api.py`](../sls/api.py) | 在 Python 代码中调用完整命令行入口，正常结束返回 `0` |
| `summarize_single_run(rows, *, traffic="full_buffer", config=None)` | [`sls/reporting.py`](../sls/reporting.py) | 从种子列表汇总 UE 分位数、均值、系统吞吐、零速率比例、初传/总 BLER、秩占比、分速度统计及 MU/SRS/Oracle 诊断 |
| `summarize_csi_sweep(output_dir, *, traffic="full_buffer")` | [`sls/reporting.py`](../sls/reporting.py) | 核验 4 个子目录的 `drop_fingerprint_sha256` 与种子一致性，返回 `(summary_dict, curves_dict)` |
| `save_single_report(output_dir, rows=None, *, traffic="full_buffer")` | [`sls/reporting.py`](../sls/reporting.py) | 生成单模式 `ue_thp_cdf.png`、`ue_thp_ecdf.csv`、`summary.json`、`README.md` 并自动执行 `verify_saved_ecdf` |
| `save_csi_report(output_dir, *, traffic="full_buffer")` | [`sls/reporting.py`](../sls/reporting.py) | 生成 4 工况总对照图、CSV、JSON（含 4,000 次配对自助法 95% CI）与 Markdown 摘要 |
| `paired_bootstrap_change(base, variant, seeds=None, *, draws=4000, rng_seed=41803)` · `srs_quantile_changes(curves, seeds=None, *, draws=4000, rng_seed=41803)` | [`sls/reporting.py`](../sls/reporting.py) | 计算任意种子数（`>= 1`）下的成对系统吞吐量 / 分位数变化及 95% 置信区间 |
| `load_seed_records` · `read_seed` · `verify_saved_ecdf` · `seed_payload_sha256` | [`sls/reporting.py`](../sls/reporting.py) | 种子读取、SHA-256 完整性校验以及 ECDF CSV 逐阶梯精度复核（容差 `1e-12`） |
| `CSI_MODES` · `case_name` · `step_points` · `ecdf_quantiles` · `parameter_text` · `power_signature` | [`sls/reporting.py`](../sls/reporting.py) | 模式命名、阶梯 ECDF 计算与规范化参数签名工具 |
| `simulate` · `draw_channel` · `drop_fingerprint` · `simulation_hash` · `TrafficCase` · `BANDS` · `FREQUENCIES` · `NETWORK` · `SimConfig` | [`sls/engine.py`](../sls/engine.py) / [`sls/config.py`](../sls/config.py) | 底层单种子仿真引擎、信道撒点、物理撒点指纹与源码版本哈希 |
| `CODEBOOK_SUBSETS` · `FULL_POWER_MODES` · `codebook_matrices` · `select_tpmi` | [`sls/r19_ul_codebook.py`](../sls/r19_ul_codebook.py) | 3GPP TS 38.211 4 端口 62 档上行码本查询与宽带最优 TPMI 选择器 |

### 5.3 直接可运行的 Python 示例

```python
from sls import (
    load_seed_records,
    preset_config,
    run_csi_sweep,
    run_simulation,
    summarize_single_run,
)


if __name__ == "__main__":
    # 1. 纯内存快速冒烟（不写磁盘，适合脚本调参或单元测试）
    cfg = preset_config("smoke", srs_csi="rce", dmrs_csi="rce", device="auto")
    res = run_simulation(cfg, output_dir=None, verbose=False)
    print("UE P50 (Mbps):", res["summary"]["quantiles_mbps"]["p50"])
    print("System (Mbps):", res["summary"]["system_mbps"])

    # 2. 4 工况成对 CSI 扫描（workers > 1 在 CUDA 上采用 spawn 多进程，顶层调用应放入 if __name__ == "__main__":）
    sweep_cfg = preset_config("quick", device="auto")
    sweep_res = run_csi_sweep(
        sweep_cfg,
        output_dir="results/quick_sweep_demo",
        resume=True,
        workers=2,
        parallel_backend="auto",
    )
    for item in sweep_res["summary"]["paired_system_goodput_changes"]:
        print(f"{item['reference']} -> {item['variant']}: {item['change']:+.2%}")

    # 3. 事后读取已保存的种子做二次统计分析
    rows = load_seed_records("results/quick_sweep_demo/srs_rce_dmrs_rce")
    summary = summarize_single_run(rows)
    print(
        "初传 BLER:",
        summary["initial_bler"],
        "MU 共享比例:",
        summary["mu_scheduling"]["simultaneous_mu_fraction"],
    )
```

---

## 6. 输出目录、断点续跑与导出数据格式

**默认输出目录命名规则**：未指定 `--output` 时，结果自动写入 `results/` 下；其中 `32R`、`64R`、`128R` 目录名分别追加 `_32r`、`_64r`、`_128r`，`256R` 沿用原目录名，再按运行模式追加 `_csi_sweep` 或 `_srs_<mode>_dmrs_<mode>`。`configuration.json` 中以 `network.num_rx_ant` 记录接收端口总数，`bs_panel` 按 `[行, 列, 极化]` 记录阵面（如 `64R -> [8, 4, 2]`、`256R -> [16, 8, 2]`）。更换阵面后会触发重算，汇总报告也会校验全部种子的阵面一致性。

### 6.1 输出目录结构

**单模式运行（`run_simulation`）**：

```text
<output_dir>/
├── configuration.json       # 本次完整运行参数、代码指纹 simulation_sha256 与签名前缀
├── seeds/
│   ├── seed_42.json         # 单种子原子落盘结果（含 payload_sha256 与物理撒点指纹）
│   └── ...
├── summary.json             # 汇总统计指标（严格 JSON，不含 NaN/Infinity）
├── ue_thp_ecdf.csv          # 精确阶梯 ECDF 数据表（可直接导入 Excel / Python 绘图）
├── ue_thp_cdf.png           # 220 DPI 手机吞吐量 CDF 曲线图
└── README.md                # 自动生成的指标汇总小报告
```

**4 工况成对扫描（`run_csi_sweep` / `--csi-sweep`）**：

```text
<output_dir>/
├── srs_ice_dmrs_ice/        # 单模式完整子目录（含独立 seeds/ 与图表）
├── srs_ice_dmrs_rce/
├── srs_rce_dmrs_ice/
├── srs_rce_dmrs_rce/
├── summary.json             # 4 模式总汇总、成对系统吞吐量变化 95% CI、SRS 分位数变化 CI 与撒点指纹
├── ue_thp_ecdf.csv          # 4 条曲线合并后的精确阶梯 ECDF
├── ue_thp_cdf.png           # 4 模式同图对比 CDF 曲线
└── README.md                # 4 模式 Markdown 对照总表
```

**独立 FTP Model 3 专题脚本（`tools/run_r19_ftp3_study.py`）**：

```text
<output_dir>/
├── profiles/
│   └── <profile>_seed<N>.json  # 各业务工况单种子原始记录（供 --replot-only 离线复用）
├── summary.json                # meta + 6 组业务吞吐/UPT/时延/RU 利用率/稳态漂移总表
├── ecdf_ue_goodput.csv         # 6 组业务 UE 日历吞吐经验 CDF
├── ecdf_file_upt.csv           # 5 组 FTP3 突发文件 UPT 经验 CDF
├── ftp3_thp_cdf.png            # 240 DPI 1×2 并排吞吐与 UPT CDF 主图
├── ftp3_dashboard.png          # 240 DPI 2×2 综合仪表板（含时延与 PRB 利用率）
└── README.md                   # 自动生成的中文对照报告（含 RU 明细与稳态核验）
```

### 6.2 断点续跑校验与文件安全保护

- **同参数断点续跑**：新建实验或同参数续跑时，每完成 1 颗种子即原子落盘一次；中断后重跑原命令，校验通过的种子自动跳过。
- **换参数与目录隔离保护**：更换参数时建议指定新的 `--output`。若仍指向已有完整实验的目录，程序会先把新配置的结果暂存在同一磁盘，待全部种子成功后才替换旧数据；中途报错会保留旧实验并清理暂存结果。单模式与 4 工况 CSI 扫描必须分开目录保存，且程序会拒绝覆盖非仿真报告的 `README.md`（例如仓库根目录自身的 `README.md`）。
- **报告原子更新与回滚**：保存报告时会先完整生成 PNG、CSV、JSON 与 README，再成组替换目标文件；若因文件被其他程序占用导致替换失败，程序会尝试回滚本次已更新的文件（关闭占用程序后执行 `--report-only` 即可补出报告；若回滚也失败，错误信息会给出备份路径）。该机制用于防范运行时写入异常，无法保证突然断电时跨文件事务一致性。

启用 `--resume`（默认开启）时，每个缓存种子必须同时通过以下 **5 项校验**：

1. **文件完整未损坏**：严格 JSON 中无重复键或非有限数值，业务类型与配置一致，且 `payload_sha256` 与实时重算的 `seed_payload_sha256(record)` 一致；
2. **模式与参数完全一致**：`seed`、`srs_csi`、`dmrs_csi`、`srs_model`、`num_rx_ant`、`dmrs_symbols`、`precoding`、`codebook_subset`、`full_power_mode`、`ruu_mode` 与完整签名 `signature` 全部匹配；
3. **代码与依赖未改动**：`signature[0]` 中的 `simulation_sha256` 一致（自动覆盖核心 `sls/` 源码、对应 RE/PRB 校准表 `sls/data/*.json`、Sionna 内置 `PDSCH_table1.json` 及 `sionna` / `torch` / `numpy` / `scipy` 版本号）；
4. **时长、设备与人数一致**：预热/测量时长、计算设备、业务集合和全网总 UE 数一致，且能通过 `summarize_single_run` 完整校验；
5. **四模式共享同一物理撒点**：在 `--csi-sweep` 下，同一种子的 4 种 CSI 模式必须具有完全相同的 64 位物理撒点指纹 `drop_fingerprint_sha256`。

> [!WARNING]
> **什么时候会自动重算而不复用旧缓存？**
> 只要修改了核心物理源码或校准表、调整了无线/阵面/功控/设备参数、升级了核心依赖库版本，或手工改动过 `seed_<N>.json` 内容，`--resume` 都会自动放弃旧缓存并重算该种子，避免不同版本的结果混用。

### 6.3 导出文件 Schema 速查

<details>
<summary>展开查看 <code>ue_thp_ecdf.csv</code>、<code>summary.json</code> 与 FTP3 专题脚本完整字段列表</summary>

#### 1. 主仿真器 `ue_thp_ecdf.csv`

UTF-8 编码，固定 6 列：

```csv
srs_csi,dmrs_csi,ue_goodput_mbps,ues_at_or_below,ues_total,cdf
```

每次保存报告后，程序自动调用 `verify_saved_ecdf()` 逐阶梯核对 CSV 与原始每部手机吞吐量数组（绝对容差 `1e-12`），通过核验的总阶梯数写入 `summary.json["ecdf_steps_verified"]`。

#### 2. 主仿真器 `summary.json`（严格 JSON，`allow_nan=False`）

- **单模式核心字段**：
  - **基础与吞吐分布**：`num_rx_ant`、`traffic`、`seeds`、`num_seeds`、`ues`、`ues_per_seed`、`zero_rate_ues`、`zero_rate_fraction`、`quantiles_mbps`（`p5`/`p25`/`p50`/`p75`/`p95`）、`mean_ue_mbps`、`system_mbps`、`system_mbps_per_seed`（以及存在时的 `srs_csi`、`dmrs_csi`）
  - **链路与重传统计**：`initial_attempts`、`initial_nacks`、`initial_bler`、`retry_attempts`、`retry_nacks`、`retry_bler`、`all_attempts`、`all_nacks`、`all_attempt_bler`、`mean_initial_mcs`、`mean_all_mcs`、`initial_rank_shares`、`all_rank_shares`
  - **分组与核验**：`speed_groups`、`per_seed`、`ecdf_steps_verified`（启用 `--no-only-full` 双业务时同时附带 `ftp3` 子摘要）
  - **可选诊断块**：`power_statistics_basis`、`power_capped_attempts`/`power_capped_fraction`、`power_target_capped_attempts`/`power_target_capped_fraction`（种子记录包含功率触顶统计时自动透出）；`mu_scheduling`（包含双用户口径 `simultaneous_pair_fraction`/`paired_ue_attempts`/`paired_ue_attempt_fraction`、全体多用户共享口径 `simultaneous_mu_fraction`/`shared_ue_attempts`/`shared_ue_attempt_fraction` 及双符号 DMRS 下的 `shared_grants_by_ue_count`）；`same_grant_forecast_error`、`same_grant_oracle`、`srs_estimation`
- **4 工况成对扫描顶层字段**：
  - `traffic`、`seeds`、`configurations`、`num_rx_ant`、`cases`（映射 4 个 `srs_<mode>_dmrs_<mode>` 单模式摘要）、`paired_system_goodput_changes`、`srs_quantile_changes`、`drop_fingerprint_sha256`、`ecdf_steps_verified`（若 4 种模式均含 FTP3 且主口径为 `full_buffer`，同时内嵌 `ftp3` 对照子摘要）

#### 3. 独立 FTP Model 3 专题脚本导出格式（`tools/run_r19_ftp3_study.py`）

- **`ecdf_ue_goodput.csv` / `ecdf_file_upt.csv`**：UTF-8 编码，固定 4 列：`profile,rank_index,<ue_goodput_mbps|file_upt_mbps>,cdf_probability`
- **`summary.json`**：顶层包含 `meta`（种子、阵面、时间窗、物理层配置、并发与耗时）、`ecdf_ue_goodput_rows`、`ecdf_file_upt_rows` 与 `profiles[]`；每条 `profile` 记录包含：
  - **吞吐与队列**：`offered_mbps_per_ue`、`offered_system_mbps`、`delivered_system_mbps`、`ue_goodput_mbps`（`p5`/`p50`/`p95`/`mean`）、`file_upt_mbps`、`file_delay_ms`、`cohort_arrived_files`、`cohort_completed_files`、`cohort_unfinished_files`、`cohort_completion_rate`
  - **RU 与空分复用**：`prb_utilization`、`band_utilization`、`mu_shared_ratio`、`mu_group_pct`（1/2/3/4 UE 占比）、`avg_ues_per_occupied_band`、`avg_layers_per_occupied_band`、`mean_active_ues`
  - **稳态与射频**：`half_window_drift_pct`、`half1_mean_active_ues`、`half2_mean_active_ues`、`zero_arrival_ues`、`zero_rate_with_arrivals_ues`、`initial_bler`、`all_bler`、`mean_initial_mcs`、`initial_rank_pct`

</details>

---

## 7. 常见问题与排障速查

以下高频报错与现象均直接对应 [`sls/api.py`](../sls/api.py)（`SimulationConfig.__post_init__`）、[`sls/result_io.py`](../sls/result_io.py) 与 [`sls/reporting.py`](../sls/reporting.py) 的校验逻辑：

| 常见报错 / 现象 | 原因 | 解决方法 |
| :--- | :--- | :--- |
| `ValueError`：码本 / `mode1` 组合被拒绝 | 按 TS 38.214 §6.1.1.1，`full_power_mode="mode1"` 必须同时搭配 `precoding="codebook"` 及非全相干子集（`partialAndNonCoherent` 或 `nonCoherent`），不允许使用默认的全相干子集 `fullyAndPartialAndNonCoherent` | 完整传入 `--precoding codebook --codebook-subset partialAndNonCoherent --full-power-mode mode1`，或直接使用 `--preset high_fidelity` |
| `ValueError`：`dmrs_symbols=2` 或 `ruu_mode="linear"` 校验失败 | `dmrs_symbols=2` 依赖 `mu_prediction="receiver"`（同时要求 `mu_irc=True`、`srs_model="pilot_ls"`）；`ruu_mode="linear"` 依赖 `mu_irc=True` | 保持默认的 `--mu-irc`、`--srs-model pilot_ls`、`--mu-prediction receiver`，不要与 `--no-mu-irc`、`--srs-model fixed_nmse` 或 `--channel-model four-group` 混用 |
| `ValueError`：`trace_slots` / `warmup_slots` 必须跨完整 `DDDSU` 周期 | 启用诊断轨迹（`trace_slots > 0`）时，`trace_slots` 与 `warmup_slots` 均须为 TDD 周期 `5` 的整数倍 | 将两者设为 `5` 的倍数，或传 `--trace-slots 0` 关闭诊断轨迹采集 |
| `ValueError`：`Output already contains a single run / CSI sweep` 或拒绝覆盖 `README.md` | 目录隔离保护禁止在同一 `--output` 混放单模式与 4 工况扫描结果，且禁止覆盖标题不匹配的 `README.md`（防止误覆写仓库根目录 `README.md`） | 为单模式、4 工况扫描或不同参数实验分别指定独立的 `--output results/<实验名>` 目录 |
| Windows 下多路并行触发 `spawn` / `RuntimeError` | CUDA 上 `--workers > 1` 默认使用 `spawn` 多进程，子进程会重新导入主脚本模块 | 在自定义 Python 脚本中把 `run_simulation` / `run_csi_sweep` 放进 `if __name__ == "__main__":` 保护块，或改用 `--workers 1` / `--parallel-backend thread` |
| GPU 显存不足（CUDA OOM） | 并发 worker 数偏高（每个 256R 进程需独立持有波束域信道张量） | 调低 `--workers`（8 GB 显存建议 `--workers 1` 或 `2`），或改用 `--device cpu` / 较小阵面（如 `--num-rx-ant 64`） |
| `--resume` 没有跳过已完成种子，触发重算 | 核心物理源码/校准表变动、核心依赖库版本升级，或更改了阵面（`num_rx_ant`）/功控/设备/导频等签名字段 | 属防混用安全机制；若只想基于旧结果重绘图表，请直接运行 `--report-only --output <已有目录>` |

---

[← 物理模型](physical_models.md) · [系统架构](architecture.md) · [返回首页](../README.md)
