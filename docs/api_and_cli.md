[← 返回首页](../README.md) · [系统架构](architecture.md) · [物理模型](physical_models.md) · **CLI & API**

# CLI 与 Python API 实用手册

这份手册面向日常跑实验和二次开发的读者：先介绍**环境安装**与**直接可复制的常用命令**，再用大白话讲清**最常调整的核心开关**与**内置预设**，最后附上**全部 49 个命令行参数**、**Python 编程接口**以及**输出文件格式说明**。所有字段与默认值均严格对齐 [`sls/api.py`](../sls/api.py)、[`sls/reporting.py`](../sls/reporting.py) 与 [`sls/engine.py`](../sls/engine.py)。

**目录**：[1. 安装与常用命令速查](#1-安装与常用命令速查) · [2. 核心开关白话解释](#2-核心开关白话解释) · [3. 内置预设对照表](#3-内置预设对照表) · [4. 完整 CLI 参数手册（49 项）](#4-完整-cli-参数手册49-项) · [5. Python 编程接口](#5-python-编程接口) · [6. 输出目录、断点续跑与导出数据格式](#6-输出目录断点续跑与导出数据格式)

---

## 1. 安装与常用命令速查

### 1.1 安装与启动方式

环境要求 **Python >= 3.11**、**PyTorch >= 2.9.1**、**Sionna >= 2.2**（对齐 `pyproject.toml` 与 Sionna 2.2 依赖）。建议先按本地硬件安装对应版本的 PyTorch（CUDA 或 CPU 版本均可），再在仓库根目录执行可编辑安装：

```bash
pip install -e ".[dev]"
```

安装完成后，以下三种命令行启动方式完全等价：

```bash
python run_pusch_sls.py [OPTIONS]
python -m sls [OPTIONS]
pusch-sls [OPTIONS]          # 执行 `pip install -e .` 安装后可用
```

### 1.2 常用实验命令（直接复制就能跑）

按你的目标挑选最接近的一条命令直接运行即可：

| 我想做什么 | 场景与规模 | 直接复制就能跑的命令 |
| :--- | :--- | :--- |
| **冒烟验证**（检查环境是否装好） | 1 种子、42 UE、`10 + 20` 时隙 | `python run_pusch_sls.py --preset smoke --output results/smoke_demo` |
| **试跑 64R** | 每扇区 8 行 × 4 列 × 2 极化 | `python run_pusch_sls.py --preset smoke --num-rx-ant 64` |
| **小规模快速 4 工况对比**（看趋势） | 2 种子、84 UE、`200 + 400` 时隙 | `python run_pusch_sls.py --preset quick --csi-sweep --output results/quick_4mode` |
| **单种子高保真全网试跑**（抽查细节） | 1 种子、210 UE、双符号 DMRS + 码本 | `python run_pusch_sls.py --preset high_fidelity --seeds 1 --csi-sweep --output results/hifi_1seed` |
| **复现 10 种子经典 SVD 基线**（4 工况） | 10 种子、210 UE、单符号 DMRS + SVD | `python run_pusch_sls.py --preset outdoor_4mode --csi-sweep --workers 2 --output results/outdoor_4mode_full --resume` |
| **复现 10 种子高保真 4 工况对照** | 10 种子、210 UE、双符号 DMRS + 码本 | `python run_pusch_sls.py --preset high_fidelity --seeds 10 --csi-sweep --workers 2 --output results/hifi_4mode_10seed --resume` |
| **配对评估 6 组 FTP Model 3 突发业务（20 s 稳态 + RU）** | 210 UE 高保真、`4s+20s+4s` + Full Buffer | `python tools/run_r19_ftp3_study.py --device cuda:0 --full-buffer-measure-slots 8000 --output results/ftp3_study_20s`（离线重绘可加 `--replot-only`） |
| **中断后断点续跑**（自动跳过已完成种子） | 仅补跑未完成的种子 | 重新运行原命令（`--resume` 默认开启，已完成的种子会自动校验并跳过） |
| **自定义功控或在纯 CPU 上跑单工况** | 以 `quick` 为基础修改 `P0` 与设备 | `python run_pusch_sls.py --preset quick --srs-csi rce --dmrs-csi rce --p0-dbm -100 --device cpu --output results/custom_p0` |
| **不重跑仿真，仅重绘图表与报告** | 从已有 `seeds/*.json` 重新汇总 | `python run_pusch_sls.py --report-only --output results/outdoor_4mode_full` |
| **查看全部内置预设及参数摘要** | 打印配置清单后退出 | `python run_pusch_sls.py --list-presets` |

> [!TIP]
> `high_fidelity` 预设默认只跑 `2` 颗种子（`42..43`），方便快速试跑；如需完整 10 种子正式实验，在命令中追加 `--seeds 10` 即可。

### 1.3 运行设备与并行参数说明

- **自动选设备（`--device auto`）**：默认会优先使用可用的 NVIDIA CUDA GPU，没有独立显卡时自动退回纯 CPU 环境；也可显式传入 `--device cpu` 或 `--device cuda:0`。
- **多路并行（`--workers 1..4`）**：运行多种子或 `--csi-sweep` 时，可设置 `--workers 2..4` 同时运行多个种子或工况。默认 `--parallel-backend auto` 会在 GPU 上自动采用多进程（`process`）、在 CPU 上自动采用多线程（`thread`），无论设置几个 worker，统计结果均与单路完全一致。
- **长时间实验建议**：多轮全网实验建议保留默认的 `--resume`，中途中断后重跑同一命令即可自动续接，无需从头开始。

---

## 2. 核心开关白话解释

命令行共有 49 个开关，但常用的有下面这 8 组参数。先看懂它们各自管什么，再按需查阅后文的完整参数手册：

| 核心开关 | 可选值 | 一句话大白话解释 | 怎么选？ |
| :--- | :--- | :--- | :--- |
| `--num-rx-ant` | `32` / `64` / `128` / `256` | 每扇区的接收端口总数，已包含两个极化。手机始终为 4T。 | 默认 256R。对比不同阵面时固定种子，分别保存结果。 |
| `--srs-csi` / `--dmrs-csi` | `ice` / `rce` | **`ice` = 理想已知信道**（假设基站零误差知道真实无线信道）；**`rce` = 真实导频估计**（基站只能从带噪声与邻区干扰的参考信号里现场估测）。`--srs-csi` 控制“探路排班”阶段，`--dmrs-csi` 控制“收包解调”阶段。 | 想一次性测齐 4 种组合直接加 `--csi-sweep`；只想单独跑某一种就分别指定这两个参数。 |
| `--dmrs-symbols` | `1` / `2` | 每个时隙花 **1 个还是 2 个符号**来放解调导频。`1` 符号开销更低（每 PRB 留 156 RE 传数据，同频最多 **2 部手机**共享）；`2` 符号多占一点导频资源（每 PRB 留 144 RE），但正交端口翻倍（同频最多 **4 部手机**同时发）且干扰估计样本更多。 | 经典基线用 `1`；贴近高负荷多用户高保真场景用 `2`（`high_fidelity` 预设默认 `2`）。 |
| `--ruu-mode` | `flat` / `linear` | 基站从导频残差估算外部干扰协方差 `R_uu` 时的去自信号方式。**`flat`** 假设相邻子载波信道平坦；**`linear`** 会额外扣掉频域上的线性斜坡，防止宽带频选信道把自家信号误当成干扰抑制掉。 | 经典基线用 `flat`；高保真宽带色散场景推荐 `linear`（`high_fidelity` 默认 `linear`）。 |
| `--precoding` | `svd` / `codebook` | 手机 4 天线发射时的波束赋形方式。**`svd`** 是理想连续特征预编码；**`codebook`** 是 3GPP 标准 4 端口离散码本（从标准 62 个固定档位 `TPMI` 里挑选，并可配合 `--codebook-subset` 与 `--full-power-mode mode1` 模拟真实商用手机的天线相干能力与单功放限幅）。 | 理论基线选 `svd`；模拟现网商用终端选 `codebook`（`high_fidelity` 默认 `codebook` + `partialAndNonCoherent` + `mode1`）。 |
| `--only-full` / `--no-only-full` | 布尔开关（默认开启） | 业务流量模型：**`--only-full`** 只跑“满队列（Full-Buffer）”业务，假设每部手机始终有数据可发，用来评估极限容量；**`--no-only-full`** 会额外再跑一套“突发文件上传（3GPP FTP3）”业务。 | 吞吐量基准保持默认即可；需对比突发业务体验时传 `--no-only-full`，或直接运行 [`tools/run_r19_ftp3_study.py`](../tools/run_r19_ftp3_study.py) 评估多组典型 FTP3 负载并导出文件 UPT / 时延 CDF。 |
| `--device` / `--workers` / `--parallel-backend` | 设备与并发参数 | 控制在哪里算、同时跑几路：`--device auto` 自动选用 GPU 或 CPU；`--workers 1..4` 控制并发路数；`--parallel-backend auto` 会按设备自动选择多进程或多线程后端。 | 单次小实验保持默认；跑多种子或 `--csi-sweep` 时按机器资源设 `--workers 2..4`。 |
| `--resume` / `--report-only` | 缓存与出图开关 | `--resume`（默认开启）会自动校验并复用已完成的种子结果；`--report-only` 不重新仿真，只根据输出目录里已有的数据重新生成图表、CSV 和 Markdown 报告。 | 长实验保持默认 `--resume`；改了报告样式或只需补出图时用 `--report-only`。 |

---

## 3. 内置预设对照表

不传 `--preset` 时，程序默认以 `SimulationConfig()` 为起点；传入 `--preset <名称>` 后，会先加载整套预设，再用你命令行里额外指定的参数覆盖个别字段。

| 预设名 | 种子数（范围） | 每扇区 UE（全网总数） | 预热 / 测量时隙 | 场景与业务 | 核心物理层配置 | 功控 `(P0, α)` · 选秩 | 适用场景 |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- | :--- |
| `smoke` | `1` (`42`) | `2` (`42`) | `10 / 20` | 纯室外 3/30 km/h · Full-Buffer | `mu_irc=True`, `pilot_ls`, `nr_ls`, `dmrs=1`, `svd`, `flat` | `(-96, 0.8)` · `capacity` | 安装后快速确认环境可运行 |
| `quick` | `2` (`42..43`) | `4` (`84`) | `200 / 400` | 纯室外 3/30 km/h · Full-Buffer | `mu_irc=True`, `pilot_ls`, `nr_ls`, `dmrs=1`, `svd`, `flat` | `(-96, 0.8)` · `capacity` | 调参后快速查看 4 模式趋势 |
| `outdoor_4mode` | `10` (`42..51`) | `10` (`210`) | `8000 / 8000` | 纯室外 3/30 km/h · Full-Buffer | `mu_irc=True`, `pilot_ls`, `nr_ls`, `dmrs=1`, `svd`, `flat` | `(-96, 0.8)` · `capacity` | 完整 10 种子经典 SVD 基准 |
| `high_fidelity` | `2` (`42..43`) | `10` (`210`) | `8000 / 8000` | 纯室外 3/30 km/h · Full-Buffer | `dmrs=2 (144 RE)`, `ruu=linear`, `codebook (partialAndNonCoherent/mode1)` | `(-96, 0.8)` · `capacity` | 高保真对照（双符号 FD-OCC + 线性 `R_uu` + 3GPP 码本；正式跑可加 `--seeds 10`） |
| `mixed_210ue` | `10` (`42..51`) | `10` (`210`) | `800 / 5000` | 80% 室内 / 20% 室外 · FB + FTP3 | `mu_irc=False`, `fixed_nmse`, `nr_ls`, `single_user` (`rce/ice`) | `(-102, 0.9)` · `headroom` | 室内外混合 + 突发文件（FTP3）单用户对照 |

> 补充细节：`smoke` 与 `mixed_210ue` 默认关闭诊断轨迹窗口与最低速率探针门控（`trace_slots=0`, `floor_probe_ms=None`）；`quick`、`outdoor_4mode` 与 `high_fidelity` 默认开启 `floor_probe_ms=400.0`，诊断窗口分别为 `200` / `2000` / `2000` 时隙。

---

## 4. 完整 CLI 参数手册（49 项）

下面 5 张表收录了 [`sls/api.py`](../sls/api.py) `build_arg_parser()` 定义的全部 **49 个**命令行开关（含 `--flag` / `--no-flag` 成对布尔开关）。括号中标注了未选预设时 `SimulationConfig` 的默认值。

### 4.1 预设与扫描模式（5 项）

| 参数 | 类型 / 可选值 | 说明 |
| :--- | :--- | :--- |
| `--preset` | `{smoke, quick, outdoor_4mode, high_fidelity, mixed_210ue}` | 选用哪一套内置预设作为起点（默认 `None`，使用 `SimulationConfig()` 默认值） |
| `--list-presets` | 开关 | 打印全部内置预设的参数摘要后直接退出 |
| `--csi-sweep` | 开关 | 在完全相同的物理信道撒点上一次性跑完 4 种 `(SRS ICE/RCE) × (DMRS ICE/RCE)` 组合并生成对照报告 |
| `--srs-csi` | `{ice, rce}` | 单模式下探路（SRS）使用理想信道还是真实估计（默认 `rce`） |
| `--dmrs-csi` | `{ice, rce}` | 单模式下解调（DMRS）使用理想信道还是真实估计（默认 `rce`） |

### 4.2 物理模型与接收机（12 项）

| 参数 | 类型 / 可选值 | 说明 |
| :--- | :--- | :--- |
| `--srs-model` | `{pilot_ls, fixed_nmse}` | SRS 估计模型：TS 38.211 物理导频估计含邻区污染（默认 `pilot_ls`），或固定 `-15 dB` 误差抽象（`fixed_nmse`） |
| `--dmrs-model` | `{nr_ls, legacy_ls}` | DMRS 估计模型：TS 38.211 Type-1 真实导频估计（默认 `nr_ls`），或旧版高斯投影近似（`legacy_ls`） |
| `--dmrs-symbols` | `{1, 2}` | 前置 Type-1 DMRS 符号数：`1`（默认，156 RE/PRB，最多 2 UE 配对）或 `2`（144 RE/PRB，FD-OCC 最多 4 UE 共享） |
| `--precoding` | `{svd, codebook}` | 手机发射预编码：宽带连续 SVD 特征基（默认 `svd`）或 3GPP TS 38.211 4 端口 TPMI 离散码本（`codebook`） |
| `--codebook-subset` | `{fullyAndPartialAndNonCoherent, partialAndNonCoherent, nonCoherent}` | TS 38.331 手机天线相干能力子集（默认全集；设为非默认值须配合 `--precoding codebook`） |
| `--full-power-mode` | `{full, mode1}` | TS 38.213 §7.1.1 功放限幅模式：`full`（默认，理想总功率）或 `mode1`（$`\rho/4`$ 单功放限幅，须同时配合 `--precoding codebook` 与非全相干子集 `nonCoherent` 或 `partialAndNonCoherent`） |
| `--ruu-mode` | `{flat, linear}` | 干扰协方差估计零空间：`flat`（默认，平坦模型，`24×sym` 自由度）或 `linear`（消除频域线性斜坡，`12×sym` 自由度，抑制宽带色散泄漏） |
| `--mu-irc` / `--no-mu-irc` | 布尔开关（默认开启） | 开启或关闭 16 维波束域联合 MMSE-IRC 接收机与同扇区多用户复用 |
| `--mu-prediction` | `{receiver, single_user}` | 调度前 SINR 预测方式：接收机匹配多用户联合预测含因果 `R_uu` 与多普勒老化（默认 `receiver`），或旧版单用户预测（`single_user`） |
| `--rank-policy` | `{capacity, goodput, headroom}` | 空间流数（Rank 1–4）选择策略（默认 `capacity`；开启 `--mu-irc` 时必须为 `capacity`） |
| `--channel-model` | `{exact, four-group}` | 精确逐路径多普勒信道 `R19ExactChannel`（默认 `exact`），或非服务路径 4 组多普勒聚类近似（`four-group`） |

### 4.3 调度、准入与场景（14 项）

| 参数 | 类型 / 可选值 | 说明 |
| :--- | :--- | :--- |
| `--pf-admission` / `--no-pf-admission` | 布尔开关（默认开启） | 开启或关闭调度前的候选 MCS 准入过滤（避免给信道极差的候选白白分配资源） |
| `--rank1-rescue` / `--no-rank1-rescue` | 布尔开关（默认开启） | 开启或关闭弱信号单流抢救机制（多流发不动时回退到 1 层保连通；依赖 `--pf-admission`） |
| `--outdoor-only` / `--no-outdoor-only` | 布尔开关（默认开启） | 纯室外无穿墙损耗场景（`True`），或 80% 室内 / 20% 室外混合场景（`False`） |
| `--outdoor-mixed-speeds` / `--no-outdoor-mixed-speeds` | 布尔开关（默认开启） | 纯室外场景下是否按 80% 步行 `3 km/h` + 20% 车速 `30 km/h` 混合分配移动速度 |
| `--only-full` / `--no-only-full` | 布尔开关（默认开启） | 仅运行 Full-Buffer 满队列业务（`True`），或同时运行 Full-Buffer + 3GPP FTP3 突发文件业务（`False`） |
| `--min-mcs` | `{0, 3}` | 允许调度使用的最低 NR Table 1 编码速率档位（默认 `0`，覆盖 `0–28` 全部档位） |
| `--floor-probe-ms` | float | 防止边缘手机长期饿死的最低速率探针周期，单位毫秒（默认 `400.0`） |
| `--no-floor-probe` | 开关 | 关闭探针周期门控（不可与 `--floor-probe-ms` 同时传入） |
| `--trace-slots` | int | 诊断轨迹记录的时隙长度（默认 `2000`，传 `0` 关闭；非零时与 `warmup_slots` 均须为 `5` 的倍数） |

### 4.4 规模、随机种子与功控（10 项）

| 参数 | 类型 / 可选值 | 说明 |
| :--- | :--- | :--- |
| `--num-rx-ant` | int | 每扇区接收端口数。可选 `32`、`64`、`128`、`256`，默认 `256`。详见[阵面定义](physical_models.md)。 |
| `--users-per-sector` | int | 每个扇区的平均手机数（默认 `10`，21 扇区全网总手机数 = `21 × users_per_sector`） |
| `--first-seed` | int | 起始随机种子编号（`uint64` 非负整数，默认 `42`） |
| `--seeds` | int | 连续仿真的独立随机种子个数（`>= 1`，默认 `1`） |
| `--warmup-slots` | int | 正式统计前的预热时隙数（`>= 0`，1 slot = `0.5 ms`，默认 `8000`） |
| `--measure-slots` | int | 正式统计吞吐量的测量时隙数（`>= 1`，对应 `SimulationConfig.measurement_slots`，默认 `8000`） |
| `--p0-dbm` | float | 上行开环功率控制目标接收功率 $`P_0`$，单位 dBm（默认 `-96.0`） |
| `--alpha` | float | 开环路径损耗补偿系数 $`\alpha`$（默认 `0.8`） |
| `--max-power-dbm` | float | 手机最大总发射功率上限 $`P_{\max}`$，单位 dBm（默认 `17.0`） |
| `--noise-figure-db` | float | 基站接收机噪声系数 NF，单位 dB（默认 `5.0`） |

### 4.5 设备、并发、输出与断点续跑（8 项）

| 参数 | 类型 / 可选值 | 说明 |
| :--- | :--- | :--- |
| `--device` | str | 计算设备：`auto`（默认，有 CUDA 时选 `cuda:0`，否则选 `cpu`）、`cpu`、`cuda` 或 `cuda:<编号>` |
| `--workers` | int (`1..4`) | `--csi-sweep` 或多种子运行时的并发路数（默认 `1`，可按本地硬件设为 `2..4`） |
| `--parallel-backend` | `{auto, process, thread}` | `--workers > 1` 时的并发后端：`auto`（默认，CUDA 用多进程、CPU 用多线程）、`process` 或 `thread` |
| `--torch-threads` | int (`>= 1`) | 手动指定每个 worker 的 PyTorch CPU 线程数（默认 `None`，程序自动分配） |
| `--output` | path | 结果保存目录；不传时自动在 `results/` 下按预设与模式命名 |
| `--resume` / `--no-resume` | 布尔开关（默认开启） | 自动复用输出目录里通过完整性校验的 `seeds/seed_<N>.json`（切换 `--workers` 或 `--parallel-backend` 后缓存仍兼容） |
| `--report-only` | 开关 | 不运行仿真，仅从 `--output` 已有的种子 JSON 重新生成图表、CSV、JSON 与 Markdown 报告（必须配合 `--output`） |

> [!TIP]
> **CLI 自动联动保护**（详见 [`sls/api.py`](../sls/api.py) `cli_main`）：命令行遇到以下覆写时会自动对齐关联开关，减少手动配置出错：
> - 显式传 `--channel-model four-group` 且未指定 `--mu-irc`/`--srs-model` → 自动退回单用户 `mu_irc=False` 与 `fixed_nmse`（并联动重置 `single_user` / `flat` / `dmrs_symbols=1`）；
> - 显式传 `--no-pf-admission`、`--no-rank1-rescue`、`--dmrs-model legacy_ls` 或 `--rank-policy goodput|headroom` 且未指定冲突的依赖开关 → 自动联动关闭不兼容的 `rank1_rescue` / `mu_irc`（并对齐 `single_user` / `flat` / `dmrs_symbols=1`）；
> - 显式传 `--no-mu-irc` 且未指定 `--mu-prediction`/`--ruu-mode`/`--dmrs-symbols` → 自动设为 `single_user` / `flat` / `1`；
> - 显式传 `--srs-model fixed_nmse`（或 `--mu-prediction single_user`）且未指定关联开关 → 自动对齐 `mu_prediction=single_user` 与 `dmrs_symbols=1`；
> - 显式传 `--precoding svd`（或 `--codebook-subset fullyAndPartialAndNonCoherent` 且未指定 `--full-power-mode`） → 自动重置关联码本子集 / `full_power_mode=full`；显式传非全相干 `--codebook-subset` 且未指定 `--precoding` → 自动切换 `precoding=codebook`；
> - 显式传 `--no-outdoor-only` 且未指定 `--outdoor-mixed-speeds` → 自动设为 `False`。

---

## 5. Python 编程接口

> **源码位置**：[`sls/__init__.py`](../sls/__init__.py) · [`sls/api.py`](../sls/api.py) · [`sls/reporting.py`](../sls/reporting.py) · [`sls/engine.py`](../sls/engine.py)

直接在 Python 中 `from sls import ...` 即可调用配置、单工况/四工况仿真、统计分析、图表导出以及 3GPP 码本工具。

### 5.1 `SimulationConfig` 配置类与校验规则

`SimulationConfig` 是不可变配置对象（`@dataclass(frozen=True)`），提供以下常用属性与方法：
- `cfg.num_rx_ant` 指定每扇区接收端口数，例如 `preset_config("smoke", num_rx_ant=64)`。
- `cfg.only_full -> bool`：是否仅运行 `("full_buffer",)`；
- `cfg.seed_range -> range`：待仿真的连续种子区间；
- `cfg.probe_slots -> int | None`：将 `floor_probe_ms` 按 $`\lceil \text{floor\_probe\_ms} / 0.5 \rceil`$ 换算为时隙数；
- `cfg.network_config() -> SimConfig`：生成底层网络常量结构体（按 `dmrs_symbols` 自动计算 `re_per_prb = 12 × (14 - dmrs_symbols)`）。

> [!IMPORTANT]
> **`SimulationConfig.__post_init__` 强校验规则**（防止拼接不兼容的物理模型）：
> - `device` 自动经 `resolve_device()` 规范化（`auto` → `cuda:0`/`cpu`；裸 `cuda` → `cuda:0`；支持 `cpu` 与 `cuda:<int>`）；
> - `traffic_modes` 只能为 `("full_buffer",)` 或 `("full_buffer", "ftp3")`（通过 `preset_config()` 时也支持 `only_full=bool` 快捷参数）；
> - `outdoor_mixed_speeds=True` 要求 `outdoor_only=True`；`rank1_rescue=True` 要求 `pf_admission=True`；
> - `srs_model="pilot_ls"` 要求 `channel_model="exact"`；
> - `mu_irc=True` 要求 `channel_model="exact"`、`dmrs_model="nr_ls"`、`rank_policy="capacity"`、`pf_admission=True`、`rank1_rescue=True`；
> - `mu_prediction="receiver"` 要求 `mu_irc=True` 且 `srs_model="pilot_ls"`；
> - `dmrs_symbols=2` 要求 `mu_prediction="receiver"`；
> - 非默认的 `codebook_subset` 或 `full_power_mode` 要求 `precoding="codebook"`；其中 `mode1` 仅支持 `partialAndNonCoherent` 或 `nonCoherent` 两种非全相干子集（拒绝默认的 `fullyAndPartialAndNonCoherent`）。
> - `ruu_mode="linear"` 要求 `mu_irc=True`；
> - `trace_slots > 0` 时，`trace_slots` 和 `warmup_slots` 均须为 TDD 周期 `5` 的整数倍。

<details>
<summary>展开查看 <code>SimulationConfig</code> 全部 32 个字段与默认值</summary>

| 字段 | 默认值 | 字段 | 默认值 |
| :--- | :--- | :--- | :--- |
| `first_seed` | `42` | `outdoor_only` | `True` |
| `seeds` | `1` | `outdoor_mixed_speeds` | `True` |
| `warmup_slots` | `8000` | `srs_csi` | `"rce"` |
| `measurement_slots` | `8000` | `dmrs_csi` | `"rce"` |
| `device` | `"auto"` | `srs_model` | `"pilot_ls"` |
| `channel_model` | `"exact"` | `dmrs_model` | `"nr_ls"` |
| `users_per_sector` | `10` | `mu_irc` | `True` |
| `p0_dbm` | `-96.0` | `mu_prediction` | `"receiver"` |
| `alpha` | `0.8` | `pf_admission` | `True` |
| `max_power_dbm` | `17.0` | `rank1_rescue` | `True` |
| `noise_figure_db` | `5.0` | `min_mcs` | `0` |
| `rank_policy` | `"capacity"` | `floor_probe_ms` | `400.0` |
| `traffic_modes` | `("full_buffer",)` | `trace_slots` | `2000` |
| `dmrs_symbols` | `1` | `precoding` | `"svd"` |
| `codebook_subset` | `"fullyAndPartialAndNonCoherent"` | `full_power_mode` | `"full"` |
| `ruu_mode` | `"flat"` | `num_rx_ant` | `256` |

</details>

### 5.2 顶层公开导出清单（36 个符号）

| 函数 / 对象 | 所在模块 | 用途与返回值 |
| :--- | :--- | :--- |
| `PRESETS` / `preset_config(name, **overrides)` | [`sls/api.py`](../sls/api.py) | 基于内置预设创建 `SimulationConfig`，可按字段名覆写，也接受 `only_full=bool` 快捷参数 |
| `resolve_device(device)` | [`sls/api.py`](../sls/api.py) | 规范化 `auto` / `cpu` / `cuda` / `cuda:<idx>` 设备字符串 |
| `run_simulation(config, output_dir=None, *, resume=True, generate_report=True, verbose=True, workers=1, torch_threads=None, parallel_backend="auto")` | [`sls/api.py`](../sls/api.py) | 运行单一 `(srs_csi, dmrs_csi)` 工况；`output_dir=None` 时纯内存运行不写盘（双业务同样附加 `summary["ftp3"]`）；返回 `{"configuration", "records", "summary", ["output_dir"]}` |
| `run_csi_sweep(config, output_dir, *, resume=True, generate_report=True, verbose=True, workers=1, torch_threads=None, parallel_backend="auto")` | [`sls/api.py`](../sls/api.py) | 在相同物理撒点上运行全 4 种 CSI 组合并生成 4 个子目录和总对照报告；返回 `{"output_dir", "modes", "records", "summary"}` |
| `cli_main(argv=None)` | [`sls/api.py`](../sls/api.py) | 在 Python 代码中调用完整命令行入口，正常结束返回 `0` |
| `summarize_single_run(rows, *, traffic="full_buffer", config=None)` | [`sls/reporting.py`](../sls/reporting.py) | 从种子列表汇总 UE 分位数、均值、系统吞吐、零速率比例、初传/总 BLER、秩占比、分速度统计及 MU/SRS/Oracle 诊断 |
| `summarize_csi_sweep(output_dir, *, traffic="full_buffer")` | [`sls/reporting.py`](../sls/reporting.py) | 核验 4 个子目录的 `drop_fingerprint_sha256` 与种子一致性，返回 `(summary_dict, curves_dict)` |
| `save_single_report(output_dir, rows=None, *, traffic="full_buffer")` | [`sls/reporting.py`](../sls/reporting.py) | 生成单模式 `ue_thp_cdf.png`、`ue_thp_ecdf.csv`、`summary.json`、`README.md` 并自动执行 `verify_saved_ecdf` |
| `save_csi_report(output_dir, *, traffic="full_buffer")` | [`sls/reporting.py`](../sls/reporting.py) | 生成 4 条件总对照图、CSV、JSON（含 4,000 次配对自助法 95% 置信区间）与 Markdown 摘要 |
| `paired_bootstrap_change` / `srs_quantile_changes` | [`sls/reporting.py`](../sls/reporting.py) | 计算任意种子数（`>= 1`）下的成对吞吐量 / 分位数变化及 95% 置信区间 |
| `load_seed_records` / `read_seed` / `verify_saved_ecdf` / `seed_payload_sha256` | [`sls/reporting.py`](../sls/reporting.py) | 种子读取、SHA-256 完整性校验以及 ECDF CSV 逐阶梯精度复核（容差 `1e-12`） |
| `CSI_MODES` / `case_name` / `step_points` / `ecdf_quantiles` / `parameter_text` / `power_signature` | [`sls/reporting.py`](../sls/reporting.py) | 模式命名、阶梯 ECDF 计算与规范化参数签名工具 |
| `simulate` / `draw_channel` / `drop_fingerprint` / `simulation_hash` / `TrafficCase` / `BANDS` / `FREQUENCIES` / `NETWORK` / `SimConfig` | [`sls/engine.py`](../sls/engine.py) / [`sls/config.py`](../sls/config.py) | 底层单种子仿真引擎、信道撒点、物理撒点指纹与源码版本哈希 |
| `CODEBOOK_SUBSETS` / `FULL_POWER_MODES` / `codebook_matrices` / `select_tpmi` | [`sls/r19_ul_codebook.py`](../sls/r19_ul_codebook.py) | 3GPP TS 38.211 4 端口 62 档上行码本查询与宽带最优 TPMI 选择器 |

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

    # 2. 4 工况成对 CSI 扫描（workers > 1 采用 spawn 多进程，所有顶层调用均应放入 if __name__ == "__main__":）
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

未指定 `--output` 时，32R、64R、128R 的目录名分别带有 `_32r`、`_64r`、`_128r`，256R 沿用原目录名。仿真配置里的 `network.num_rx_ant` 记录接收端口总数，`bs_panel` 按行、列、极化记录阵面。例如 64R 对应 `[8, 4, 2]`。更换阵面后会重新计算，汇总报告会检查各个种子的阵面是否一致。

### 6.1 跑完后文件夹里有什么？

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

### 6.2 `--resume` 断点续跑如何校验缓存？

新建实验或用相同参数续跑时，程序每完成一个种子就保存一次。中断后重跑原命令，已经校验通过的种子会直接复用。

换参数时建议指定新的 `--output`。如果仍使用已有完整实验的目录，程序会把新配置的结果暂存在同一磁盘上，等全部种子成功后再替换旧数据。中途报错会保留旧实验，并丢弃这批暂存的新结果。单模式与四组 CSI 对比必须分开保存，项目本身的 README 也不能用作报告。

生成报告时，程序会先写好图、CSV、摘要和说明，再一起更新。若文件被其他程序占用，程序会尝试恢复本次已经替换的文件。关闭占用文件的程序后，可用 `--report-only` 重新生成报告。若恢复也失败，报错信息会给出备份路径。这项保护处理运行时写入错误，无法保证突然断电时多份文件同时更新。

启用 `--resume`（默认开启）时，程序会检查以下五项。

1. **文件完整未损坏**：JSON 中没有重复字段或非有限数值，业务类型与配置一致，且 `payload_sha256` 与实时重算的 `seed_payload_sha256(record)` 一致；
2. **模式与参数完全一致**：`seed`、`srs_csi`、`dmrs_csi`、`srs_model` 与完整签名 `signature` 完全匹配；
3. **代码与依赖未改动**：`signature[0]` 中的 `simulation_sha256` 一致（自动覆盖核心 `sls/` 源码、对应 RE/PRB 校准表 `sls/data/*.json`、Sionna 内置 `PDSCH_table1.json` 及 `sionna`/`torch`/`numpy`/`scipy` 版本号）；
4. **时长、设备与人数一致**：预热/测量时长、计算设备、业务集合和总手机数一致，且通过 `summarize_single_run` 校验；
5. **四模式共享同一批物理撒点**：在 `--csi-sweep` 下，同一随机种子的 4 种模式必须具有完全相同的 64 位物理撒点指纹 `drop_fingerprint_sha256`。

> [!WARNING]
> **什么时候会自动重算而不复用旧缓存？**
> 只要修改了核心物理源码或校准表、调整了无线/功控/设备参数、升级了核心依赖库版本，或手工改过 `seed_<N>.json` 中的数据，`--resume` 都会自动放弃旧缓存并重算该种子，避免不同版本的结果混用。

### 6.3 导出文件 Schema 速查

<details>
<summary>展开查看 <code>ue_thp_ecdf.csv</code> 与 <code>summary.json</code> 完整字段列表</summary>

#### `ue_thp_ecdf.csv`

UTF-8 编码，固定 6 列：

```csv
srs_csi,dmrs_csi,ue_goodput_mbps,ues_at_or_below,ues_total,cdf
```

每次保存报告后，程序会自动运行 `verify_saved_ecdf()`，逐阶梯核对 CSV 与原始每部手机吞吐量数组（绝对容差 `1e-12`），通过核验的总阶梯数写入 `summary.json["ecdf_steps_verified"]`。

#### `summary.json`（严格 JSON，`allow_nan=False`）

- **单模式核心字段**：
  - **基础与吞吐分布**：`traffic`、`seeds`、`num_seeds`、`ues`、`ues_per_seed`、`zero_rate_ues`、`zero_rate_fraction`、`quantiles_mbps`（`p5`/`p25`/`p50`/`p75`/`p95`）、`mean_ue_mbps`、`system_mbps`、`system_mbps_per_seed`
  - **链路与重传统计**：`initial_attempts`、`initial_nacks`、`initial_bler`、`retry_attempts`、`retry_nacks`、`retry_bler`、`all_attempts`、`all_nacks`、`all_attempt_bler`、`mean_initial_mcs`、`mean_all_mcs`、`initial_rank_shares`、`all_rank_shares`
  - **分组与核验**：`speed_groups`、`per_seed`、`ecdf_steps_verified`（启用 `--no-only-full` 双业务时同时附带 `ftp3` 子摘要）
  - **可选诊断块**：`power_statistics_basis`、`power_capped_attempts`/`power_capped_fraction`、`power_target_capped_attempts`/`power_target_capped_fraction`（新版种子记录包含功率触顶统计时自动透出）；`mu_scheduling`（包含双用户口径 `simultaneous_pair_fraction`/`paired_ue_attempts`/`paired_ue_attempt_fraction`、全体多用户共享口径 `simultaneous_mu_fraction`/`shared_ue_attempts`/`shared_ue_attempt_fraction` 以及双符号 DMRS 下的 `shared_grants_by_ue_count`）、`same_grant_forecast_error`、`same_grant_oracle`、`srs_estimation`
- **4 条件扫频顶层字段**：
  - `traffic`、`seeds`、`configurations`、`cases`（映射 4 个 `srs_<mode>_dmrs_<mode>` 单模式摘要）、`paired_system_goodput_changes`、`srs_quantile_changes`、`drop_fingerprint_sha256`、`ecdf_steps_verified`（若 4 种模式均含 FTP3 且主口径为 `full_buffer`，同时内嵌 `ftp3` 对照子摘要）

</details>

---

[← 物理模型](physical_models.md) · [系统架构](architecture.md) · [返回首页](../README.md)
