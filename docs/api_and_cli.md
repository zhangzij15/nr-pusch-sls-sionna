[← 返回首页](../README.md) · [系统架构](architecture.md) · [物理模型](physical_models.md) · [性能优化](performance_guide.md) · **CLI & API**

# CLI 与 Python API 实用手册

这份手册面向日常跑实验和二次开发的读者：最前面放了**直接复制就能跑的常用命令**和**核心参数大白话解释**，后面附上**全部 5 套内置预设**、**全部 48 个命令行开关**、**Python 编程接口**与**输出文件格式说明**，所有字段与默认值均严格对齐 [`sls/api.py`](../sls/api.py)、[`sls/reporting.py`](../sls/reporting.py) 与 [`sls/engine.py`](../sls/engine.py)。

**目录**：[1. 常用命令速查表（直接复制就能跑）](#1-常用命令速查表直接复制就能跑) · [2. 核心开关白话解释表](#2-核心开关白话解释表) · [3. 内置预设（`PRESETS`）对照表](#3-内置预设presets对照表) · [4. 完整 CLI 参数分组手册（48 项）](#4-完整-cli-参数分组手册48-项) · [5. Python 高层编程接口](#5-python-高层编程接口) · [6. 输出目录、断点续跑与导出数据格式](#6-输出目录断点续跑与导出数据格式)

---

## 1. 常用命令速查表（直接复制就能跑）

安装或检出仓库后，以下三种命令行启动方式完全等价：

```bash
python run_pusch_sls.py [OPTIONS]
python -m sls [OPTIONS]
pusch-sls [OPTIONS]          # 执行 `pip install -e .` 安装后可用
```

挑你最接近的场景直接复制运行即可：

| 我想做什么 | 预计耗时参考 | 直接复制就能跑的命令 |
| :--- | :--- | :--- |
| **5 秒冒烟验收**（检查 Python / Sionna / GPU 环境是否装好） | 约 5 秒 | `python run_pusch_sls.py --preset smoke --output results/smoke_demo` |
| **1-seed 快速验证**（小网 84 UE，4 模式跑通看趋势） | 约 30 秒–2 分钟 | `python run_pusch_sls.py --preset quick --seeds 1 --csi-sweep --output results/quick_1seed` |
| **1-seed 高保真全网验证**（210 UE、双符号 DMRS + 码本，单种子快速抽查） | 约几分钟–十几分钟 | `python run_pusch_sls.py --preset high_fidelity --seeds 1 --csi-sweep --parallel-backend process --workers 2 --device cuda:0 --output results/hifi_1seed` |
| **正式 4 模式高保真多进程并行扫频**（210 UE、10 种子，8 GB 显卡推荐） | 约 2–2.5 小时 | `python run_pusch_sls.py --preset high_fidelity --seeds 10 --csi-sweep --parallel-backend process --workers 2 --device cuda:0 --output results/hifi_4mode_10seed --resume` |
| **经典 SVD 基线模式**（210 UE、10 种子、单符号 DMRS + 连续 SVD 预编码） | 约 1.5–2 小时 | `python run_pusch_sls.py --preset outdoor_4mode --csi-sweep --parallel-backend process --workers 2 --device cuda:0 --output results/outdoor_4mode_svd --resume` |
| **中断后断点续跑**（电脑休眠、关机或 Ctrl+C 后原命令续算，已完种子秒级跳过） | 仅补跑剩余种子 | `python run_pusch_sls.py --preset high_fidelity --seeds 10 --csi-sweep --parallel-backend process --workers 2 --device cuda:0 --output results/hifi_4mode_10seed --resume` |
| **单工况在纯 CPU 上试跑**（自定义目标功率 `P0`） | 视规模而定 | `python run_pusch_sls.py --preset quick --srs-csi rce --dmrs-csi rce --p0-dbm -100 --device cpu --output results/custom_p0` |
| **不重跑仿真，仅重绘图表与 Markdown 报告** | 约 1–3 秒 | `python run_pusch_sls.py --report-only --output results/hifi_4mode_10seed` |
| **查看全部内置预设及参数摘要** | 即时 | `python run_pusch_sls.py --list-presets` |

> [!TIP]
> `high_fidelity` 预设默认只跑 `2` 个种子（`42..43`），方便快速对比高保真效果；如果要跑完整 10 种子正式实验，在命令里补上 `--seeds 10` 即可。另外 `--resume` 默认就是开启的，显式写出来只是为了更醒目。

---

## 2. 核心开关白话解释表

命令行总共有 48 个开关，但平时 90% 的实验只会改下面这 7 组核心开关。先把它们用大白话看懂，再按需查阅后文的完整参数表：

| 核心开关 | 可选值 | 一句话大白话解释 | 怎么选？ |
| :--- | :--- | :--- | :--- |
| `--srs-csi` / `--dmrs-csi` | `ice` / `rce` | **`ice` = 上帝视角（理想已知信道）**，假设基站零误差知道无线信道；**`rce` = 现实视角（真实导频估计）**，基站只能从带噪声和邻区干扰的导频里去猜。`--srs-csi` 管“探路排班”阶段，`--dmrs-csi` 管“收信拆包”阶段。 | 想一次性测齐 4 种组合（`ICE/ICE`、`ICE/RCE`、`RCE/ICE`、`RCE/RCE`）直接加 `--csi-sweep`；只想单独跑某一种就分别指定。 |
| `--dmrs-symbols` | `1` / `2` | 每个时隙花 **1 个还是 2 个符号**来放解调导频。`1` 符号省开销（每 PRB 留 156 RE 传数据，同频最多 **2 部手机**共享）；`2` 符号多花一点导频位置（每 PRB 留 144 RE），但换来更多正交端口（同频最多 **4 部手机**同时发）且干扰样本翻倍。 | 经典基线选 `1`；贴近高负荷多用户高保真场景选 `2`（`high_fidelity` 预设已默认设为 `2`）。 |
| `--ruu-mode` | `flat` / `linear` | 基站从导频残差里估外部干扰 `R_uu` 时的“去自信号”方法。**`flat`** 假设相邻子载波信道是平的；**`linear`** 会额外扣掉频率上的“线性斜坡”，防止宽带频选信道把自己的信号当成干扰误杀（防“自零陷”）。 | 常规快速对比选 `flat`；高保真宽带色散场景推荐 `linear`（`high_fidelity` 默认 `linear`）。 |
| `--precoding` | `svd` / `codebook` | 手机 4 根天线发信号时的波束对准方式。**`svd`** 是理想连续赋形（像能任意角度微调的探照灯）；**`codebook`** 是 3GPP 现网标准离散码本（只能从标准规定的 62 个固定档位 `TPMI` 里挑，并可配合 `--codebook-subset` 与 `--full-power-mode mode1` 模拟真实手机硬件能力与单功放限幅）。 | 看理论上限或跑经典基线选 `svd`；模拟现网商用手机选 `codebook`（`high_fidelity` 默认 `codebook` + `partialAndNonCoherent` + `mode1`）。 |
| `--parallel-backend` | `auto` / `process` / `thread` | 开启多路并发时的底层方式：**`process`** 开多个独立系统进程，彻底绕开 Python 全局锁（GIL）吃满多核 CPU + GPU；**`thread`** 在单进程里开多线程共享同一份只读信道，更省内存；**`auto`（默认）**自动选最优——用显卡（CUDA）时自动选 `process`，用纯 CPU 时自动选 `thread`。 | 绝大多数情况保持默认 `auto` 或显式写 `process` 即可；只在内存特别紧张的纯 CPU 机器上手动选 `thread`。 |
| `--workers` | `1` .. `4` | 同时并发跑几个任务（默认 `1`）。开启后在多种子时按整颗种子分片，单种子扫频时按同 `srs_csi` 模式对分片并复用 SRS 探路缓存。 | **8 GB 显卡强烈推荐设为 `2`**（每进程只占约 1.1 GB 显存，提速接近翻倍且稳定）；16 GB 以上显卡可试 `3` 或 `4`。无论设几，最终每个手机的吞吐结果与 `--workers 1` 逐比特一致。 |
| `--only-full` / `--no-only-full` | 开关（默认开启） | 模拟手机平时怎么发数据：**`--only-full`** 只跑“满队列业务（Full-Buffer）”，假设每部手机永远有发不完的数据，用来压测系统极限容量；**`--no-only-full`** 会额外再跑一套“突发文件上传业务（3GPP FTP3）”，模拟真实用户一阵一阵传文件。 | 做吞吐量极限基准看 Full-Buffer 就够（默认开启）；需要评估真实突发业务下的时延与吞吐时传 `--no-only-full`。 |

> 想进一步了解多进程并发、显存瘦身和不同显卡的推荐搭配，请看 [性能优化通俗解读与提速指南](performance_guide.md)。

---

## 3. 内置预设（`PRESETS`）对照表

不传 `--preset` 时，程序默认以 `SimulationConfig()` 为起点；传入 `--preset <名称>` 后，会先加载整套预设，再用你命令行里额外写的参数覆盖个别字段。

| 预设名 | 种子数（范围） | 每扇区 UE（全网总数） | 预热 / 测量时隙 | 场景与业务 | 核心物理层配置 | 功控 `(P0, α)` · 选秩 | 适合什么时候用 |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- | :--- |
| `smoke` | `1` (`42`) | `2` (`42`) | `10 / 20` | 纯室外 3/30 km/h · Full-Buffer | `mu_irc=True`, `pilot_ls`, `nr_ls`, `dmrs=1`, `svd`, `flat` | `(-96, 0.8)` · `capacity` | 刚装完环境，5 秒确认能跑通 |
| `quick` | `2` (`42..43`) | `4` (`84`) | `200 / 400` | 纯室外 3/30 km/h · Full-Buffer | `mu_irc=True`, `pilot_ls`, `nr_ls`, `dmrs=1`, `svd`, `flat` | `(-96, 0.8)` · `capacity` | 改参数后快速看 4 模式大致趋势 |
| `outdoor_4mode` | `10` (`42..51`) | `10` (`210`) | `8000 / 8000` | 纯室外 3/30 km/h · Full-Buffer | `mu_irc=True`, `pilot_ls`, `nr_ls`, `dmrs=1`, `svd`, `flat` | `(-96, 0.8)` · `capacity` | 完整 10 种子经典 SVD 基线基准 |
| `high_fidelity` | `2` (`42..43`) | `10` (`210`) | `8000 / 8000` | 纯室外 3/30 km/h · Full-Buffer | `dmrs=2 (144 RE)`, `ruu=linear`, `codebook (partialAndNonCoherent/mode1)` | `(-96, 0.8)` · `capacity` | 高保真对照（双符号 FD-OCC + 线性 `R_uu` + 3GPP 码本；正式跑可加 `--seeds 10`） |
| `mixed_210ue` | `10` (`42..51`) | `10` (`210`) | `800 / 5000` | 80% 室内 / 20% 室外 · FB + FTP3 | `mu_irc=False`, `fixed_nmse`, `nr_ls`, `single_user` (`rce/ice`) | `(-102, 0.9)` · `headroom` | 室内外混合 + 突发文件（FTP3）单用户功控对比 |

> 补充细节：`smoke` 与 `mixed_210ue` 默认关闭诊断窗口和防饿死探针门控（`trace_slots=0`, `floor_probe_ms=None`）；`quick`、`outdoor_4mode` 与 `high_fidelity` 默认开启 `floor_probe_ms=400.0`，诊断窗口分别为 `200` / `2000` / `2000` 时隙。

---

## 4. 完整 CLI 参数分组手册（48 项）

下面 5 张表收录了 [`sls/api.py`](../sls/api.py) `build_arg_parser()` 定义的全部 **48 个**命令行开关（含 `--flag` / `--no-flag` 成对布尔开关）。括号里标注了未选预设时 `SimulationConfig` 的默认值。

### 4.1 预设与扫描模式（5 项）

| 参数 | 类型 / 可选值 | 说明 |
| :--- | :--- | :--- |
| `--preset` | `{smoke, quick, outdoor_4mode, high_fidelity, mixed_210ue}` | 选用哪一套内置预设作为起点（默认 `None`，使用 `SimulationConfig()` 默认值） |
| `--list-presets` | 开关 | 打印全部内置预设的参数摘要后直接退出 |
| `--csi-sweep` | 开关 | 在完全相同的手机撒点上一次性跑完 4 种 `(SRS ICE/RCE) × (DMRS ICE/RCE)` 组合并出总对照报告 |
| `--srs-csi` | `{ice, rce}` | 单模式下探路（SRS）用理想信道还是真实估计（默认 `rce`） |
| `--dmrs-csi` | `{ice, rce}` | 单模式下解调（DMRS）用理想信道还是真实估计（默认 `rce`） |

### 4.2 物理模型与接收机（12 项）

| 参数 | 类型 / 可选值 | 说明 |
| :--- | :--- | :--- |
| `--srs-model` | `{pilot_ls, fixed_nmse}` | SRS 估计模型：TS 38.211 物理导频估计含邻区污染（默认 `pilot_ls`），或固定 `-15 dB` 误差对比抽象（`fixed_nmse`） |
| `--dmrs-model` | `{nr_ls, legacy_ls}` | DMRS 估计模型：TS 38.211 Type-1 真实导频估计（默认 `nr_ls`），或旧版高斯投影近似（`legacy_ls`） |
| `--dmrs-symbols` | `{1, 2}` | 前置 Type-1 DMRS 符号数：`1`（默认，156 RE/PRB，最多 2 UE 配对）或 `2`（144 RE/PRB，FD-OCC 最多 4 UE 共享） |
| `--precoding` | `{svd, codebook}` | 手机发信预编码：宽带连续 SVD 特征基（默认 `svd`）或 3GPP TS 38.211 4 端口 TPMI 离散码本（`codebook`） |
| `--codebook-subset` | `{fullyAndPartialAndNonCoherent, partialAndNonCoherent, nonCoherent}` | TS 38.331 手机天线相干能力子集（默认全集；设为非默认值须配合 `--precoding codebook`） |
| `--full-power-mode` | `{full, mode1}` | TS 38.213 §7.1.1 功放限幅模式：`full`（默认，理想总功率）或 `mode1`（$`\rho/4`$ 单功放限幅，须配合 `--precoding codebook`） |
| `--ruu-mode` | `{flat, linear}` | 干扰协方差估计零空间：`flat`（默认，平坦模型，`24×sym` 自由度）或 `linear`（扣掉频率线性斜坡，`12×sym` 自由度，防色散自零陷） |
| `--mu-irc` / `--no-mu-irc` | 布尔开关（默认开启） | 开启或关闭 16 维波束域联合 MMSE-IRC 接收机与同扇区多用户复用 |
| `--mu-prediction` | `{receiver, single_user}` | 调度前的 SINR 预测方式：接收机匹配多用户联合预测含因果 `R_uu` 与多普勒老化（默认 `receiver`），或旧版单用户预测（`single_user`） |
| `--rank-policy` | `{capacity, goodput, headroom}` | 空间流数（Rank 1–4）选择策略（默认 `capacity`；开启 `--mu-irc` 时必须为 `capacity`） |
| `--channel-model` | `{exact, four-group}` | 精确逐路径多普勒信道 `R19ExactChannel`（默认 `exact`），或非服务路径 4 组多普勒聚类近似（`four-group`） |

### 4.3 调度、准入与场景（14 项）

| 参数 | 类型 / 可选值 | 说明 |
| :--- | :--- | :--- |
| `--pf-admission` / `--no-pf-admission` | 布尔开关（默认开启） | 开启或关闭调度前的候选 MCS 准入过滤（防止给信号过差的候选白白分配资源） |
| `--rank1-rescue` / `--no-rank1-rescue` | 布尔开关（默认开启） | 开启或关闭弱信号单流抢救机制（多流发不动时降到 1 层保连接；依赖 `--pf-admission`） |
| `--outdoor-only` / `--no-outdoor-only` | 布尔开关（默认开启） | 纯室外无穿墙损耗场景（`True`），或 80% 室内 / 20% 室外混合场景（`False`） |
| `--outdoor-mixed-speeds` / `--no-outdoor-mixed-speeds` | 布尔开关（默认开启） | 纯室外场景下是否按 80% 步行 `3 km/h` + 20% 车速 `30 km/h` 混合分配速度 |
| `--only-full` / `--no-only-full` | 布尔开关（默认开启） | 只跑 Full-Buffer 满队列业务（`True`），或同时跑 Full-Buffer + 3GPP FTP3 突发文件业务（`False`） |
| `--min-mcs` | `{0, 3}` | 允许调度使用的最低 NR Table 1 编码速率档位（默认 `0`，覆盖全范围 `0–28`） |
| `--floor-probe-ms` | float | 防边缘手机饿死的最低速率兜底探针周期，单位毫秒（默认 `400.0`） |
| `--no-floor-probe` | 开关 | 关闭兜底探针周期门控（不能与 `--floor-probe-ms` 同时传入） |
| `--trace-slots` | int | 诊断黑匣子记录的时隙长度（默认 `2000`，传 `0` 关闭；非零时与 `warmup_slots` 都必须是 `5` 的倍数） |

### 4.4 规模、随机种子与功控（9 项）

| 参数 | 类型 / 可选值 | 说明 |
| :--- | :--- | :--- |
| `--users-per-sector` | int | 每个扇区的平均手机数（默认 `10`，21 扇区全网总手机数 = `21 × users_per_sector`） |
| `--first-seed` | int | 第一个随机种子编号（`uint64` 非负整数，默认 `42`） |
| `--seeds` | int | 连续仿真的独立随机种子个数（`>= 1`，默认 `1`） |
| `--warmup-slots` | int | 正式统计前的预热时隙数（`>= 0`，1 slot = `0.5 ms`，默认 `8000`） |
| `--measure-slots` | int | 正式统计吞吐量的测量时隙数（`>= 1`，对应 `SimulationConfig.measurement_slots`，默认 `8000`） |
| `--p0-dbm` | float | 手机开环功率控制的目标接收功率 $`P_0`$，单位 dBm（默认 `-96.0`） |
| `--alpha` | float | 开环路径损耗补偿系数 $`\alpha`$（默认 `0.8`） |
| `--max-power-dbm` | float | 手机最大总发射功率上限 $`P_{\max}`$，单位 dBm（默认 `17.0`） |
| `--noise-figure-db` | float | 基站接收机噪声系数 NF，单位 dB（默认 `5.0`） |

### 4.5 设备、并发、输出与断点续跑（8 项）

| 参数 | 类型 / 可选值 | 说明 |
| :--- | :--- | :--- |
| `--device` | str | 计算设备：`auto`（默认，有 CUDA 自动选 `cuda:0`，否则选 `cpu`）、`cpu`、`cuda` 或 `cuda:<编号>` |
| `--workers` | int (`1..4`) | `--csi-sweep` 或多种子运行时的并发路数（默认 `1`；8 GB 显卡推荐 `2`，结果与 `--workers 1` 逐比特一致） |
| `--parallel-backend` | `{auto, process, thread}` | `--workers > 1` 时的并发后端：`auto`（默认，CUDA 自动用 `spawn` 多进程、CPU 自动用共享信道多线程）、`process`（独立进程混合分片）或 `thread`（共享只读信道多线程） |
| `--torch-threads` | int (`>= 1`) | 手动指定每个 worker 的 PyTorch CPU 线程数（默认 `None` 自动调优：串行 `min(3, CPU数)`、多线程 `4`、多进程每进程 `clamp(CPU数 // (2 × workers), 2, 4)`） |
| `--output` | path | 结果保存目录；不传时自动在 `results/` 下按预设和模式命名 |
| `--resume` / `--no-resume` | 布尔开关（默认开启） | 自动复用输出目录里通过哈希和指纹核验的 `seeds/seed_<N>.json`（切换 `--workers` 或 `--parallel-backend` 后缓存仍 100% 互通） |
| `--report-only` | 开关 | 不跑仿真，只从 `--output` 已有的种子 JSON 重新画图、导出 CSV/JSON 和 Markdown 报告（必须配合 `--output`） |

> [!TIP]
> **CLI 自动联动保护**（详见 [`sls/api.py`](../sls/api.py) `cli_main`）：为了省去手动配齐一堆关联开关的麻烦，命令行遇到以下覆写会自动帮你对齐依赖项：
> - 显式传 `--no-mu-irc` 且没指定 `--mu-prediction`/`--ruu-mode`/`--dmrs-symbols` → 自动设为 `single_user` / `flat` / `1`；
> - 显式传 `--srs-model fixed_nmse` 且没指定 `--mu-prediction`/`--dmrs-symbols` → 自动设为 `single_user` / `1`；
> - 显式传 `--precoding svd` 且没指定 `--codebook-subset`/`--full-power-mode` → 自动重置为默认全集与 `full`；
> - 显式传 `--no-outdoor-only` 且没指定 `--outdoor-mixed-speeds` → 自动设为 `False`。

---

## 5. Python 高层编程接口

> **源码位置**：[`sls/__init__.py`](../sls/__init__.py) · [`sls/api.py`](../sls/api.py) · [`sls/reporting.py`](../sls/reporting.py) · [`sls/engine.py`](../sls/engine.py)

直接在 Python 里 `from sls import ...` 就能调用所有核心配置、并发执行、统计绘图和 3GPP 码本工具。

### 5.1 `SimulationConfig` 配置类与合法性约束

`SimulationConfig` 是不可变配置对象（`@dataclass(frozen=True)`），内置了常用属性与辅助方法：
- `cfg.only_full -> bool`：是否只跑 `("full_buffer",)`；
- `cfg.seed_range -> range`：待运行的连续种子区间；
- `cfg.probe_slots -> int | None`：把 `floor_probe_ms` 按 $`\lceil \text{floor\_probe\_ms} / 0.5 \rceil`$ 换算成时隙数；
- `cfg.network_config() -> SimConfig`：生成底层网络常量结构体（自动按 `dmrs_symbols` 算好 `re_per_prb = 12 × (14 - dmrs_symbols)`）。

> [!IMPORTANT]
> **`SimulationConfig.__post_init__` 强校验规则**（防止把不兼容的物理模型拼在一起）：
> - `device` 自动经 `resolve_device()` 规范化（`auto` → `cuda:0`/`cpu`；裸 `cuda` → `cuda:0`；支持 `cpu` 与 `cuda:<int>`）；
> - `traffic_modes` 只能是 `("full_buffer",)` 或 `("full_buffer", "ftp3")`（用 `preset_config()` 时也可传 `only_full=bool` 快捷别名）；
> - `outdoor_mixed_speeds=True` 要求 `outdoor_only=True`；`rank1_rescue=True` 要求 `pf_admission=True`；
> - `srs_model="pilot_ls"` 要求 `channel_model="exact"`；
> - `mu_irc=True` 要求 `channel_model="exact"`、`dmrs_model="nr_ls"`、`rank_policy="capacity"`、`pf_admission=True`、`rank1_rescue=True`；
> - `mu_prediction="receiver"` 要求 `mu_irc=True` 且 `srs_model="pilot_ls"`；
> - `dmrs_symbols=2` 要求 `mu_prediction="receiver"`；
> - 非默认的 `codebook_subset` 或 `full_power_mode` 要求 `precoding="codebook"`；
> - `ruu_mode="linear"` 要求 `mu_irc=True`；
> - `trace_slots > 0` 时，`trace_slots` 和 `warmup_slots` 都必须是 TDD 周期 `5` 的整数倍。

<details>
<summary>展开查看 <code>SimulationConfig</code> 全部 31 个字段与默认值</summary>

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
| `ruu_mode` | `"flat"` | | |

</details>

### 5.2 常用函数与顶层导出清单

| 函数 / 对象 | 所在模块 | 用途与返回值 |
| :--- | :--- | :--- |
| `PRESETS` / `preset_config(name, **overrides)` | [`sls/api.py`](../sls/api.py) | 基于内置预设创建 `SimulationConfig`，可按字段名覆写，也接受 `only_full=bool` 快捷参数 |
| `resolve_device(device)` | [`sls/api.py`](../sls/api.py) | 规范化 `auto` / `cpu` / `cuda` / `cuda:<idx>` 设备字符串 |
| `run_simulation(config, output_dir=None, *, resume=True, generate_report=True, verbose=True, workers=1, torch_threads=None, parallel_backend="auto")` | [`sls/api.py`](../sls/api.py) | 跑单一 `(srs_csi, dmrs_csi)` 工况；`output_dir=None` 时纯内存运行不写盘（双业务同样附加 `summary["ftp3"]`）；返回 `{"configuration", "records", "summary", ["output_dir"]}` |
| `run_csi_sweep(config, output_dir, *, resume=True, generate_report=True, verbose=True, workers=1, torch_threads=None, parallel_backend="auto")` | [`sls/api.py`](../sls/api.py) | 在相同物理撒点上跑全 4 种 CSI 组合（支持多进程/多线程并发且逐比特一致）并生成 4 个子目录和总报告；返回 `{"output_dir", "modes", "records", "summary"}` |
| `cli_main(argv=None)` | [`sls/api.py`](../sls/api.py) | 在代码里直接调用完整命令行入口，正常结束返回 `0` |
| `summarize_single_run(rows, *, traffic="full_buffer", config=None)` | [`sls/reporting.py`](../sls/reporting.py) | 从种子列表汇总 UE 分位数、均值、系统吞吐、零速率比例、初传/总 BLER、秩占比、分速度统计及 MU/SRS/Oracle 诊断 |
| `summarize_csi_sweep(output_dir, *, traffic="full_buffer")` | [`sls/reporting.py`](../sls/reporting.py) | 核验 4 个子目录的 `drop_fingerprint_sha256` 与种子一致性，返回 `(summary_dict, curves_dict)` |
| `save_single_report(output_dir, rows=None, *, traffic="full_buffer")` | [`sls/reporting.py`](../sls/reporting.py) | 生成单模式 `ue_thp_cdf.png`、`ue_thp_ecdf.csv`、`summary.json`、`README.md` 并自动跑 `verify_saved_ecdf` |
| `save_csi_report(output_dir, *, traffic="full_buffer")` | [`sls/reporting.py`](../sls/reporting.py) | 生成 4 条件总对照图、CSV、JSON（含 4,000 次配对自助法 95% 置信区间）与 Markdown 摘要 |
| `paired_bootstrap_change` / `srs_quantile_changes` | [`sls/reporting.py`](../sls/reporting.py) | 计算任意种子数（`>= 1`）下的成对吞吐量 / 分位数变化及 95% 置信区间 |
| `load_seed_records` / `read_seed` / `verify_saved_ecdf` / `seed_payload_sha256` | [`sls/reporting.py`](../sls/reporting.py) | 种子读取、SHA-256 完整性校验以及 ECDF CSV 逐阶梯精度复核（容差 `1e-12`） |
| `CSI_MODES` / `case_name` / `step_points` / `ecdf_quantiles` / `parameter_text` / `power_signature` | [`sls/reporting.py`](../sls/reporting.py) | 模式命名、阶梯 ECDF 计算与规范化参数签名工具 |
| `simulate` / `draw_channel` / `drop_fingerprint` / `simulation_hash` / `TrafficCase` / `BANDS` / `FREQUENCIES` / `NETWORK` / `SimConfig` | [`sls/engine.py`](../sls/engine.py) / [`sls/config.py`](../sls/config.py) | 底层单种子引擎、信道撒点、物理撒点指纹与源码版本哈希 |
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

# 1. 纯内存快速冒烟（不写磁盘，适合单元测试或验证新想法）
cfg = preset_config("smoke", srs_csi="rce", dmrs_csi="rce", device="auto")
res = run_simulation(cfg, output_dir=None, verbose=False)
print("UE P50 (Mbps):", res["summary"]["quantiles_mbps"]["p50"])
print("System (Mbps):", res["summary"]["system_mbps"])

# 2. 双进程并行跑 4 条件高保真 CSI 扫频（注意：Windows 下多进程请放进 if __name__ == "__main__":）
if __name__ == "__main__":
    sweep_cfg = preset_config("high_fidelity", seeds=2, device="auto")
    sweep_res = run_csi_sweep(
        sweep_cfg,
        output_dir="results/hifi_sweep_demo",
        resume=True,
        workers=2,
        parallel_backend="process",
    )
    for item in sweep_res["summary"]["paired_system_goodput_changes"]:
        print(f"{item['reference']} -> {item['variant']}: {item['change']:+.2%}")

    # 3. 事后读取已跑完的种子做二次统计
    rows = load_seed_records("results/hifi_sweep_demo/srs_rce_dmrs_rce")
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

### 6.1 跑完后文件夹里有什么？

**单模式运行（`run_simulation`）**：

```text
<output_dir>/
├── configuration.json       # 本次完整运行参数、代码指纹 simulation_sha256 与签名前缀
├── seeds/
│   ├── seed_42.json         # 单种子原子落盘结果（含 payload_sha256 与物理撒点指纹）
│   └── ...
├── summary.json             # 汇总统计指标（严格 JSON，绝不含 NaN/Infinity）
├── ue_thp_ecdf.csv          # 精确阶梯 ECDF 数据表（可直接导入 Excel / Python 绘图）
├── ue_thp_cdf.png           # 200 DPI 手机吞吐量 CDF 曲线图
└── README.md                # 自动生成的中文/英文指标汇总小报告
```

**4 条件成对扫频（`run_csi_sweep` / `--csi-sweep`）**：

```text
<output_dir>/
├── srs_ice_dmrs_ice/        # 同上单模式完整子目录（含独立 seeds/ 与图表）
├── srs_ice_dmrs_rce/
├── srs_rce_dmrs_ice/
├── srs_rce_dmrs_rce/
├── summary.json             # 4 模式总汇总、成对系统吞吐量变化 95% CI、SRS 分位数变化 CI 与撒点指纹
├── ue_thp_ecdf.csv          # 4 条曲线合并后的精确阶梯 ECDF
├── ue_thp_cdf.png           # 4 模式同图对比 CDF 曲线
└── README.md                # 4 模式 Markdown 对照总表
```

### 6.2 `--resume` 断点续跑怎么判断缓存能不能复用？

每个种子跑完后都会先写临时文件再原子替换到 `seeds/seed_<N>.json`，绝不会因为中途强杀进程而留下半截坏文件。再次运行且启用 `--resume`（默认开启）时，`resumable_seed()` 会同时核对 5 道关口，全部通过才复用旧结果：

1. **文件内容没损坏**：JSON 可正常读取，且 `payload_sha256` 与实时重算的 `seed_payload_sha256(record)` 完全一致；
2. **模式与参数完全一致**：`seed`、`srs_csi`、`dmrs_csi`、`srs_model` 与完整签名 `signature` 一字不差；
3. **代码与依赖没改动**：`signature[0]` 携带的 `simulation_sha256` 一致（自动监控核心 `sls/` 源码、对应 RE/PRB 校准表 `sls/data/*.json`、Sionna 内置 `PDSCH_table1.json` 及 `sionna`/`torch`/`numpy`/`scipy` 版本号）；
4. **时长、设备与人数一致**：预热/测量时长、计算设备、业务集合和总手机数一致，且能通过 `summarize_single_run` 校验；
5. **四模式撒点严格同一批人**：在 `--csi-sweep` 下，同一随机种子的 4 种模式必须拥有相同的 64 位物理撒点指纹 `drop_fingerprint_sha256`。

> [!WARNING]
> **什么时候会自动重算而不复用旧缓存？**
> 只要你修改了核心物理源码或校准表、改了无线/功控/设备参数、升级了 `torch`/`sionna`/`numpy`/`scipy`，或者手工改过 `seed_<N>.json` 里的任何数字，`--resume` 都会自动拒绝旧缓存并重新仿真该种子，彻底杜绝新旧版本结果混在一起。

### 6.3 导出文件 Schema 速查

<details>
<summary>展开查看 <code>ue_thp_ecdf.csv</code> 与 <code>summary.json</code> 完整字段列表</summary>

#### `ue_thp_ecdf.csv`

UTF-8 编码，固定 6 列：

```csv
srs_csi,dmrs_csi,ue_goodput_mbps,ues_at_or_below,ues_total,cdf
```

每次保存报告后，程序都会自动跑一遍 `verify_saved_ecdf()`，逐阶梯核对 CSV 与原始每部手机吞吐量数组（绝对容差 `1e-12`），校验通过的总阶梯数写入 `summary.json["ecdf_steps_verified"]`。

#### `summary.json`（严格 JSON，`allow_nan=False`）

- **单模式核心字段**：
  - **基础与吞吐分布**：`traffic`、`seeds`、`num_seeds`、`ues`、`ues_per_seed`、`zero_rate_ues`、`zero_rate_fraction`、`quantiles_mbps`（`p5`/`p25`/`p50`/`p75`/`p95`）、`mean_ue_mbps`、`system_mbps`、`system_mbps_per_seed`
  - **链路与重传统计**：`initial_attempts`、`initial_nacks`、`initial_bler`、`retry_attempts`、`retry_nacks`、`retry_bler`、`all_attempts`、`all_nacks`、`all_attempt_bler`、`mean_initial_mcs`、`mean_all_mcs`、`initial_rank_shares`、`all_rank_shares`
  - **分组与核验**：`speed_groups`、`per_seed`、`ecdf_steps_verified`（启用 `--no-only-full` 双业务时同时附带 `ftp3` 子摘要）
  - **可选诊断块**：`mu_scheduling`（包含双用户口径 `simultaneous_pair_fraction`/`paired_ue_attempts`/`paired_ue_attempt_fraction`、全体多用户共享口径 `simultaneous_mu_fraction`/`shared_ue_attempts`/`shared_ue_attempt_fraction` 以及双符号 DMRS 下的 `shared_grants_by_ue_count`）、`same_grant_forecast_error`、`same_grant_oracle`、`srs_estimation`
- **4 条件扫频顶层字段**：
  - `traffic`、`seeds`、`configurations`、`cases`（映射 4 个 `srs_<mode>_dmrs_<mode>` 单模式摘要）、`paired_system_goodput_changes`、`srs_quantile_changes`、`drop_fingerprint_sha256`、`ecdf_steps_verified`（若 4 种模式均含 FTP3 且主口径为 `full_buffer`，同时内嵌 `ftp3` 对照子摘要）

</details>

---

[← 性能优化](performance_guide.md) · [物理模型](physical_models.md) · [系统架构](architecture.md) · [返回首页](../README.md)
