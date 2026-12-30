# 操作说明（交付包 `NILM_JiaXing_Final_Delivery`）

> **2026-12-30 算法复核**　见[算法复核与优化验证](docs/算法复核与优化验证.md)。两场四方法功率融合已按同一相位参考重算，结果见 `outputs/metrics/disagg_regression.json`。11 类模型原始精度和端侧量化的开放集正确数分别为 46/58、45/58。下文 98.778% 为标签回放的电量比，五场绝对偏差合计 1.228874 kWh。此前报告和图中的历史参数与误差保留作对照。

> 2026-12-28 系统核对修订版：本版为半波不对称度 `halfwave` 定义修正、模型/Python/C 同步重训复测后的最终交付说明；
> 所有命令已在全新隔离虚拟环境（`python -m venv` + `requirements-lock.txt` 精确安装）中从零复跑通过，
> 逐步日志与返回码见 `logs/audit/repro_steps.json` 与 `logs/audit/repro_*.log`；完整核对过程与残余风险见
> `docs/系统代码与文档核对及可复现性审计报告.md`。

## 1. 目录结构

```text
NILM_JiaXing_Final_Delivery/
├─ requirements.txt / requirements-lock.txt   ← ★直接依赖与全量精确锁版本（Python 3.12.14 验证）
├─ README_操作说明.md                         ← 本文件
├─ notebook/
│  ├─ NILM_JiaXing_完整建模与验证.ipynb        ← 14 个 markdown + 14 个代码 cell（已含执行输出）
│  └─ notebook_运行校验报告.txt                ← 逐 cell 执行状态与耗时
├─ nilm_jx/                                   ← 算法包（预处理/特征/模型/融合/放电量分解/评价/绘图）
├─ scripts/                                   ← s00~s53 可独立重跑脚本（含 s47 数据集/s48 训练/s49 离线预测/
│                                                s50 事件驱动分类电量/s52 审计功能测试/s53 无 Jupyter 顺序执行 Notebook）
├─ tests/                                     ← test_event_energy.py(16) + test_audit_edge.py(8) 共 24 项单元测试
├─ datasets/                                  ← 直接可用的结构化训练/验证/测试数据
│  ├─ steady_all21/ steady_multiload/         ← 104 维完整特征基线（Fisher Top-30）
│  ├─ steady_all21_compact/ steady_multiload_compact/ ← 21 维低资源候选（compact16 主模型）
│  ├─ steady_all21_phase27/ steady_multiload_phase27/ ← 27 维含谐波相位扩展（phase20 备选/守门模型）
│  └─ README_数据集说明.md
├─ data/
│  ├─ raw_samples/                           ← 代表性原始 .npz（多负载 6 支路 5min/15s + 单负载连续样本）
│  └─ raw_format/                            ← 离线抽样预测用原始采集格式片段（58×1s + manifest.csv/json）
├─ firmware/                                 ← 静态 C99 实现（无 malloc，N32G455CEQ7 目标工具链实测达标）+ SIL
│  ├─ include/ src/ tests/ target/           ← 头文件、源码、测试样本/脚本、目标 MCU 启动/链接脚本
│  ├─ sil/logs/ sil/results/                 ← SIL 过程日志与结果（sil_summary.json / target_mcu_build.json 等）
│  └─ Makefile / build.ps1 / README_C.md
├─ outputs/
│  ├─ cache/series/                          ← 6 场会话 1Hz/5Hz/分支功率序列缓存
│  ├─ cache/t2/steady_feats.npz             ← 全量稳态特征（2133×104 + 周期平均波形；halfwave 已修订）
│  ├─ cache/t3/                              ← 暂态事件窗 574×22400 与清单
│  ├─ features/transient/                    ← 48 维暂态特征、V-I 几何
│  ├─ events/                                ← 事件检测、调试样本、四口径真值 CSV
│  ├─ disagg/                                ← A/B 两场支路级分解结果
│  ├─ disagg_event_energy/                   ← 事件驱动分类电量（日/周/月/年平均、逐事件归因、legacy 对照）
│  ├─ models/                                ← 部署模型 JSON/NPZ + 测试集预测表（C 端共用）
│  ├─ offline_predict/                       ← 离线抽样预测输出（predictions.csv/decisions.json/summary.json）
│  ├─ metrics/                               ← 全部指标 JSON（train_test.json/event_opt.json/open_set_enroll.json 等）
│  └─ legacy_104/                            ← 旧 104 维/动态基线归档（模型/指标/SIL/堆峰值，指标按修订口径同步）
├─ notebook_outputs/                         ← Notebook 运行生成的图与样本表
├─ logs/                                     ← 运行日志；logs/audit/ 为本轮系统核对与从零复现日志
├─ docs/
│  ├─ 系统代码与文档核对及可复现性审计报告.md   ← ★本轮核对/修复/功能适配/泛化/复现记录
│  ├─ 算法设计说明书.md / .docx               ← 详细算法设计（公式/参数/接口 + 流程图 A1~A7、P1~P5）
│  ├─ 事件驱动电量匹配问题分析与日志说明.md / .docx ← 未匹配 OFF/未知电量根因、日志标签、策略对比与边界修复
│  ├─ 事件检测优化变更说明.md
│  ├─ C_SIL测试报告.md / .docx               ← 由 build_report.py 从 SIL/目标编译结果自动生成
│  ├─ 工程化前后性能对比报告.md / .docx        ← 由 build_report.py 自动生成
│  ├─ flowcharts/                           ← 12 张高清流程图 PNG（A1~A7、P1~P5）
│  └─ 报告_NILM嘉兴数据分析_学位论文格式.docx  ← 完整长报告（历史版本，指标以本版与最新 JSON 为准）
├─ 最终算法测试报告.md / .docx
└─ README_操作说明.md                        ← 本文件
```

## 2. 运行环境与精确依赖（从零搭建）

### 2.1 已验证环境

- 操作系统：Windows 11 x64（Linux 同法可用）；Python **3.12.14**。
- **直接依赖（`requirements.txt`）**：

| 包 | 精确版本 | 用途 |
|---|---|---|
| numpy | 2.3.5 | 数值/特征/模型推理 |
| pandas | 3.0.1 | CSV/manifest 读取与汇总 |
| Pillow | 12.3.0 | 绘图输出（Notebook/报告图） |
| python-docx | 1.2.0 | DOCX 报告生成（build_report） |
| torch | 2.6.0（本机安装后 `torch.__version__ = 2.6.0+cpu`） | 1D-CNN 可选路径（主生产路径不依赖 GPU） |

- **全量传递依赖精确锁版本**见 `requirements-lock.txt`（17 项：filelock 4.7.0、fsspec 2026.9.0、Jinja2 3.1.6、lxml 6.2.1、MarkupSafe 3.0.4、mpmath 1.3.0、networkx 3.7、numpy 2.3.5、pandas 3.0.1、pillow 12.3.0、python-dateutil 4.0.0、python-docx 1.2.0、setuptools 84.2.1、sympy 1.13.1、torch 2.6.0、typing_extensions 4.16.0、tzdata 2026.6）。
- **不需要** sklearn / scipy / matplotlib / Jupyter / 网络（Notebook 可用 `scripts/s53_run_notebook.py` 无 Jupyter 顺序执行）。
- 可选外部工具：MinGW-w64 `gcc`/`mingw32-make`/`nm`（主机 C 构建与 SIL）、`arm-none-eabi-gcc` 12.3.1（目标 MCU 交叉编译，`build_target.py` 自动在 `ARM_NONE_EABI_BIN`/PATH/STM32CubeIDE 内置路径查找）。
- 可选外部数据：独立批次 2026-11-13 原始数据（`s52` 跨批次验证用，默认 `F:\Project\NILM\Data\20261113_SingleLoadNew`，不存在或加 `--skip-new-batch` 自动跳过）；其他脚本只依赖包内缓存。

### 2.2 新建隔离环境并安装精确依赖

> 已在 `%TEMP%\nilm_repro_venv_jx` 从零执行；`pip freeze` 与 `requirements-lock.txt` 17 项完全一致（`logs/audit/repro_pip_freeze.txt`）。

Windows PowerShell（在交付包根目录）：

```powershell
Set-Location F:\Project\NILM\Code\NILM_JiaXing_Final_Delivery
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements-lock.txt
# 仅需直接依赖时也可：python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
python -X utf8 -c "import numpy,pandas,PIL,docx,torch; print('OK', numpy.__version__, pandas.__version__, PIL.__version__, torch.__version__)"
```

Linux/macOS：

```bash
cd NILM_JiaXing_Final_Delivery
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements-lock.txt
```

> 若本机无 `python` 命令，可使用任意 Python 3.12 解释器创建 venv（原验证机基础解释器：`C:\Users\dychint\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe`）。
> Windows 终端建议 `-X utf8` 避免中文路径/日志乱码。

## 3. Notebook 分步运行说明

1. 用 Jupyter 打开 `notebook/NILM_JiaXing_完整建模与验证.ipynb`，Kernel 选择已安装依赖的 Python 3.12，Run All；
2. 若本机无 Jupyter，可直接运行 `python -X utf8 scripts/s53_run_notebook.py`：按顺序执行全部 14 个代码 cell，日志写入 `logs/audit/notebook_exec.log`，全部通过返回码 0；
3. 运行产物写入 `notebook_outputs/`（6 张 PNG、`sample_decisions.csv`、`notebook_event_debug_excerpt.log`、`notebook_summary.json`）。

| 节 | 内容 | 关键输出/当前实测 |
|---|---|---|
| 0 | 环境与路径 | ROOT、fs=6400 Hz、SPC=128 |
| 1 | 原始数据样本与处理后数据总览 | 5 分钟 6 支路原始 npz 1,920,146 行、fs≈6403.5 Hz、299.9 s；稳态 2133×104；暂态 574 窗；6 场功率序列 |
| 2 | 谐波/THD/Fisher | h2..h15 幅值比、电压 THD 3.70%、Fisher Top 特征 |
| 3 | 事件检测与真值复核 + DEBUG 日志 | 标准/扩增(gap5)/快速(gap3/2) 四口径；标准 vote2 R 0.9690/FDR 0.0458、vote3 R 0.9535/FDR 0.0315 |
| 4 | 稳态建模与泛化 | 随机窗口 vs 分组 5 折对照；多负载固定 0.9384 / 嵌套 0.9367，all21 固定 0.6330 / 嵌套 0.6290；留会话/噪声/跨域 |
| 5 | 开放集拒识 + 每类 2 窗重训 | AM 89.65%±3.40%、PM_batch1 99.02%±0.15%，两折加权 **95.08%**，断言通过（`verify_target passed=true`） |
| 6 | 暂态/V-I 轨迹与电量分解 | V-I 轨迹图；B_sparse MAE 97.0 W、R² 0.8318、总电量相对误差 0.03% 等分解对照 |
| 7 | 抽样测试样本预测与决策 | 12 个留出 AM 样本：正确接受 6、正确拒识 4、接受但误判 2；`sample_decisions.csv` |
| 8 | 实时推理模拟 | 稳态单样本推理亚毫秒~毫秒级（纯 numpy）；PM_1127_A 90 s 在线 CUSUM 检出 2/2 事件并输出事件→暂态识别→决策日志 |
| 9 | 小结与复现命令 | `notebook_summary.json` |

## 4. 命令行全流程复现（在交付包根目录、已激活 venv 执行）

```powershell
$py = "python"

# 0) Python 单元测试（24 项：事件电量 16 + 审计边界 8）
& $py -X utf8 -m unittest discover -s tests -v

# 1) 事件检测优化、真值复核、调试日志与开放集/泛化验证
& $py -X utf8 scripts\s44_audited_truth.py    # 四口径真值 CSV -> outputs/events/truth_*.csv, event_truth_audit.json
& $py -X utf8 scripts\s42_event_opt.py        # 标准/扩增(gap5) 复验 -> outputs/metrics/event_opt.json
& $py -X utf8 scripts\s41_event_debug.py      # 核心分支 DEBUG 日志 + 样本表 -> logs/, outputs/events/event_debug_events.csv
& $py -X utf8 scripts\s45_open_set_enroll.py  # 开放集 + 每类 2 窗重训 -> open_set_enroll.json（应打印 95.08%, passed=True）
& $py -X utf8 scripts\s46_generalization.py   # 嵌套CV/噪声/留会话/跨域 -> generalization.json

# 2) 数据集重建、模型训练与离线预测（halfwave 修订后可确定性重建全部数据/模型/C 模型数据）
& $py -X utf8 scripts\s47_prepare_datasets.py
& $py -X utf8 scripts\s48_train_test.py --feature-set compact --export-c   # 训练 compact16 + phase20 并导出 3 个 float32 C 模型
& $py -X utf8 scripts\s49_offline_predict.py --input data\raw_format\clips

# 3) 事件驱动分类电量（默认 safe+ignore；并复现全量与旧口径对照）
& $py -X utf8 scripts\s50_event_energy.py --events outputs\events\events_detected.csv --filter-col verdict --filter-value PASS --label-col cls_truth --out outputs\disagg_event_energy
& $py -X utf8 scripts\s50_event_energy.py --events outputs\events\events_detected.csv --label-col cls_truth --out outputs\disagg_event_energy\all_detected
& $py -X utf8 scripts\s50_event_energy.py --events outputs\events\events_detected.csv --filter-col verdict --filter-value PASS --label-col cls_truth --off-match-policy legacy --unknown-policy track --out outputs\disagg_event_energy\legacy_baseline\pass
& $py -X utf8 scripts\s50_event_energy.py --events outputs\events\events_detected.csv --label-col cls_truth --off-match-policy legacy --unknown-policy track --out outputs\disagg_event_energy\legacy_baseline\all_detected

# 4) Notebook 顺序执行（无需 Jupyter）
& $py -X utf8 scripts\s53_run_notebook.py

# 5) C 固件 SIL 全流程（自动 build/vectors/unit/feature/pred/events/edge/resources/target_mcu/benchmark）
#    若 gcc/mingw32-make 不在 PATH，先加入 MinGW bin 目录（例：C:\ProgramData\MATLAB\SupportPackages\R2023b\3P.instrset\mingw_w64.instrset\bin）
& $py -X utf8 firmware\tests\run_sil.py          # 10/10 准则 PASS
& $py -X utf8 firmware\tests\build_report.py     # 重新生成 docs/C_SIL测试报告.* 与 docs/工程化前后性能对比报告.*

# 6) 审计功能适配/干扰/时长/跨批次测试（不依赖外部新批次可加 --skip-new-batch）
& $py -X utf8 scripts\s52_audit_validation.py     # -> logs/audit/functional_audit.json
```

> 全新隔离环境实测：以上 17 个步骤（含 4 组 s50）返回码全部为 0，耗时与日志见 `logs/audit/repro_steps.json` / `logs/audit/repro_*.log`。
> `s47` 重新生成 `data/raw_format/clips` 需读取本机原始切分文件（`nilm_jx/config.py` 的 `DATA_ROOT` 或其环境变量 `NILM_DATA_ROOT` 覆盖；原验证路径 `F:\Project\NILM\Data\NILM-JiaXing`）。如仅使用包内已提供片段与缓存，可跳过 s47。

## 5. 完整训练测试脚本、离线抽样预测与直接可用数据（27 维特征 / compact16 + phase20 守门）

为满足 100 kB RAM / 400 kB Flash 与低延时，主算法为：
**27 维特征（compact21 + phase6：h2_cos/h3_cos/h3_sin/h5_sin/vi_minor/vi_aspect）→ compact16 主分类器 + phase20 含谐波相位守门（仅 multiload）**；
不依赖 6400 点 FFT / STFT / db4 小波 / Hilbert 包络；`all21` 不启用守门；phase20 也可通过 `--model phase20` 单独使用（备选）。原 104 维/Top30 基线归档在 `outputs/legacy_104/`（已按修订后的 halfwave 口径重训）。

### 5.1 脚本与流程

- `scripts/s47_prepare_datasets.py`：从 `outputs/cache/t2/steady_feats.npz` 确定性生成 6 个结构化数据集目录与 58 个原始格式片段（`data/raw_format/`）。
- `scripts/s48_train_test.py`：默认 `--feature-set compact`；仅在 train 拟合 Fisher 选择与 z-score 标准化；训练 kNN(k=5, 距离加权)/GaussianNB/RandomForest；给出 val/test 与 5 折分组 CV 指标，导出部署 JSON/NPZ 与 3 个 float32 C 模型（`firmware/include/nilm_model.h`、`firmware/src/nilm_model_data.c`）。`--feature-set full104` 复算旧 104 维/Top30 基线（输出 `train_test_full104.json`，注意会覆盖 `outputs/models/steady_all21*.json` 等 104 模型文件，勿与紧凑模型混用；交付包已归档）。
- `scripts/s49_offline_predict.py`：原始 `.npz` → `phase_features`（27 维）→ compact16 主模型推理；`steady_multiload` 再叠加 phase20 守门，`ACCEPT = base_accept AND guard_accept`（守门仅拒绝、不改 top1）；输出逐片段/逐模型明细与汇总。

### 5.2 结构化数据集与当前训练结果（`outputs/metrics/train_test.json`，2026-12-28 复测）

| 数据集 | 规模/维度 | 划分 | kNN val / test / 5折分组 CV | 开放集阈值 |
|---|---|---|---|---|
| `steady_all21_compact` | 2133×21 | 随机 70/15/15：1493/320/320 | 0.9844 / **0.9969** / **0.6118±0.1543** | −1.731747 |
| `steady_multiload_compact` | 1143×21 | 按片段组：765/190/188（8 类） | 1.0000 / **1.0000** / **0.9606±0.0390** | −0.291319 |
| `steady_all21_phase27`（备选） | 2133×27 | 同上 | 0.9688 / 0.9781 / 0.6219±0.1655 | −2.616077 |
| `steady_multiload_phase27`（守门/备选） | 1143×27 | 同上 | 0.9947 / **1.0000** / **0.9523±0.0372** | **−0.418521** |
| `steady_all21`（104 维基线） | 2133×104 | 同上 | 0.9688 / 0.9906 / 0.6330±0.1224 | −3.378551 |
| `steady_multiload`（104 维基线） | 1143×104 | 同上 | 1.0000 / 1.0000 / 0.9384±0.0479 | −0.474493 |

- `steady_all21*` 为窗口级分层随机划分（同片段上限口径），跨片段/跨会话诚实评估请引用 `fold` 分组 CV、s45 留会话与 s46 嵌套 CV；
- 每个数据集目录含 `train/val/test.csv`、`dataset.npz`、`feature_schema.json`、`class_map.json`、`dataset_card.json`；详见 `datasets/README_数据集说明.md`。
- 训练脚本只在 train 上做 Fisher 选特征与标准化；5 折分组 CV 在每折训练折内重新拟合。

### 5.3 原始格式离线抽样结果（`outputs/offline_predict/summary.json`，float64 输入）

`data/raw_format/clips/`：58 个 1 s 原始采集格式 `.npz`（42 个 all21 test 覆盖 21 类 + 16 个 multiload test 覆盖 8 类），键仅 `timestamp / MCB{ch}_V / MCB{ch}_I`，真值在 `manifest.csv`。

| 模型 / 子集 | 样本数 | top1 准确率 | 接受率 | 已接受准确率 |
|---|---|---|---|---|
| `steady_all21` / all21 test | 42 | **1.0000 (42/42)** | 1.0000 | 1.0000 |
| `steady_all21` / multiload test | 16 | 1.0000 (16/16) | 1.0000 | 1.0000 |
| `steady_all21` / 全部 58 | 58 | **1.0000 (58/58)** | 1.0000 | 1.0000 |
| `steady_multiload`（混合守门）/ multiload test | 16 | 1.0000 (16/16) | 0.9375 (15/16) | 1.0000 |
| `steady_multiload` / 范围外 20 片段 | 20 | — | 拒识率 **1.0000 (20/20)** | — |
| `steady_multiload` / 范围内 38 片段 | 38 | — | 接受且正确 **0.6842 (26/38)** | — |
| `steady_multiload` / 全部 58 | 58 | 0.5690 (33/58) | 0.4483 (26/58) | **1.0000** |

方案对比（同一批 58 片段，float64）：compact16 单独接受率 0.7414、已接受准确率 0.6977、范围外拒识 0.4000（8/20）；phase20 单独接受率 0.4655、已接受准确率 1.0000、范围内接受并正确 0.7105（27/38）、范围外拒识 1.0000；混合守门 top1 不降、范围外拒识 1.0000、已接受准确率 1.0000。
量化后，电视片段 `rawclip_multiload_054_ch1` 的基础分数从 −0.256 降至 −0.311，低于 −0.2913 门限。SIL 接受 25/58，原始精度离线接受 26/58。两者已接受样本均正确，全体第一候选正确数分别为 34/58 和 33/58。SIL 的 116/116 对决策一致性是在相同 int16 量化输入上与 Python 对比。

### 5.4 事件驱动分类电量（`scripts/s50_event_energy.py`，默认 safe + ignore）

根据事件记录 `(session, t, ΔP, direction)` 与识别结果维护分类活跃实例状态机，区间积分并切分日/周/月/年桶；默认 `--off-match-policy safe --unknown-policy ignore`，关键日志默认写 `<out>/event_energy.log`。

当前实测（`outputs/disagg_event_energy/summary.json`，PASS 111 条事件/5 会话/2.93 h）：
- 归因 89、未匹配 OFF 22、未知 0；归因总电量 **5.03843 kWh**；实测总线 5.100744 kWh，归因占比 **98.778%**（`bus_compared_sessions=5`）；覆盖 2 日/1 周/1 月/1 年；
- 全量 509 条检测事件（`all_detected/`）：归因 89 / 未匹配 22 / 忽略未知 398（`ignored_unknown`）；未知电量占比 0%，总线占比 90.842%；
- 旧口径对照（`legacy_baseline/pass`、`legacy_baseline/all_detected`）：PASS 归因 98 / 未匹配 13 / 3.6967 kWh（72.474%）；全量未知 7.2350 kWh（81.247%）精确复现；
- 合成 365 天跨年自检：A 730.00 / B 182.25 / C 115.5833 kWh，`all_pass=True`。

## 6. 工程化静态 C 实现与软件在环（SIL，`firmware/`）

- 实现：C99 + libm，无 malloc/free；单例静态上下文 `g_nilm_ctx=82,736 B`；`nilm_features.c`（27 维 compact21+phase6，复用整周期平均 DFT 复相位与 V-I 2×2 协方差，半波 `halfwave` 按 64 点半周期移位相加）、`nilm_knn.c`（float32 16 维主模型 + 20 维守门）、`nilm_events.c`（优化三路事件检测+鲁棒融合+后处理）、`nilm_model_data.c`（3 个 float32 模型，原型 205,712 B）、`nilm_cli.c`。
- **目标 MCU（N32G455CEQ7，arm-none-eabi-gcc 12.3.1，Cortex-M4F hard-float，-Os）**：
  - Flash **236,968 B = 231.41 kB**（`.isr_vector 64 + .text 26,360 + .rodata 210,448 + .data 初值 96`），400 kB 预算占 57.85%（余 168.59 kB），512 kB 物理占 45.20%；
  - RAM 含 8,196 B 栈预留 **91,032 B = 88.90 kB**（静态 .data+.bss 82,836 B=80.89 kB），100 kB 预算占 88.90%（余 11.10 kB），144 kB 物理占 61.74%；最大单函数栈帧 4,352 B（特征提取）；
  - 双链接脚本 `firmware/target/n32g455_budget_400k100k.ld` 与 `n32g455_512k144k.ld` 均链接成功；源码/目标文件/ELF 0 处 malloc/free。
- 主机对照（x86_64 MinGW GCC 8.1.0 -Os，含 PE/CRT 浪费上界）：静态 RAM 87,412 B=85.36 kB，+8 kB 栈=95,604 B=93.36 kB；Flash 上界 244,408 B=238.68 kB；旧动态 104 维堆峰值稳态 1,265,153 B / 事件 1,920,232 B。
- 当前 SIL 结果（`firmware/sil/results/sil_summary.json`，10/10 准则 PASS，耗时 89.46 s）：
  - 严格编译 0 warning；单元 **32/32**；27 维特征 58 片段×27 维=**1566/1566 点**通过（最大绝对误差 1.184e-7，最差特征 form_i）；
  - 原始片段 116/116 对（58 片段×2 模型）与 Python（同量化输入）一致；all21 test top1 100%，multiload test 100%，范围外 20 片段拒识 100%；
  - 结构化测试集 508/508 top1/决策一致：C 准确率 all21 **99.69%** / multiload **100%**，multiload 最终接受率 95.21%、已接受准确率 100%，最大 score 差 3.33e-7；
  - 事件 2 场×5 路径=10 组指标与 Python/event_opt 一致：标准真值 vote2 P .9542/R .9690/FDR .0458，vote3 P .9685/R .9535/FDR .0315（达标）；
  - 边界/负向 25/25；主机 C 稳态中位 **799.25 µs/样本**（旧动态 14 ms，约 17.5×；受主机后台负载影响，多次复测 0.50–0.80 ms）；事件 vote3 两场平均 **37.05 ms/场**（多次复测 20–40 ms）。
- 复现命令见 §4 第 5 步；报告由 `firmware/tests/build_report.py` 生成/更新。

## 7. 可配置参数说明（全量）

### 7.1 全局配置 `nilm_jx/config.py`

| 参数 | 默认值 | 说明 |
|---|---|---|
| `FS` | 6400 | 采样率 Hz |
| `SPC` | 128 | 每工频周期采样点（50 Hz） |
| `F_MAINS` | 50.0 | 工频 Hz |
| `POWER_WIN` / `FINE_WIN` | 6400 / 1280 | 1 Hz 功率窗/5 Hz 细粒度窗点数 |
| `BRANCH_IDS` / `BUS_REF_CH` | (1..6) / 1 | 支路通道与总线参考相通道 |
| `PHASE_CHANNELS` / `PHASE_OF` | U=(1,2), V=(3,4), W=(5,6) | 三相分相接线映射 |
| `V_RMS_RANGE` | (180.0, 260.0) | 电压有效值有效范围 V |
| `P_MAX` / `I_RMS_MAX` | 20000.0 / 80.0 | 功率/电流有效上界 W / A |
| `DATA_ROOT` | `F:\Project\NILM\Data\NILM-JiaXing`（可用环境变量 `NILM_DATA_ROOT` 覆盖） | 全量原始数据根目录；`SINGLE_LOAD_DIR`/`MULTILOAD_SESSIONS`/`TRUTH_FILES` 自动派生 |
| `SINGLE_LOAD_NEW_DIR` | `...\20261113_SingleLoadNew` | 独立批次目录（s52 跨批次测试） |
| `EVENT_DEFAULTS` | p_win_s=1.0, detect_thr_w=8.0, min_gap_s=3.0, candidate_thr=4.0, match_tol_s=60.0 | 事件默认参数 |

### 7.2 特征提取参数（`nilm_jx/features/steady.py::SteadyConfig` / `compact.py`）

- 稳态窗：`win_s=1.0, step_s=0.5, sub_win_s=0.2, within_rel_std_max=0.03, neighbor_dp_rel=0.15, dominant_dp_rel=0.15, on_floor_w=8.0, on_margin_w=5.0, max_win_single=60, max_win_split=20, min_sep_s=2.0, max_per_class=250, seed=0`。
- 位端特征：27 维见 `compact.PHASE_FEATURE_NAMES`；`halfwave` 按整周期平均电流半周期（64 点）移位 `mean|avg_i[q]+avg_i[q+64]|/rms(ic)` 计算；compact16 主模型取 Fisher Top-16，phase20 取 Top-20。
- C 端量化：`V_SCALE=1024/32767`（±1024 V int16）、`I_SCALE=64/32767`（±64 A int16）；C 单元固定量 `NILM_RAW_N` 等见 `firmware/include/nilm_config.h`。
- 104 维完整基线参数/分组见 `outputs/features/steady_feature_spec.md`。

### 7.3 分类模型与训练参数（`scripts/s48_train_test.py`）

| 项 | 参数 | 说明 |
|---|---|---|
| 分类器 | kNN k=5（距离加权，score=−sqrt(mean d²_topk)）、GaussianNB、RandomForest(n_estimators=80, max_depth=12, random_state=0) | 主部署为 kNN |
| 特征选择 | `--feature-set compact`（Top-16；phase27 Top-20）；`--topk` 可覆盖；`--feature-set full104`（Top-30） | Fisher 判别比仅在 train 拟合 |
| 开放集 | `target_accept=0.95`，group-LOO 距离 5% 分位阈值 | 写入模型 JSON/头文件 |
| CLI | `--datasets all21,multiload`、`--skip-rf`、`--skip-phase`、`--export-c` | `--export-c` 生成 `nilm_model.h/.c` |
| 分组 CV | 按 `fold` 5 折，每折内重拟合 Fisher/标准化/kNN | 防泄漏 |

### 7.4 事件检测参数（`scripts/s42_event_opt.py::OPT_PARAMS`，C 端同参数 `nilm_events.c`）

- `mean_shift`: `win_s=[3,5,8], lag_s=2, k_sigma=4.0, abs_floor=8.0, min_gap_s=4.0`
- `transient`: `hp_win_s=0.8, env_win_s=0.2, k_sigma=3.0, min_energy=1.0, min_abs_w=2.0, min_gap_s=3.0`
- `cusum`: `slack_w=2.0, h=2.0, min_dp_w=8.0, min_gap_s=2.0, local_backtrack=True, lookback_s=15, wloc=2, ref_win_post=3, hold_s=4`
- 后处理 `postprocess_events`: `min_abs_dp=20 W, nms_gap_s=5.0, step_min_w=20, step_alpha=0.0, sign_check=True`；融合 `merge_detection_votes_robust`：vote2 `ms∩transient tol_s=4.0/min_votes=2`，vote3 `ms∩cusum∩transient tol_s=6.0/min_votes=3`，`sign_consistent=True, ratio_min=0.05`
- 真值标注：支路阶跃 `thr=20 W`，标准 `gap=10 s`（129 条），扩增 `gap=5 s`（143 条），快速 `gap=3/2 s`（155/162 条）；匹配容差 `tol=6.0 s`（3 s 召回另报）

### 7.5 各脚本 CLI 参数

- `s49_offline_predict.py`：`--input`（npz 文件或目录默认 `data\raw_format\clips`）、`--manifest`、`--models`（默认 `steady_all21,steady_multiload`；`all`）、`--channel`（多支路选择）、`--window-s 1.0`、`--window-mode auto|center|first|scan`、`--stride-s 0.5`、`--out outputs\offline_predict`。
- `s50_event_energy.py`：`--events`、`--recognition`（可选独立识别 CSV）、`--label-col`、`--recognition-tol 2.0`、`--filter-col/--filter-value`、`--series-dir`、`--no-bus-compare`、`--tz-offset 8.0`、`--match-tol-rel 0.5`、`--match-tol-abs 20.0`、`--off-match-policy safe|legacy`、`--unknown-policy ignore|track`、`--log-level INFO|DEBUG|WARNING|ERROR`、`--log-file`、`--skip-synthetic`、`--out`。
- `s52_audit_validation.py`：`--skip-new-batch`；环境变量 `NILM_NEW_BATCH_ROOT`（默认 `F:\Project\NILM\Data\20261113_SingleLoadNew`）；组内物理响应模型见脚本 `_perturb` 与输出 `functional_audit.json`。
- `s53_run_notebook.py`：无参数；顺序执行 Notebook 代码 cell，日志 `logs/audit/notebook_exec.log`。
- `s45_open_set_enroll.py`：`TOPK=30, k=5, seeds=[7,17,27], ns=[0,2,5]`；`s46_generalization.py`：外层 5 折/内层 3 折，`k∈{1,3,5,7,11}`、`topk∈{15,30,50}`，噪声等级 `[0,5%,10%,15%]`，基础 `kBASE=5/BASE_TOPK=30`。
- `s44_audited_truth.py`：真值 gap 10/5/3/2 s 四口径；`s41_event_debug.py`：DEBUG 日志到 `logs/event_detection_debug.log`。

### 7.6 C 固件参数与容量（`firmware/include/nilm_config.h`）

- 编译：`-std=c99 -Os -Wall -Wextra -Werror -pedantic`（主机 MinGW）；目标 `-mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -Os --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections`。
- 静态容量：`NILM_MAX_N1HZ=2048`、`NILM_MAX_N5HZ=10240`、`NILM_MS_MAX_CAND=512`、`NILM_MS_MAX_EVENTS=256`、`NILM_CU_MAX_RAW=512`、`NILM_CU_MAX_EVENTS=256`、`NILM_TR_MAX_PEAKS=4096`、`NILM_TR_MAX_EVENTS=384`、`NILM_FUSED_MAX_EVENTS=256`；超限置 overflow 并截断。
- 目标资源预算：`n32g455_budget_400k100k.ld`（Flash 400 kB / RAM 100 kB，含 8 kB 栈预留）与 `n32g455_512k144k.ld`（Flash 512 kB / RAM 144 kB）。
- CLI 模式：`features / analyze / predict-features / events / footprint / bench-steady / bench-events`（见 `firmware/README_C.md`）。

## 8. 标准化验证方法与预期输出（当前实测基线）

| 验证项 | 命令 | 预期结果（当前已验证） | 记录/产物 |
|---|---|---|---|
| 依赖与隔离环境 | `pip install -r requirements-lock.txt`；`pip freeze` | rc=0；17 项版本与 lock 完全一致 | `logs/audit/repro_pip_install.log`、`repro_pip_freeze.txt` |
| Python 单元测试 | `python -m unittest discover -s tests -v` | **24 tests OK**（事件电量 16 + 审计边界 8） | `logs/audit/repro_unittest.log` |
| 事件真值/优化 | s44 → s42 | 标准真值 vote2 R 0.9690/FDR 0.0458；vote3 R 0.9535/FDR 0.0315；扩增 gap5 R 0.8951/0.8811 | `outputs/metrics/event_opt.json` |
| 开放集+2窗入库 | s45 | n=0 45.47% → n=2 **95.08%**（target 95.17%，passed=True）→ n=5 97.64% | `open_set_enroll.json` |
| 泛化实验 | s46 | 多负载固定 0.9384±0.0479 / 嵌套 0.9367±0.0513；all21 0.6330±0.1224 / 0.6290±0.1426；噪声 clean 0.9384/10% 0.9099 | `generalization.json` |
| 数据集与原始片段 | s47 | 6 个数据集目录；58 个 raw clips + manifest | `datasets/*/dataset_card.json`、`data/raw_format/manifest.csv` |
| 训练与导出 | s48 `--feature-set compact --export-c` | all21 test 0.9969/gcv 0.6118；multiload test 1.0/gcv 0.9606；phase20 all21 0.9781 / multiload 1.0/gcv 0.9523；3 模型导出 | `train_test.json`、`firmware/include/nilm_model.h` |
| 离线抽样预测 | s49 | all21 58/58=1.0；multiload 范围外拒识 1.0、已接受准确率 1.0、范围内接受且正确 0.6842 | `outputs/offline_predict/summary.json` |
| 事件驱动电量 | s50 四组 | PASS：归因 89 / 未匹配 22 / 5.03843 kWh / 总线 98.778%；all：忽略 398 未知 / 未知占比 0%；legacy 精确复现 13/81.2%；合成 365 天 `all_pass=True` | `outputs/disagg_event_energy/**/summary.json` |
| Notebook | s53（或无 Jupyter 用 Jupyter 打开） | **14/14 code cells PASSED**，6 图 + 样本表 + `notebook_summary.json` | `logs/audit/repro_s53_notebook.log` |
| C SIL | `firmware/tests/run_sil.py` | **10/10 准则 PASS**：unit 32/32、feature 1566/1566、pred_clips 116/116、pred_split 508/508、events 10/10、edge 25/25、resources/target_mcu/benchmark PASS | `firmware/sil/results/sil_summary.json`、`logs/audit/repro_sil.log` |
| 目标 MCU 资源 | run_sil 内 `build_target.py` | Flash 236,968 B=231.41 kB；RAM 91,032 B=88.90 kB（含 8 kB 栈）；无 malloc/free | `target_mcu_build.json` |
| 功能适配/干扰/时长/跨批次 | s52（可加 `--skip-new-batch`） | all21 test 0.9969（阻性 0.988/感性 1.0/容性 1.0）；multiload test 1.0（守门接受 0.9521、接受即正确 1.0）；原始片段 clean 1.0；窗长 0.25/0.5/1.0 s = 0.948/0.966/1.0；干扰与跨批次实测详见 JSON 与审计报告 | `logs/audit/functional_audit.json` |
| C 主机单元/构建（可选直接验证） | `mingw32-make clean all footprint` / `mingw32-make test`（在 `firmware/`） | 0 warning；32/32 PASS | `firmware/sil/logs/build.log`、`c_unit_tests.log` |
| 报告再生 | `python firmware/tests/build_report.py` | 重新生成 `docs/C_SIL测试报告.*`、`docs/工程化前后性能对比报告.*`（与最新 SIL/JSON 一致） | `logs/audit/repro_build_report.log` |

## 9. 本轮审计发现与闭环修复摘要

详细过程与原始证据见 `docs/系统代码与文档核对及可复现性审计报告.md`；核心修复：
1. **事件电量模块 5 类边界逻辑缺陷**：同刻事件 OFF→MODE→ON 排序、`unknown_label` 参数生效、MODE 同类/功率充足约束、同类 OFF 超容差诊断计数、总线对比零阶保持与覆盖会话统计（`tests/test_event_energy.py` 16/16 通过，PASS 数值保持 89/22/5.03843 kWh/98.778%）。
2. **C 固件与 Python 边界健壮性**：特征提取非法 scale/非有限输入拒绝、kNN 非有限/越界/并列 tie/单类 top2 防护、守门失败状态一致性、NaN/Inf 特征清理（`tests/test_audit_edge.py` 8/8、C 单元 32/32、SIL edge 25/25 通过）。
3. **半波特征定义错误（逻辑-文档不一致）**：原 `halfwave` 用整窗前后半段相加，与文档/特征名“半波不对称度”不符且随窗长/周期数剧烈变化（0.5 s 窗识别精度因此骤降至 39.7%）；已统一改为整周期平均电流按基波半周期（64 点）移位相加，Python/C 同步并重训 3 个模型、更新全部缓存/数据集/C 模型数据/SIL 向量；修订后 0.25/0.5/1.0 s 窗 all21 top1 由 60.3/39.7/98.3% 提升至 **94.8/96.6/100.0%**，原始片段 all21 100%，test all21 99.69%。
4. **依赖与可复现性**：新增 `requirements.txt`/`requirements-lock.txt`，从零新建隔离 venv 按 lock 安装并全流程 17 步 rc=0；修复 `s00_inventory.py`、`s17_literature_map.py` 硬编码可选路径为环境变量/缺失跳过；`s36b` 重复字典键清理；新增 `s52/s53` 与 `tests/test_audit_edge.py`。
5. **文档同步**：README、算法设计说明书、数据集说明、原始数据格式说明、事件检测/事件电量文档、C SIL/工程化对比报告（自动生成）全部同步到最新模型、阈值、SIL/资源/复测数值；`最终算法测试报告` 增补本版实测与限制说明。

**残余风险与边界（如实披露）**：
- 强干扰下鲁棒性不足：电流宽带噪声 0.5%/1%/2%/5% Irms 时 all21 原始片段 top1 降至 81.0%/75.9%/74.1%/69.0%；物理电压波动 ±10% 为 91.4%；3%/5% 电压谐波物理响应 81.0%、仅电压畸变 69.0%。根因是 `logQ/q_over_s` 对高 PF 负载噪声的 sqrt 敏感性与谐波/相位特征对电压畸变敏感；建议后续采用基波相量定义 Q/PF、传感标定/滤波/多窗平均后重训。
- 跨批次开放集：独立 2026-11-13 批次 all21 top1 93.22%（活跃窗 96.43%、已接受准确率 98.18%），multiload 守门范围内接受率仅 9.68%（3/31，接受即正确 100%），范围外拒识 100%；现场需批次门限标定/少量入库。
- 多源公开数据集（REDD/UK-DALE/REFIT/PLAID/AMPds/SHED 等）采样与通道格式不兼容本 6400 Hz 特征管线，未纳入交叉验证；现有跨批次/跨会话证据来自 6 场自采多负载会话、留会话/分组 CV 与 2026-11-13 独立批次。
- 目标 MCU 未做硬件在环（HIL）实测；主机基准耗时受后台负载波动（C 稳态中位 0.50–0.80 ms/样本、事件 20–40 ms/场）。

## 10. 全量原始数据接入（可选）

完整原始数据位于 `F:\Project\NILM\Data\NILM-JiaXing`（6 场多负载会话 + 单负载切分，约 15.6 GB；另含 7z 压缩包），交付包已放代表性原始样本（`data/raw_samples/`）与全量处理后缓存，Notebook 与核心脚本无需外部大文件即可复现；仅 `s47` 重建 58 raw clips 与 s00~s06 全量重算需原始数据。

### 10.1 目录核对

`nilm_jx/config.py` 的 `DATA_ROOT` 默认指向 `F:\Project\NILM\Data\NILM-JiaXing`，支持环境变量 `NILM_DATA_ROOT` 覆盖。验证命令：

```powershell
python -X utf8 -c "from nilm_jx import config as C; import os; print('DATA_ROOT =', C.DATA_ROOT, os.path.isdir(C.DATA_ROOT)); [print(' ', k, os.path.isdir(v), v) for k, v in C.MULTILOAD_SESSIONS.items()]; print('single =', os.path.isdir(C.SINGLE_LOAD_DIR), C.SINGLE_LOAD_DIR); print('multi_split =', os.path.isdir(C.MULTILOAD_SPLIT_DIR), C.MULTILOAD_SPLIT_DIR)"
```

预期全部 `True`（6 场会话：`PM_1126_batch1`、`PM_1126_batch2`、`AM_1126`、`AM_1127_super`、`PM_1127_A`、`PM_1127_B`；`single`/`multi_split` 在 `NILM_嘉兴(切分)` 下）。

### 10.2 从原始数据重建缓存（可选，会覆盖包内现有缓存，建议先备份 outputs/）

按顺序运行 `s00_inventory → s01_build_index → s02_validate_foundation → s02b_event_table → s03_event_detect → s04_steady_features → s07_select_reduce → s05_transient_features → s06_vi_features`；其中 s04/s05 构建 104 维稳态/暂态特征库与 `outputs/cache/series/` 等。重建后即可继续 s44/s42/s41/s45/s46 与 Notebook；完整长报告复现顺序见 `docs/handoff_参考.md` 第 6 节。若仅重建交付数据/模型：只需 `s47_prepare_datasets.py → s48_train_test.py --feature-set compact --export-c`（s47 读取原始文件切片，需 `DATA_ROOT` 下原始数据可用）。

## 11. 常见问题

- **Notebook 图片未显示**：无 IPython 时 `show_img` 打印本地图片路径；图片保存在 `notebook_outputs/`；用 Jupyter 会自动内嵌。
- **中文乱码/编码错误**：命令行加 `-X utf8`；Notebook/脚本已用 UTF-8 读写。
- **脚本跑不通**：确认在交付包根目录、已激活 venv 且依赖按 `requirements-lock.txt` 安装；s42/s44 依赖 `outputs/cache/series/`，s45/s46/s47 依赖 `outputs/cache/t2/steady_feats.npz`（均已随包提供）。
- **s48 --feature-set full104 注意**：会用 104 维模型覆盖 `outputs/models/steady_{all21,multiload}_knn_deploy.json`；要保留紧凑主模型时先备份，或还原 `steady_all21*`/`steady_multiload*`（phase20 文件不受影响）。
- **验证数字对不上**：先核对 `logs/audit/repro_steps.json` 全 rc=0 与 `outputs/metrics/` 对应 JSON；Notebook 第 5 节断言 `abs(acc-0.9517)<=0.001`（当前 actual=0.9508，已通过）；若误改缓存/随机种子会触发。
- **SIL 构建失败**：确认 `gcc`/`mingw32-make`/`nm` 在 PATH（或 MinGW 目录），目标 MCU 需 `arm-none-eabi-gcc`（`ARM_NONE_EABI_BIN` 或 STM32CubeIDE 内置路径）；可加 `run_sil.py --skip-generate` 复用已有向量。
- **Word/DOCX 被占用**：编辑 `docs/*.docx` 时先关闭 Word。

## 12. 交接文件索引

| 文件/目录 | 说明 |
|---|---|
| `requirements.txt` / `requirements-lock.txt` | 直接依赖与全量精确锁版本 |
| `notebook/NILM_JiaXing_完整建模与验证.ipynb` | 完整 Notebook（14 个代码 cell，s53 顺序执行 14/14 PASS） |
| `docs/系统代码与文档核对及可复现性审计报告.md` | 本轮系统核对、修复清单、功能/泛化/干扰/复现证据与残余风险 |
| `最终算法测试报告.md/.docx` | 最终算法测试报告（含历史轮次与 2026-12-28 修订实测） |
| `docs/算法设计说明书.md/.docx` | 算法/公式/参数/接口 + 算法流程图 A1~A7、程序流程图 P1~P5（v1.1 已同步修订） |
| `docs/事件驱动电量匹配问题分析与日志说明.md/.docx` | 未匹配 OFF / 未知电量根因、日志标签、safe/ignore 与边界修复（§4.2.1） |
| `docs/事件检测优化变更说明.md` | 事件检测优化变更与复跑说明 |
| `docs/C_SIL测试报告.md/.docx` | 由 build_report.py 自动生成的 SIL/目标 MCU 完整报告（最新数值） |
| `docs/工程化前后性能对比报告.md/.docx` | 104→27 维/静态化 方案对比报告（最新数值） |
| `datasets/README_数据集说明.md` | 6 个结构化数据集定义、划分、指标、阈值、halfwave 修订说明 |
| `data/raw_format/README_原始数据格式.md` | 58×1s 原始格式片段说明与离线预测结果 |
| `firmware/README_C.md` | C99 静态固件说明、API、构建、目标 MCU 实测、移植建议 |
| `firmware/tests/run_sil.py` / `build_report.py` / `target/build_target.py` | SIL 一键宿主、报告生成、目标交叉编译 |
| `firmware/sil/results/*` | SIL 汇总与分项结果（`sil_summary.json` / `resources.json` / `target_mcu_build.json` / `engineering_compare.json` 等） |
| `scripts/s52_audit_validation.py` | 功能适配/干扰/时长/跨批次/时延/参考指标汇总脚本（输出 `logs/audit/functional_audit.json`） |
| `scripts/s53_run_notebook.py` | 无 Jupyter 顺序执行 Notebook 脚本 |
| `tests/test_event_energy.py` / `tests/test_audit_edge.py` | 24 项 Python 边界/策略回归测试 |
| `logs/audit/` | 审计与从零隔离环境复现日志（`repro_steps.json`、`repro_*.log`、`functional_audit.json` 等） |
| `outputs/legacy_104/` | 旧 104 维/动态基线归档（模型/指标/SIL/堆峰值；训练指标已按修订口径同步） |
| `docs/报告_NILM嘉兴数据分析_学位论文格式.docx` | 完整长报告（历史版本；最新算法/部署指标以本版文档与 JSON 为准） |
