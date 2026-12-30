# NILM — Non-Intrusive Load Monitoring (双路线整合学习工程)

基于原仓库两条不同工程师交付的 NILM 技术路线整合重构的**标准机器学习 / PyTorch + 嵌入式工程化综合学习分支**（`learn/reproducible-mcu`）：
- **路线 A（源自 `develop_own`）**：现代 Python + **PyTorch (`NILMCNN1D`/`NILMCNN2D`)** + **LightGBM** + **FastAPI** 云端算法工程，配套 **`edge_mcu/`**（NNoM INT8 Q7 量化 CNN + LGBM 决策树 C 引擎）。
- **路线 B（源自 `liuzhuo_feature/nilm_algo` 嘉兴交付包）**：27 维**时移不变谐波相位 + V-I 协方差**低资源特征、**异构双域开放集守门 kNN (`compact16 + phase20`)**、留会话 **2 窗现场入库**、**三路互补全票事件检测 (`vote2/vote3`)**、**事件驱动安全电量账本 + FISTA 谐波相量稀疏分解**，配套 **`edge_mcu_static/`**（零 `malloc` 静态联合体 `g_nilm_ctx` C99 固件 + N32G455 链接脚本 + Python↔C SIL 校验）。

> 两条路线面对同一款微断 MCU（**N32G455CEQ7**，Cortex-M4F，6400 Hz / 50 Hz = 128 点/周期），在数据质量、特征物理、模型范式、事件检测、电量分解和嵌入式内存管理上高度互补。详见 [04. 双技术路线深度对比](docs/04_two_routes_comparison.md)。

---

## 项目结构

```text
.
├── pyproject.toml                   # 标准 Python / uv 包配置 (src layout, pytest, ruff)
├── Makefile                         # 路线 A + 路线 B + 双 MCU 仿真统一命令
├── configs/
│   ├── single_load.yaml             # 路线 A 单负载信号参数、切分策略、LightGBM / PyTorch CNN1D 超参
│   └── multi_load.yaml              # 路线 A 多负载事件检测、差分特征、CNN2D 与云端 30 维 API 配置
├── data/
│   ├── README.md                    # 双路线数据集说明与数据质量对比
│   ├── processed/                   # [路线 A] 5 周期 int16 波形 + 152 条多负载差分特征
│   ├── reference_results/           # [路线 A] 5 场景多负载电量分解 CSV 参考产出
│   └── jiaxing/                     # [路线 B] 嘉兴实测数据集（未截断 float64 波形 + 真实多负载时序）
│       ├── steady_all21/            #   2133×104 特征 + 128 点周期波形 (21 类，含 group/session/fold)
│       ├── steady_multiload/        #   1143×104 特征 + 128 点周期波形 (11 类，按片段组隔离划分)
│       ├── raw_clips/               #   58 个真实 float64 1 秒原始采集片段 (6400 Hz，无 1A 截断)
│       ├── events/                  #   PM_1127_A/B 真实 30 分钟 1Hz/5Hz 功率序列 + 标准/扩增真值
│       └── disagg/                  #   PM_1127_A/B 四方法支路分解对齐数据 + 检测事件表
├── src/nilm/                        # ★ 统一 Python 算法包
│   ├── config.py / utils.py         # 配置加载、随机种子、设备选择、日志
│   ├── data/                        # PyTorch Dataset、时序块无泄漏划分、波形增强
│   ├── features/                    # 路线 A (52->15 特征) + 路线 B (phase_compact.py 27 维时移不变特征)
│   ├── models/                      # PyTorch CNN1D/CNN2D、LightGBM、Ensemble + open_set_knn.py 双域守门
│   ├── training/                    # 通用 PyTorch TorchTrainer
│   ├── multi_load/                  # StepEventDetector + fusion_event_detector.py (三路全票) + disaggregation.py (安全电量账本 + FISTA)
│   ├── serving/                     # 云端推理引擎 + FastAPI 服务
│   └── deployment/                  # [路线 A 端侧桥接] PyTorch -> BN融合/INT8 Q7 -> NNoM、LGBM -> C
├── scripts/                         # CLI 脚本（路线 A：eda~export_mcu；路线 B：exp_jiaxing_* & verify_c_static_sil）
├── tests/                           # pytest 单元测试（16 项覆盖双路线核心算法与量化导出）
├── edge_mcu/                        # [路线 A 端侧目标] NNoM INT8 CNN1D + LightGBM (~146KB Flash / ~21KB RAM)
├── edge_mcu_static/                 # [路线 B 端侧目标] 零堆静态 union C99 + 3 模型 kNN + 三路事件 + N32G455 ld
└── docs/
    ├── 01_algorithm_architecture.md # 路线 A 算法全景架构与原仓库梳理
    ├── 02_signal_and_features.md    # 电力信号处理、特征工程与数据质量避坑
    ├── 03_pytorch_to_mcu_bridge.md  # 从 PyTorch / LightGBM 走向 Cortex-M4 MCU
    ├── 04_two_routes_comparison.md  # ★ 双技术路线八维深度对比（develop_own vs liuzhuo_feature）
    ├── 05_jiaxing_openset_events_disagg.md # ★ 嘉兴路线实战精讲（开放集/三路事件/FISTA/静态 C99 SIL）
    ├── flowcharts/                  # 6 张高清算法/程序架构流程图 PNG
    └── legacy_reports/              # 原 N32G455 评估与 NNoM 踩坑 HTML 报告备份
```

---

## 快速开始

### 1. 环境准备（使用 `uv`）

```bash
make setup     # 创建 Python 3.12 .venv 并以 editable 模式安装 nilm 及 dev 依赖
make test      # 运行 pytest 单元测试套件
```

### 2. 云端算法主线（PyTorch + LightGBM + FastAPI）

```bash
make cloud-all # 依次运行：EDA -> 特征筛选 -> LightGBM -> PyTorch CNN1D -> 融合评估 -> 多负载 CNN2D/LGBM
make serve     # 启动 FastAPI 云端推理服务 (http://127.0.0.1:8000/docs)
```

也可以按需单步运行，例如指定设备或轮数训练 PyTorch 模型：

```bash
.venv/bin/python scripts/train_cnn1d.py --device cpu --epochs 35
.venv/bin/python scripts/evaluate_ensemble.py
```

### 3. 嘉兴路线整合实验（路线 B：开放集守门 + 三路事件 + FISTA 分解 + 静态 C99 SIL）

```bash
make jiaxing-openset  # 诚实分组 5 折 CV 对照 + 58 片段双域守门 (OOD拒识 40%->100%) + 2 窗入库 (45.5%->95.7%)
make jiaxing-events   # 真实 PM_1127_A/B 对比：单路中位差分 vs 三路全票 vote2/vote3 (R=95.4%, FDR=3.15%)
make jiaxing-disagg   # 安全事件电量账本 (safe+ignore vs legacy+track) + 四方法融合 + FISTA 谐波稀疏解耦
make mcu-static-sil   # 编译运行 edge_mcu_static/ 32 项 C 单测 + 58×27 特征 Python↔C SIL 校验 (误差 1.18e-7)
make mcu-static-size  # 查看单例静态 g_nilm_ctx (82,736 B) 内存布局
```

### 4. 路线 A 端侧 MCU 工程化学习桥接（NNoM INT8 CNN + LightGBM）

```bash
make mcu-export  # 直接导出刚训练好的 PyTorch NILMCNN1D + LightGBM -> C 头文件，并编译运行 edge_mcu 验证
make mcu-trace   # 单帧解剖：逐环节查看 ADC -> DFT -> 2KB位图 -> LGBM -> INT8 CNN -> 融合输出
make mcu-size    # 查看各 C 模块代码段与静态内存占用
make mcu-orig    # 运行原作者原始 C 权重作为对照基线
```

---

## 实测复现基准（`make all` 全链路验证）

| 场景 / 模型 | 划分策略 | 准确率 | Macro-F1 | 备注 |
|---|---|---:|---:|---|
| LightGBM (15 维特征) | 严格时序块（零泄漏） | 99.06% | 98.93% | 1000 棵树，留 5 窗隔离带 |
| **PyTorch `NILMCNN1D`** (128 点波形) | 严格时序块（零泄漏） | 94.67% | 93.61% | 14,340 参数，AdamW + CosineLR |
| **云端融合（LGBM + PyTorch CNN1D）** | **严格时序块（零泄漏）** | **99.56%** | **99.44%** | 有效帧 99.54%，较单模型 +0.50% |
| 云端融合（LGBM + PyTorch CNN1D） | 分层随机划分（原工程基线） | 99.94% | 99.93% | LGBM 99.94% / PyTorch CNN1D 97.89% |
| 多负载差分 LightGBM | 严格 3 折分层 CV (151 事件) | 62.91% | 52.52% | 云端 30 维 API 延迟 0.044 ms/条 |
| 多负载 PyTorch `NILMCNN2D` (V-I 图) | 严格 3 折分层 CV (151 事件) | 28.48% | 14.16% | 小样本下 2D CNN 过拟合明显 |
| **MCU C 固件 INT8 端到端 (`edge_mcu`)** | 1000 帧大金标 (886 有效帧) | **100.00%** | — | PyTorch→INT8 CNN1D **96.73%**（原工程基线 82.62%），43 帧边界测试 `PASS` |
| **路线 B：`compact16` + `phase20` 双域守门** | 58 真实 float64 片段 (11 类模型) | 79.31% (开放集) | — | 范围外拒识 **20/20 (100%)**，已接受准确率 **100%**（单 `compact16` 仅拒识 40%） |
| **路线 B：留会话 + 现场 2 窗入库** | 留一会话 (AM / PM_batch1) | **95.66%** | — | `n=0` 45.47% → `n=2` 95.66% → `n=5` 98.02%（Fisher-30 kNN） |
| **路线 B：三路全票事件检测 (`vote3`)** | 真实 PM_1127_A/B (129 标准真值) | R=95.35% / P=96.85% | F1=96.09% | 误检率 **FDR=3.15%**（对比单路中位差分 FDR=19.23%） |
| **路线 B：四方法支路功率融合** | 真实 PM_1127_A / B (6 支路) | R²=0.9177 / 0.7584 | — | MAE = **78.21 W** (A 场) / **190.12 W** (B 场) |
| **路线 B：静态 C99 SIL (`edge_mcu_static`)** | 58 片段 × 27 维 = 1566 点 | **58/58 (all21)** | — | 32/32 C 单测 PASS，最大特征误差 **`1.184e-7`**，`g_nilm_ctx=82,736 B` |

---

## 核心文档导航

1. [01. 算法全景与原仓库梳理](docs/01_algorithm_architecture.md)：单负载与多负载技术演进、模型选型与云端服务设计。
2. [02. 电力信号处理与特征工程](docs/02_signal_and_features.md)：6400 Hz / 50 Hz 整周期 DFT、复功率相量、V-I 轨迹与特征筛选，以及原数据的 3 个关键坑（电风扇 `int16 k=1` 归零、80% 滑窗泄漏、未对齐 FFT 相位）。
3. [03. 从 PyTorch / LightGBM 走向 Cortex-M4 MCU](docs/03_pytorch_to_mcu_bridge.md)：专为云端算法工程师撰写的端侧桥接指南（BN 代数融合、NCL→HWC 轴转换、INT8 Q7 移位量化、CMSIS-NN 4×4 权重交织、0 堆内存与金标回归验证）。
4. [04. 双技术路线深度对比（`develop_own` vs `liuzhuo_feature/nilm_algo`）](docs/04_two_routes_comparison.md)：八大维度全景对照、路线 B 对路线 A 三个历史坑的工程印证、选型决策指南与专利系统延展。
5. [05. 嘉兴路线实战精讲](docs/05_jiaxing_openset_events_disagg.md)：27 维时移不变特征、异构双域开放集守门与 2 窗入库、三路全票事件检测、安全电量账本 + FISTA 谐波稀疏分解与静态 C99 SIL 动手指南。
