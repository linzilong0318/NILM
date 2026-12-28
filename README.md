# NILM — Non-Intrusive Load Monitoring (PyTorch + LightGBM + FastAPI)

基于原嵌入式 NILM 工程（完整保留在 `main` 分支）重构的**标准机器学习 / PyTorch 算法工程**（分支 `learn/reproducible-mcu`）：
- **主线定位**：现代 Python + **PyTorch** + **LightGBM** + **FastAPI** 云端算法研发架构（`src/nilm/`、`configs/`、`scripts/`、`tests/`），基于仓库唯一可用的原始波形数据 `data/processed/dataset_5cycle.npz` 与多负载差分数据 `data/processed/multi_load_diff/` 全链路可复现。
- **副线延伸（MCU 学习桥接）**：将原工程极有价值的 Cortex-M4 嵌入式工程化抽离为独立解耦的 `src/nilm/deployment/`（导出桥接层）与 `edge_mcu/`（C99 固件仿真目标），让你直接把 **PyTorch `nn.Module`** 和 **LightGBM** 模型一键量化导出到 MCU C 引擎中完成 bit 级验证。

---

## 项目结构

```text
.
├── pyproject.toml                   # 标准 Python / uv 包配置 (src layout, pytest, ruff)
├── Makefile                         # 云端训练/评估/服务/测试/MCU 导出统一命令
├── configs/
│   ├── single_load.yaml             # 单负载信号参数、切分策略、LightGBM / PyTorch CNN1D / 融合超参
│   └── multi_load.yaml              # 多负载事件检测、差分特征、CNN2D 与云端 30 维 API 配置
├── data/
│   ├── README.md                    # 数据字段说明、原工程缺失数据及 int16 截断坑说明
│   ├── processed/
│   │   ├── dataset_5cycle.npz       # 12,000 帧 × 640 点 5 周期原始电压/电流波形 (20 类家电)
│   │   └── multi_load_diff/         # 152 条多负载差分事件特征/波形/V-I 图 + 100 条云端测试样本
│   └── reference_results/           # 原作者 5 场景多负载电量分解 CSV 参考产出
├── src/nilm/                        # ★ 核心 Python 算法包
│   ├── config.py                    # YAML -> 强类型 Dataclass 配置加载
│   ├── utils.py                     # 确定性随机种子、设备无关选择 (cuda/mps/cpu)、日志
│   ├── data/                        # PyTorch Dataset、严格时序块无泄漏划分、波形增强
│   ├── features/                    # 6400Hz/50Hz 查表 DFT、相量功率、V-I 轨迹、52->15 特征筛选
│   ├── models/                      # PyTorch NILMCNN1D / NILMCNN2D、LightGBM、WeightedEnsemble
│   ├── training/                    # 通用 PyTorch TorchTrainer (AdamW/CosineLR/AMP/checkpoint)
│   ├── multi_load/                  # 多负载 StepEventDetector、Hart 差分特征、LoadStateManager
│   ├── serving/                     # 云端推理引擎 (SingleLoadEngine/MultiLoadCloudEngine) + FastAPI
│   └── deployment/                  # [端侧桥接] PyTorch -> BN融合/INT8 Q7量化 -> NNoM、LGBM -> C 表
├── scripts/                         # 单一职责 CLI 脚本 (eda / select_features / train_* / evaluate / export_mcu)
├── tests/                           # pytest 单元测试 (特征、PyTorch 模型、FastAPI 接口、量化导出)
├── edge_mcu/                        # [隔离的端侧运行目标] 原 C99 MCU 固件 + 本机 PC 仿真 Makefile
└── docs/
    ├── 01_algorithm_architecture.md # 单负载/多负载算法架构与原仓库梳理
    ├── 02_signal_and_features.md    # 电力信号处理、特征工程与数据质量避坑
    ├── 03_pytorch_to_mcu_bridge.md  # ★ 写给 PyTorch/云端工程师的 MCU 工程化精讲
    └── legacy_reports/              # 原作者 N32G455 芯片评估与 NNoM 踩坑 HTML 报告备份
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

### 3. 端侧 MCU 工程化学习桥接（可选）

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

---

## 核心文档导航

1. [01. 算法全景与原仓库梳理](docs/01_algorithm_architecture.md)：单负载与多负载技术演进、模型选型与云端服务设计。
2. [02. 电力信号处理与特征工程](docs/02_signal_and_features.md)：6400 Hz / 50 Hz 整周期 DFT、复功率相量、V-I 轨迹与特征筛选，以及原数据的 3 个关键坑（电风扇 `int16 k=1` 归零、80% 滑窗泄漏、未对齐 FFT 相位）。
3. [03. 从 PyTorch / LightGBM 走向 Cortex-M4 MCU](docs/03_pytorch_to_mcu_bridge.md)：专为云端算法工程师撰写的端侧桥接指南（BN 代数融合、NCL→HWC 轴转换、INT8 Q7 移位量化、CMSIS-NN 4×4 权重交织、0 堆内存与金标回归验证）。
