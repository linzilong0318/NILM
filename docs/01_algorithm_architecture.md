# 01. NILM 算法全景架构与原仓库梳理

本文从**机器学习算法工程师**视角，把原仓库（完整保留在 `main` 分支）中混杂的 4 条实验线索梳理清晰，并对应到当前分支重构后的标准包结构 `src/nilm/`。

---

## 1. 任务定义与业务场景

非侵入式负荷监测（NILM）通过配电箱单点高频电压/电流采样（6400 Hz，工频 50 Hz），在不给每个电器加装独立智能插座的前提下，完成两类任务：

1. **单负载稳态识别**（20 类家电）：给出一帧稳态波形，识别设备类别并输出有功功率。
2. **多负载并发分解**（家庭真实场景）：多个电器同时运行时，先检测投切事件（`on`/`off`），再对前后稳态做差分识别新投切的设备，最后用状态机累计每个设备的用电量（Wh）。

---

## 2. 原仓库四条线索 → 本分支清晰重构映射

| 原 `main` 分支线索 | 原工程痛点 | 重构后的标准位置 |
|---|---|---|
| `SW/CODE/nilm_algorithm/`（单负载离线算法） | 缺原始长波形无法重跑；TensorFlow/Keras 版本冲突；脚本耦合全局路径 | `src/nilm/{data,features,models,training}/` + `scripts/{eda,select_features,train_lgbm,train_cnn1d,evaluate_ensemble}.py`（全面迁移到 **PyTorch**） |
| `SW/CODE/nilm_algorithm/multi_load/`（组合负载 + 云端 FastAPI） | 存在 3 版事件检测器与 70MB 过程 PNG；测试集与训练源重合导致指标失真 | `src/nilm/multi_load/` + `src/nilm/serving/` + `scripts/train_multiload.py`（补齐 **PyTorch CNN2D** 与严格 3 折交叉验证） |
| `SW/CODE/nilm_algorithm/convert_to_nnom*.py`（早期 NNoM 试水） | 硬编码 Windows `D:\Workspace\...` 路径、依赖未上传的 `nnom-master` | `src/nilm/deployment/quantize_nnom.py`（直接输入 PyTorch `NILMCNN1D`，零外部工具依赖） |
| `SW/CODE/nilm_mcu/`（最终 Cortex-M4 固件） | 嵌入在 PCM `SW/CODE/` 目录下，混杂 `.exe`/`.bat` | 独立隔离到 `edge_mcu/`，通过 `scripts/export_mcu.py` 与 `edge_mcu/Makefile` 桥接 |

---

## 3. 核心算法架构（云端主线）

### 3.1 单负载多模态融合（`scripts/train_lgbm.py` + `scripts/train_cnn1d.py` + `scripts/evaluate_ensemble.py`）

```text
640 点同步 V/I 帧 (100ms @ 6400Hz)
  │
  ├─► [帧有效性门控] check_frame_validity() ──► 无电压 / 投切暂态 / 空载 直接短路返回
  │
  ├─► 分支 1（物理先验特征）: extract_mcu_features() [15维] ──► LightGBM (50轮×20类=1000树) ──┐
  │                                                                                            ├─► WeightedEnsemble ──► 类别 + 置信度 + 功率
  └─► 分支 2（端到端波形）  : extract_cycle_waveform() [128点] ─► PyTorch NILMCNN1D (14K参数) ─┘    (0.571 LGBM + 0.429 CNN1D)
```

- **为什么保留“树模型 + 轻量 CNN”双分支？**
  LightGBM 擅长利用有量纲的物理特征（基波导纳 `y1_mag`、无功功率 `q_reactive`、各次谐波绝对幅值）精准区分功率等级；PyTorch `NILMCNN1D` 直接学习归一化后的单周期波形形态，不受绝对电流幅值缩放影响，两者在物理意义上天然互补。
- **为什么云端多了一个 `NILMCNN2D`（`src/nilm/models/cnn2d.py`）？**
  离线原方案还包含对 `128×128` V-I 李萨如轨迹图建模的 2D-CNN（权重 0.3）。该模型在云端内存毫无压力，但在 MCU 端因激活张量需要 ~459 KB SRAM 超过目标芯片 144 KB 上限而被砍掉。本分支保留 PyTorch `NILMCNN2D` 并在 `scripts/train_multiload.py` 中直接用于多负载差分 V-I 图建模。

### 3.2 组合负载流水线与云端服务（`src/nilm/multi_load/` + `src/nilm/serving/`）

1. **事件检测**（`StepEventDetector`）：0.1 s 分箱计算有功功率 $P$ 与电流 RMS → 前后 0.5 s 中位数差分 → $|\Delta P| \ge 20\text{ W}$ → 不应期 + 持续保持滤波 + 2 s WBF 合并。
2. **Hart 稳态差分特征**（`DifferentialFeatureExtractor`）：计算事件后稳态减事件前稳态的 20 维增量（`delta_p/q/s/pf/rms`、`delta_y_*`、`delta_i3/5/7` 及上下文 `pre_p/q`、`post_p/q`），消除背景并发负载叠加。
3. **活跃负载状态机**（`LoadStateManager`）：`on` 事件入栈、`off` 事件按最接近 $|\Delta P|$ 匹配出栈并积分用电量（Wh）。
4. **FastAPI 云端推理**（`src/nilm/serving/api.py`）：提供 `POST /predict/single`（640 点原始帧）、`POST /predict/multiload`（30 维扩展协议：20 维有效 + 10 维预留 0）与 `/health`、`/labels` 端点，并通过 `pytest` 的 `TestClient` 覆盖自动化测试。

---

## 4. 数据划分与真实泛化评估原则

在 `src/nilm/data/splits.py` 中，所有训练脚本默认**同时报告两种切分策略**：
1. **`split_temporal_block`（推荐主基准，零泄漏）**：对每个负载把 `(原始帧, 加噪帧)` 成对绑定，按时间顺序划分为前 70% 训练 / 中 15% 验证 / 后 15% 测试，并在块边界跳过 5 个窗口，彻底消除 80% 滑窗重叠造成的数据泄漏。
2. **`split_stratified_random`（复现原工程对照）**：与原作者一致的分层随机切分，仅用于与原 MCU 金标基线做公平对比。

同样地，多负载 152 条事件数据（`scripts/train_multiload.py`）使用**无增强泄漏的严格 3 折分层交叉验证**来衡量真实泛化，避免重蹈原工程把训练集样本直接放进 `test_samples.csv` 导致 100% 虚高的覆辙。
