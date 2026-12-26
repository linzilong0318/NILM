# NILM 工程梳理与 MCU 工程化可复现学习指南

> 本分支（`learn/reproducible-mcu`）在保留 `main` 分支原始工程完整历史的前提下，清理了约 93 MB 的实验截图、Windows `.exe` 和重复压缩包，并围绕仓库中**唯一完整的原始波形数据 `SW/CODE/nilm_mcu/data/dataset_5cycle.npz`**（及多负载现存差分数据），重构了一套**零 TensorFlow/PyTorch 依赖、一键端到端可复现、专为 Python/云端算法工程师设计的 MCU 工程化学习套件**。

---

## 1. 30 秒一键跑通全链路

只需本机已有的 `python3`（`numpy / scipy / scikit-learn / lightgbm / pandas`）和 `cc / make`（macOS/Linux 自带），无需 GPU、无需安装 TensorFlow/PyTorch/NNoM 外部仓库：

```bash
# 一键按顺序执行 Step 1 ~ Step 6 + 真实 MCU C 引擎编译验证 + 单帧全流程解剖
make all
```

也可以按学习进度分步运行：

| 命令 | 内容 | 重点学习目标 |
|---|---|---|
| `make step1` | 探索 `dataset_5cycle.npz` 与信号公式镜像校验 | 看清 5 周期 int16 数据结构，亲眼见到「电风扇 `k=1` 量化归零」陷阱 |
| `make step2` | 从 640 点原始波形提取 52 维特征 → 3 步筛选 | 理解方差/相关性(MI)/LGBM Gain 筛选，发现原工程「未对齐谐波相位」问题 |
| `make step3` | 训练 MCU 版 LGBM + 滑窗泄漏审计 + 导出纯 C 数组表 | 对比随机划分 vs 严格时序块划分；把 1000 棵树压平为 58 KB 只读 C 表（误差 `6.66e-16`） |
| `make step4` | 纯 NumPy 训练 CNN1D + BN 融合 + INT8 Q7 量化 + 导出 NNoM 头文件 | **不把量化当黑盒**：亲手看懂 Conv-BN 融合、Q-format 移位推导与 CMSIS-NN 4×4 权重重排 |
| `make step5` | 生成 43 帧边界金标 + 1000 帧大金标 + 编译运行真实 MCU C 代码 | 用本机 C 编译器链接原版 `SW/CODE/nilm_mcu/` 源码，完成 Python vs C bit 级验收 |
| `make c-trace` | 单帧 MCU 推理全过程逐环节解剖（支持 `./nilm_lab/c_sim/build/reproduced/nilm_trace <帧号>`） | 直观看到 640 点 ADC 码值如何经过 DFT、2KB 位图、1000 棵树、INT8 CNN 产出最终结果 |
| `make step6` | 组合负载差分特征与云端 LightGBM 推理复现 | 连接单负载端侧方案与多负载云端方案，理解真实并发场景的难度 |
| `make c-orig` | 编译运行原作者原始 C 权重作为基线对照 | 直观对比复现模型（CNN INT8 **97.07%**）与原工程模型（CNN INT8 **82.62%**） |

---

## 2. 一张图看懂原工程为什么显得混乱（以及如何分清主线）

原工程 `SW/CODE/` 实际上把作者先后做过的 **4 条演进路线** 混放在一起：

```mermaid
flowchart LR
    T1["路线 1：单负载离线算法<br/>SW/CODE/nilm_algorithm/<br/>2s 窗 / 52→15维 / LGBM+CNN1D+CNN2D<br/>(缺原始长波形，不可直接重训)"]
    T2["路线 2：早期 NNoM 试水<br/>convert_to_nnom*.py<br/>outputs/nnom_c & embedded_deploy<br/>(踩坑：CNN2D 爆 SRAM、Conv-ReLU-BN 顺序错)"]
    T3["路线 3：多负载并发 & 云端<br/>nilm_algorithm/multi_load/<br/>事件检测 v1→v5→step_detector<br/>差分特征 + 状态机 + FastAPI"]
    T4["路线 4：最终 MCU 工程化落地 ★<br/>SW/CODE/nilm_mcu/<br/>5周期(640点) / 0堆内存 / 22KB RAM<br/>LGBM扁平表 + CNN1D(INT8/NNoM)"]

    T1 --> T2 --> T4
    T1 --> T3
```

---

## 3. 目录导航

```text
NILM-develop_own/
├── LEARNING_GUIDE.md                   # 本文档（总入口与学习路线图）
├── Makefile                            # 一键运行全部 6 步实验与 C 仿真
├── docs/                               # 专为 Python/云端背景撰写的 4 篇深度讲义
│   ├── 01_repo_architecture.md         # 原仓库全景梳理、文件地图、缺失数据说明
│   ├── 02_signal_and_features.md       # 6400Hz/50Hz 整周期 DFT、相量功率、2KB V-I 位图、解析 PCA
│   ├── 03_mcu_engineering.md           # ★ MCU 工程化精解（0 堆内存、Q7 量化、BN 融合、LGBM 树表、CMSIS-NN）
│   └── 04_multi_load_and_cloud.md      # 组合负载事件检测演进、差分特征与云端 FastAPI 架构
├── nilm_lab/                           # 全新整理的端到端可复现学习工程
│   ├── common/
│   │   ├── config.py                   # 统一常量（与 C 端 nilm_config.h 严格对齐）
│   │   ├── dataset.py                  # 数据加载 + 随机划分 vs 严格时序块无泄漏划分
│   │   └── signal_features.py          # Python/C 逐公式镜像信号处理 + 52 维特征提取
│   ├── steps/
│   │   ├── step01_explore_data.py      # Step 1: 数据探索与 int16 定标截断诊断
│   │   ├── step02_feature_pipeline.py  # Step 2: 52→15 维三步特征筛选复现
│   │   ├── step03_train_export_lgbm.py # Step 3: LGBM 训练、泄漏审计与纯 C 导出
│   │   ├── step04_train_quantize_cnn1d.py # Step 4: 纯 NumPy CNN1D + BN 融合 + Q7 量化 + NNoM 导出
│   │   ├── step05_gen_golden_and_verify.py # Step 5: 金标生成 + 真实 MCU C 引擎回归验收
│   │   └── step06_multiload_cloud_demo.py  # Step 6: 多负载差分特征与云端推理复现
│   └── c_sim/
│       ├── Makefile                    # 支持 MODEL=reproduced 与 MODEL=original 无缝切换编译
│       └── demo_trace.c                # 单帧全流程逐环节解剖程序
└── SW/CODE/                            # 清理掉 93MB 冗余图片/exe/zip 后的原工程源码（供对照阅读）
    ├── nilm_mcu/                       # 原作者最终 MCU C 固件 + dataset_5cycle.npz + deployment_guide.html
    └── nilm_algorithm/                 # 原作者离线单负载、多负载与云端部署源码 + diff_train_data
```

---

## 4. 推荐 5 天学习路线（面向 Python/云端背景）

1. **Day 1 — 摸清全局与数据**：先读 [`docs/01_repo_architecture.md`](docs/01_repo_architecture.md)，运行 `make step1`，弄清 20 类负载、640 点 5 周期帧结构，以及原工程数据里的两个坑。
2. **Day 2 — 掌握电力信号与轻量化特征**：读 [`docs/02_signal_and_features.md`](docs/02_signal_and_features.md)，运行 `make step2`，然后**左右分屏对照阅读** [`nilm_lab/common/signal_features.py`](nilm_lab/common/signal_features.py) 和 [`SW/CODE/nilm_mcu/feature/feature_extract.c`](SW/CODE/nilm_mcu/feature/feature_extract.c)——这是从 Python 算法过渡到嵌入式 C 代码的最佳入门！
3. **Day 3 — 树模型上 MCU（零依赖纯 C）**：读 [`docs/03_mcu_engineering.md`](docs/03_mcu_engineering.md) 第 1~4 节，运行 `make step3`，对照阅读 [`nilm_lab/steps/step03_train_export_lgbm.py`](nilm_lab/steps/step03_train_export_lgbm.py) 与仅 61 行的 [`SW/CODE/nilm_mcu/model/lgbm.c`](SW/CODE/nilm_mcu/model/lgbm.c)。
4. **Day 4 — CNN 量化与 NNoM 部署全拆解（重点！）**：精读 [`docs/03_mcu_engineering.md`](docs/03_mcu_engineering.md) 第 5~7 节，运行 `make step4 && make step5 && make c-trace && make c-size`，看懂 BN 融合、`bias_lshift/output_rshift`、CMSIS-NN 4×4 权重交织、静态内存池和金标验证体系。
5. **Day 5 — 拓展到组合负载与云端架构**：读 [`docs/04_multi_load_and_cloud.md`](docs/04_multi_load_and_cloud.md)，运行 `make step6`，理解单负载 MCU 方案走向真实家庭多负载场景还需要迈过哪些坎。

---

## 5. 实测复现结果与原工程对照

以下结果全部由本分支 `make all` 在 macOS 本机真实跑通验证：

| 实验指标 | 原工程基线 (`MODEL=original`) | 本分支复现 (`MODEL=reproduced`) | 说明 |
|---|---:|---:|---|
| 15 维特征 C vs Python 最大相对误差 | `1.228e-3` | `1.228e-3` | `feature_extract.c` float32 vs Python float64 |
| 功率 C vs Python 最大相对误差 | `2.842e-6` | `2.842e-6` | 128 点查表基波 DFT |
| LGBM 单独精度（随机划分 1000 帧有效帧） | 99.89% (885/886) | 99.89% (885/886) | 1000 棵树，Flash 58.1 KB，C 复算偏差 `6.66e-16` |
| LGBM 严格时序块无泄漏划分（测试集 1800 帧） | 未评估 | **99.06%** (有效帧 99.01%) | 消除 80% 滑窗重叠泄漏后的真实泛化 |
| **CNN1D INT8 精度（真实 NNoM C 引擎，886 有效帧）** | 82.62% (732/886) | **97.07%** (860/886) | 纯 NumPy 训练 + 手写 BN 融合 & Q7 量化，**0% 量化掉点** |
| **端到端融合精度（真实 MCU C 固件，1000 帧）** | 100.00% (886/886) | **100.00%** (886/886) | 43 帧边界测试 + 1000 帧大金标全部 `PASS` |
| MCU 资源预算（Cortex-M4F N32G455） | Flash ~127KB / RAM ~22KB | Flash ~125KB / RAM ~22KB | **0 字节动态堆内存 (`malloc`)**，单帧 2.8~4.2ms @144MHz |
| 多负载云端 LGBM（151 条真实事件 3 折 CV） | 仅测已见样本 100% | **61.59%** (Macro-F1 50.79%) | 揭示小样本多负载并发的真实挑战 |

---

## 6. 学习中必须知道的原工程 5 大“工程坑”

这些不是小毛病，而是真实工业界做算法→MCU 落地最常踩的坑，已在本套件各步骤中通过代码直接复现并剖析：

1. **ADC 定标 `k=1` 导致小电流负载被量化归零**（Step 1 揭示）：原脚本直接 `np.rint(i)` 转为 `int16`（1 LSB = 1 A），电风扇电流峰值 `< 0.5 A` 全部变成 `0`，98.75% 被帧检测判为无负载；LED 灯也只剩 `{-1, 0, 1}` 三阶梯。工程上必须用 mA 级定标（如 1 LSB = 1 mA）。
2. **80% 重叠滑窗的随机划分泄漏**（Step 3 揭示）：5 周期窗口步长仅 1 周期且附带加噪副本，随机划分会导致几乎完全相同的波形同时落入 train/test，使指标虚高。
3. **未对齐基波的 FFT 相位变成白噪声**（Step 2 揭示）：原 `fft_features.py` 直接取 `np.angle(X[h])` 未减 `h * phase1`，受截取起始点影响变成 `[-\pi, \pi]` 均匀随机噪声而被筛除；改用相对相位后 `phase5`/`phase3` 立刻跃居前十。
4. **`Conv -> ReLU -> BN` 无法做 BN 融合**（Step 4 揭示）：原 `train_cnn1d_mcu.py` 代码里仍残留 `Conv1D(..., activation='relu')` 后接 `BN` 的错误写法（虽然保存的 `.keras` 已重训修正）。部署到 NNoM/TFLM/CMSIS-NN 必须严格写成 `Conv -> BN -> ReLU`。
5. **NNoM/CMSIS-NN 的 `local_softmax_q7` 是 2 的幂次近似**（Step 5 & `docs/03` 揭示）：为了避免 MCU 上调用 20 次 `expf`，NNoM 用位运算 `1 << (x - base)` 近似 Softmax，虽保住了 `argmax`，但会让概率值与浮点 Softmax 出现偏差（调融合权重时必须知情）。
