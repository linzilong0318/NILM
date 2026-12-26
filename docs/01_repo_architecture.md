# 01. 原工程全景梳理与文件地图

本文回答：**原作者到底做了哪些工作？为什么 `SW/CODE/` 看起来很混乱？哪些文件缺原始数据跑不了、哪些可以立刻复现？**

---

## 1. 项目背景与硬件约束

- **任务**：非侵入式负荷识别（NILM, Non-Intrusive Load Monitoring）——仅通过配电箱总表/分路断路器（MCB1~MCB6）的同步电压/电流采样（6400 Hz，工频 50 Hz），识别当前接入的是 20 种家用电器中的哪一种，并估算各设备用电量。
- **20 类负载**（由 25 个原始采集文件汇总，其中 `LED1~LED6` 合并为 `LED灯`）：
  `0:LED灯, 1:吸尘器, 2:吹风机, 3:微波炉, 4:抽油烟机, 5:水泵, 6:洗碗机, 7:洗衣机含泵, 8:烘干机, 9:烤箱, 10:烧水壶, 11:电压力锅, 12:电取暖器, 13:电磁炉, 14:电视, 15:电风扇, 16:电饭煲, 17:空气炸锅, 18:空调, 19:跑步机`。
- **目标 MCU 芯片**（详见 `SW/CODE/nilm_algorithm/outputs/embedded_deploy/n32g455_deployment_eval.html`）：
  **国民技术 N32G455CEQ7** — ARM Cortex-M4F（带单精度 FPU + DSP SIMD），144 MHz，**512 KB Flash / 144 KB SRAM**。

---

## 2. 四条演进路线（为什么原目录显乱）

原作者在一个目录里迭代了 4 个阶段，且把中间产物、实验 PNG 截图、Windows `.exe`、重复 `.zip` 全提交到了 Git：

### 路线 1：单负载离线算法研发（`SW/CODE/nilm_algorithm/`）
- **核心思路**：读取 25 个预切分单负载 `.npz`（每个文件含 1 个负载从空载→稳态运行的完整录制，键名 `MCB{ch}_V` / `MCB{ch}_I`）→ 用 RMS 分箱 + Otsu 阈值找稳态段 → 切 **2 秒窗口（12800 点）、0.5 秒步长** + 4 倍轻量增强（加噪+循环相移）→ 三路融合模型：
  - **LightGBM**（权重 0.4）：52 维手工特征 → 3 步筛出 **15 维**
  - **1D-CNN**（权重 0.3）：中间 1 周期 128 点归一化电流波形
  - **2D-CNN**（权重 0.3）：128×128 V-I 轨迹灰度图
- **离线指标**：测试集 6700 样本融合准确率 99.99%（注意存在 75% 滑窗重叠）。
- **可运行性**：**缺少 `单负载切分/*.npz`、`单负载数据/`、`事件检测算法/`**，无法直接重跑 `train.py` / `recognize_all.py` / `pipeline.py`。但本分支的 `nilm_lab/steps/step02_feature_pipeline.py` 已利用 `dataset_5cycle.npz` 完整复现了 52→15 维特征筛选全流程。

### 路线 2：早期 MCU/NNoM 探索（`nilm_algorithm/convert_to_nnom*.py`, `retrain_cnn1d_nnom.py`, `outputs/nnom_c/`, `outputs/embedded_deploy/`）
- **核心产出**：
  - `outputs/nnom_c/nnom_conversion_report.html`：详细记录了从 TF 2.22 → TF 2.14 → NNoM v0.4.3 转换的 6 个大坑（最经典的是 `Conv->ReLU->BN` 无法 BN 融合导致迁移准确率暴跌到 5.6%）。
  - `outputs/embedded_deploy/n32g455_deployment_eval.html`：算出 **CNN2D 需要 ~459 KB SRAM，远超 N32G455 的 144 KB SRAM**，由此拍板在 MCU 端砍掉 CNN2D，并从 per-channel 量化切换为 CMSIS-NN 兼容的 **per-tensor** 量化。
- **为什么混乱**：硬编码了作者 Windows 路径 `D:\Workspace\PythonSpace\nnom_test\nnom-master` 和 `d:\Workspace\PythonSpace\NILM_嘉兴\`，且打包了一份未裁剪的 `nnom_core/`、`.exe` 和 `embedded_deploy.zip`（本分支已清理掉重复二进制/zip/未裁剪副本，保留 HTML 报告与全部 Python 源码）。

### 路线 3：多负载并发 & 云端部署（`SW/CODE/nilm_algorithm/multi_load/`）
- **背景**：真实家庭同时开多个电器，单负载绝对特征失效。
- **核心模块**：
  - 事件检测迭代 3 版：`event_detector.py`（GLRT + 30s 滑窗中位数基线）→ `event_detector_v5.py`（四路宽检测 + 验证）→ `step_detector.py`（纯功率/RMS 阶跃 + WBF 融合，被主流程 `nilm_pipeline.py` 选用）。
  - 差分特征（`differential_features.py`）：事件后稳态减事件前稳态（20 维差分特征 + 差分波形 + 差分 V-I 图）。
  - 活跃负载状态机与电量分解（`load_state_manager.py` + `nilm_pipeline.py`）。
  - 云端推理服务（`cloud_deploy/`）：FastAPI + Docker + LightGBM，30 维输入（前 20 维有效，后 10 维预留 0）。
- **可运行性**：原始多负载波形未上传，但仓库留有 `outputs/diff_train_data/`（152 条真实事件差分特征）和 `cloud_deploy/test_samples.csv`（100 条 30 维样本）。本分支 `step06_multiload_cloud_demo.py` 可直接复现！

### 路线 4：最终 MCU 工程化落地（`SW/CODE/nilm_mcu/`）★ 核心学习目标
- **重大工程重构**：
  - 窗口从 2 秒（12800 点）压到 **5 个工频周期 = 640 点 = 100 ms**；
  - 去掉 CNN2D，仅保留 **LGBM（1000 棵树，58 KB Flash）+ CNN1D（INT8 NNoM，13.6 KB 权重）**；
  - 纯 C99 实现全部信号处理、15 维特征提取、LGBM 树推理和裁剪版 NNoM 内核；
  - **0 字节 `malloc` 堆分配**，总占用仅 **~127 KB Flash / ~22 KB RAM**，单帧推理 **2.8~4.2 ms @ 144 MHz**；
  - 自带 **`data/dataset_5cycle.npz`**（12,000 帧原始 int16 波形）和 PC 端 C 金标验证体系（`test_pipeline.c` + `test_large.c`）以及精良的手册 `deployment_guide.html`！

---

## 3. 原代码文件速查表

| 路径 | 角色 | 缺原始数据能否运行？ | 学习优先级 |
|---|---|---|---|
| `SW/CODE/nilm_mcu/deployment_guide.html` | 嵌入式终端部署手册（架构/资源/集成示例） | 浏览器直接打开 | ★★★★★ |
| `SW/CODE/nilm_mcu/config/nilm_config.h` | MCU 全局宏定义、门限、特征顺序枚举 | C 头文件 | ★★★★★ |
| `SW/CODE/nilm_mcu/app/nilm.{h,c}` | 对外唯一 API `nilm_init()` / `nilm_process_frame()` | 可通过 `make c-test` 编译运行 | ★★★★★ |
| `SW/CODE/nilm_mcu/signal/signal_proc.{h,c}` | 128 点查表 DFT、相量功率、帧检测、CNN Q7 归一化 | 可编译运行 | ★★★★★ |
| `SW/CODE/nilm_mcu/feature/feature_extract.{h,c}` | 15 维特征（谐波 DFT + 2KB V-I 位图 + 解析 PCA） | 可编译运行 | ★★★★★ |
| `SW/CODE/nilm_mcu/model/lgbm.{h,c}` + `lgbm_model.{h,c}` | 60 行纯 C 树遍历 + 扁平只读数组表 | 可编译运行 | ★★★★★ |
| `SW/CODE/nilm_mcu/model/cnn1d.{h,c}` + `weights_cnn1d.h` | NNoM 静态内存池封装 + INT8 权重头文件 | 可编译运行 | ★★★★★ |
| `SW/CODE/nilm_mcu/nnom/` | 裁剪版 NNoM 运行时（仅留 7 个 int8 HWC 算子） | 可编译运行 | ★★★★☆ |
| `SW/CODE/nilm_mcu/tools/*.py` | 原作者的训练/导出/金标脚本（部分依赖 Windows/TF/nnom） | **已由 `nilm_lab/steps/step01~05` 全面跨平台重构替代** | ★★★☆☆ |
| `SW/CODE/nilm_algorithm/feature_extraction/*.py` | 离线 52 维 + 扩展特征源码 | 仅作算法参考（缺长波形） | ★★★☆☆ |
| `SW/CODE/nilm_algorithm/feature_selection/select_features.py` | 3 步特征筛选实现 | 由 `step02` 复现 | ★★★☆☆ |
| `SW/CODE/nilm_algorithm/multi_load/{step_detector,differential_features,load_state_manager,nilm_pipeline}.py` | 多负载事件检测、差分特征与电量分解状态机 | 仅作架构参考（缺多负载长波形） | ★★★☆☆ |
| `SW/CODE/nilm_algorithm/multi_load/cloud_deploy/` | FastAPI + LightGBM 云端服务 | `inference.py` 已在 `step06` 运行验证 | ★★★☆☆ |
| `SW/CODE/python/plot_waveforms.py` | 独立的 CSV ADC 波形绘图小脚本 | 缺 CSV 数据 | ★☆☆☆☆ |

---

## 4. 本分支 (`learn/reproducible-mcu`) 相对 `main` 做了什么清理？

为了让你打开目录树一眼就能看清核心工程，我们在新分支移除了以下**非源码冗余文件**（共瘦身 ~93 MB，原始文件仍完整保存在 `main` 分支中，随时 `git checkout main` 查看）：

- `SW/CODE/nilm_algorithm/multi_load/outputs/figures/`（600+ 张中间实验 PNG，~70 MB）
- `SW/CODE/nilm_algorithm/outputs/figures/recognition*/`（50 张 PNG）
- `SW/CODE/nilm_algorithm/outputs/embedded_deploy/nnom_core/`（与 `nilm_mcu/nnom/` 重复的未裁剪 NNoM 源码）
- `SW/CODE/nilm_algorithm/outputs/nnom_c/*.exe` 与 `SW/CODE/nilm_mcu/test/nilm_large.exe`（Windows 二进制）
- `SW/CODE/nilm_algorithm/outputs/nnom_c/**/reference_predictions.npz`（16 MB 过时缓存）
- `embedded_deploy.zip` 与 `cloud_deploy.zip`（重复打包的 zip）
- 全部 `__pycache__/`
