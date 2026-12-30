# Data Directory

本分支包含原仓库中所有实际上传的可用数据，统一整理在 `data/` 下：

## 1. `data/processed/dataset_5cycle.npz`（单负载主数据集）
- **来源**：由原作者从 25 路单负载原始采集波形（6400 Hz，50 Hz 工频）提取稳态段后，按 1 周期步长滑窗切分为 5 周期（640 点 = 100 ms）帧，并配对 1 条 30~40 dB 加噪副本生成。
- **数组结构**：
  - `frame_v`: `(12000, 640) int16` — 同步电压波形（单位 V，定标系数 `k=1`）
  - `frame_i`: `(12000, 640) int16` — 同步电流波形（单位 A，定标系数 `k=1`）
  - `X_feat`: `(12000, 15) float32` — 15 维手工稳态特征（功率/导纳 + 谐波 + V-I 轨迹）
  - `X_wave`: `(12000, 128) float32` — 中间 1 个工频周期（索引 256..383）归一化电流波形
  - `y`: `(12000,) int32` — 类别 ID（`0..19`，共 20 类，其中 `LED1~LED6` 合并为 `0: LED灯`）
  - `load`: `(12000,) str` — 原始采集负载名（25 个负载，每个 480 帧）
- **已知数据质量问题**（`scripts/eda.py` 会自动复现诊断）：
  1. **小电流 int16 截断**：由于直接按 `1 LSB = 1 A` 四舍五入，`电风扇 (class 15)` 99.97% 的电流采样点被归零，474/480 帧被判为无负载；`LED灯`/`电视`也仅剩 `{-1, 0, 1}` 三个台阶。
  2. **相邻滑窗 80% 重叠**：同一负载内相邻窗口重叠 4 个周期，且 `(2k, 2k+1)` 成对为原始/加噪副本，因此随机划分存在严重泄漏；本项目默认同时提供**严格时序块无泄漏划分**与**原版随机划分**对照。

## 2. `data/processed/multi_load_diff/`（组合负载差分特征数据）
- `diff_features.csv` & `labels.csv`：152 条真实投切事件（107 条多负载并发 + 45 条单负载）的 20 维 Hart 差分特征。
- `diff_waveforms.npz`：`(152, 128) float32` 差分电流周期波形。
- `diff_vi_images.npz`：`(152, 128, 128) float32` 差分 V-I 轨迹图。
- `cloud_test_samples.csv`：100 条 30 维云端 API 协议格式测试样本（前 20 维有效 + 后 10 维预留 0）。

## 3. `data/jiaxing/`（整合自 `liuzhuo_feature/nilm_algo` 嘉兴交付包，路线 B）

新分支补齐了原 `develop_own` 中缺失的高质量原始浮点波形与真实多负载长时序数据，我们精选了约 13 MB 最具学习价值的核心子集：

- **`data/jiaxing/raw_clips/`**：58 个真实 1 秒 6400 Hz float64 原始采集 `.npz` 片段（`timestamp`, `MCB{ch}_V`, `MCB{ch}_I`）及 `manifest.csv`。无 1 A 量化截断，覆盖全部 21 类（38 个多负载范围内 + 20 个范围外），用于 27 维特征提取、开放集拒识及 Python↔C99 SIL 校验。
- **`data/jiaxing/steady_all21/`** 与 **`steady_multiload/`**：2133×104（21 类，新增`冰箱`）和 1143×104（11 类，严格按片段组隔离）结构化数据集，同时内嵌 `Xw (N, 2, 128)` 整周期平均 V/I 波形及 `group / session / split / fold` 诚实分组字段。
- **`data/jiaxing/events/`**：真实 30 分钟多负载会话 `PM_1127_A` / `PM_1127_B` 的 1 Hz / 5 Hz 总线功率序列，以及 `standard (gap=10s, 129条)`、`expanded (gap=5s, 143条)` 支路完备真值表。
- **`data/jiaxing/disagg/`**：`PM_1127_A/B_aligned.npz`（四方法支路功率估计 vs 6 支路实测真值 `P_true`）及 `events_detected.csv`（509 条检测事件，用于事件驱动电量账本 `safe+ignore` vs `legacy+track` 对照）。

## 4. 未纳入仓库的大文件说明
嘉兴完整原始采数（约 15.6 GB）与原专利重复 PDF/DOCX 归档未复制进学习分支；如需查阅完整专利交底书或学位论文式长报告，可直接切换或用 `git show` 查阅 `liuzhuo_feature/nilm_algo` 分支下的 `DOC/Patent/` 与 `SW/SDD/`。
