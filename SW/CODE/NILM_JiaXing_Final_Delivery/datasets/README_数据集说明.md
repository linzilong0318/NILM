# 直接可用的训练/验证/测试结构化数据集说明

> **2026-12-28 复核修订**：半波不对称度 `halfwave` 修正为整周期平均电流按基波半周期移位相加 / 去均值 Irms（与窗长无关），
> 缓存、数据集、3 个模型与 C 特征实现已同步重算；下列指标均为修订后重新实测。
>
> **2026-12-27 更新（27 维含相位扩展 + 混合守门主口径）**：为满足 100 kB RAM / 400 kB Flash 与低延时，主训练/部署流程为
> **27 维特征（compact21 + phase6）→ compact16 主分类器 + phase20 含谐波相位守门（multiload）**，对应目录
> `steady_all21_compact/`、`steady_multiload_compact/` 与 `steady_all21_phase27/`、`steady_multiload_phase27/`。
> 原 104 维数据集保留作为完整特征基线与对比参考。
> compact16 主模型结果：all21 test **0.9938**（5 折分组 CV 0.6142±0.1502）；multiload test **1.0000**（5 折分组 CV **0.9606±0.0390**）。
> phase20 备选/守门模型结果：multiload val 0.9947 / test 1.0000 / 5 折 CV 0.9393±0.0459，范围外 20 片段拒识 **100%**、接受即正确 **100%**；
> 守门仅拒绝、不改变主分类器 top1。训练与导出：`python scripts/s48_train_test.py --feature-set compact --export-c`（导出 3 个 C 模型）。

本目录由 `scripts/s47_prepare_datasets.py` 从 `outputs/cache/t2/steady_feats.npz` 确定性生成，
无需再读 15.6 GB 原始数据即可直接训练与测试。特征为稳态 1 s 窗的 104 维特征
（`nilm_jx/features/steady.py::window_features`，与原始数据重建流程一致）。

## 1. 目录与文件

```text
datasets/
├─ README_数据集说明.md
├─ datasets_summary.json            ← 生成汇总（含 sha256/划分/类别统计）
├─ steady_all21/                    ← 21 类完整 104 维基线（同片段随机划分/Top30 对比参考）
├─ steady_multiload/                ← 多负载 104 维基线（按片段组划分）
├─ steady_all21_compact/            ← 21 类紧凑 21 维候选特征（compact16 主模型）
├─ steady_multiload_compact/        ← 多负载 11 类紧凑 21 维（compact16 主模型）
├─ steady_all21_phase27/            ← ★27 维含谐波相位扩展（phase20 备选/守门）
├─ steady_multiload_phase27/        ← ★27 维含谐波相位扩展（phase20 备选/守门）
│  └─ 每个目录均含 train/val/test.csv、dataset.npz、feature_schema.json、
│     class_map.json、dataset_card.json
```

CSV 列（UTF-8-SIG，可直接 Excel/pandas 打开）：

| 元数据列 | 说明 |
|---|---|
| `sample_id` | 样本唯一 id（`group@t_center`） |
| `split` | `train` / `val` / `test` |
| `source` | `single`（单负载切分）/ `split`（多负载切分） |
| `session` | 会话名：`AM` / `PM_batch1` / `PM_batch2` / `single_load` |
| `group` | 片段组（单负载片段 / 多负载切分片段的唯一组 id） |
| `class_label` | 真值类别（中文，共 21 类） |
| `fold` | 分组 5 折交叉验证折号（按 group 分组，供诚实 CV 复算） |
| `p_w, v_rms, i_rms, dominant, t_center, raw_file` | 窗功率/电压/电流、主档位标记、窗中心时刻、来源片段名 |

其后 104 列为 `feature_schema.json` 中 `feature_names` 顺序的特征值。`dataset.npz` 键：
`X(2133/1143×104 float64)`, `y`, `ids`, `group`, `session`, `source`, `split`, `fold`,
`p_w`, `v_rms`, `i_rms`, `dominant`, `t_center`, `raw_file`, `feat_names`, `Xw(n×2×128 float32)`。

## 2. steady_all21（21 类）

- 规模：**2133 窗 × 104 维 × 21 类**；`source`：单负载 990 / 多负载 1143；
  会话：AM 482 / PM_batch1 655 / PM_batch2 6 / single_load 990。
- 划分：`stratified_window_random(seed=42, 70/15/15)`：
  **train 1493 / val 320 / test 320**，三个 split 均覆盖全部 21 类。
- **口径警告（务必阅读）**：该固定划分是窗口级分层随机，同一片段的相邻窗会同时出现在训练与测试，
  属于“单负载同片段上限口径”（kNN 测试 0.9875），**不能直接当跨片段/跨会话现场精度**；
  `dataset_card.json` 已明确标注。请同时使用 `fold` 列复算 5 折分组 CV（诚实口径）。
- 同时提供：`outputs/models/steady_all21_knn_deploy.json`（可部署 kNN，与 C 端共用）、
  `outputs/models/steady_all21_knn_native.npz`、`outputs/models/test_predictions_steady_all21.csv`。

参考结果（`outputs/metrics/train_test.json`，训练阶段仅在 train 上拟合 Fisher-30/标准化）：

| 模型 | train acc | val acc | test acc | test macro-F1 |
|---|---|---|---|---|
| 可部署 kNN(k=5, distance) | 1.0000 | 0.9656 | **0.9875** | 0.9764 |
| GaussianNB | 0.8399 | 0.8500 | 0.8719 | 0.8000 |
| RandomForest(80 树) | 0.9993 | 0.9906 | 0.9969 | 0.9960 |
| kNN 5 折**分组** CV（诚实口径） | — | — | **0.6469 ± 0.1522**（min 0.4976 / max 0.9136） | macro-F1 0.4369 |

> 分组 CV 0.6469 与既有报告 §12.8 的 0.647 完全一致：单负载 19 个类大多只有 1 个片段，
> 留组即“未见类”，这是类别覆盖不足的诚实反映，不是模型训练代码问题。
> 实际现场建议使用开放集拒识 + 每类 2 窗入库（见 `s45_open_set_enroll.py`，95.17%）。

## 3. steady_multiload（多负载现场 11 类，按片段组划分）

- 规模：**1143 窗 × 104 维 × 11 类**（AM/PM_batch1/PM_batch2 多负载切分）。
- 划分规则（`group_aware_multiload_split(seed=42)`）：
  - 片段组数 ≥3 的类：约 15% 组给 val、15% 组给 test（各至少 1 组），其余 train；
  - 组数 = 2 的类（电取暖器）：1 组 train / 1 组 test；
  - 组数 = 1 的稀有类（吸尘器、吹风机、电风扇）：整组留在 train。
- 结果：**train 765（11 类）/ val 190（7 类）/ test 188（8 类：LED照明、冰箱、抽油烟机、
  洗衣机、电取暖器、电视、电饭煲、空调）**，val/test 组与 train 组完全无交集（无同片段泄漏）。
- 注意：test 不包含 3 个单片段稀有类（吸尘器/吹风机/电风扇），因此固定 test 指标只覆盖
  较充分的 8 类；这 3 类的未见组泛化应通过开放集拒识 + 每类 2 窗入库（脚本 s45）评估。

参考结果：

| 模型 | train acc | val acc | test acc | test macro-F1 |
|---|---|---|---|---|
| 可部署 kNN(k=5, distance) | 1.0000 | 1.0000 | **1.0000** | 1.0000 |
| GaussianNB | 0.9320 | 0.8947 | 0.9521 | 0.7735 |
| RandomForest(80 树) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| kNN 5 折**分组** CV（`fold` 列，全部 11 类） | — | — | **0.9605 ± 0.0407**（min 0.9103 / max 0.9962） | macro-F1 0.8579 |

- 5 折分组 CV 0.9605 与既有报告完全一致；固定 group test 1.0 说明所选 8 类的未见片段组可分性很好。
- 开放集门限（训练集留一组 group-LOO kNN 距离 5% 分位，目标已知接受率 95%）：
  `steady_multiload` 阈值 **-0.45245**，`steady_all21` 阈值 **-3.16969**（写入模型 JSON/头文件）。

## 4. 使用方式

```powershell
$py = "C:\Users\dychint\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"

# 1) 从缓存重建数据集与原始格式抽样片段（可选；本包已生成好）
& $py -X utf8 scripts\s47_prepare_datasets.py

# 2) 训练 compact16 主模型 + phase20 含相位备选/守门模型，并导出 3 个 float32 C 模型（默认 --feature-set compact）
& $py -X utf8 scripts\s48_train_test.py --feature-set compact --export-c
#    如需复算旧 104 维/Top30 基线：加 --feature-set full104（输出 train_test_full104.json）

# 3) 原始采集格式离线抽样预测
& $py -X utf8 scripts\s49_offline_predict.py --input data\raw_format\clips
```

`s48_train_test.py` 读取本目录 `dataset.npz`，流程严格：Fisher 选特征与标准化只在 train 拟合
（5 折 group CV 在每折训练折内重新拟合），产出：
`outputs/metrics/train_test.json`、`outputs/models/steady_{all21,multiload}_knn_deploy.json`、
`outputs/models/steady_{all21,multiload}_phase20_knn_deploy.json`、
`outputs/models/test_predictions_steady_*.csv`、`firmware/include/nilm_model.h`、
`firmware/src/nilm_model_data.c`（3 个模型：multiload 765×16、all21 1493×16、guard_multiload 765×20）。

27 维扩展特征（新增 6 维）为：`h2_cos, h3_cos, h3_sin, h5_sin, vi_minor, vi_aspect`；前 21 维与
`compact_features` 完全一致。离线抽样预测 `s49_offline_predict.py` 对 `steady_multiload` 叠加 phase20 守门：
`ACCEPT = base_accept (compact16) AND guard_accept (phase20)`，`steady_all21` 仅用 compact16。
C 端可通过 `--model multiload|all21|phase20` 选择模型（`phase20` 为 20 维含相位备选模型）。

## 5. 特征与口径说明

- 104 维 = power(10) + current(7) + harm(44: 2..15 次谐波 ratio/cos/sin + THD + 奇偶比) +
  tf(19: 6 频带 + 谱熵 + db4 5 层小波 6 + STFT 5 频带 + 调制指数) +
  shape(5) + wave(7) + env(3: Hilbert 包络) + vi(9: V-I 轨迹几何)。
- 特征名/量纲/分组详见 `feature_schema.json`；Python 实现见 `nilm_jx/features/steady.py`、
  `spectro.py`、`nilm_jx/utils/signal.py`；C 实现见 `firmware/src/nilm_features.c`（SIL 实测
  58 片段 ×27 维紧凑+相位特征最大绝对误差 1.18e-7；旧 104 维归档在 `outputs/legacy_104/`）。
- `p_rel_std/p_skew/dp_ratio/p_peak_rel` 4 个依赖片段稳态基线的特征在原始单窗直接提取时取
  `window_features` 默认口径（0/0/P/1）；它们不在两个部署模型的 Fisher-30 中，不影响推理。
