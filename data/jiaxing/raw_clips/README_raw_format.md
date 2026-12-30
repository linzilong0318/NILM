# 抽样预测用原始采集格式数据说明（data/raw_format/）

本目录提供**直接可用于离线抽样预测**的原始采集格式 `.npz` 片段，键名/结构与现场采集/切分文件
完全一致（不放任何派生特征或额外数组，真值放在独立 manifest 中）：

```python
with np.load("data/raw_format/clips/rawclip_all21_001_ch3.npz") as z:
    z["timestamp"]   # 原始时间戳切片（来自采集文件）
    z["MCB3_V"]      # 该支路电压原始波形（float64，6400 点 = 1 s @ 6400 Hz）
    z["MCB3_I"]      # 该支路电流原始波形（float64，6400 点）
```

## 1. 内容与规模

- `clips/`：**58 个 1 s 原始片段**（约 5.8 MB，每片段只含该样本所在支路的 `MCB{ch}_V`、`MCB{ch}_I` 与 `timestamp`）：
  - **42 个**来自 `datasets/steady_all21` 的 test 划分，覆盖全部 **21 类**（每类 2 个窗，取时间分散的首/尾测试窗）；
  - **16 个**来自 `datasets/steady_multiload` 的 test 划分，覆盖测试集全部 **8 类**（每类 2 个窗：
    LED照明、冰箱、抽油烟机、洗衣机、电取暖器、电视、电饭煲、空调）。
- `manifest.csv`：逐片段真值与溯源（`clip_file, dataset, split, sample_id, true_class, source, session, group,
  branch, raw_file, t_center, sample_start, n_samples, fs, p_w, v_rms, i_rms, multiload_dataset_split,
  in_multiload_classes`）。
- `manifest.json`：同内容 JSON 版本。
- 说明：`dataset` 为 `all21` 表示来自 21 类数据集的测试片段；为 `multiload` 表示来自多负载数据集的测试片段。
  这些片段由 `scripts/s47_prepare_datasets.py` 从原始切分文件按结构化样本的 `t_center` 精确切出，
  可直接用 `nilm_jx.features.steady.window_features` / `scripts/s49_offline_predict.py` 复算特征。

> 原始**连续多通道流**样本仍在 `data/raw_samples/`：
> `multiload_AM_15s_6branch.npz`、`multiload_AM_5min_6branch.npz`（6 支路 + `UaN/UbN/UcN_I` + timestamp），
> 以及单负载 `single_吹风机_157s.npz`、`single_LED3_13s.npz`、`single_空气炸锅_145s.npz`；
> 它们同样是原始采集格式，可用于较长时段的波形/事件分析。

## 2. 离线抽样预测用法

```powershell
$py = "C:\Users\dychint\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"

# 预测 data/raw_format/clips 下全部 58 个片段（自动读取 manifest 真值并统计）
& $py -X utf8 scripts\s49_offline_predict.py --input data\raw_format\clips --out outputs\offline_predict

# 也可只测单个片段，或对原始流取中心 1 s / 扫描全部 1 s 窗（--window-mode center|scan --stride-s 0.5）
& $py -X utf8 scripts\s49_offline_predict.py --input data\raw_format\clips\rawclip_all21_001_ch3.npz
& $py -X utf8 scripts\s49_offline_predict.py --input data\raw_samples\multiload_AM_15s_6branch.npz --channel 1 --window-mode scan
```

脚本流程：读取原始 `.npz` → 选通道并切 1 s 窗 → `phase_features` 提取 27 维特征（compact21+phase6）→
`outputs/models/steady_{all21,multiload}_knn_deploy.json`（compact16 主模型）推理；
`steady_multiload` 再叠加 `steady_multiload_phase20_knn_deploy.json`（20 维含谐波相位守门），
`ACCEPT = base_accept AND guard_accept`（守门仅拒绝、不改 top1）；`steady_all21` 不启用守门。
输出 top1/top2/置信度/开放集分数/门限/基础与守门分数/**决策**（`ACCEPT:<类别>` 或 `REJECT`）。

输出文件（默认 `outputs/offline_predict/`）：

| 文件 | 内容 |
|---|---|
| `predictions.csv` | 逐片段 × 逐模型的预测、置信度、open-set 分数、接受/拒识、正确标志 |
| `decisions.json` | 逐片段 top-3 概率与决策详情（便于人工核查） |
| `summary.json` | 按数据集/划分/模型汇总的准确率、接受率、已接受准确率、开放集准确率 |

## 3. 当前运行结果（`outputs/offline_predict/summary.json`，compact16 + phase20 守门）

> 2026-12-28 复核修订：`halfwave` 修正为整周期平均电流按基波半周期移位定义（与窗长无关），模型重训并同步 C 特征实现，
> 离线预测结果与 SIL 均已重新实测；`steady_multiload` 采用 compact16 主分类器 + phase20 含谐波相位守门（守门阈值 **-0.418521**，
> base 模型阈值 **-0.291319**），`steady_all21` 仅 compact16。
> 旧 104 维/Top30 模型的离线结果归档在 `outputs/legacy_104/offline_predict/summary.json`。

| 模型 / 子集 | 样本数 | top1 准确率 | 接受率 | 已接受准确率 | 开放集准确率 |
|---|---|---|---|---|---|
| `steady_all21` / all21 test 片段 | 42 | 1.0000 (42/42) | 1.0000 | 1.0000 | 1.0000 |
| `steady_all21` / multiload test 片段 | 16 | 1.0000 (16/16) | 1.0000 | 1.0000 | 1.0000 |
| `steady_all21` / 全部 58 片段 | 58 | 1.0000 (58/58) | 1.0000 | 1.0000 | 1.0000 |
| `steady_multiload` / multiload test 片段 | 16 | 1.0000 (16/16) | 0.9375 (15/16) | 1.0000 | 1.0000 |
| `steady_multiload` / 范围内 38 片段 | 38 | — | — | **0.6842（接受且正确率 26/38）** | — |
| `steady_multiload` / 范围外 20 片段 | 20 | — | 拒识率 **1.0000 (20/20)** | — | — |
| `steady_multiload` / 全部 58 片段 | 58 | 0.5690 (33/58) | 0.4483 (26/58) | **1.0000** | 1.0000 |

方案对比（同一批 58 片段，float64 输入）：
- compact16 单独：多负载 top1 0.5690、接受率 0.7414、已接受准确率 0.6977、范围外拒识 0.4000（8/20）；
- phase20 单独：多负载 top1 0.5690、接受率 0.4655、已接受准确率 1.0000、范围内接受并正确 0.7105（27/38）、范围外拒识 1.0000；
- **compact16 + phase20 守门（选用）**：top1 0.5690（不变）、接受率 0.4483、已接受准确率 1.0000、范围内接受并正确 0.6842（26/38）、范围外拒识 **1.0000**。
说明：守门在保持 top1 不降的同时恢复开放集拒识 100%，代价是部分已知样本被拒识（需通过每类 2 窗重训/门限现场标定调整运行点）；
C 端 int16 量化口径下因 1 个电视边界片段（`rawclip_multiload_054_ch1`）基础分数由 -0.256 变为 -0.311 越过 -0.2913 门限，
SIL 接受数为 25 而非离线的 26（top1 与已接受准确率不变；另 1 个被拒的电风扇片段在边界上 top1 在抽油烟机/电风扇间翻转）。详见 `docs/工程化前后性能对比报告.md`。
C 静态实现与 Python 参考在相同量化输入上 116/116 对片段×模型决策（含守门分数/判定）完全一致（`firmware/sil/results/prediction_parity_clips.csv`）。

## 4. 可复现性

重新生成片段与清单：`python scripts/s47_prepare_datasets.py`（读取本机原始切分文件；
数据不在默认位置时设环境变量 `NILM_DATA_ROOT`）。已在包内提供生成结果，无需重跑即可使用。
