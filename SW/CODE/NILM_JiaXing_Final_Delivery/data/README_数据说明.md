# 数据说明
## 1. 包内原始数据样本（data/raw_samples/）
| 文件 | 大小 | 内容 |
|---|---|---|
| multiload_AM_5min_6branch.npz | 168.43 MB | 真实多负载 AM 会话 5 分钟原始波形（timestamp, MCB1_V/I..MCB6_V/I, UaN/UbN/UcN_I；1,920,146 行，fs≈6400 Hz） |
| multiload_AM_15s_6branch.npz | 7.75 MB | 真实多负载 AM 会话 15 s 原始波形（95,822 行） |
| manifest_multiload_AM.json | 0.02 MB | 多负载 AM 会话采集 manifest |
| single_吹风机_157s.npz | 22.98 MB | 单负载吹风机 157 s 原始波形（MCB4_V/I） |
| single_LED3_13s.npz | 1.92 MB | 单负载 LED3 13 s 原始波形（MCB3_V/I） |
| single_空气炸锅_145s.npz | 21.23 MB | 单负载空气炸锅 145 s 原始波形 |
| raw_truth_PM_1127_A_analysis.json | 0.02 MB | PM_1127_A 标注真值参考 JSON |
| raw_truth_PM_1127_A_ground_truth.csv | 0.00 MB | PM_1127_A 标注真值参考 CSV |

## 2. 全量处理后缓存（outputs/）
- `outputs/cache/series/*_p6400hz_v1.npz`：6 场会话 1 Hz / 5 Hz / 分支功率、电流序列；
- `outputs/cache/t2/steady_feats.npz`：2133 个稳态窗 × 104 维特征 + 周期电流/电压波形 Xw + 标签/分组/来源；
- `outputs/cache/t3/transient_samples.npz`、`transient_windows.npz`：574 个暂态事件窗（22400 点 @6400Hz）与元数据；
- `outputs/features/transient/transient_feats.npz`：48 维暂态特征、24 维独立稳态特征、V-I 几何；
- `outputs/events/`：事件检测结果、调试样本、truth_standard / truth_expanded_gap5 / truth_rapid_gap3 / truth_rapid_gap2 / truth_audited_all CSV；
- `outputs/disagg/`：PM_1127_A/B 四类分解方法结果（P_hat/P_true/P_bus/P_class）；
- `outputs/metrics/`：全部指标 JSON（含 event_opt、event_truth_audit、event_debug、open_set_enroll、generalization、unseen_analysis、fusion_requirements 等）。

## 3. 完整原始数据

完整原始数据约 15.6 GB（含 7z 压缩包共约 30 GB），位于 `F:\Project\NILM\Data\NILM-JiaXing`，未复制进交付包。包内代表性原始样本 + 全量处理后缓存可独立完成 Notebook 与全部模型/验证实验；若要从原始数据重算全部特征，请按 README_操作说明.md 第 7 节接入。

## 4. 新增抽样预测原始格式数据与结构化数据集

- `data/raw_format/clips/`：58 个 1 s 原始采集格式 `.npz`（`timestamp + MCB{ch}_V/I`，来自 all21 test 21 类 + multiload test 8 类），配套 `manifest.csv`；详见 `data/raw_format/README_原始数据格式.md`。`data/raw_samples/` 中的 15 s / 5 min / 单负载 `.npz` 也是原始采集格式，可用于连续流分析。
- `datasets/steady_all21/`、`datasets/steady_multiload/`（104 维基线）及 `steady_all21_compact/`、`steady_multiload_compact/`（21 维）、`steady_all21_phase27/`、`steady_multiload_phase27/`（27 维含相位扩展）：直接可用的训练/验证/测试结构化数据（CSV+NPZ+schema+数据卡），由 `scripts/s47_prepare_datasets.py` 从 `outputs/cache/t2/steady_feats.npz` 生成；详见 `datasets/README_数据集说明.md`。
