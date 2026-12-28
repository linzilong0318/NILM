# NILM 嘉兴数据分析 · 使用说明

> 代码根目录：`F:\Project\NILM\Code\Python\algo_JiaXingData`
> 数据目录（只读）：`F:\Project\NILM\Data\NILM-JiaXing`

## 1. 环境

| 项 | 值 |
|---|---|
| Python | `C:\Users\dychint\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe` |
| 已装 | numpy 2.3.5 / pandas 3.0.1 / torch 2.6.0+cpu / Pillow 12 / python-docx |
| 缺失 | scipy、scikit-learn、matplotlib、lightgbm、xgboost、pywt、numba（无外网，不能 pip 安装） |

所有算法（分类器、聚类、降维、小波、绘图）均由 numpy/torch 自实现，见 `nilm_jx/`。

推荐在 PowerShell 中设置一次：

```powershell
$py = "C:\Users\dychint\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
$code = "F:\Project\NILM\Code\Python\algo_JiaXingData"
```

## 2. 代码结构

```
algo_JiaXingData/
├─ nilm_jx/                     算法库
│  ├─ config.py                 路径 / 采样率 / 通道 / 类别 / 真值路径 / 检测默认参数
│  ├─ io/
│  │   ├─ loader.py             会话索引、npz 读取、总线合成、1Hz+5Hz 功率序列（带缓存）
│  │   └─ events_truth.py       真值解析、★时间偏移校正、★事件-信号对齐
│  ├─ preprocess/               清洗、整周期重采样、稳态/暂态分段、事件检测（T1）
│  ├─ features/
│  │   ├─ steady.py             稳态特征（T2）
│  │   ├─ spectro.py            频谱/时频特征（T2）
│  │   ├─ selection.py          特征选择与降维（T2）
│  │   ├─ transient.py          暂态特征（T3）
│  │   └─ vi_traj.py            V-I 轨迹 2D 与几何特征（T3）
│  ├─ models/                   kNN / NB / MLP / 1D-CNN / 2D-CNN / RF / PCA / LDA /
│  │                            KMeans / GMM / 开放集 / 级联 / 暂态预识别
│  ├─ disaggregate/             功率分配 / NMF / 谐波稀疏编码 / 波形合成近似（T4）
│  ├─ evaluate/                 指标（分类/事件/回归/电量）、资源评估
│  └─ utils/                    signal（信号原语）、plot（PIL 绘图）
├─ scripts/                     流水线脚本 s00→s26（各自可独立重跑）
├─ outputs/
│  ├─ cache/series/*.npz        会话功率序列（首次生成后复用）
│  ├─ cache/t1..t5/             各方向特征缓存
│  ├─ events/                   事件真值对齐表、事件窗清单
│  ├─ metrics/*.json            所有指标
│  └─ figures/t1..t5/           图表
├─ reports/                     分章节报告（sec_*.md）+ 总报告
└─ logs/                        运行日志
```

## 3. 复现流程

```powershell
# ① 盘点与索引（几分钟）
& $py -X utf8 $code\scripts\s00_inventory.py
& $py -X utf8 $code\scripts\s01_build_index.py        # 构建 1Hz/5Hz 功率序列缓存（约 8~10 分钟）

# ② 基础自检与真值对齐（约 2 分钟）
& $py -X utf8 $code\scripts\s02_validate_foundation.py
& $py -X utf8 $code\scripts\s02b_event_table.py       # ★ 事件真值对齐表

# ③ 特征工程
& $py -X utf8 $code\scripts\s04_steady_features.py
& $py -X utf8 $code\scripts\s05_transient_features.py
& $py -X utf8 $code\scripts\s06_vi_features.py
& $py -X utf8 $code\scripts\s07_select_reduce.py

# ④ 识别与预识别
& $py -X utf8 $code\scripts\s08_classify_steady.py
& $py -X utf8 $code\scripts\s09_transient_prefilter.py
& $py -X utf8 $code\scripts\s10_cascade.py

# ⑤ 事件检测 / 分解 / 无监督 / 算力
& $py -X utf8 $code\scripts\s03_event_detect.py
& $py -X utf8 $code\scripts\s11_disaggregate.py
& $py -X utf8 $code\scripts\s12_unsupervised.py
& $py -X utf8 $code\scripts\s13_open_set.py
& $py -X utf8 $code\scripts\s14_resource_profile.py

# ⑥ 补充分析（EDA / 文献映射 / 基线 / 总汇）
& $py -X utf8 $code\scripts\s02_eda.py
& $py -X utf8 $code\scripts\s16_overview.py
& $py -X utf8 $code\scripts\s17_literature_map.py
& $py -X utf8 $code\scripts\s18_baseline_event.py
& $py -X utf8 $code\scripts\s19_summary.py        # 生成 §12 综合结论（读 metrics/*.json）
& $py -X utf8 $code\scripts\s20_build_refs.py      # 参考文献注册表（R001~R178）
& $py -X utf8 $code\scripts\s21_batch_walk.py      # §7 逐批次数据处理与分析
& $py -X utf8 $code\scripts\s22_pipeline_stages.py # §8 全流程阶段复盘
& $py -X utf8 $code\scripts\s24_online_sim.py      # §9 模拟在线检测 → online_sim.json
& $py -X utf8 $code\scripts\s25_online_identify.py # §9 在线识别 → online_identify.json
& $py -X utf8 $code\scripts\s23_online_report.py   # §9 离线/在线测试章节
& $py -X utf8 $code\scripts\s26_algobasis.py       # §10 算法依据 + 附录 D
& $py -X utf8 $code\scripts\s27_selection_heatmaps.py  # §11 特征选择/相关性/类画像/混淆矩阵/模型对比
& $py -X utf8 $code\scripts\s28_train_curves.py   # §11 四条训练曲线（MLP×2、1D-CNN、2D-CNN）
& $py -X utf8 $code\scripts\s28b_tune_cnn.py     # §11 CNN 曲线重跑（1D 80 轮、2D 稳定化）
& $py -X utf8 $code\scripts\s30_modelanalysis.py  # §11 章节正文与表格
& $py -X utf8 $code\scripts\s31_single_multi_split.py  # §12 单/多负载分开验证（识别四口径）
& $py -X utf8 $code\scripts\s32_extra_protocols.py   # §12 补充口径（留片段/闭集/时间外推）
& $py -X utf8 $code\scripts\s33_validation_matrix.py  # §12 章节正文
& $py -X utf8 $code\scripts\s34_visual_matrix.py   # §12/§13 直观图（矩阵总览/条形/划分示意）
& $py -X utf8 $code\scripts\s36_feature_ablation.py # §13.5.9 特征组消融（8 个物理域）
& $py -X utf8 $code\scripts\s35_experiments.py    # §13 章节正文（特征清单/划分/逐轮/指标总表）
& $py -X utf8 $code\scripts\s36b_synthetic_validation.py  # §14 三项补充实验（支路完备真值/注入阶跃/增量入库）
& $py -X utf8 $code\scripts\s37_validation_extra.py      # §14 章节正文（表 14-1~14-8、图 14-1~14-4）
& $py -X utf8 $code\scripts\s38_scheme_eval.py            # §15 方案与离线指标总表（表 15-1~15-14、图 15-1~15-2）

# ⑦ 合并总报告（md + docx，含 100 张图 / 235 张表；论文排版版另见 s29）
& $py -X utf8 $code\scripts\s15_report.py
```

> 说明：`s19_summary.py` 必须在 §7 依赖的指标 JSON 生成之后、`s15_report.py` 之前运行；
> `s15_report.py` 会做合并校验（图片/指标/代码引用是否都存在、是否有未替换占位符）。

## 4. 关键约定（改代码前必读）

1. **时间基准**：`T.load_truth_events(sid)` 返回的 `t_rec` 已做采集器时钟偏移校正；
   事件级取窗用 `outputs/events/truth_events_aligned.npz` 的 `t_event`（信号真实阶跃时刻）。
2. **总线口径**：`p_bus = Σ p_k`（物理可加）；`i_bus = Σ i_k` 仅作单相等效工程口径，
   三相谐波矢量分析须用 `phaseU/V/W` 分相数据。
3. **功率公式**：`P = Σ_h Vh·Ih·cos(φv_h − φi_h)`，不能假设电压相位为 0。
4. **序列对齐**：1 Hz 与 5 Hz 序列不能按索引比较（文件间 backlog 空档），须按时间插值。
5. **无效通道**：`valid` 掩码（V_rms > 20 V）为 0 的通道功率已置 0，不要当真实负载。

## 5. 产物索引

| 产物 | 路径 | 内容 |
|---|---|---|
| 数据集盘点 | `outputs/inventory.json` | 目录/文件/片段/真值/manifest |
| 会话索引 | `outputs/index_sessions.json` | 6 个批次的行数、时长、功率统计 |
| 单负载索引 | `outputs/index_single_load.json` | 25 个片段类别/时长/通道 |
| 事件真值（原始） | `outputs/events_groundtruth.csv` | 181 条 |
| ★事件真值（对齐） | `outputs/events/truth_events_aligned.csv/.npz` | 173 条，113 条已对齐 |
| 基础自检 | `outputs/metrics/foundation_check.json` | 功率口径/阶跃/总线一致性 |
| 时间偏移 | `outputs/metrics/time_offsets.json` | 各批次偏移 |
| 各方向指标 | `outputs/metrics/*.json` | 见各报告章节 |
| 总报告 | `reports/报告_NILM嘉兴数据分析.md/.docx` | 由 s15_report.py 生成（约 292,341 字符 / 242 表 / 100 图） |
| 论文排版版 | `reports/报告_NILM嘉兴数据分析_学位论文格式_含单多负载验证.docx`（原 `..._学位论文格式.docx` 若被 Word 占用则保留旧版） | 由 s29_thesis_docx.py 生成（封面/中英文摘要/目录/第 N 章/图 N-K/表 N-K） |
| 交接说明 | `handoff.md` | 项目状态、复现顺序、已知坑、剩余工作 |
| 分章源文件 | `reports/sec_{data,intro,literature,event,steady,transient,disagg,unsup,batch,pipeline,onlinetest,algobasis,modelanalysis,summary}.md` | 各方向负责人生成，s15 合并 |
| 问题记录 | `reports/ISSUES.md`（已并入总报告**附录 C**） | 404 行：环境/数据/口径 + T1~T5 各方向踩坑 + Lead 校验记录 |
| 探测脚本归档 | `_scratch/` | 过程性探测脚本，非交付内容 |

## 6. 章节与代码对应

| 章节 | 主题 | 主要脚本 | 主要指标 |
|---|---|---|---|
| §0 | 数据集、预处理、时间基准校正 | s00 / s01 / s02 / s02b | foundation_check、time_offsets |
| §1 | 任务理解、技术路线、文献专利对照 | s17 | literature_map |
| §2 | 事件检测（启停 + 状态切换） | s02_eda / s03_event_detect | event_detection、event_calibration、event_segments |
| §3 | 稳态特征与单负载识别 | s04 / s07 / s08 / s09 / s10_report_tables | steady_* |
| §4 | 暂态特征、V-I 轨迹、预识别早退、级联 | s05 / s06 / s09_transient_prefilter / s10_cascade | transient_* |
| §5 | 电量分解（分摊/稀疏/NMF/波形合成） | s11 | disagg_* |
| §6 | 无监督 / 半监督 / 开放集 / 端侧资源 | s12 / s13 / s14 | unsup_*、resource_profile |
| §7 | 逐批次数据处理与分析（按处理顺序） | s21 | index_sessions / eda_bus / eda_truth / event_detection |
| §8 | 全流程阶段复盘（EDA→特征→训练→验证→测试） | s22 | steady_* / transient_* / disagg_* / resource_profile |
| §9 | 离线测试与模拟在线测试 | s24 / s25 / s23 | online_sim、online_identify |
| §10 | 算法依据与文献/专利对照（附录 D 为参考文献） | s20 / s26 | references（R001~R178） |
| §11 | 特征选择、训练曲线与模型性能对比（补充分析） | s27 / s28 / s28b / s30 | t7_analysis、train_curves |
| §12 | 测试验证矩阵：单负载/多负载 × 识别/检测/分解 × 流程阶段 | s31 / s32 / s33 | sm_split |
| §13 | 实验设置、完整特征清单与全部指标对照 | s34 / s35 | train_curves、各 metrics |
| §14 | 补充验证：真值完备性 / 单负载可验证性 / 增量入库 | s36b / s37 | synth_validation |
| §15 | 算法方案与离线性能全面评估（方案总表 / 三划分指标 / 能力评级） | s38 | 各 metrics 汇总 |
| §16 | 综合结论与交付建议 | s19 | 汇总自全部 JSON |
| 排版 | 学位论文式 docx（封面/摘要/目录/图表题） | s29 | thesis_docx.py |
