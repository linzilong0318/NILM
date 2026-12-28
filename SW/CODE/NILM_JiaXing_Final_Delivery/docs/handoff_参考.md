# handoff.md —— 嘉兴 NILM 项目交接说明

> 交接时间：2026-12-10　|　工作目录：`F:\Project\NILM\Code\Python\algo_JiaXingData`
> 一句话状态：**分析、算法实现、验证与学位论文式报告已全部完成**；剩余工作只有“Word 占用导致论文文件回填”和可选的端侧部署验证。

---

## 1. 这个项目要做什么

用嘉兴现场实测数据（6 场会话 / 88 个文件 / 201 分钟 / 77.18M 行）开发并验证非侵入式负荷监测（NILM）算法，覆盖三件事：

1. **电器种类识别**（单负载 + 多负载）；
2. **启停事件检测**与启停模式切换识别；
3. **电量分解**（总功率 → 各支路在统计时间内的电量）。

外加两条工程要求：暂态/稳态特征**分别提取、不共用**；暂态区分度大时用于**预识别早退**以节省算力（会议纪要 `Data\NILM-JiaXing\刘卓的视频会议.txt`）。

---

## 2. 当前交付物（都在 `reports/`）

| 文件 | 说明 | 规模 |
|---|---|---|
| `报告_NILM嘉兴数据分析_学位论文格式_含单多负载验证.docx` | **主交付**：学位论文排版（封面/中英文摘要/目录/第 0~17 章/图 图N-K/表 表N-K/页眉页脚域） | 2.9 MB，2303 段，242 表，100 图，目录 170 条 |
| `报告_NILM嘉兴数据分析.docx` | 普通排版版 | 2.7 MB |
| `报告_NILM嘉兴数据分析.md` | 报告全文 Markdown 源（可 grep/复算引用） | 292,341 字符 / 6,191 行 |
| `ISSUES.md` | 问题与口径说明台账（§5 第 1~9 条记录了九轮修改） | —— |
| `docs/README.md` | 目录结构 + 52 个脚本 → 章节的映射 + 复现命令 | —— |
| `handoff.md` | **本文件**：交接状态、复现顺序、坑与剩余工作 | 167 行 |

> 两个学位论文版文件现均为最新：报告_NILM嘉兴数据分析_学位论文格式.docx 已由 ..._含单多负载验证.docx 覆盖（2026-12-24 18:54），内容含 §12 / §13.5.9 / §14 补充验证 / §15 方案与离线指标总表 / §16 多路径融合（含 16.8 未见类归因、16.9 事件优化达标与调试日志）/ §17 结论。

---

## 3. 报告结构（怎么读）

| 章 | 内容 | 关键结论 |
|---|---|---|
| §0 | 数据集、时基校正、总体方法 | 5 场会话时钟偏移 4.6~41.5 s，不校正真值全错 |
| §1 | 任务理解与技术路线 | —— |
| §2 | 事件检测与稳态/暂态分段 | 多负载 P/R/F1 0.245/0.642/0.355 |
| §3 | 稳态特征与单负载识别 | 分组 CV 0.642（诚实口径） |
| §4 | 暂态特征 / V-I 轨迹 / 预识别早退 | 暂态 0.561→0.650（V-I 融合） |
| §5 | 多负载电量分解 | B_sparse MAE 97 W（A 场）/ 251 W（B 场） |
| §6 | 无监督 / 半监督 / 开放集 / 资源 | purity 0.767；AUROC 0.937；1236 ms/分钟 |
| §7-§9 | 逐批次分析 / 流程复盘 / 在线测试 | 在线 F1 0.379 |
| §10 | 文献与专利对照 | 算法出处 |
| §11 | 特征选择、训练曲线、模型对比 | Fisher-30 稳定 Jaccard 1.0 |
| **§12** | **测试验证矩阵：单/多负载 × 识别/检测/分解 × 流程阶段** | 单负载 20 类 vs 多负载 11 类，交集仅 10 类 |
| **§13** | **完整特征清单 / 划分 / 逐轮收敛 / 指标总表** | 104 维稳态 + 48 维暂态；194 表全在这里 |
| **§14** | **补充验证：真值完备性 / 单负载可验证性 / 增量入库** | 支路完备真值下检测 P 0.245→0.557~0.672（与审计 0.594 一致）；每类补 2~5 标注 → 0.88~0.99 |
| **§15** | **算法方案与离线性能全面评估（方案总表 / 训练-验证-测试三段指标 / 能力评级）** | kNN-Fisher30 分组 0.642；检测 F1 0.355（完备真值 0.762）；分解 R² 0.832/0.374；1236 ms/分钟 |
| **§16** | **需求对齐的多路径融合方案（§16.8 未见类归因 / §16.9 事件优化与调试日志）** | 事件检测标准真值达标：ms∩transient R 0.969/FDR 0.046，vote3 R 0.954/FDR 0.032；组合留会话 0.4576 归因未见类 54.16%，每类 2/5 窗增量→95.17%/97.63% |
| §17 | 综合结论与交付建议 | 分场景方法推荐 |

---

## 4. 数据（只读，勿改）

- `F:\Project\NILM\Data\NILM-JiaXing\`：6 场会话（AM/PM × 1126/1127），88 个 `.npz`/`.txt` 文件，1 Hz 功率 + 5 Hz 细粒度 + 6400 Hz 原始波形（每周期 128 点）。
- 人工开关记录 181 条 → 有效 170 → 严格对齐 113 条；逐支路电量真值仅 PM_1127_A / PM_1127_B 两场有。
- 缓存：`outputs/cache/t2/steady_feats.npz`（2133 窗 × 104 维，含 `source` 字段 single 990 / split 1143）、`outputs/cache/t3/transient_samples.npz`（574 事件窗）。

**三条铁律**（改代码前必读）：① 时间基准必须校正；② 交叉验证必须按片段/会话分组；③ 真值不全时必须在报告里写明，不能把“未匹配”当“误报”。

---

## 5. 环境（不要换 Python）

`C:\Users\dychint\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe`

- 已装：numpy 2.3.5、pandas 3.0.1、torch 2.6.0+cpu、Pillow、python-docx。
- **没有** scipy / sklearn / matplotlib（不要引入）。画图只用 `nilm_jx/utils/plot.py`（`line_plot/bar_plot/heatmap/scatter/grid/save`）。
- `torch.optim` 在本运行时不可用 → 统一用 `nilm_jx/models/base.py::torch_manual_adam`。
- Windows 终端输出乱码时加 `-X utf8`；PowerShell 的 `*>` 重定向写 UTF-16，`read` 工具读不了，别用它落日志。

---

## 6. 怎么重跑（按依赖顺序）

`powershell
$py = "C:\Users\dychint\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
$code = "F:\Project\NILM\Code\Python\algo_JiaXingData"

# ① 数据与特征（缓存命中可跳过，共约 3 分钟）
& $py -X utf8 $code\scripts\s00_inventory.py
& $py -X utf8 $code\scripts\s01_build_index.py
& $py -X utf8 $code\scripts\s02_validate_foundation.py
& $py -X utf8 $code\scripts\s03_event_detect.py
& $py -X utf8 $code\scripts\s04_steady_features.py
& $py -X utf8 $code\scripts\s07_select_reduce.py
& $py -X utf8 $code\scripts\s05_transient_features.py
& $py -X utf8 $code\scripts\s06_vi_features.py
& $py -X utf8 $code\scripts\s08_classify_steady.py
& $py -X utf8 $code\scripts\s11_disaggregate.py
& $py -X utf8 $code\scripts\s12_unsupervised.py
& $py -X utf8 $code\scripts\s13_open_set.py
& $py -X utf8 $code\scripts\s14_resource_profile.py

# ② 报告分析章（§11 约 83 s；§12 约 67 s；§13 约 20 s）
& $py -X utf8 $code\scripts\s21_batch_walk.py
& $py -X utf8 $code\scripts\s22_pipeline_stages.py
& $py -X utf8 $code\scripts\s24_online_sim.py
& $py -X utf8 $code\scripts\s27_selection_heatmaps.py
& $py -X utf8 $code\scripts\s28_train_curves.py
& $py -X utf8 $code\scripts\s28b_tune_cnn.py
& $py -X utf8 $code\scripts\s30_modelanalysis.py
& $py -X utf8 $code\scripts\s31_single_multi_split.py
& $py -X utf8 $code\scripts\s32_extra_protocols.py
& $py -X utf8 $code\scripts\s34_visual_matrix.py
& $py -X utf8 $code\scripts\s33_validation_matrix.py
& $py -X utf8 $code\scripts\s35_experiments.py
& $py -X utf8 $code\scripts\s36b_synthetic_validation.py   # §14 三项实验
& $py -X utf8 $code\scripts\s37_validation_extra.py
& $py -X utf8 $code\scripts\s38_scheme_eval.py     # §15 方案与离线指标总表
& $py -X utf8 $code\scripts\s39_fusion_requirements.py   # §16 基线与需求对齐实验（约 80 s）
& $py -X utf8 $code\scripts\s42_event_opt.py             # §16.9 事件检测路径优化复验
& $py -X utf8 $code\scripts\s41_event_debug.py           # §16.9 核心分支 DEBUG 日志 + 漏检/误检样本表
& $py -X utf8 $code\scripts\s43_unseen_analysis.py       # §16.8 组合留会话未见类归因
& $py -X utf8 $code\scripts\s40_fusion_report.py         # §16 章节正文（含 16.8/16.9）

# ③ 汇总与排版
& $py -X utf8 $code\scripts\s19_summary.py
& $py -X utf8 $code\scripts\s15_report.py        # md + 普通 docx，约 40 s
& $py -X utf8 $code\scripts\s29_thesis_docx.py --strict   # 学位论文 docx，自检失败项必须为 0
`

章节文件在 `reports/sec_*.md`，由 `s15_report.py` 的 `ORDER` 列表决定顺序；插新章要同时改 `ORDER` 和 `TITLES`。

---

## 7. 关键数字速查（答辩/交接口径）

| 任务 | 单负载 | 多负载 |
|---|---|---|
| 识别 | 同片段 0.986（上限，仅 LED 有 6 段可留 1.0） | 窗口组闭集 0.9598（5 折均值 0.9605）；留会话全样本（样本加权）0.4576（未见类 54.16%：AM 64.73%、batch1 46.87%；闭集 0.9981）；每类 2/5 窗增量入库→95.17%/97.63%（两折加权） |
| 事件检测 | 无真值，仅 461 条弱监督过渡窗（|ΔP| 中位 300 W） | 人工口径 P/R/F1 0.245/0.642/0.355（审计后精度 0.59）；§16.4 支路完备真值：优化后标准真值（129 条）ms∩transient R 0.969/FDR 0.046、vote3 R 0.954/FDR 0.032（达标）；扩展真值（143 条含快速双沿）R 0.895/0.881、FDR 0.023/0.008 |
| 电量分解 | 不可验证（单负载=支路） | B_sparse MAE 97.0 / 250.6 W，R² 0.832 / 0.374 |
| 跨场景 | 单→多 kNN 0.729 / RF 0.848 | 多→单 0.382（不可用） |
| 在线 | 未覆盖 | cusum D=5 s+确认 F1 0.379，延迟 5.0 s |
| 补充验证（§14） | 段内划分**必然退化**（25 段 0 个多类段），0.986 是记忆精度 | 完备真值检测 P 0.557~0.672 / R 0.880~0.951；每类 2~5 标注 → 留会话 0.88~0.99 |

混合口径（21 类 5 折分组 CV）= **0.642**，这是“类别覆盖差”造成的，**不能当现场精度引用**——原话写在 §12.8，量化证据在 §14.4。

---

## 8. 已知问题 / 坑

1. **Word 占用**：`reports/报告_NILM嘉兴数据分析_学位论文格式.docx` 被 WINWORD 锁定，写入报 PermissionError；用第 2 节那条 Copy-Item 回填。
2. ~~单负载识别 0.0122~~：早期用了整类留出，已改为按类分组轮转（strat_group_folds），0.9859 属“同片段上限”，已在 §12 注明。
3. **matplotlib 不可用**：所有图必须走 `nilm_jx/utils/plot.py`；它基于 PIL，`heatmap` 索引是 `m[j, i]`（行=y，列=x）。
4. **JS 生成 Python 源码时**：模板字符串里不能出现反引号/`${`；本仓库脚本里的 markdown 反引号用 `String.fromCharCode(96)` 拼，Python 里写 `chr(10)` 代替 `\n`。
5. **报告里的图编号/表编号是自动算的**：新增图要在 alt 里写 `图 12-x …`（以“图”开头才保留自己的编号），表要先写一行 `**表 12-x 标题**`，否则渲染器只给 `表 N-K`。
6. `s15_report.py` 合并后会做图片/指标/代码引用存在性校验，打印 `[OK] 合并校验通过` 才算成功。

---

## 9. 剩余可做（优先级从高到低）

1. ~~关闭 Word → 回填主 docx 文件名~~（已完成：..._学位论文格式.docx 已与 ..._含单多负载验证.docx 同步为最新版）。
2. 端侧真实设备验证：§6.5 的 ARM 系数是推算（A53 ≈ 10~11 s/分钟），需要在目标板实测一次，替换 §13.5.8 的折算值。
3. 补数据：单负载 19 个类各只有 1 个片段，多负载仅 3 场有逐窗标注；按“每类 ≥3 个独立片段”补采，可把 §12.3 的留片段验证从“仅 LED”扩到全部类——§14.3 已实验证明段内划分必然退化，这条补采是**唯一**出路。
4. 开放集 + 增量学习落地：§12.8 已定位“未见类”是现场主要风险，离线 AUROC 0.937；§14.4 已给出标注预算（每类 2~5 窗 → 0.88~0.99），但**在线增量入库流程尚未实现**（当前是离线重训）。
5. 如需 PDF 版：`soffice --headless --convert-to pdf`（当前环境未验证 LibreOffice 可用性）。
6. 按 §16 达标矩阵补强（优先级）：① 事件检测标准真值已达标（§16.9：ms∩transient R0.969/FDR0.046、vote3 R0.954/FDR0.032），下一步按 gap=5 s 扩增真值补录 14 条快速循环双沿并优化相邻事件检测（当前扩增真值 R0.895/0.881）、在新增会话锁定参数复核；② 组合留会话 0.458 已归因未见类 54.16%（§16.8），落地在线增量入库工程化（开放集拒识 AUROC 0.937 + 每类 2~5 窗，两折加权 95.17%/97.63%）并补采 8 个单会话类（空调/洗衣机/冰箱/电饭煲等）；③ 分支典型负载 top2 13.2%/16.8% → 分支表校准/更高次谐波/暂态归因；④ 补采每类 ≥3 独立片段 + 热泵/电热水器/快充类；⑤ 连续 ≥7 天采集验证自然日/周/月 MAPE。

---

## 10. 关键代码位置

| 模块 | 文件 |
|---|---|
| 配置（路径、fs、SPC） | `nilm_jx/config.py` |
| 稳态 104 维特征 | `nilm_jx/features/steady.py` + `spectro.py` |
| 暂态 48 维 / V-I 几何 | `nilm_jx/features/transient.py` / `vi.py` |
| 特征选择 | `nilm_jx/features/selection.py`（Fisher/MI/RFE/Jaccard） |
| 模型 | `nilm_jx/models/`（knn / naive_bayes / mlp / tree / cnn1d / cnn2d / base） |
| 分割与指标 | `nilm_jx/evaluate/metrics.py`（`cv_group_split`） |
| 多路径融合算子 / 事件稳健融合 / 后处理 / 调试日志 | `nilm_jx/fusion/scheme.py`、`nilm_jx/preprocess/events.py` |
| 绘图（唯一入口） | `nilm_jx/utils/plot.py` |
| 学位论文渲染 | `nilm_jx/utils/thesis_docx.py`（1650 行：三线表/题注/目录/页眉页脚域） |
