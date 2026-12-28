# -*- coding: utf-8 -*-
"""s33_validation_matrix.py —— 生成 §12「测试验证矩阵：单负载/多负载 × 三类任务 × 算法流程」。

数据来源（全部可复算）：outputs/metrics/sm_split.json（s31+s32）、event_detection.json、
disagg_summary.json、online_sim.json、steady_selection.json。
图：outputs/figures/t7/fig_sm_*.png
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C

REP = os.path.join(C.REPORT_ROOT, "sec_validationmatrix.md")
FIG = "../outputs/figures/t7"
MODEL_CN = {"knn": "kNN(k=5)", "gnb": "高斯NB", "mlp": "MLP(64,32)", "rf": "随机森林(120)"}


def load(name):
    with open(os.path.join(C.METRIC_ROOT, name), encoding="utf-8") as f:
        return json.load(f)


def main():
    sm = load("sm_split.json")
    ed = load("event_detection.json")
    ds = load("disagg_summary.json")
    osim = load("online_sim.json")
    sel = load("steady_selection.json")
    comp, rec, det = sm["composition"], sm["recognition"], sm["detection"]
    extra = sm.get("extra", {})
    L = []

    def A(s=""):
        L.append(s)

    def img(name, caption):
        A("![%s](%s/%s)" % (caption, FIG, name))
        A("")

    A("## §12 测试验证矩阵：单负载 / 多负载 × 三类任务 × 算法流程")
    A("")
    A("> 本章回答一个在前十章里被“混合口径”掩盖的问题：**同一个指标，在单负载数据上测和在多负载数据上测，"
      "含义完全不同**。因此本章把验证拆成三个维度——① 场景（单负载 / 多负载）；② 任务（电器种类识别 / 事件检测 / "
      "电量分解）；③ 流程阶段（预处理与时基 → 特征与选择 → 模型 → 在线），逐格给出“这一格能不能验证、用什么口径、结果多少”。"
      "所有数字来自 `sm_split.json`（由 `scripts/s31_single_multi_split.py`、`scripts/s32_extra_protocols.py` 生成），"
      "与此前各章不冲突，只是把口径讲清楚。")
    A("")

    A("### §12.1 两类数据的构成差异（为什么必须分开验证）")
    A("")
    A("| 项 | 单负载 | 多负载 |")
    A("|---|---|---|")
    A("| 来源 | `NILM_嘉兴(切分)/单负载切分` 的 25 个片段 | 3 场多负载会话（20261126 AM / PM_batch1 / PM_batch2） |")
    A("| 稳态样本（1 s 窗 / 0.5 s 步长） | %d | %d |" % (comp["single"]["n"], comp["multi"]["n"]))
    A("| 分组单位 | %d 个片段 | %d 个窗组（每组的 30 s 切块） |" % (comp["single"]["n_segments"], comp["multi"]["n_windows_groups"]))
    A("| 覆盖类别 | %d 类 | %d 类 |" % (comp["single"]["n_classes"], comp["multi"]["n_classes"]))
    A("| 独有类别 | " + "、".join(comp["classes_single_only"]) + " | " + "、".join(comp["classes_multi_only"]) + " |")
    A("| 人工开关真值 | 无 | 181 条记录 / 170 条有效 / 113 条严格对齐 |")
    A("| 逐支路电量真值 | 无（只有一台，功率即支路） | PM_1127_A / PM_1127_B 两场 |")
    A("| 可用验证口径 | 同片段内（时间/随机划分）、跨片段（仅 LED 有 6 段） | 窗口组 5 折（闭集）、留一会话（含未见类）、会话内时间外推 |")
    A("")
    A("> 说明：稳态识别样本只取自 3 场多负载会话（20261126 的 AM / PM_batch1 / PM_batch2，其余两场 20261127 "
      "的会话用于事件真值、分解与在线测试，见 §0.1）。因此本章“多负载”指的是“有逐窗类别标注的多负载片段”。")
    A("")
    A("**关键事实**：单负载 20 类与多负载 11 类只有 10 类重合。把它们混在同一个 21 类交叉验证里，"
      "任何一折都会同时缺“只在单负载出现的 10 类”和“只在多负载出现的冰箱”，于是折内训练集必然缺类——"
      "这正是 §3.5 的 21 类分组 CV 只有 0.642、而 §11 拆开看单负载内能到 0.986 的根本原因。**不是模型变了，是验证问题变了。**")
    A("")
    img("fig_sm_counts.png", "图 12-1 单负载与多负载的类别样本量对比（同一行是同一类，空白表示该类在该场景无样本）")
    A("**读图**：左图 20 类里 10 类只有单负载样本（微波炉、水泵、洗碗机、烘干机、烤箱、烧水壶、电压力锅、电磁炉、"
      "空气炸锅、跑步机），右图多负载只有 11 类且集中在 LED 照明、空调、洗衣机、抽油烟机、电视、冰箱六类（占 88%）。"
      "类别覆盖如此不同，**单负载上算出的精度不能直接当作多负载现场的精度**。")
    A("")

    A("### §12.2 三轴验证矩阵总览")
    A("")
    A("先给一张“一眼看懂”的总览图：行是流程阶段，列是单/多负载，颜色即“这一格能不能验证”——绿=可做主验证，黄=只能弱监督或部分验证，红=不可验证，格内写关键结果。下面的表 12-1 是同一张图的文字版。")
    A("")
    img("fig_vm_matrix.png", "图 12-2 验证矩阵总览：7 个流程阶段 × 单/多负载（绿=可验证，黄=部分，红=不可）")
    A("**读图**：单负载列只有“特征/特征选择”是纯绿，识别是黄（只能同片段上限），检测/分解/在线全是红；多负载列基本全绿。**红格不是算法没做，而是数据里没有可对照的真值**——检测缺人工开关记录、分解缺并行支路。")
    A("")
    A("表 12-1 把“流程阶段 × 场景”逐格填上：哪一格可验证、用什么口径、结论是多少。")
    A("")
    A("**表 12-1 流程阶段 × 场景的验证矩阵（★ 表示该格为主口径）**")
    A("")
    A("| 流程阶段 | 单负载 | 多负载 | 结论（本报告采用） |")
    A("|---|---|---|---|")
    A("| ① 数据预处理与时基校正 | 不需要（片段自带起点，单文件无跨文件时钟问题） | ★必需：5 场会话时钟偏移 4.6~41.5 s；不校正则 113 条真值全部对不上 | 时基校正是多负载验证的前提，见 §0.3、附录 C |")
    A("| ② 特征工程（104 维） | 类内可分性：Fisher 排序 5 种子 Jaccard=%.2f，单负载内类中心分离清楚 | 跨场景迁移：单负载排的 Top-30 直接用于多负载测试，kNN %.4f | 特征本身可跨场景用，但**排序要按目标场景重排**（全体排序在多负载上 %.4f 最好） |" % (
        sel["stability"]["fisher_topk"]["mean_jaccard"], sm["feature_transfer"]["acc_on_multi_test"]["single"], sm["feature_transfer"]["acc_on_multi_test"]["all"]))
    A("| ③ 特征选择 | Fisher/MI 排序稳定（Jaccard 1.0）；RFE 0.51 | 单/多负载 Fisher Top-30 的 Jaccard=%.2f（几乎同一组特征） | 30 维是场景无关的“通用判别子集”，见 §11.2 |" % sm["feature_transfer"]["jaccard_single_multi"])
    A("| ④ 电器种类识别 | ★同片段内 %.4f（kNN）——只能算上限 | ★窗口组 5 折 %.4f（闭集）；留一会话全样本 %.4f（未见类占 47%%~65%%），闭集内 %.4f | 多负载现场的真实瓶颈是“新会话里出现训练没见过的类”，不是类间混淆 |" % (
        rec["single_indomain"]["knn"]["acc_mean"], rec["multi_window_cv"]["knn"]["acc_mean"],
        rec["multi_leave_session"]["knn"]["acc_micro"], rec["multi_leave_session"]["knn"]["closed_set_acc"]))
    A("| ⑤ 事件检测 | 弱监督：461 条单负载过渡窗（无人工真值）→ 只能验证窗构造与 ΔP 幅值 | ★人工真值 113 条：P=%.3f / R=%.3f / F1=%.3f（口径 A），审计后精度约 %.2f | 事件级指标只在多负载可算，见 §12.4 |" % (
        det["multi_truth"]["caliber_A"]["precision"], det["multi_truth"]["caliber_A"]["recall"],
        det["multi_truth"]["caliber_A"]["f1"], det["multi_truth"]["audit"]["precision_est_after_audit"]))
    A("| ⑥ 电量分解 | 不可验证（单负载无并行支路，分解恒等）；只用于建负荷库/先验 | ★PM_1127_A/B 逐支路真值：B_sparse 逐秒 MAE %.1f / %.1f W，R² %.3f / %.3f | 分解只在多负载验证，两场差异说明“负荷组合复杂度”影响很大 |" % (
        ds["per_session"]["PM_1127_A"]["B_sparse"]["overall"]["mae"], ds["per_session"]["PM_1127_B"]["B_sparse"]["overall"]["mae"],
        ds["per_session"]["PM_1127_A"]["B_sparse"]["overall"]["r2"], ds["per_session"]["PM_1127_B"]["B_sparse"]["overall"]["r2"]))
    A("| ⑦ 模拟在线测试 | 未覆盖（片段 13~1875 s，无流式意义） | ★6 场多负载会话流式回放：cusum D=5 s+确认 F1=%.3f，决策时延中位 %.1f s | 在线只在多负载做，见 §12.6 |" % (
        [c for c in sm["online"]["configs"] if "5s+确认" in c["name"]][0]["f1"],
        [c for c in sm["online"]["configs"] if "5s+确认" in c["name"]][0]["decision_lat_med_s"]))
    A("")
    A("按任务再压缩成一张“能不能验证”的表：")
    A("")
    A("**表 12-2 三类任务 × 两种场景的验证可行性**")
    A("")
    A("| 任务 | 单负载 | 多负载 | 说明 |")
    A("|---|---|---|---|")
    A("| 电器种类识别 | 可验证，但只能“同片段内”；跨片段仅 LED 有 6 段可留 | 可验证（窗口组闭集 / 留会话含未见类 / 跨场景） | 单负载给“上限”，多负载给“现场值” |")
    A("| 事件检测 | **不可验证 P/R/F1**（无人工记录），只能做检出与幅值的弱监督 | 可验证（113 条严格对齐真值、分支级、审计） | 这是数据采集决定的，不是算法问题 |")
    A("| 电量分解 | **不可验证**（单负载功率=支路功率，分解恒等） | 可验证（两场逐支路真值） | 单负载只贡献“负荷库/先验” |")
    A("")

    img("fig_vm_tasks.png", "图 12-3 三类任务 × 场景：能不能验证、验证到什么程度")
    A("")
    A("### §12.3 任务一：电器种类识别")
    A("")
    img("fig_vm_recognition.png", "图 12-4 kNN 在八种验证口径下的精度（同一批特征与模型，只换划分）")
    A("")
    A("**这四个数字必须一起看**：同一模型、同一批特征，只换“怎么划分数据”，精度就从 0.986 掉到 0.458、再到 0.382——"
      "掉下来的每一档都对应一种真实的部署场景（同片段→同会话新窗组→新会话→新场景）。"
      "注：留一会话的 0.458 是按**样本加权**的全样本准确率；若按三场会话等权平均则为 0.628"
      "（PM_batch2 只有 6 个窗，等权平均会把这一场 1.0 的精度放大 1/3，不代表现场）。")
    A("")
    A("")
    A("**表 12-3 单负载 / 多负载 / 跨场景的识别精度（样本加权 acc，括号内为 macro-F1；macro-F1 只在测试中实际出现或预测过的类上平均）**")
    A("")
    A("| 验证口径 | kNN | GNB | MLP | 随机森林 | 口径含义 |")
    A("|---|---|---|---|---|---|")
    rows = [("单负载内·同片段时间划分（上限）", "single_indomain", "同片段切 5 折：相邻窗高度相关，只能当上限"),
            ("多负载内·窗口组 5 折（闭集）", "multi_window_cv", "同一会话内按 30 s 窗组留出，类别齐全"),
            ("多负载内·留一会话（全样本）", "multi_leave_session", "留整场会话：含训练期没见过的类")]
    for title, key, note in rows:
        cells = []
        for m in ("knn", "gnb", "mlp", "rf"):
            r = rec[key][m]
            cells.append("%.4f (%.4f)" % (r["acc_micro"] if "acc_micro" in r else r["acc"], r["macro_f1"]))
        A("| %s | %s | %s |" % (title, " | ".join(cells), note))
    lo = extra["multi_leave_session_detail"]
    A("| 多负载内·留一会话（闭集样本 %d 条） | %.4f | %.4f | %.4f | %.4f | 只算训练期见过的类 |" % (
        lo["n_closed"], rec["multi_leave_session"]["knn"]["closed_set_acc"], rec["multi_leave_session"]["gnb"]["closed_set_acc"],
        rec["multi_leave_session"]["mlp"]["closed_set_acc"], rec["multi_leave_session"]["rf"]["closed_set_acc"]))
    for tag, label in (("single_to_multi", "跨场景：单负载训练 → 多负载测试"), ("multi_to_single", "跨场景：多负载训练 → 单负载测试")):
        cells = []
        for m in ("knn", "gnb", "mlp", "rf"):
            r = rec["cross"]["%s|%s" % (tag, m)]
            cells.append("%.4f (闭集 %.4f)" % (r["acc"], r["closed_set_acc"]))
        A("| %s | %s | %s |" % (label, " | ".join(cells), "训练/测试来自不同场景"))
    A("")
    A("**表 12-3b 留一会话（多负载严口径）的分会话结果（kNN，样本加权）**")
    A("")
    A("| 留出的会话 | 样本数 | 未见类样本占比 | 全样本 acc | 闭集 acc（仅训练见过的类） |")
    A("|---|---|---|---|---|")
    for r in lo.get("per_session", []):
        A("| %s | %d | %.1f%% | %.4f | %s |" % (
            r["session"], r["n"], 100 * r["unseen_frac"], r["acc"],
            ("%.4f" % r["closed_set_acc"]) if r.get("closed_set_acc") is not None else "—"))
    A("")
    ci = rec["single_indomain"]["knn"].get("acc_ci95"), rec["multi_window_cv"]["knn"].get("acc_ci95"), \
        rec["multi_leave_session"]["knn"].get("acc_ci95")
    A("kNN 准确率的 95%% 置信区间（按片段组做 cluster bootstrap，2000 次重采样）：单负载 %s、多负载窗口组 %s、"
      "留一会话 %s。区间已计入“同片段窗高度相关”的方差，比按窗重采样更保守。" % tuple(
          ("[%.4f, %.4f]" % tuple(x)) if x else "—" for x in ci))
    A("")
    A("**读表**：")
    A("")
    A("- **单负载内 0.986（kNN）/ 0.993（RF）不是“识别做到了 99%%”**，而是“同一段录音相邻 0.5 s 的窗几乎一样”，"
      "只能作为同分布上限；单负载里唯一有多个片段的是 LED 照明（6 段），留片段验证 6 折全部 %.3f。"
      "其余 19 类只有 1 个片段，**单负载数据在结构上无法做跨片段泛化验证**。" % extra["single_leave_segment"]["rows"]["LED照明"]["acc_mean"])
    A("- **多负载窗口组 %.4f** 是闭集、同类分布的合理上限（kNN）；换成留一会话，全样本（按样本加权）掉到 %.4f，"
      "但闭集样本上是 %.4f——差距全部来自“未见类占比 47%%~65%%”（三场分别 %.3f / %.3f / %.0f%%）。"
      "**结论：多负载现场的主要风险不是“分错类”，而是“新会话出现训练没见过的负荷”**，"
      "对应工程动作是开放集拒识（§6.4，AUROC 0.937）+ 增量入库，而不是继续调分类器。" % (
          rec["multi_window_cv"]["knn"]["acc_mean"], rec["multi_leave_session"]["knn"]["acc_micro"],
          rec["multi_leave_session"]["knn"]["closed_set_acc"],
          lo["unseen_frac"][0], lo["unseen_frac"][1], lo["unseen_frac"][2]))
    A("- **跨场景**：单→多 kNN %.4f、随机森林 %.4f（随机森林在分布外更稳）；多→单 kNN 只有 %.4f，"
      "闭集内也只有 %.4f——**多负载训练不能直接迁移回单负载**，因为多负载样本缺少 10 类单负载电器。"
      "这条结论决定了部署方式：**负荷库必须按现场/按批次增量扩充，不能指望一次训练全场景通用**。" % (
          rec["cross"]["single_to_multi|knn"]["acc"], rec["cross"]["single_to_multi|rf"]["acc"],
          rec["cross"]["multi_to_single|knn"]["acc"], rec["cross"]["multi_to_single|knn"]["closed_set_acc"]))
    A("")
    img("fig_sm_conf_single.png", "图 12-5 kNN 单负载内混淆矩阵（同片段时间划分，行归一化）")
    img("fig_sm_conf_multi.png", "图 12-6 kNN 多负载留一会话混淆矩阵（含未见类，行归一化）")
    A("**读图**：单负载矩阵对角块干净（绝大多数类 1.0），错分只发生在电感类之间（洗衣机/抽油烟机/电风扇）；"
      "多负载留会话矩阵里出现大量整行空白（该类在训练折中不存在），直观显示了“未见类”问题。")
    A("")
    img("fig_sm_perclass.png", "图 12-7 每类精度对比：左=单负载内（上限），右=多负载留一会话（含未见类）")
    A("**读图**：右图里 LED 照明、电视、抽油烟机保持 ≥0.99，而洗衣机、电饭煲、吸尘器整类为 0——"
      "不是这些类难分，而是它们在留出的那场会话里没有对应训练样本。这与图 12-6 的空白行一致，"
      "也是“补数据要按类补”的直接依据。")
    A("")
    img("fig_sm_feature_transfer.png", "图 12-8 单负载训练→多负载测试：三种特征排序（各 30 维）下的 kNN 精度")
    A("**读图**：单负载排序 0.7288、多负载排序 0.7892、全体排序 0.8268。三者 Fisher Top-30 的 Jaccard 高达 %.2f，"
      "说明“哪些特征有用”是场景无关的稳定知识；差距来自**排序里对目标场景类别的加权**——"
      "用全体数据排序（含两类场景信息）最好，纯单负载排序最差。工程上等价于“特征集可固定，"
      "上线前用现场少量样本重排一次”。" % sm["feature_transfer"]["jaccard_single_multi"])
    A("")

    A("### §12.4 任务二：事件检测")
    A("")
    img("fig_vm_detection.png", "图 12-9 事件检测：多负载有真值可算 P/R/F1，单负载只能弱监督")
    A("")
    A("**口径声明**：事件检测的 P/R/F1 只能在多负载会话上算（人工开关记录只存在于 6 场多负载会话），"
      "单负载录音没有任何人工记录，因此单负载侧**不做 P/R/F1**，只做“过渡窗构造 + ΔP 幅值”的弱监督检查。")
    A("")
    A("**表 12-4 事件检测：多负载（主口径）与单负载（弱监督）**")
    A("")
    A("| 项 | 单负载 | 多负载 |")
    A("|---|---|---|")
    A("| 真值来源 | 无人工记录；过渡窗由信号构造（%d 条） | 人工开关 181 条 → 有效 170 → 严格对齐 113 |" % det["single_weak"]["n_single"])
    A("| 精确率 / 召回率 / F1 | 不可计算 | 口径 A（90 s 容差）：0.245 / 0.642 / 0.355；口径 B（30 s 容差）：0.199 / 0.796 / 0.318 |")
    A("| 时刻误差 | 不可计算（无真值） | 口径 B 下中位 %.2f s、P90 %.2f s |" % (det["multi_truth"]["time_error_B"]["median_s"], det["multi_truth"]["time_error_B"]["p90_s"]))
    A("| 幅值 ΔP | 过渡窗 abs(ΔP) 中位 %.0f W，与支路实测一致（单负载支路=总功率） | 相对误差中位 %.1f%% |" % (
        det["single_weak"]["dp_abs_median_w"], 100 * (det["multi_truth"].get("dp_error") or {}).get("rel_median", 0.0)))
    A("| 审计修正 | — | 342 个未匹配事件中审计 abs(ΔP)≥50 W 的 221 个，其中 %.1f%% 是真实状态切换 → 修正后精度约 %.2f |" % (
        100 * det["multi_truth"]["audit"]["share_real_of_audited"], det["multi_truth"]["audit"]["precision_est_after_audit"]))
    A("| 分支级（可观测支路） | — | P=%.3f / R=%.3f / F1=%.3f |" % (
        det["multi_truth"]["branch_level"]["precision"], det["multi_truth"]["branch_level"]["recall"],
        det["multi_truth"]["branch_level"]["f1"]))
    A("")
    A("**表 12-5 事件检测的分会话结果（多负载，口径 A / B）**")
    A("")
    A("| 会话 | 检出数 | 真值数 | 对齐真值 | A: TP/FP/FN | A: P/R/F1 | B: R |")
    A("|---|---|---|---|---|---|---|")
    for r in det["multi_truth"]["per_session"]:
        A("| %s | %d | %d | %d | %d/%d/%d | %.3f / %.3f / %.3f | %.3f |" % (
            r["session"], r["n_det"], r["n_truth_all"], r["n_truth_matched"],
            r["A_tp"], r["A_fp"], r["A_fn"], r["A_P"], r["A_R"], r["A_F1"], r["B_R"]))
    A("")
    A("**解读**：")
    A("")
    A("- 单负载侧 461 条过渡窗的存在证明“检测器在单台电器启停上能定位到过渡”，但**这不等于检测精度**——"
      "没有人工记录就无法区分“真事件”和“干扰导致的功率台阶”。")
    A("- 多负载侧精确率低（0.245）的根因已在 §2.7/附录 C 说明：真值只记录人工开关动作，"
      "而现场存在大量真实但未记录的状态切换（温控、变频调制）；审计表明 77.8% 的未匹配事件是真实切换，"
      "**修正后精度约 0.59，若再算上 |ΔP|<50 W 的比例则接近 0.93**。")
    A("- 分支级（只看有实测支路的 6 条支路）召回 0.894，说明**检测能力本身不是瓶颈**，"
      "瓶颈是“总功率口径下多事件叠加 + 真值不完整”。")
    A("")

    A("### §12.5 任务三：电量分解（多负载唯一可验证）")
    A("")
    A("单负载录音只有一台电器，功率分解恒等，**没有任何分解指标可算**；它在本项目里的角色是"
      "“建立负荷库/谐波先验”（`prior_lib.npz`）。分解的全部指标都来自两场多负载会话的逐支路真值：")
    A("")
    img("fig_vm_disagg.png", "图 12-10 电量分解逐秒 MAE：同一方法在 A/B 两场差可达 2.6 倍")
    A("")
    A("**表 12-6 逐秒分解指标（PM_1127_A / PM_1127_B，六种方法）**")
    A("")
    A("| 方法 | A 场 MAE (W) | A 场 R² | A 场 份额 TV | A 场 活跃 F1 | B 场 MAE (W) | B 场 R² | B 场 份额 TV | B 场 活跃 F1 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for m in ("A1_accum", "A2_share", "B_sparse", "C_nmf_prior", "C_nmf_rnd", "D_synth"):
        a = sm["disagg"]["per_session"]["PM_1127_A"][m]
        b = sm["disagg"]["per_session"]["PM_1127_B"][m]
        A("| %s | %.1f | %.3f | %.3f | %.3f | %.1f | %.3f | %.3f | %.3f |" % (
            m, a["mae"], a["r2"], a["share_tv"], a["active_f1"], b["mae"], b["r2"], b["share_tv"], b["active_f1"]))
    A("")
    A("**解读**：")
    A("")
    A("- A 场（负荷组合较简单）B_sparse 逐秒 MAE 97.0 W、R² 0.832；B 场（同时运行台数更多、含变频空调）"
      "MAE 250.6 W、R² 0.374。**同一方法跨会话差 2.6 倍**，说明分解精度强烈依赖“负荷组合复杂度”，"
      "不能用一个场的数字代表全部现场。")
    A("- 60 s 窗口电量误差：A 场 B_sparse %.5f kWh/窗，B 场 %.5f kWh/窗；900 s 窗口 MAPE 见 §5.3。" % (
        sm["disagg"]["per_session"]["PM_1127_A"]["B_sparse"]["win_60s_mae_kwh"],
        sm["disagg"]["per_session"]["PM_1127_B"]["B_sparse"]["win_60s_mae_kwh"]))
    A("- 整场累计总电量：A2/B_sparse/C_nmf/D_synth 都按实测总线功率缩放，总电量误差恒为 0（**构造使然，不能当精度**）；"
      "A1_accum 不受此约束——A 场 +2.36%，B 场 **+211.4%**（累积法在循环负荷上发散，ch2 单支路 +714.6%）。"
      "真正可比的判据是逐支路电量误差与份额 TV：B_sparse 的 5 条有效支路平均绝对误差 **57.4% / 62.9%**，"
      "D_synth **36.7% / 38.2%**（份额 TV 0.129 / 0.144 最优）。这也是报告 §5.5 推荐 B_sparse 的原因："
      "逐秒 MAE 最低，而 D_synth 以 3.8× 算力换份额与整段电量精度。")
    A("")

    A("### §12.6 模拟在线测试（多负载唯一覆盖）")
    A("")
    A("**表 12-7 六种在线检测配置（6 场多负载会话流式回放）**")
    A("")
    A("| 配置 | P | R | F1 | 时刻中位误差 (s) | 决策时延中位 (s) | ΔP 相对误差 | 总线重构 MAE (W) |")
    A("|---|---|---|---|---|---|---|---|")
    for c in sm["online"]["configs"]:
        A("| %s | %.3f | %.3f | %.3f | %.2f | %.1f | %.3f | %.1f |" % (
            c["name"], c["precision"], c["recall"], c["f1"], c["time_err_med_s"] or 0.0,
            c["decision_lat_med_s"] or 0.0, c["dp_rel_err_med"] or 0.0, c["bus_recon_mae_mean_w"] or 0.0))
    A("")
    A("**解读**：在线指标与离线同口径（90 s 容差、ΔP 容差 0.5|ΔP|+10 W），因此可以直接和表 12-4 比："
      "离线 mean_shift F1=0.355，在线最好的 cusum D=5 s+确认 F1=0.379，**流式化没有损失精度**，"
      "代价是决策时延从 0.3 s 抬到 5 s（确认窗）。单负载未纳入在线测试：单段录音 13~1875 s，"
      "塞进流式框架只能测 1~2 次启停，没有统计意义。")
    A("")

    A("### §12.7 按流程阶段的单/多负载结论")
    A("")
    A("**表 12-8 流程阶段逐项的差异与处置**")
    A("")
    A("| 阶段 | 单负载上的表现 | 多负载上的表现 | 差异来源 | 处置 |")
    A("|---|---|---|---|---|")
    A("| 时基校正 | 无需处理 | 偏移 4.6~41.5 s，不校正则真值全错 | 采集器时钟独立 | 必须逐批估计偏移（§0.3） |")
    A("| 稳态窗提取 | 25 段 / 990 窗，1 s 窗 0.5 s 步 | 96 个窗组 / 1143 窗，含叠加与背景负荷 | 切分方式不同 | 统一 1 s/0.5 s，保留 group 字段 |")
    A("| 特征 | 类中心分离度大（Fisher 排序稳定） | 单负载排序可直接用于多负载（0.729） | 分布差异 | 30 维通用子集 + 现场重排 |")
    A("| 识别 | 0.986（同片段上限）；跨片段仅 LED 可验 | 0.9605（闭集）/ 0.458（含未见类，样本加权），闭集内 0.998 | 类别覆盖差 | 开放集 + 增量入库 |")
    A("| 事件检测 | 只能弱监督（461 条过渡窗） | P/R/F1 = 0.245/0.642/0.355，审计后 0.59 | 人工真值只在多负载 | 单负载用于阈值标定的辅助 |")
    A("| 分解 | 不可验证 | B_sparse MAE 97/251 W，R² 0.83/0.37 | 支路真值只在多负载 | 多负载验，单负载供先验 |")
    A("| 在线 | 未覆盖 | F1 0.379、时延 5 s | 片段时长 | 只做多负载流式 |")
    A("")

    A("### §12.8 本章结论")
    A("")
    A("1. **单负载指标是上限、不是现场值**：单负载内 0.986 来自“同片段相邻窗”，唯一可跨片段的 LED 照明 6 折 1.0；"
      "其余 19 类只有 1 个片段，单负载数据在结构上无法验证跨片段泛化。")
    A("2. **多负载的真实瓶颈是“未见类”而不是混淆**：窗口组闭集 0.9605，留一会话全样本（样本加权）0.458 但闭集样本 0.9981；"
      "留出会话里 47%~65% 的样本属于训练期没见过的类。注：旧稿写的 0.6275 是三场会话等权平均，"
      "PM_batch2 仅 6 窗却占 1/3 权重，不能代表全样本；正文一律用样本加权的 0.458。"
      "工程动作是开放集拒识 + 增量入库。")
    A("3. **类别覆盖差是“混合口径 0.642”的主因**：单负载 20 类、多负载 11 类、交集仅 10 类；"
      "把两者混在一个 21 类 CV 里，折内必然缺类。§3.5 的 0.642 应在报告里注明“混合口径”，不能当现场精度引用。")
    A("4. **跨场景迁移有方向性**：单→多 kNN 0.729 / RF 0.848（可用），多→单 0.382（不可用）；"
      "特征排序的 Jaccard=1.0，说明“哪些特征有用”可复用，缺的是“类别覆盖”。")
    A("5. **事件检测的 P/R/F1 只能多负载算**，单负载侧只有弱监督；多负载精确率低是“真值不全 + 事件叠加”造成的，"
      "审计后 0.59、分支级召回 0.894，检测能力本身不是瓶颈。")
    A("6. **电量分解只能多负载验证**，且同一方法跨会话差 2.6 倍（A 场 MAE 97 W vs B 场 251 W），"
      "60 s 窗口电量误差 A 0.0016 / B 0.0043 kWh；单负载只作为负荷库/先验来源。")
    A("")
    A("> 本章脚本：`scripts/s31_single_multi_split.py`（识别四口径 + 跨场景 + 检测/分解/在线数据装配）、"
      "`scripts/s32_extra_protocols.py`（单负载留片段、留会话闭集、会话内时间外推）、"
      "`scripts/s33_validation_matrix.py`（本章正文）。图 12-1~12-5 在 `outputs/figures/t7/`。")
    A("")

    with open(REP, "w", encoding="utf-8") as f:
        f.write(chr(10).join(L) + chr(10))
    print("[validation] ->", REP, "lines:", len(L))


if __name__ == "__main__":
    sys.exit(main())
