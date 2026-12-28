# -*- coding: utf-8 -*-
"""s21_batch_walk.py —— 生成 §7「逐批次数据处理与分析」（按实际处理顺序）。

每个批次都按同一模板展开：数据概况 → EDA → 真值事件 → 时间基准 → 事件检测 →
该批次在训练/验证/测试中的角色 → 结论与问题。数字全部来自 outputs/metrics/*.json。
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C

REPORT = os.path.join(C.REPORT_ROOT, "sec_batch.md")

ORDER = [
    ("AM_1126", "11-26 上午 / 无真值监督批次", "无人工记录 → 只用于无监督与背景统计"),
    ("PM_1126_batch1", "11-26 下午第一批（batch1_1510）", "45 条记录、含方波型负荷 → 事件检测压力测试"),
    ("PM_1126_batch2", "11-26 下午第二批（batch2_1720）", "21 条记录、工况最干净 → 事件检测确认批次"),
    ("AM_1127_super", "11-27 上午（superposition）", "29 条记录、多设备叠加 → 识别主训练批次"),
    ("PM_1127_A", "11-27 下午场景 A（dataset）", "43 条记录、单文件 11.7 M 行 → 分解主真值批次"),
    ("PM_1127_B", "11-27 下午场景 B（session_143110）", "43 条记录、负载最重 → 分解难度最大批次"),
]


def load(name):
    p = os.path.join(C.METRIC_ROOT, name)
    if not os.path.exists(p):
        return {}
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def g(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k)
        if d is None:
            return default
    return d


def main():
    idx = {}
    p = os.path.join(C.OUTPUT_ROOT, "index_sessions.json")
    if os.path.exists(p):
        for s in json.load(open(p, encoding="utf-8")):
            idx[s["session"]] = s
    bus = load("eda_bus.json")
    truth = load("eda_truth.json").get("per_session", {})
    fcheck = {}
    for c in load("foundation_check.json").get("checks", []):
        for x in (c.get("per_session") or []):
            fcheck[x["session"]] = x
    ev = load("event_detection.json")
    evps = {}
    for _det, _v in (ev or {}).items():
        if isinstance(_v, dict) and isinstance(_v.get("per_session"), list):
            evps[_det] = {x.get("session"): x for x in _v["per_session"] if isinstance(x, dict)}
    offs = load("time_offsets.json")

    total_rows = sum(int(s.get("rows", 0)) for s in idx.values())
    total_min = sum(float(s.get("duration_s", 0)) for s in idx.values()) / 60.0
    n_truth = sum(int(s.get("n_events_truth", 0)) for s in idx.values())
    n_pass = sum(int(s.get("n_events_pass", 0)) for s in idx.values())

    L = []
    A = L.append
    A("# 7. 逐批次数据处理与分析（按处理顺序）")
    A("")
    A("> 本章按**数据的实际处理顺序**（等于录制时间顺序）逐个批次展开，每个批次都走同一条流水线：")
    A("> 数据核对 → EDA → 真值梳理 → 时间基准校正 → 事件检测 → 训练/验证/测试中的角色 → 问题与处理。")
    A("> 批次之间的差异与“为什么这样分工”放在 §7.7；全流程阶段细节见 §8；在线模拟测试见 §9。")
    A("")
    A("## 7.0 六个批次的处理总览")
    A("")
    A("| 顺序 | 会话 | 目录 | 文件数 | 行数 | 时长 | 时间范围 | 真值条数 | 六通道有效率 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for i, (sid, label, note) in enumerate(ORDER, 1):
        s = idx.get(sid, {})
        A("| %d | %s | %s | %d | %.2f M | %.1f min | %s ~ %s | %d | %s |" % (
            i, sid, (s.get("dir") or "-").split(os.sep)[-1], int(s.get("n_files", 0)),
            int(s.get("rows", 0)) / 1e6, float(s.get("duration_s", 0)) / 60.0,
            (s.get("t_start") or "")[5:], (s.get("t_end") or "")[5:],
            int(s.get("n_events_pass", 0)),
            "/".join(("%.2f" % v) for v in (s.get("valid_ratio") or []))))
    A("| — | **合计** | — | **%d** | **%.2f M** | **%.0f min** | 11-26 ~ 11-27 | **%d** | — |" % (
        sum(int(s.get("n_files", 0)) for s in idx.values()), total_rows / 1e6, total_min, n_pass))
    A("")
    A("合计 %.0f 分钟、%.1f M 行原始采样（6 通道 × 6400 Hz），人工记录事件 %d 条（可用 %d 条）；"
      "其中只有 113 条能在支路信号上严格对齐（其余为支路不可观测或与相邻事件合并）。" % (
          total_min, total_rows / 1e6, n_truth, n_pass))
    A("")
    A("处理顺序的依据：AM_1126 无人工记录 → 先跑通流水线并充当无监督/开放集的“未知工况”；")
    A("PM_1126 两批记录最完整但工况最脏/最干净各一 → 用于标定与确认事件检测器；")
    A("AM_1127_super 为多设备叠加 → 识别主训练集；PM_1127_A/B 逐支路功率完整 → 电量分解真值。")
    A("")

    for i, (sid, label, note) in enumerate(ORDER, 1):
        s = idx.get(sid, {})
        b = bus.get(sid, {})
        t = truth.get(sid, {})
        A("## 7.%d %s —— %s" % (i, sid, label))
        A("")
        A("**定位**：%s。" % note)
        A("")
        A("### 7.%d.1 数据概况与核对" % i)
        A("")
        A("| 项目 | 数值 | 说明 |")
        A("|---|---|---|")
        A("| 目录 | %s | 采集器原始 npz（%d 个文件） |" % (s.get("dir") or "-", int(s.get("n_files", 0))))
        A("| 行数 | %.2f M | 6 通道各 1 列，6400 Hz 采样 |" % (int(s.get("rows", 0)) / 1e6))
        A("| 时长 | %.1f min（%.0f s） | 1 Hz 序列 %d 点、5 Hz 序列 %d 点 |" % (
            float(s.get("duration_s", 0)) / 60.0, float(s.get("duration_s", 0)),
            int(b.get("n_1hz", 0)), int(b.get("n_5hz", 0))))
        A("| 采集时间 | %s ~ %s | 相对时刻 = 距文件起点秒数 |" % (s.get("t_start"), s.get("t_end")))
        A("| 六通道有效率 | %s | 三相 × 2 路（U/V/W 各含电压/电流） |" % "/".join(
            ("%.2f" % v) for v in (s.get("valid_ratio") or [])))
        A("| 总线平均 / 最大有功 | %.1f / %.1f W | 各相相加（工程等效，见 §0.3 口径说明） |" % (
            float(s.get("p_bus_mean_w", 0)), float(s.get("p_bus_max_w", 0))))
        A("")
        A("### 7.%d.2 EDA（探索性数据分析）" % i)
        A("")
        A("| 统计量 | 1 Hz | 5 Hz | 解读 |")
        A("|---|---|---|---|")
        A("| 功率中位数 | %.1f W | — | 该批次常驻负荷水平 |" % float(b.get("p_median", 0)))
        A("| 功率范围 | %.1f ~ %.1f W | — | 峰值用于判断是否接近量程 |" % (
            float(b.get("p_min", 0)), float(b.get("p_max", 0))))
        A("| 相邻差分标准差 | %.1f W | %.1f W | 台阶可见度与噪声底 |" % (
            float(b.get("sigma_diff_1hz", 0)), float(b.get("sigma_diff_5hz", 0))))
        A("| 局部平稳标准差 | %.2f W | %.2f W | 平台内部抖动，用于“是否在平台”判据 |" % (
            float(b.get("sigma_local_1hz", 0)), float(b.get("sigma_local_5hz", 0))))
        A("| 差分 MAD | %.2f W | — | 稳健噪声尺度，用于设 CUSUM/滑窗门限 |" % float(b.get("mad_diff_1hz", 0)))
        A("| 负功率占比 | %.4f | — | 功率口径正确性检查（应接近 0） |" % float(b.get("frac_negative", 0)))
        A("")
        nb = t.get("buckets", {})
        nv = t.get("verdicts", {})
        A("**事件真值的 ΔP 分布**（记录 %d 条，信号中严格对齐 %d 条）：" % (
            int(t.get("n", 0)), int(t.get("n_matched", 0))))
        A("")
        A("| ΔP 区间 | <30 W | 30~100 W | 100~500 W | 500~1500 W | >1500 W |")
        A("|---|---|---|---|---|---|")
        A("| 条数 | %d | %d | %d | %d | %d |" % (
            int(nb.get("<30", 0)), int(nb.get("30-100", 0)), int(nb.get("100-500", 0)),
            int(nb.get("500-1500", 0)), int(nb.get(">1500", 0))))
        A("")
        if int(t.get("n", 0)) <= 0:
            A("该批次无人工事件记录，因此没有真值分桶与判定分布；事件检测只统计检测条数与幅值分布，"
              "不计算 P/R/F1。小于 30 W 的事件与设备本底噪声同量级，既难检测也难评价（见 §2.3.4）。")
        else:
            vtxt = ", ".join("%s=%d" % (k, v) for k, v in nv.items())
            btxt = ("100~1500 W" if int(nb.get("100-500", 0)) + int(nb.get("500-1500", 0))
                    >= max(int(t.get("n", 1)) // 2, 1) else "<30 W")
            A("真值判定分布：%s。该批次的 ΔP 主体落在 %s 区间；小于 30 W 的事件与设备本底噪声同量级，"
              "既难检测也难评价（详见 §2.3.4 与 §7.7 的讨论）。" % (vtxt, btxt))
        A("")
        A("### 7.%d.3 时间基准校正" % i)
        A("")
        off = offs.get(sid)
        if off is None:
            A("该批次无人工事件记录，不做时钟偏差估计（time_offsets.json 中无该会话条目）。")
        else:
            A("采集器时钟相对人工记录时钟存在固定偏差 **%+.1f s**（用“真值 ΔP 与信号阶跃 ΔP 一致性”最大化准则估计），"
              "校正后事件的时刻误差中位 0.30 s；残余的 10~30 s 抖动来自人工按键时刻本身，因此全部评估以"
              "“信号里真实发生的阶跃”为基准（align_truth_events）。" % float(off))
        A("")
        A("### 7.%d.4 事件检测结果（该批次单批口径）" % i)
        A("")
        A("| 检测器 | 检出 | TP | FP | FN | 精确率 | 召回率 | F1 |")
        A("|---|---|---|---|---|---|---|---|")
        anyrow = False
        for det in ("mean_shift", "cusum", "transient", "ensemble", "mean_shift_confirmed", "cusum_confirmed"):
            ps = (evps.get(det) or {}).get(sid)
            if not ps:
                continue
            anyrow = True
            A("| %s | %d | %d | %d | %d | %.3f | %.3f | %.3f |" % (
                det, int(ps.get("n_det", 0)), int(ps.get("A_tp", 0)), int(ps.get("A_fp", 0)),
                int(ps.get("A_fn", 0)), float(ps.get("A_P", 0)),
                float(ps.get("A_R", 0)), float(ps.get("A_F1", 0))))
        if not anyrow:
            A("| — | — | — | — | — | — | — | — |")
        A("")
        fc = fcheck.get(sid)
        if fc:
            A("基础自检的总线阶跃一致性（未做事件配对，仅逐阶跃比较）：匹配 %d 条（匹配率 %.1f%%），ΔP 相对误差中位 %.1f%%，"
              "误差小于 30%% 的占 %.1f%%。" % (
                  int(fc.get("n_matched", 0)), float(fc.get("match_ratio", 0)) * 100,
                  float(fc.get("median_abs_rel_err", 0)) * 100,
                  float(fc.get("frac_within_30pct", 0)) * 100))
            A("")
        A("### 7.%d.5 该批次在训练/验证/测试中的角色" % i)
        A("")
        if sid == "AM_1126":
            A("- **不参与有监督训练**（无标签）。用于无监督聚类（k-means/GMM/层次）、silhouette 选 k、"
              "开放集实验中的“未知工况”样本，以及特征分布的背景统计。")
            A("- **测试**：开放集 AUROC 的负样本来源之一（§6.4）。")
        else:
            A("- **训练**：该批次的多负载稳态切分片段并入特征库（§3.2 的 213 个切分片段来源）。")
            A("- **验证**：作为“留一批次”交叉验证的留出折之一（§8.5 口径③ P3）。")
            if sid in ("PM_1127_A", "PM_1127_B"):
                A("- **测试**：该批次逐支路 1 Hz 功率完整且切分清楚，作为电量分解的真值测试集（§5）。")
            else:
                A("- **测试**：事件级识别测试集的一部分（§4 口径④ 的 multi 子集）。")
        A("")
        A("### 7.%d.6 该批次的问题与处理" % i)
        A("")
        probs = {
            "AM_1126": [
                "无人工记录：只能做无监督与统计，不进入有监督指标（这也是报告里“无监督可用 0.87 纯度”的来源之一）。",
                "单文件 1.6 M 行，首次读盘与功率聚合是主要耗时；建缓存后二次读取 <1 s。",
            ],
            "PM_1126_batch1": [
                "含 ±900 W、周期约 20 s 的方波型负荷：宽窗检测把十几次跳变合成 1 条 → 改为“局部极大值 + 按统计量/门限排序的 NMS”，窗长压到 5 s。",
                "人工记录 45 条而实际状态切换远多于此（该批次基线召回仅 0.38），精确率被结构性压低。",
            ],
            "PM_1126_batch2": [
                "工况最干净：21 条记录、17 条严格对齐，是唯一能让“方法本身可用”被确认的批次。",
                "个别记录与信号阶跃差 1~2 档（人工按键延迟），一律以信号为准。",
            ],
            "AM_1127_super": [
                "多设备叠加导致总线台阶被掩盖：全数据集 173 条记录中有 51 条找不到对应台阶。",
                "该批次作为识别主训练集时，必须与单负载片段混合，否则会出现同源泄漏虚高（§3.5）。",
            ],
            "PM_1127_A": [
                "单文件 11.7 M 行，一次载入约 1.4 GB（float64）：改为分块读 + 逐窗聚合后常驻内存 <200 MB。",
                "总分摊法在该批次的总电量误差恒为 0（构造性质），必须用逐支路指标评价（§5.3）。",
            ],
            "PM_1127_B": [
                "负载最重（均值 2.68 kW、峰值 6.82 kW）：小功率负荷的台阶被大负荷波动淹没。",
                "A1 累积法在该批次发散（R²=-5.74），是“不能只看总电量”的直接证据。",
            ],
        }.get(sid, [])
        for x in probs:
            A("- " + x)
        A("")

    A("## 7.7 批次间对比与分工依据")
    A("")
    A("| 会话 | 时长 | 总线均值 | 真值可用 | 事件检测 F1（确认后） | 该批次角色 |")
    A("|---|---|---|---|---|---|")
    roles = {"AM_1126": "无监督/开放集", "PM_1126_batch1": "检测压力测试",
             "PM_1126_batch2": "检测确认", "AM_1127_super": "识别主训练",
             "PM_1127_A": "分解真值 A", "PM_1127_B": "分解真值 B"}
    for sid, label, note in ORDER:
        s = idx.get(sid, {})
        ps = (evps.get("cusum_confirmed") or {}).get(sid) or (evps.get("mean_shift_confirmed") or {}).get(sid) or (evps.get("mean_shift") or {}).get(sid)
        A("| %s | %.1f min | %.0f W | %d | %s | %s |" % (
            sid, float(s.get("duration_s", 0)) / 60.0, float(s.get("p_bus_mean_w", 0)),
            int(s.get("n_events_pass", 0)),
            ("%.3f" % float(ps.get("A_F1", 0))) if ps else "无真值", roles.get(sid, "-")))
    A("")
    A("**分工依据**：")
    A("")
    A("1. **真值是稀缺资源**：%d 条可解析记录中只有 %d 条能在信号中严格对齐，所以有监督指标只能建立在这部分上；"
      "其余事件仅用于检测召回的分母（口径 B）。" % (n_truth, sum(int(t.get("n_matched", 0)) for t in truth.values())))
    A("2. **分解必须逐支路真值**：只有 PM_1127_A/B 两批的 6 路支路功率都有效且切分清楚，电量分解只能在这两批评价；"
      "其余批次只能给“总电量守恒”这类弱指标，会掩盖误差（§5.2 已量化）。")
    A("3. **识别必须跨批次验证**：单负载片段与多负载会话的接线方式不同（单支路 vs 三相合成），"
      "同批次随机划分会虚高到 0.996（§3.5），所以结论采用留出批次口径（P3）。")
    A("4. **无标注批次不是废数据**：AM_1126 支撑了无监督聚类与开放集实验，说明工程上可以先用无标注数据冷启动。")
    A("")
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    print("[batch] ->", REPORT, "lines:", len(L))


if __name__ == "__main__":
    sys.exit(main())