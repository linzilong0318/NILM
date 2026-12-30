# -*- coding: utf-8 -*-
"""s44_audited_truth.py —— 快速循环双沿真值补录与扩增真值复核。

产出
----
  outputs/events/truth_standard.csv           支路阶跃 gap=10 s
  outputs/events/truth_expanded_gap5.csv      支路阶跃 gap=5 s
  outputs/events/truth_rapid_gap3.csv         支路阶跃 gap=3 s
  outputs/events/truth_rapid_gap2.csv         支路阶跃 gap=2 s
  outputs/events/truth_audited_all.csv        四种间隔的参考事件与快速标志
  outputs/metrics/event_truth_audit.json      整体指标和统一配对后的分层召回率

说明
----
* 真值只由各支路实测功率的中位差分（label_branch_steps）独立标注，不用总线检测器结果。
* gap 是同一支路相邻阶跃的最小间隔：旧标准 gap=10 s 会把快速循环/短脉冲的另一个沿抑制掉；
  gap=3 s 保留间隔 >3 s 的双沿（覆盖 4 s 及以上周期的快速循环），并用总线 5 Hz 平台阶跃
  与支路波形做诊断核验（短脉冲可能因窗口内含返回沿导致短窗校验偏小，故仅作诊断列，不删真值）。
* 复核规则沿用 s42 的优化配置：多尺度均值差 + 高灵敏暂态 + 局部回溯 CUSUM →
  merge_detection_votes_robust → postprocess_events（20 W + 5 Hz 平台阶跃同向 + 5 s NMS）。
* 同时给出一个“快速双沿模式”变体（更小 NMS/更短平台窗）供后续对比，不替代主配置。
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from nilm_jx import config as C
from nilm_jx.io import loader as L
from nilm_jx.preprocess import events as PE
from nilm_jx.fusion import (merge_detection_votes_robust, postprocess_events, group_events_by_time)
import s36b_synthetic_validation as S
import s42_event_opt as S42

OUT = os.path.join(C.METRIC_ROOT, "event_truth_audit.json")
EV_DIR = os.path.join(C.OUTPUT_ROOT, "events")
SESSIONS = ["PM_1127_A", "PM_1127_B"]
# 标定真值口径：gap -> 名称
TRUTH_GAPS = [(10, "standard"), (5, "expanded_gap5"), (3, "rapid_gap3"), (2, "rapid_gap2")]


def build_truth(sid, ser, gap):
    """返回 (events, rows)。events=[(t_epoch, dp_total)]；rows 含分支来源与快速标记。"""
    t = np.asarray(ser["t"], float)
    Pb = np.asarray(ser["p"], float)
    t5 = np.asarray(ser["t_fine"], float)
    p5 = np.asarray(ser["p_bus_fine"], float)
    t0 = float(t[0])
    raw = []
    for k in range(Pb.shape[1]):
        ii, dd = S.label_branch_steps(Pb[:, k], thr=20.0, gap=gap)
        for i, d in zip(ii, dd):
            if abs(d) >= 20.0:
                raw.append({"t": float(t[i]), "dp": float(d), "branch": k + 1})
    raw.sort(key=lambda r: r["t"])
    if not raw:
        return [], []
    groups = []
    cur = [raw[0]]
    for r in raw[1:]:
        if r["t"] - cur[-1]["t"] <= 2.0:
            cur.append(r)
        else:
            groups.append(cur)
            cur = [r]
    groups.append(cur)
    # 只比较同一支路、不同组的相邻原始沿。组均值不能用作任一支路的实际投切时刻。
    previous = {}
    nearest = [None] * len(groups)
    pulse_edges = set()
    for gi, group in enumerate(groups):
        for edge in group:
            br = edge["branch"]
            if br in previous:
                prev_gi, prev = previous[br]
                if prev_gi != gi:
                    dt = edge["t"] - prev["t"]
                    for idx in (prev_gi, gi):
                        if nearest[idx] is None or dt < nearest[idx]:
                            nearest[idx] = dt
                    if dt <= 10.0 and np.sign(edge["dp"]) != np.sign(prev["dp"]):
                        pulse_edges.add(prev_gi)
            previous[br] = gi, edge
    rows = []
    events = []
    for gi, g in enumerate(groups):
        tt = float(np.mean([x["t"] for x in g]))
        dp = float(np.sum([x["dp"] for x in g]))
        branches = sorted(set(x["branch"] for x in g))
        same_gap = nearest[gi]
        # 总线短窗/长窗诊断
        def med_step(a0, a1, b0, b1):
            m1 = (t5 >= tt + a0) & (t5 <= tt + a1)
            m2 = (t5 >= tt + b0) & (t5 <= tt + b1)
            if m1.sum() < 2 or m2.sum() < 2:
                return np.nan
            return float(np.median(p5[m2]) - np.median(p5[m1]))
        step_short = med_step(-1.5, -0.4, 0.4, 1.5)
        step_long = med_step(-4.0, -1.0, 1.0, 4.0)
        m_pk1 = (t5 >= tt - 1.0) & (t5 <= tt - 0.4)
        m_pk2 = (t5 >= tt + 0.4) & (t5 <= tt + 1.0)
        peak = np.nan
        if m_pk1.sum() and m_pk2.sum():
            peak = float(max(np.max(np.abs(p5[m_pk2] - np.median(p5[m_pk1]))),
                             np.max(np.abs(p5[m_pk1] - np.median(p5[m_pk2])))))
        is_rapid = same_gap is not None and same_gap <= 10.0
        rows.append({
            "session": sid, "truth_id": gi + 1, "t_rel": round(tt - t0, 2), "t_epoch": round(tt, 3),
            "dp_w": round(dp, 1), "branches": "+".join(str(b) for b in branches),
            "n_branches": len(branches), "same_branch_nearest_gap_s": round(same_gap, 2) if same_gap is not None else None,
            "is_rapid_dual": int(is_rapid), "pulse_edge": int(gi in pulse_edges),
            "step_short_w": None if not np.isfinite(step_short) else round(step_short, 1),
            "step_long_w": None if not np.isfinite(step_long) else round(step_long, 1),
            "peak_w": None if not np.isfinite(peak) else round(peak, 1),
        })
        events.append((tt, dp))
    return events, rows


def eval_rule(det, truth):
    pairs, tp, fp, fn = S42.match_global(det, truth, 6.0)
    _, tp3, _, fn3 = S42.match_global(det, truth, 3.0)
    P = tp / max(tp + fp, 1e-9)
    R = tp / max(tp + fn, 1e-9)
    return {
        "n_truth": len(truth), "n_det": len(det), "tp": tp, "fp": fp, "fn": fn,
        "P": round(P, 4), "R": round(R, 4),
        "F1": round(2 * P * R / max(P + R, 1e-9), 4),
        "FDR": round(fp / max(tp + fp, 1e-9), 4),
        "R_within_3s": round(tp3 / max(tp3 + fn3, 1e-9), 4),
    }


def recall_by_kind(sessions):
    """按全精度真值索引分层。每个会话统一配对，检测结果不得在两层分别认领。"""
    counts = {name: {"n": 0, "tp": 0} for name in ("rapid_dual", "normal")}
    for det, truth, rows in sessions:
        pairs, _, _, _ = S42.match_global(det, truth, 6.0)
        matched = {i for i, _, _, _ in pairs}
        for i, row in enumerate(rows):
            group = counts["rapid_dual" if row["is_rapid_dual"] else "normal"]
            group["n"] += 1
            group["tp"] += int(i in matched)
    for group in counts.values():
        group["R"] = round(group["tp"] / max(group["n"], 1), 4)
    return counts


def rapid_aware_events(ev, series):
    """快速双沿模式：检测器同 s42，但后处理 NMS 2.5 s + 更短平台窗 [-1.5,-0.3]/[0.3,1.5]。"""
    ms, cu, tr = ev["mean_shift"], ev["cusum"], ev["transient"]
    r2 = merge_detection_votes_robust([ms, tr], tol_s=4.0, min_votes=2, prefer_index=0,
                                      sign_consistent=True, ratio_min=0.05)
    r3 = merge_detection_votes_robust([ms, cu, tr], tol_s=6.0, min_votes=3, prefer_index=0,
                                      sign_consistent=True, ratio_min=0.05)
    out = {}
    for name, raw in (("ms_transient_rapidmode", r2), ("vote3_rapidmode", r3)):
        out[name] = postprocess_events(raw, series, min_abs_dp=20.0, nms_gap_s=2.5,
                                       step_min_w=15.0, step_alpha=0.0,
                                       step_windows=((-1.5, -0.3), (0.3, 1.5)), sign_check=True)
    return out


def main():
    t0 = time.time()
    os.makedirs(EV_DIR, exist_ok=True)
    data = S42.build_data()
    all_rows = []
    truth_by = {}
    rows_by = {}
    det_by = {}
    for sid in SESSIONS:
        ser = data[sid]["series"]
        truth_by[sid] = {}
        rows_by[sid] = {}
        for gap, name in TRUTH_GAPS:
            evs, rows = build_truth(sid, ser, gap)
            truth_by[sid][name] = evs
            rows_by[sid][name] = rows
            for r in rows:
                all_rows.append(dict(r, truth_set=name))
            print("truth %-9s %-14s n=%d rapid=%d" % (sid, name, len(rows), sum(x["is_rapid_dual"] for x in rows)))
        # 检测器与规则
        ev = S42.run_detectors(ser, S42.OPT_PARAMS)
        rules = S42.build_rules(ev, ser, S42.OPT_PARAMS)
        rules.update(rapid_aware_events(ev, ser))
        det_by[sid] = rules

    # 写 CSV
    for gap, name in TRUTH_GAPS:
        p = os.path.join(EV_DIR, f"truth_{name}.csv")
        cols = list(all_rows[0].keys())
        with open(p, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in all_rows:
                if r["truth_set"] == name:
                    w.writerow(r)
    cols = list(all_rows[0].keys())
    with open(os.path.join(EV_DIR, "truth_audited_all.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    # 指标汇总
    out = {"generated_by": "scripts/s44_audited_truth.py", "sessions": SESSIONS,
           "truth_sets": {}, "per_session": {}, "elapsed_s": None, "params": S42.OPT_PARAMS}
    for gap, name in TRUTH_GAPS:
        out["truth_sets"][name] = {
            "gap_s": gap,
            "n_total": int(sum(len(rows_by[s][name]) for s in SESSIONS)),
            "n_rapid_dual": int(sum(sum(x["is_rapid_dual"] for x in rows_by[s][name]) for s in SESSIONS)),
            "n_pulse_edge": int(sum(sum(x["pulse_edge"] for x in rows_by[s][name]) for s in SESSIONS)),
            "note": "gap=%d s 支路阶跃真值；gap≤5 起纳入快速循环双沿" % gap,
        }
        for rn in ("ms_transient_opt", "vote3_opt", "ms_transient_rapidmode", "vote3_rapidmode"):
            tp = sum(eval_rule(det_by[s][rn], truth_by[s][name])["tp"] for s in SESSIONS)
            fp = sum(eval_rule(det_by[s][rn], truth_by[s][name])["fp"] for s in SESSIONS)
            fn = sum(eval_rule(det_by[s][rn], truth_by[s][name])["fn"] for s in SESSIONS)
            ntr = sum(eval_rule(det_by[s][rn], truth_by[s][name])["n_truth"] for s in SESSIONS)
            P = tp / max(tp + fp, 1e-9)
            R = tp / max(tp + fn, 1e-9)
            # 3s recall
            tp3 = 0; nt3 = 0
            for s in SESSIONS:
                tr = truth_by[s][name]
                _, a, _, b = S42.match_global(det_by[s][rn], tr, 3.0)
                tp3 += a; nt3 += a + b
            out["truth_sets"][name].setdefault("rules", {})[rn] = {
                "n_truth": ntr, "tp": tp, "fp": fp, "fn": fn,
                "P": round(P, 4), "R": round(R, 4),
                "F1": round(2 * P * R / max(P + R, 1e-9), 4),
                "FDR": round(fp / max(tp + fp, 1e-9), 4),
                "R_within_3s": round(tp3 / max(nt3, 1), 4),
            }
        # 按快速/普通真值分别召回（仅主配置两路径）
        for rn in ("ms_transient_opt", "vote3_opt"):
            out["truth_sets"][name].setdefault("rule_by_kind", {})[rn] = recall_by_kind(
                (det_by[s][rn], truth_by[s][name], rows_by[s][name]) for s in SESSIONS)

    for sid in SESSIONS:
        out["per_session"][sid] = {}
        for name in ("standard", "expanded_gap5", "rapid_gap3"):
            out["per_session"][sid][name] = {
                rn: eval_rule(det_by[sid][rn], truth_by[sid][name])
                for rn in ("ms_transient_opt", "vote3_opt", "ms_transient_rapidmode", "vote3_rapidmode")
            }
    out["elapsed_s"] = round(time.time() - t0, 1)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("[truth-audit] ->", OUT)
    for name, v in out["truth_sets"].items():
        print(" %-14s n=%3d rapid=%3d | ms_tr R=%.3f FDR=%.3f | vote3 R=%.3f FDR=%.3f | rapidmode ms R=%.3f vote3 R=%.3f" % (
            name, v["n_total"], v["n_rapid_dual"],
            v["rules"]["ms_transient_opt"]["R"], v["rules"]["ms_transient_opt"]["FDR"],
            v["rules"]["vote3_opt"]["R"], v["rules"]["vote3_opt"]["FDR"],
            v["rules"]["ms_transient_rapidmode"]["R"], v["rules"]["vote3_rapidmode"]["R"]))


if __name__ == "__main__":
    sys.exit(main())
