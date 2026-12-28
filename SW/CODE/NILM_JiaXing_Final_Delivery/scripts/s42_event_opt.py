# -*- coding: utf-8 -*-
"""s42_event_opt.py —— 事件检测 ms∩transient / vote3 两条路径的优化与达标复验。

背景
----
s39 的 §16.4 基线（旧参数 + 旧贪心投票）：
  ms∩transient  P 0.897 / R 0.814 / FDR 0.103
  vote3         P 0.936 / R 0.682 / FDR 0.064
均未达到附件“检出率 ≥95% / 误检率 ≤5%”。

本脚本固化并复验本轮优化（全部在旧参数对照下同口径评估）：
  1) 检测器参数：多尺度均值差（[3,5,8]s / gap 4s）、暂态能量（hp 0.8s / env 0.2s /
     kσ 3 / min_energy 1 / min_abs 2W / gap 3s）、CUSUM（slack 2 / h 2 / gap 2s +
     局部阶跃回溯 + 触发后基线保护 local_backtrack=True）；
  2) 融合算子：merge_detection_votes_robust（全局簇分配 + 同向/幅值比门控 +
     3 路全票优先），避免旧贪心投票被早到小事件抢占；
  3) 后处理：|ΔP|≥20 W 物理门限 + 5 s 时间 NMS（保留 |ΔP| 最大者）。

真值口径
--------
* standard（沿用 §16.4 口径）：支路阶跃 thr=20W、NMS gap=10s，±2s 归并 → A/B 共 129 条；
* expanded（含快速循环/短脉冲双沿）：同法但 gap=5s → 共 143 条，用于检验真值完备性
  对召回/误检率的影响（旧真值 gap=10 会漏标同一脉冲的另一个沿，这些“漏标真值”会被
  计成 FP，导致 FDR 被高估）。

输出
----
  outputs/metrics/event_opt.json
"""
from __future__ import annotations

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
from nilm_jx.fusion import (merge_detection_votes, merge_detection_votes_robust,
                            postprocess_events, group_events_by_time)

OUT = os.path.join(C.METRIC_ROOT, "event_opt.json")
SESSIONS = ["PM_1127_A", "PM_1127_B"]

OPT_PARAMS = {
    "mean_shift": dict(win_s=[3, 5, 8], lag_s=2, k_sigma=4.0, abs_floor=8.0, min_gap_s=4.0),
    "transient": dict(hp_win_s=0.8, env_win_s=0.2, k_sigma=3.0, min_energy=1.0,
                      min_abs_w=2.0, min_gap_s=3.0),
    "cusum": dict(slack_w=2.0, h=2.0, min_dp_w=8.0, min_gap_s=2.0,
                  local_backtrack=True, lookback_s=15, wloc=2, ref_win_post=3, hold_s=4),
}
BASE_FALLBACK = {
    "mean_shift": dict(win_s=[5], lag_s=2, k_sigma=4.0, abs_floor=8.0, min_gap_s=8.0),
    "cusum": dict(slack_w=5.0, h=20.0, min_dp_w=12.0, min_gap_s=8.0),
    "transient": dict(hp_win_s=1.2, env_win_s=0.8, k_sigma=8.0, min_energy=2.0,
                      min_abs_w=5.0, min_gap_s=8.0),
}


def match_global(det, truth, tol=6.0):
    """一对一全局最近匹配，返回 (pairs, tp, fp, fn)；pairs=[(i_truth, j_det, dt, dp_err)]."""
    pairs = []
    for i, (tt, td) in enumerate(truth):
        for j, (dt, dd) in enumerate(det):
            d = abs(dt - tt)
            if d <= tol:
                pairs.append((d, i, j))
    pairs.sort()
    ut, ud = set(), set()
    out = []
    for d, i, j in pairs:
        if i in ut or j in ud:
            continue
        ut.add(i)
        ud.add(j)
        out.append((i, j, d, det[j][1] - truth[i][1]))
    return out, len(ut), len(det) - len(ud), len(truth) - len(ut)


def evals(det, truth):
    pairs, tp, fp, fn = match_global(det, truth, 6.0)
    _, tp3, _, fn3 = match_global(det, truth, 3.0)
    P = tp / max(tp + fp, 1e-9)
    R = tp / max(tp + fn, 1e-9)
    dp_err = float(np.median([abs(x[3]) for x in pairs])) if pairs else None
    return {
        "n_truth": len(truth), "n_det": len(det), "tp": tp, "fp": fp, "fn": fn,
        "P": round(P, 4), "R": round(R, 4),
        "F1": round(2 * P * R / max(P + R, 1e-9), 4),
        "FDR": round(fp / max(tp + fp, 1e-9), 4),
        "R_within_3s": round(tp3 / max(tp3 + fn3, 1e-9), 4),
        "dp_err_median_w": round(dp_err, 1) if dp_err is not None else None,
    }


def make_truth(t, Pb, gap):
    import s36b_synthetic_validation as S
    raw = []
    for k in range(Pb.shape[1]):
        ii, dd = S.label_branch_steps(Pb[:, k], thr=20.0, gap=gap)
        for i, d in zip(ii, dd):
            if abs(d) >= 20.0:
                raw.append((float(t[i]), float(d)))
    raw.sort()
    return group_events_by_time(raw, 2.0)


def build_data():
    data = {}
    for sid in SESSIONS:
        ser = L.get_power_series(sid, verbose=False)
        t = np.asarray(ser["t"], float)
        Pb = np.asarray(ser["p"], float)
        series = {"t": t, "p": Pb, "p_bus": np.asarray(ser["p_bus"], float),
                  "t_fine": np.asarray(ser["t_fine"], float),
                  "p_bus_fine": np.asarray(ser["p_bus_fine"], float)}
        data[sid] = {
            "series": series, "t0": float(t[0]),
            "truth_standard": make_truth(t, Pb, 10),
            "truth_expanded": make_truth(t, Pb, 5),
        }
    return data


def run_detectors(series, params):
    out = {}
    for nm, cls in (("mean_shift", PE.MeanShiftDetector), ("cusum", PE.CusumDetector),
                    ("transient", PE.TransientEnergyDetector)):
        ev = cls(**params[nm]).detect(series)
        out[nm] = [(float(e.t), float(e.dp)) for e in ev]
    return out


def postprocess_opt(raw, series, nms_gap_s=5.0):
    return postprocess_events(raw, series, min_abs_dp=20.0, nms_gap_s=nms_gap_s,
                              step_min_w=20.0, step_alpha=0.0, sign_check=True)


def build_rules(ev, series, params):
    ms, cu, tr = ev["mean_shift"], ev["cusum"], ev["transient"]
    rules = {
        "mean_shift_opt": ms,
        "cusum_opt": cu,
        "transient_opt": tr,
    }
    # 优化路径
    raw2 = merge_detection_votes_robust([ms, tr], tol_s=4.0, min_votes=2,
                                        prefer_index=0, sign_consistent=True, ratio_min=0.05)
    raw3 = merge_detection_votes_robust([ms, cu, tr], tol_s=6.0, min_votes=3,
                                        prefer_index=0, sign_consistent=True, ratio_min=0.05)
    rules["ms_transient_opt_raw"] = raw2
    rules["vote3_opt_raw"] = raw3
    rules["ms_transient_opt"] = postprocess_opt(raw2, series, nms_gap_s=5.0)
    rules["vote3_opt"] = postprocess_opt(raw3, series, nms_gap_s=5.0)
    # 消融：旧贪心融合算子（相同优化检测器 + 相同后处理）
    raw2_legacy = merge_detection_votes([ms, tr], tol_s=4.0, min_votes=2, prefer_index=0)
    raw3_legacy = merge_detection_votes([ms, cu, tr], tol_s=4.0, min_votes=3, prefer_index=0)
    rules["ms_transient_legacymerge_ablation"] = postprocess_opt(raw2_legacy, series, nms_gap_s=5.0)
    rules["vote3_legacymerge_ablation"] = postprocess_opt(raw3_legacy, series, nms_gap_s=5.0)
    # 消融：不做 5 s NMS
    rules["ms_transient_opt_nonms_ablation"] = postprocess_opt(raw2, series, nms_gap_s=0.0)
    rules["vote3_opt_nonms_ablation"] = postprocess_opt(raw3, series, nms_gap_s=0.0)
    # 消融：CUSUM 用旧回溯（local_backtrack=False）但其余参数相同
    p_cu_old = dict(params["cusum"])
    p_cu_old["local_backtrack"] = False
    cu_old = [(float(e.t), float(e.dp)) for e in PE.CusumDetector(**p_cu_old).detect(series)]
    rules["cusum_legacy_alg_ablation"] = cu_old
    raw3_oldcu = merge_detection_votes_robust([ms, cu_old, tr], tol_s=6.0, min_votes=3,
                                              prefer_index=0, sign_consistent=True, ratio_min=0.05)
    rules["vote3_legacy_cusum_ablation"] = postprocess_opt(raw3_oldcu, series, nms_gap_s=5.0)
    return rules


def main():
    t0 = time.time()
    ev_meta = json.load(open(os.path.join(C.METRIC_ROOT, "event_detection.json"), encoding="utf-8"))
    bp = (ev_meta.get("_meta") or {}).get("best_params", {})
    base_params = {k: (bp.get(k) or BASE_FALLBACK[k]) for k in BASE_FALLBACK}
    # 确保 base cusum 不带新参数
    base_params["cusum"] = {k: v for k, v in base_params["cusum"].items()
                            if k not in ("local_backtrack", "lookback_s", "wloc", "ref_win_post", "hold_s")}

    data = build_data()
    per_session = {}
    merged_ref = {}
    rules_all = {}
    for sid in SESSIONS:
        d = data[sid]
        ev = run_detectors(d["series"], OPT_PARAMS)
        rules = build_rules(ev, d["series"], OPT_PARAMS)
        rules_all[sid] = {rn: evals(det, d["truth_standard"]) for rn, det in rules.items()}
        rules_all[sid + "|expanded"] = {rn: evals(det, d["truth_expanded"]) for rn, det in rules.items()}
        per_session[sid] = {
            "n_truth_standard": len(d["truth_standard"]),
            "n_truth_expanded": len(d["truth_expanded"]),
            "rules_standard": rules_all[sid],
            "rules_expanded": rules_all[sid + "|expanded"],
        }

    # 合并两场（按规则汇总 TP/FP/FN）
    for tk, key in (("standard", "rules_standard"), ("expanded", "rules_expanded")):
        merged = {}
        for rn in per_session[SESSIONS[0]][key]:
            tp = sum(per_session[s][key][rn]["tp"] for s in SESSIONS)
            fp = sum(per_session[s][key][rn]["fp"] for s in SESSIONS)
            fn = sum(per_session[s][key][rn]["fn"] for s in SESSIONS)
            ntr = sum(per_session[s][key][rn]["n_truth"] for s in SESSIONS)
            P = tp / max(tp + fp, 1e-9)
            R = tp / max(tp + fn, 1e-9)
            tp3 = sum(per_session[s][key][rn]["R_within_3s"] * per_session[s][key][rn]["n_truth"] for s in SESSIONS)
            merged[rn] = {
                "n_truth": ntr, "tp": tp, "fp": fp, "fn": fn,
                "P": round(P, 4), "R": round(R, 4),
                "F1": round(2 * P * R / max(P + R, 1e-9), 4),
                "FDR": round(fp / max(tp + fp, 1e-9), 4),
                "R_within_3s": round(tp3 / max(ntr, 1), 4),
            }
        merged_ref[tk] = merged

    # 基线（来自 s39 的 fusion_requirements.json，若存在则直接引用）
    base_ref = {}
    fr_path = os.path.join(C.METRIC_ROOT, "fusion_requirements.json")
    if os.path.exists(fr_path):
        fr = json.load(open(fr_path, encoding="utf-8"))
        for rn in ("mean_shift", "transient", "cusum", "vote2_ms_transient", "vote3"):
            if rn in fr.get("detection_fusion", {}).get("merged", {}):
                base_ref[rn] = fr["detection_fusion"]["merged"][rn]

    res = {
        "generated_by": "scripts/s42_event_opt.py",
        "truth_definitions": {
            "standard": "支路阶跃 thr=20W、label_branch_steps gap=10s，±2s 归并（沿用 §16.4 口径）",
            "expanded": "同法但 gap=5s，保留快速循环/短脉冲的两个沿（更完备，用于核验真值漏标影响）",
            "n_standard": int(sum(len(data[s]["truth_standard"]) for s in SESSIONS)),
            "n_expanded": int(sum(len(data[s]["truth_expanded"]) for s in SESSIONS)),
            "match": "6 s 一对一全局最近匹配；R_within_3s 为 3 s 容差召回；FDR = FP/(TP+FP)",
        },
        "opt_params": OPT_PARAMS,
        "base_params": base_params,
        "baseline_ref_from_s39": base_ref,
        "per_session": per_session,
        "merged": merged_ref,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("[event_opt] ->", OUT, "elapsed", res["elapsed_s"], "s")
    for tk in ("standard", "expanded"):
        print(" -- truth", tk)
        for rn in ("ms_transient_opt", "vote3_opt", "ms_transient_opt_nonms_ablation",
                   "vote3_opt_nonms_ablation", "vote3_legacy_cusum_ablation"):
            v = merged_ref[tk][rn]
            print("    %-32s TP=%d FP=%d FN=%d P=%.3f R=%.3f F1=%.3f FDR=%.3f R3s=%.3f" % (
                rn, v["tp"], v["fp"], v["fn"], v["P"], v["R"], v["F1"], v["FDR"], v["R_within_3s"]))


if __name__ == "__main__":
    sys.exit(main())
