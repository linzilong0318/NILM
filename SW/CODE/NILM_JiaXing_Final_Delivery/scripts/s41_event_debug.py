# -*- coding: utf-8 -*-
"""s41_event_debug.py —— 事件检测核心分支日志 + 漏检/误检样本排查。

产物
----
  logs/event_detection_debug.log          逐候选/逐触发/逐拒绝/逐融合决策的 DEBUG 日志
  outputs/events/event_debug_events.csv   两条路径（ms∩transient / vote3）的 TP/FP/FN 样本表
  outputs/events/event_debug_summary.json 按会话/路径/原因的计数汇总

说明
----
* 日志来自 nilm_jx.preprocess.events（MeanShift / CUSUM / Transient / 平台确认）与
  nilm_jx.fusion.scheme（merge_detection_votes_robust / postprocess_events）。
* 样本表同时对照 standard 真值（gap=10）与 expanded 真值（gap=5）：若某 FP 在 expanded
  真值 6 s 内命中，说明它其实是旧真值漏标的快速循环/短脉冲边沿，便于区分“真误报”与
  “真值缺口”。
* 运行：python -X utf8 scripts/s41_event_debug.py
"""
from __future__ import annotations

import csv
import json
import logging
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from nilm_jx import config as C
from nilm_jx.fusion import merge_detection_votes_robust, postprocess_events
import s42_event_opt as S42

LOG_PATH = os.path.join(C.LOG_ROOT, "event_detection_debug.log")
EV_DIR = os.path.join(C.OUTPUT_ROOT, "events")
CSV_PATH = os.path.join(EV_DIR, "event_debug_events.csv")
SUM_PATH = os.path.join(C.OUTPUT_ROOT, "metrics", "event_debug.json")
RULES = ("ms_transient", "vote3")


def setup_logging():
    os.makedirs(C.LOG_ROOT, exist_ok=True)
    logger = logging.getLogger()
    for h in list(logger.handlers):
        logger.removeHandler(h)
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    fh = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logging.getLogger("nilm.events")


def bus_stats(series, t):
    t5 = np.asarray(series["t_fine"], float)
    p5 = np.asarray(series["p_bus_fine"], float)
    m1 = (t5 >= t - 4.0) & (t5 <= t - 1.0)
    m2 = (t5 >= t + 1.0) & (t5 <= t + 4.0)
    mp = (t5 >= t - 1.0) & (t5 <= t + 1.0)
    if m1.sum() < 2 or m2.sum() < 2:
        return None, None, None, None
    pre = float(np.median(p5[m1]))
    post = float(np.median(p5[m2]))
    peak = float(np.max(np.abs(p5[mp] - pre))) if mp.sum() else None
    return pre, post, post - pre, peak


def near_paths(t, ev, tol=8.0):
    out = []
    for nm in ("mean_shift", "cusum", "transient"):
        arr = ev.get(nm, [])
        if not arr:
            continue
        z = min(arr, key=lambda x: abs(x[0] - t))
        if abs(z[0] - t) <= tol:
            out.append("%s:%+.1f@%.2f" % (nm, z[1], z[0] - t))
    return out


def nearest_truth(t, truth):
    if not truth:
        return None, None
    z = min(truth, key=lambda x: abs(x[0] - t))
    return float(z[0]), float(t - z[0])


def reason_for_fp(t, dp, truth_standard, truth_expanded, raw_det):
    tt_s, dt_s = nearest_truth(t, truth_standard)
    tt_e, dt_e = nearest_truth(t, truth_expanded)
    if dt_e is not None and abs(dt_e) <= 6.0 and not (dt_s is not None and abs(dt_s) <= 6.0):
        return "truth_gap_expanded_truth_has_event"
    if dt_s is not None and abs(dt_s) <= 12.0:
        zt = next(x for x in truth_standard if abs(x[0] - t) == abs(dt_s))
        if np.sign(zt[1]) != np.sign(dp) and abs(dt_s) <= 6.0:
            return "mirror_or_sign_conflict"
        return "near_standard_truth_%.1fs" % abs(dt_s)
    if abs(dp) < 25.0:
        return "small_unmatched_20_25w"
    if raw_det is not None:
        return "no_truth_near_device_event"
    return "no_truth_near"


def reason_for_fn(tt, td, ev, raw_det, active_paths):
    # 在融合后处理前存在近似事件 -> 被幅值/阶跃/NMS 后处理过滤
    for t, dp in raw_det:
        if abs(t - tt) <= 6.0:
            return "postprocess_filtered_raw_t=%.4f_dp=%+.1f" % (t - tt, dp)
    near = {nm: None for nm in active_paths}
    for nm in active_paths:
        for t, dp in ev.get(nm, []):
            if abs(t - tt) <= 8.0:
                if near[nm] is None or abs(t - tt) < abs(near[nm][0] - tt):
                    near[nm] = (t, dp)
    present = [nm for nm, z in near.items() if z is not None and abs(z[0] - tt) <= 6.0]
    opp = [nm for nm in present if np.sign(near[nm][1]) != np.sign(td)]
    if len(present) == len(active_paths):
        if len(opp) == len(present):
            return "path_sign_conflict_" + ",".join(opp)
        return "all_paths_present_merge_or_post"
    if opp and len(opp) == len(present):
        return "path_sign_conflict_" + ",".join(opp)
    if present:
        missing = [nm for nm in active_paths if nm not in present]
        return "missing_path_" + ",".join(missing)
    small = [nm for nm, z in near.items() if z is not None and abs(z[1]) < 20.0]
    if small:
        return "below_20w_paths_" + ",".join(small)
    if any(z is not None for z in near.values()):
        return "timing_or_threshold_miss"
    return "no_detector_trigger"


def main():
    t_start = time.time()
    LOG = setup_logging()
    os.makedirs(EV_DIR, exist_ok=True)
    data = S42.build_data()
    rows = []
    summary = {"generated_by": "scripts/s41_event_debug.py",
               "log_path": C.rel(LOG_PATH), "csv_path": C.rel(CSV_PATH),
               "rules": {}, "params": S42.OPT_PARAMS}
    rule_cfg = {
        "ms_transient": dict(paths=("mean_shift", "transient"), tol_s=4.0, min_votes=2),
        "vote3": dict(paths=("mean_shift", "cusum", "transient"), tol_s=6.0, min_votes=3),
    }
    for sid in S42.SESSIONS:
        d = data[sid]
        series = d["series"]
        t0 = d["t0"]
        truth_s = d["truth_standard"]
        truth_e = d["truth_expanded"]
        ev = S42.run_detectors(series, S42.OPT_PARAMS)
        for rule in RULES:
            cfg = rule_cfg[rule]
            det_lists = [ev[nm] for nm in cfg["paths"]]
            LOG.info("==== %s | %s | n_ms=%d n_cu=%d n_tr=%d", sid, rule,
                     len(ev["mean_shift"]), len(ev["cusum"]), len(ev["transient"]))
            raw = merge_detection_votes_robust(det_lists, tol_s=cfg["tol_s"],
                                               min_votes=cfg["min_votes"], prefer_index=0,
                                               sign_consistent=True, ratio_min=0.05)
            final = postprocess_events(raw, series, min_abs_dp=20.0, nms_gap_s=5.0,
                                       step_min_w=20.0, step_alpha=0.0, sign_check=True)
            pairs, tp, fp, fn = S42.match_global(final, truth_s, 6.0)
            matched_t = {i for i, j, dd, de in pairs}
            matched_d = {j for i, j, dd, de in pairs}
            LOG.info("==== %s | %s | truth_standard=%d final=%d TP=%d FP=%d FN=%d",
                     sid, rule, len(truth_s), len(final), tp, fp, fn)
            rsum = summary["rules"].setdefault(rule, {"per_session": {}, "tp": 0, "fp": 0, "fn": 0})
            rs = rsum["per_session"].setdefault(sid, {"tp": tp, "fp": fp, "fn": fn,
                                                      "reason_fp": Counter(), "reason_fn": Counter()})
            rsum["tp"] += tp; rsum["fp"] += fp; rsum["fn"] += fn
            # TP
            for (i, j, dt, dpdiff) in pairs:
                tt, td = truth_s[i]
                t, dp = final[j]
                pre, post, step, peak = bus_stats(series, t)
                paths = near_paths(t, ev, tol=max(cfg["tol_s"], 4.0))
                rows.append(dict(
                    session=sid, rule=rule, kind="TP", reason="matched",
                    t_rel=round(t - t0, 2), t_epoch=round(t, 2), dp=round(dp, 1),
                    truth_t_rel=round(tt - t0, 2), truth_epoch=round(tt, 2), truth_dp=round(td, 1),
                    dt_s=round(t - tt, 2), dp_diff_w=round(dpdiff, 1),
                    paths_near=";".join(paths), n_paths_near=len(paths),
                    pre_w=None if pre is None else round(pre, 1),
                    post_w=None if post is None else round(post, 1),
                    step_w=None if step is None else round(step, 1),
                    peak_w=None if peak is None else round(peak, 1),
                    nearest_expanded_dt=None))
            # FP
            for j, (t, dp) in enumerate(final):
                if j in matched_d:
                    continue
                pre, post, step, peak = bus_stats(series, t)
                paths = near_paths(t, ev, tol=max(cfg["tol_s"], 4.0))
                _, dt_e = nearest_truth(t, truth_e)
                reason = reason_for_fp(t, dp, truth_s, truth_e, raw)
                _, dt_s = nearest_truth(t, truth_s)
                LOG.info("DEBUG_FP %s | %s | t_rel=%.2f dp=%+.1f reason=%s near_truth=%.2fs "
                         "expanded_truth=%.2fs step=%s paths=%s",
                         sid, rule, t - t0, dp, reason, 999 if dt_s is None else dt_s,
                         999 if dt_e is None else dt_e, step, ";".join(paths))
                rows.append(dict(
                    session=sid, rule=rule, kind="FP", reason=reason,
                    t_rel=round(t - t0, 2), t_epoch=round(t, 2), dp=round(dp, 1),
                    truth_t_rel=None, truth_epoch=None, truth_dp=None,
                    dt_s=None if dt_s is None else round(dt_s, 2), dp_diff_w=None,
                    paths_near=";".join(paths), n_paths_near=len(paths),
                    pre_w=None if pre is None else round(pre, 1),
                    post_w=None if post is None else round(post, 1),
                    step_w=None if step is None else round(step, 1),
                    peak_w=None if peak is None else round(peak, 1),
                    nearest_expanded_dt=None if dt_e is None else round(dt_e, 2)))
                rs["reason_fp"][reason] += 1
            # FN
            for i, (tt, td) in enumerate(truth_s):
                if i in matched_t:
                    continue
                reason = reason_for_fn(tt, td, ev, raw, cfg["paths"])
                pre, post, step, peak = bus_stats(series, tt)
                paths = near_paths(tt, ev, tol=8.0)
                LOG.info("DEBUG_FN %s | %s | t_rel=%.2f dp=%+.1f reason=%s step=%s paths=%s",
                         sid, rule, tt - t0, td, reason, step, ";".join(paths))
                rows.append(dict(
                    session=sid, rule=rule, kind="FN", reason=reason,
                    t_rel=round(tt - t0, 2), t_epoch=round(tt, 2), dp=round(td, 1),
                    truth_t_rel=round(tt - t0, 2), truth_epoch=round(tt, 2), truth_dp=round(td, 1),
                    dt_s=None, dp_diff_w=None,
                    paths_near=";".join(paths), n_paths_near=len(paths),
                    pre_w=None if pre is None else round(pre, 1),
                    post_w=None if post is None else round(post, 1),
                    step_w=None if step is None else round(step, 1),
                    peak_w=None if peak is None else round(peak, 1),
                    nearest_expanded_dt=None))
                rs["reason_fn"][reason] += 1
            LOG.info("==== %s | %s | FP reasons=%s | FN reasons=%s", sid, rule,
                     dict(rs["reason_fp"]), dict(rs["reason_fn"]))
    # 汇总计数转 dict
    for rule, rv in summary["rules"].items():
        for sid, sv in rv["per_session"].items():
            sv["reason_fp"] = dict(sv["reason_fp"])
            sv["reason_fn"] = dict(sv["reason_fn"])
    summary["elapsed_s"] = round(time.time() - t_start, 1)
    columns = ["session", "rule", "kind", "reason", "t_rel", "t_epoch", "dp",
               "truth_t_rel", "truth_epoch", "truth_dp", "dt_s", "dp_diff_w",
               "paths_near", "n_paths_near", "pre_w", "post_w", "step_w", "peak_w",
               "nearest_expanded_dt"]
    with open(CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(SUM_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    LOG.info("[event-debug] log -> %s", LOG_PATH)
    LOG.info("[event-debug] csv -> %s (%d rows)", CSV_PATH, len(rows))
    LOG.info("[event-debug] summary -> %s", SUM_PATH)
    print("event debug done: %d rows -> %s" % (len(rows), CSV_PATH))
    print("summary ->", SUM_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
