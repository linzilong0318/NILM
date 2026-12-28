# -*- coding: utf-8 -*-
"""s03_event_detect.py —— 总线事件检测 / 参数标定 / 双口径评估 / 稳态-暂态分段（T1）。

运行
----
    python -X utf8 scripts/s03_event_detect.py            # 全量（含网格标定）
    python -X utf8 scripts/s03_event_detect.py --quick    # 复用已有标定结果

产物
----
    outputs/events/events_detected.csv        只含检测事件（无真值批次也包含）
    outputs/events/event_windows.npz          T2/T3 输入（字段见 reports/sec_event.md）
    outputs/metrics/event_calibration.json    网格搜索结果
    outputs/metrics/event_detection.json      双口径 P/R/F1、分桶召回、时延、FP/FN 归因
    outputs/metrics/event_segments.json       暂态时长统计、状态序列、周期状态
    outputs/figures/t1/fig1..fig5
"""
from __future__ import annotations

import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C                              # noqa: E402
from nilm_jx.io import loader as L                          # noqa: E402
from nilm_jx.io import events_truth as T                    # noqa: E402
from nilm_jx.preprocess import events as PE                  # noqa: E402
from nilm_jx.preprocess import segment as PS                 # noqa: E402
from nilm_jx.evaluate import events as E                     # noqa: E402
from nilm_jx.evaluate import metrics as M                    # noqa: E402
from nilm_jx.utils import plot as PL                         # noqa: E402
from PIL import ImageDraw                                    # noqa: E402

OUT_EV = os.path.join(C.OUTPUT_ROOT, "events")
FIG_DIR = os.path.join(C.FIG_ROOT, "t1")
os.makedirs(OUT_EV, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

SIDS_TRUTH = [s for s in C.TRUTH_FILES if os.path.exists(C.TRUTH_FILES[s])]
SIDS_ALL = list(C.MULTILOAD_SESSIONS)


def log(msg):
    print(msg, flush=True)


# ================================================================ 数据装载

def load_all_series(verbose=True):
    ser = {}
    for sid in SIDS_ALL:
        ser[sid] = L.get_power_series(sid, verbose=False)
        if verbose:
            log("  series %-16s n=%5d  fine=%6d  dur=%.0fs" % (
                sid, ser[sid]["t"].size, ser[sid]["t_fine"].size,
                ser[sid]["t"][-1] - ser[sid]["t"][0]))
    return ser


def build_references(ser):
    ref = {}
    for sid, s in ser.items():
        ref[sid] = E.build_bus_reference(s, thr_w=8.0, nms_s=6.0, merge_s=2.0)
    return ref


def build_oracle(ser):
    """支路级 oracle 参考：逐支路同一检测统计量 -> 跨支路合并（总线可观测事件）。"""
    from nilm_jx.preprocess.events import _split_stat, median_filter3, rolling_mad, _group_peaks
    out = {}
    for sid, s in ser.items():
        t5 = np.asarray(s["t_fine"], float)
        pf = np.asarray(s["p_fine"], float)
        res = float(np.median(np.diff(t5)))
        W5 = max(2, int(round(5.0 / res)))
        lag5 = max(1, int(round(2.0 / res)))
        nw = max(11, int(round(41.0 / res)))
        steps = []
        for c in range(pf.shape[1]):
            pm = median_filter3(pf[:, c])
            st, ok = _split_stat(pm, W5, lag5)
            d_ = np.diff(pm, prepend=pm[0])
            sig = 1.4826 * rolling_mad(d_, nw) / np.sqrt(2.0)
            thr = np.maximum(4.0 * sig * np.sqrt(2.0 / W5), 8.0)
            thr[~ok] = np.inf
            for k, tt, sv in _group_peaks(np.abs(st) > thr, st, t5, 5.0, thr=thr):
                steps.append((float(tt), float(sv), c + 1))
        steps.sort()
        groups, cur = [], []
        for st0 in steps:
            if cur and st0[0] - cur[-1][0] > 6.0:
                groups.append(cur)
                cur = []
            cur.append(st0)
        if cur:
            groups.append(cur)
        out[sid] = [{"t": float(np.mean([x[0] for x in g])),
                     "dp": float(np.sum([x[1] for x in g])),
                     "n": len(g), "branches": [x[2] for x in g]} for g in groups]
    return out


def load_truths():
    return {sid: {"all": E.load_truth_records(sid, "all"),
                  "matched": E.load_truth_records(sid, "matched")}
            for sid in SIDS_TRUTH}


# ================================================================ 评估

def eval_detector(evs_by_sid, truth, oracle, sids=None, tol_a=90.0, tol_b=30.0):
    """三口径汇总 + 分桶 + 时延 + ΔP/时刻误差。返回 dict。

    A: 全量真值（173），已对齐用 t_event、未对齐用 t_truth，tol 90 s
    B: 可对齐子集，t_event，tol 30 s
    C: 领队基线口径 —— 真值按 ±5 s 合并（总线合并台阶），tol 90 s，ΔP 同号+相对差<0.8
    """
    sids = sids or [s for s in evs_by_sid if s in truth]
    A = dict(tp=0, fp=0, fn=0)
    B = dict(tp=0, fp=0, fn=0)
    Cg = dict(tp=0, fp=0, fn=0)
    bucket = {}
    lat = []
    lat_b = []
    per = []
    pairs_all = {}
    for sid in sids:
        evs = evs_by_sid.get(sid, [])
        dt = np.array([e.t for e in evs], float)
        dd = np.array([e.dp for e in evs], float)
        ra = truth[sid]["all"]
        rb = truth[sid]["matched"]
        rta = np.array([r["t"] for r in ra], float)
        rda = np.array([r["dp"] for r in ra], float)
        rtb = np.array([r["t"] for r in rb], float)
        rdb = np.array([r["dp"] for r in rb], float)
        ea = E.eval_detection(dt, dd, rta, rda, tol_s=tol_a) if rta.size else None
        eb = E.eval_detection(dt, dd, rtb, rdb, tol_s=tol_b) if rtb.size else None
        rgroup = E.load_truth_grouped(sid, gap_s=5.0)
        ec = E.eval_lead(evs, rgroup, tol_s=tol_a) if rgroup else None
        row = {"session": sid, "n_det": int(dt.size),
               "n_truth_all": int(rta.size), "n_truth_matched": int(rtb.size),
               "n_truth_grouped": int(len(rgroup))}
        for tag, ee in (("A", ea), ("B", eb), ("C", ec)):
            if ee is None:
                continue
            row.update({"%s_tp" % tag: ee["tp"], "%s_fp" % tag: ee["fp"],
                        "%s_fn" % tag: ee["fn"], "%s_P" % tag: ee["precision"],
                        "%s_R" % tag: ee["recall"], "%s_F1" % tag: ee["f1"]})
            for k in ("tp", "fp", "fn"):
                (A if tag == "A" else (B if tag == "B" else Cg))[k] += ee[k]
            if tag == "B":
                lat_b.extend(np.abs(dt[[i for i, j, _ in ee["pairs"]]]
                                    - rtb[[j for i, j, _ in ee["pairs"]]]).tolist()
                             if ee["pairs"] else [])
            if tag == "A":
                lat.extend(np.abs(dt[[i for i, j, _ in ee["pairs"]]]
                                  - rta[[j for i, j, _ in ee["pairs"]]]).tolist()
                           if ee["pairs"] else [])
                for bl in E.bucket_recall(dt, dd, rta, rda, tol_s=tol_a):
                    cur = bucket.setdefault(bl["bucket"], dict(n_truth=0, n_matched=0,
                                                              n_det=0, n_det_tp=0))
                    cur["n_truth"] += bl["n_truth"]
                    cur["n_matched"] += bl["n_matched"]
                    cur["n_det"] += bl["n_det"]
                    cur["n_det_tp"] += bl["n_det_tp"]
                pairs_all[sid] = {"evs": evs, "pairs": ee["pairs"],
                                  "fp_idx": ee["fp_idx"], "fn_idx": ee["fn_idx"],
                                  "truth_all": ra, "ref_a": rta}
        per.append(row)

    def agg(c):
        p = c["tp"] / max(c["tp"] + c["fp"], 1)
        r = c["tp"] / max(c["tp"] + c["fn"], 1)
        return {"tp": c["tp"], "fp": c["fp"], "fn": c["fn"],
                "precision": p, "recall": r,
                "f1": 2 * p * r / max(p + r, 1e-9)}
    out = {"caliber_A": agg(A), "caliber_B": agg(B), "caliber_C": agg(Cg),
           "per_session": per,
           "latency": {"n": len(lat),
                       "median_s": float(np.median(lat)) if lat else None,
                       "p90_s": float(np.percentile(lat, 90)) if lat else None},
           "time_error_B": {"n": len(lat_b),
                            "median_s": float(np.median(lat_b)) if lat_b else None,
                            "p90_s": float(np.percentile(lat_b, 90)) if lat_b else None},
           "buckets": [], "_pairs": pairs_all, "_dp_err": {}}
    for name in ("<30", "30-100", "100-500", "500-1500", ">1500"):
        if name in bucket:
            b = bucket[name]
            out["buckets"].append({
                "bucket": name, "n_truth": b["n_truth"], "n_matched": b["n_matched"],
                "recall": b["n_matched"] / max(b["n_truth"], 1),
                "n_det": b["n_det"], "n_det_tp": b["n_det_tp"],
                "precision": b["n_det_tp"] / max(b["n_det"], 1)})
    # ΔP 估计误差（与真值支路实测台阶 dp_actual 比）
    errs = []
    for sid, pr in pairs_all.items():
        rb = truth[sid]["matched"]
        if not rb:
            continue
        rd_act = np.array([r["dp"] for r in rb], float)
        eb_pairs = E.eval_detection(
            np.array([e.t for e in pr["evs"]], float),
            np.array([e.dp for e in pr["evs"]], float),
            np.array([r["t"] for r in rb], float), rd_act, tol_s=tol_b)["pairs"]
        for i, j, _ in eb_pairs:
            if np.isfinite(rd_act[j]) and abs(rd_act[j]) >= 20.0:
                errs.append(abs(pr["evs"][i].dp - rd_act[j]) / abs(rd_act[j]))
    if errs:
        e = np.asarray(errs, float)
        out["dp_error"] = {"n": int(e.size), "median": float(np.median(e)),
                           "p90": float(np.percentile(e, 90)),
                           "frac_within_30pct": float(np.mean(e <= 0.3)),
                           "frac_within_50pct": float(np.mean(e <= 0.5))}
    return out


def public_metrics(res):
    """去掉内部 _pairs 后的可 JSON 化结果。"""
    return {k: v for k, v in res.items() if k != "_pairs"}


# ================================================================ 参数标定

GRID = {
    "mean_shift": [dict(win_s=w, lag_s=2, k_sigma=4.0, abs_floor=f, min_gap_s=g)
                   for w in [(5,), (3, 5), (3,)]
                   for f in [8, 12, 20]
                   for g in [5, 8, 12]],
    "cusum": [dict(slack_w=s, h=h, min_dp_w=m, min_gap_s=g)
              for s in [5, 8] for h in [20, 40] for m in [8, 12] for g in [8, 12]],
    "transient": [dict(hp_win_s=hp, env_win_s=0.8, k_sigma=k, min_energy=2.0,
                       min_abs_w=mw, min_gap_s=g)
                  for hp in [0.6, 1.2] for k in [6, 8] for mw in [3.0, 5.0]
                  for g in [8, 12]],
}

DET_CLASSES = {"mean_shift": PE.MeanShiftDetector,
               "cusum": PE.CusumDetector,
               "transient": PE.TransientEnergyDetector}


def run_detector(name, params, ser):
    det = DET_CLASSES[name](**params)
    return {sid: det.detect(s) for sid, s in ser.items()}


def calibrate(ser, truth, oracle):
    rows = []
    for name, grid in GRID.items():
        best = None
        for params in grid:
            t0 = time.time()
            out = run_detector(name, params, {s: ser[s] for s in SIDS_TRUTH})
            res = eval_detector(out, truth, oracle)
            fa = res["caliber_A"]["f1"]
            fo = eval_oracle(out, oracle)["f1"]
            J = fa + fo
            row = {"detector": name, "params": params,
                   "truth_P": res["caliber_A"]["precision"],
                   "truth_R": res["caliber_A"]["recall"],
                   "truth_F1": fa,
                   "truth_B_P": res["caliber_B"]["precision"],
                   "truth_B_R": res["caliber_B"]["recall"],
                   "truth_B_F1": res["caliber_B"]["f1"],
                   "oracle_P": 0.0, "oracle_R": 0.0, "oracle_F1": fo,
                   "J": J, "n_det": sum(len(v) for v in out.values())}
            rows.append(row)
            if best is None or J > best[0]:
                best = (J, params, row)
            log("    %-10s %-70s truthF1=%.3f oracleF1=%.3f J=%.3f (%.1fs)" % (
                name, str(params), fa, fo, J, time.time() - t0))
        log("  -> best %s: %s  truthF1=%.3f oracleF1=%.3f" % (
            name, best[1], best[2]["truth_F1"], best[2]["oracle_F1"]))
    return rows


def eval_oracle(evs_by_sid, oracle, tol=6.0):
    A = dict(tp=0, fp=0, fn=0)
    for sid in [s for s in evs_by_sid if s in oracle]:
        r = E.eval_vs_reference(evs_by_sid[sid], oracle[sid], tol_s=tol)
        A["tp"] += r["tp"]
        A["fp"] += r["fp"]
        A["fn"] += r["fn"]
    p = A["tp"] / max(A["tp"] + A["fp"], 1)
    rc = A["tp"] / max(A["tp"] + A["fn"], 1)
    return {"tp": A["tp"], "fp": A["fp"], "fn": A["fn"], "precision": p,
            "recall": rc, "f1": 2 * p * rc / max(p + rc, 1e-9),
            "tol_s": tol}


# ================================================================ 序列化

def annotate_truth(events, pairs, truth_all, tol=90.0):
    """用口径 A 的匹配结果给事件回填真值字段。"""
    by_ev = {}
    for i, j, dt in pairs:
        by_ev[int(i)] = (int(j), float(dt))
    for k, ev in enumerate(events):
        ev.meta.setdefault("cid_truth", 0)
        ev.meta.setdefault("device_truth", "")
        ev.meta.setdefault("cls_truth", "")
        ev.meta.setdefault("dp_truth", np.nan)
        ev.meta.setdefault("matched_truth", 0)
        if k in by_ev:
            j, dtv = by_ev[k]
            r = truth_all[j]
            ev.meta["cid_truth"] = int(r["cid"] or 0)
            ev.meta["device_truth"] = str(r["device"])
            ev.meta["cls_truth"] = str(r["cls"] or "")
            ev.meta["dp_truth"] = float(r["dp"]) if np.isfinite(r["dp"]) else np.nan
            ev.meta["matched_truth"] = 1
            ev.meta["truth_dt"] = dtv
    return events


def annotate_physics(events, series, truth_records):
    """支路归因 + 平台确认 + 稳态窗口右边界 + 真值判决。"""
    t_end = float(np.asarray(series["t"])[-1])
    by_t = {}
    for r in truth_records:
        by_t[int(round(r["t"]))] = r
    for ev in events:
        dk = E.branch_deltas(series, ev.t)
        k = int(np.argmax(np.abs(dk)))
        ev.meta["branch_infer"] = k + 1
        ev.meta["branch_dp"] = float(dk[k])
        ev.meta["branch_n_moving"] = int(np.sum(np.abs(dk) >= max(8.0, 0.15 * abs(ev.dp))))
        ev.meta["is_on"] = int(ev.dp >= 0)
        sus = E.sustained_branch_change(series, ev.t, k)
        ev.meta["branch_sustained"] = int(sus[0])
        ev.meta["branch_lvl_pre"] = sus[1]
        ev.meta["branch_lvl_post"] = sus[2]
        # 稳态窗 [t_steady_start, +5s]
        ss = ev.t_steady_start if np.isfinite(ev.t_steady_start) else ev.t
        ev.meta["t_steady_end"] = float(min(t_end, ss + 5.0))
        if ev.meta.get("matched_truth") == 1:
            ev.meta["branch"] = int(ev.meta.get("cid_truth") or 0) or ev.meta["branch_infer"]
            ev.meta["verdict"] = "PASS"
        else:
            ev.meta["branch"] = ev.meta["branch_infer"]
            ev.meta["verdict"] = "NOT_IN_TRUTH"
    return events


def events_to_frame(evs_by_sid, event_windows=True):
    rows = []
    for sid, evs in evs_by_sid.items():
        for ev in evs:
            m = ev.meta
            rows.append({
                "session": sid,
                "t": ev.t,
                "dp": ev.dp,
                "direction": ev.direction,
                "detector": ev.detector,
                "confidence": ev.confidence,
                "stat": ev.stat,
                "transient_s": ev.transient_s,
                "t_transient_start": ev.t_transient_start,
                "t_transient_end": ev.t_transient_end,
                "t_steady_start": ev.t_steady_start,
                "steady_power": ev.steady_power,
                "steady_std": ev.steady_std,
                "state_label": ev.state_label,
                "is_state_switch": int(bool(ev.is_state_switch)),
                "t_steady_end": m.get("t_steady_end", np.nan),
                "branch": int(m.get("branch", 0) or 0),
                "branch_infer": int(m.get("branch_infer", 0) or 0),
                "branch_dp": m.get("branch_dp", np.nan),
                "is_on": int(m.get("is_on", int(ev.dp >= 0))),
                "confirmed": int(m.get("confirmed", 1)),
                "verdict": m.get("verdict", ""),
                "level_before": m.get("level_before", np.nan),
                "level_after": m.get("level_after", np.nan),
                "cycle": int(bool(m.get("cycle", False))),
                "cycle_period_s": m.get("cycle_period_s", np.nan),
                "cid_truth": int(m.get("cid_truth", 0) or 0),
                "device_truth": m.get("device_truth", ""),
                "cls_truth": m.get("cls_truth", ""),
                "dp_truth": m.get("dp_truth", np.nan),
                "matched_truth": int(m.get("matched_truth", 0) or 0),
            })
    return pd.DataFrame(rows)


def save_event_windows(evs_by_sid, path):
    """稳定字段的事件窗清单（T2/T3 输入）。"""
    cols = {"session": [], "t_event": [], "dp": [], "direction": [],
            "branch": [], "is_on": [], "verdict": [],
            "t_transient_start": [], "t_transient_end": [], "t_steady_start": [],
            "t_steady_end": [],
            "steady_power": [], "steady_std": [], "transient_s": [],
            "confidence": [], "detector": [], "state_label": [], "is_state_switch": [],
            "cycle": [], "cycle_period_s": [],
            "cid_truth": [], "device_truth": [], "cls_truth": [],
            "dp_truth": [], "matched_truth": [],
            "branch_infer": [], "branch_dp": [], "confirmed": []}
    for sid, evs in evs_by_sid.items():
        for ev in evs:
            m = ev.meta
            cols["session"].append(sid)
            cols["t_event"].append(ev.t)
            cols["dp"].append(ev.dp)
            cols["direction"].append(1 if ev.dp >= 0 else -1)
            cols["t_transient_start"].append(ev.t_transient_start)
            cols["t_transient_end"].append(ev.t_transient_end)
            cols["t_steady_start"].append(ev.t_steady_start)
            cols["t_steady_end"].append(float(m.get("t_steady_end", np.nan)))
            cols["branch"].append(int(m.get("branch", 0) or 0))
            cols["is_on"].append(int(m.get("is_on", 1 if ev.dp >= 0 else 0)))
            cols["verdict"].append(str(m.get("verdict", "")))
            cols["branch_infer"].append(int(m.get("branch_infer", 0) or 0))
            cols["branch_dp"].append(float(m.get("branch_dp", np.nan)))
            cols["confirmed"].append(int(m.get("confirmed", 1)))
            cols["steady_power"].append(ev.steady_power)
            cols["steady_std"].append(ev.steady_std)
            cols["transient_s"].append(ev.transient_s)
            cols["confidence"].append(ev.confidence)
            cols["detector"].append(ev.detector)
            cols["state_label"].append(ev.state_label or "")
            cols["is_state_switch"].append(int(bool(ev.is_state_switch)))
            cols["cycle"].append(int(bool(m.get("cycle", False))))
            cols["cycle_period_s"].append(float(m.get("cycle_period_s", np.nan)))
            cols["cid_truth"].append(int(m.get("cid_truth", 0) or 0))
            cols["device_truth"].append(str(m.get("device_truth", "")))
            cols["cls_truth"].append(str(m.get("cls_truth", "")))
            cols["dp_truth"].append(float(m.get("dp_truth", np.nan)))
            cols["matched_truth"].append(int(m.get("matched_truth", 0) or 0))
    arrs = {}
    for k, v in cols.items():
        if k in ("session", "detector", "state_label", "device_truth", "cls_truth", "verdict"):
            arrs[k] = np.asarray(v, dtype="U48")
        elif k in ("direction", "is_state_switch", "cycle", "cid_truth", "matched_truth",
                   "branch", "branch_infer", "is_on", "confirmed"):
            arrs[k] = np.asarray(v, dtype=np.int32)
        else:
            arrs[k] = np.asarray(v, dtype=np.float64)
    # 别名：与识别/分解组约定的短字段名保持兼容
    arrs["t_trans0"] = arrs["t_transient_start"]
    arrs["t_trans1"] = arrs["t_transient_end"]
    arrs["t_steady0"] = arrs["t_steady_start"]
    arrs["t_steady1"] = arrs["t_steady_end"]
    arrs["steady_p"] = arrs["steady_power"]
    np.savez_compressed(path, **arrs)
    return arrs


# ================================================================ 绘图工具

def _axbox(size, margin):
    W, H = size
    ml, mt, mr, mb = margin
    return (ml, mt, W - mr, H - mb)


def _vlines(img, box, xlim, ylim, xs, color, width=1, dash=True):
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    for x in xs:
        if not (xlim[0] <= x <= xlim[1]):
            continue
        px = x0 + (x - xlim[0]) / (xlim[1] - xlim[0]) * (x1 - x0)
        if dash:
            y = y0
            while y < y1:
                d.line([px, y, px, min(y + 6, y1)], fill=color, width=width)
                y += 12
        else:
            d.line([px, y0, px, y1], fill=color, width=width)
    return img


def _bands(img, box, xlim, ylim, spans, color):
    """半透明感的多边形带：用间隔细线填充（PIL 无 alpha 混合，用密集竖线）。"""
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    for a, b in spans:
        a = max(a, xlim[0])
        b = min(b, xlim[1])
        if b <= a:
            continue
        pa = x0 + (a - xlim[0]) / (xlim[1] - xlim[0]) * (x1 - x0)
        pb = x0 + (b - xlim[0]) / (xlim[1] - xlim[0]) * (x1 - x0)
        x = pa
        while x <= pb:
            d.line([x, y0, x, y1], fill=color, width=1)
            x += 3
    return img


def _label(img, xy, text, color=(0, 0, 0), size=12):
    d = ImageDraw.Draw(img)
    d.text(xy, text, font=PL.get_font(size), fill=color)



# ================================================================ 支路级检测 / 状态序列

def branch_pseudo(series, c):
    """把第 c 条支路的 5 Hz 功率包装成检测器可用的 series（1 Hz 主体 + 5 Hz 精修）。"""
    t5 = np.asarray(series["t_fine"], float)
    p5 = np.asarray(series["p_fine"], float)[:, int(c) - 1]
    res = float(np.median(np.diff(t5)))
    step = max(1, int(round(1.0 / res)))
    n1 = p5.size // step
    p1 = p5[:n1 * step].reshape(n1, step).mean(axis=1) if n1 else np.zeros(0)
    t1 = t5[:n1 * step:step] if n1 else np.zeros(0)
    return {"t": t1, "p": p1.reshape(-1, 1), "p_bus": p1,
            "t_fine": t5, "p_fine": p5.reshape(-1, 1), "p_bus_fine": p5}


def eval_branch_level(ser, truth, params, tol_s=30.0):
    """支路级检测评估：每条支路单独跑检测器，只与"该支路 cid 上的可对齐真值"比。"""
    det = PE.MeanShiftDetector(**params)
    agg = dict(tp=0, fp=0, fn=0)
    per = []
    n_unlabeled_det = 0
    for sid in SIDS_TRUTH:
        refs = truth[sid]["matched"]
        for c in range(1, 7):
            evs = det.detect(branch_pseudo(ser[sid], c))
            rr = [r for r in refs if int(r["cid"] or 0) == c]
            rt = np.array([r["t"] for r in rr], float)
            rd = np.array([r["dp_actual"] if np.isfinite(r.get("dp_actual", np.nan)) else r["dp"]
                           for r in rr], float)
            dt = np.array([e.t for e in evs], float)
            dd = np.array([e.dp for e in evs], float)
            if rt.size:
                res = E.eval_detection(dt, dd, rt, rd, tol_s=tol_s)
                row = {"session": sid, "branch": c, "n_det": int(dt.size),
                       "n_ref": int(rt.size), "tp": res["tp"], "fp": res["fp"],
                       "fn": res["fn"], "P": res["precision"], "R": res["recall"],
                       "F1": res["f1"]}
            else:
                # 该支路无真值：不计入支路级 P/R 汇总（否则结构性压低精确率），单独统计
                row = {"session": sid, "branch": c, "n_det": int(dt.size), "n_ref": 0,
                       "tp": 0, "fp": 0, "fn": 0, "P": float("nan"), "R": float("nan"),
                       "F1": float("nan"), "evaluated": False}
                n_unlabeled_det += int(dt.size)
                per.append(row)
                continue
            for k in ("tp", "fp", "fn"):
                agg[k] += row[k]
            per.append(row)
    p = agg["tp"] / max(agg["tp"] + agg["fp"], 1)
    r = agg["tp"] / max(agg["tp"] + agg["fn"], 1)
    return {"tp": agg["tp"], "fp": agg["fp"], "fn": agg["fn"],
            "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9),
            "per_branch": per, "tol_s": tol_s,
            "n_det_on_unlabeled_branches": int(n_unlabeled_det),
            "note": "支路级：每条支路单独检测，只在该支路有真值时计入 P/R；无真值支路上的检测只计数不判错"}


def summarize_branch_states(branch_states, max_items=6):
    """支路状态序列摘要：设备 -> 若干次"运行期"的状态数/各态功率/驻留时间。"""
    seq = {}
    for sid, runs in branch_states.items():
        by_branch = {}
        for r in runs:
            by_branch.setdefault(int(r["branch"]), []).append(r)
        for b, rr in by_branch.items():
            rr = sorted(rr, key=lambda x: x["t0"])
            phases = []
            for r in rr:
                if phases and phases[-1]["device"] == r["device"] and r["t0"] - phases[-1]["t1"] < 3.0:
                    phases[-1]["t1"] = r["t1"]
                    phases[-1]["powers"].append(r["power"])
                    phases[-1]["dwells"].append(r["dwell_s"])
                else:
                    phases.append({"device": r["device"], "t0": r["t0"], "t1": r["t1"],
                                   "powers": [r["power"]], "dwells": [r["dwell_s"]]})
            for ph in phases:
                dev = ph["device"]
                if dev in ("", "off") or len(ph["powers"]) < 2:
                    continue
                seq.setdefault(dev, []).append({
                    "session": sid, "branch": b,
                    "n_states": len(ph["powers"]),
                    "powers_w": [round(float(x), 1) for x in ph["powers"]],
                    "dwell_s": [round(float(x), 1) for x in ph["dwells"]],
                    "duration_s": round(float(ph["t1"] - ph["t0"]), 1)})
    out = {}
    for dev, items in seq.items():
        items.sort(key=lambda x: -x["n_states"])
        out[dev] = {"n_detected_runs": len(items), "examples": items[:max_items]}
    return out


def load_baseline():
    p = os.path.join(C.METRIC_ROOT, "event_baseline.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


# ================================================================ 主流程

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="跳过网格搜索")
    args = ap.parse_args()
    t_start = time.time()
    log("=" * 78)
    log("T1 事件检测 / 分段  s03_event_detect.py")
    log("=" * 78)

    log("[1/7] 装载功率序列")
    ser = load_all_series()
    truth = load_truths()
    log("[2/7] 构建参考集（支路 oracle + 原始支路阶跃）")
    oracle = build_oracle(ser)
    ref_raw = build_references(ser)
    for sid in SIDS_ALL:
        log("  %-16s oracle=%3d  raw_ref=%3d" % (sid, len(oracle[sid]), len(ref_raw[sid])))
    for sid in SIDS_TRUTH:
        log("  %-16s truth_all=%3d truth_matched=%3d" % (
            sid, len(truth[sid]["all"]), len(truth[sid]["matched"])))

    log("[3/7] 检测器参数标定（目标 J = F1_truthA + F1_oracle）")
    if args.quick and os.path.exists(os.path.join(C.METRIC_ROOT, "event_calibration.json")):
        with open(os.path.join(C.METRIC_ROOT, "event_calibration.json"), encoding="utf-8") as fh:
            cal = json.load(fh)
        best_params = cal["best_params"]
        log("  --quick: 复用 %s" % best_params)
    else:
        rows = calibrate(ser, truth, oracle)
        best_params = {}
        for name in GRID:
            cand = [r for r in rows if r["detector"] == name]
            cand.sort(key=lambda r: -r["J"])
            best_params[name] = cand[0]["params"]
        cal = {"grid": rows, "best_params": best_params,
               "n_configs": len(rows),
               "objective": "J = F1_caliberA(truth PASS, tol 90s) + F1_oracle(tol 6s)"}
        with open(os.path.join(C.METRIC_ROOT, "event_calibration.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(cal, fh, ensure_ascii=False, indent=1)
        log("  best_params = %s" % json.dumps(best_params, ensure_ascii=False))

    log("[4/7] 用最优参数在全量会话上检测")
    evs_all = {}
    for name, params in best_params.items():
        out = run_detector(name, params, ser)
        evs_all[name] = out
        log("  %-10s n_det=%d" % (name, sum(len(v) for v in out.values())))
    ens = {}
    for sid in SIDS_ALL:
        lists = [evs_all[n][sid] for n in best_params]
        ens[sid] = PE.merge_events(lists, min_gap_s=6.0)
    evs_all["ensemble"] = ens
    log("  %-10s n_det=%d" % ("ensemble", sum(len(v) for v in ens.values())))
    # 带"平台确认"后处理的推荐配置（物理有效性判据，不依赖真值）
    for base in ("mean_shift", "cusum", "transient", "ensemble"):
        conf = {}
        for sid in SIDS_ALL:
            keep, flags, _info = PE.filter_confirmed(ser[sid], evs_all[base][sid])
            conf[sid] = keep
        evs_all[base + "_confirmed"] = conf
        log("  %-18s n_det=%d（确认后 %.0f%% 保留）" % (
            base + "_confirmed", sum(len(v) for v in conf.values()),
            100.0 * sum(len(v) for v in conf.values()) / max(1, sum(len(v) for v in evs_all[base].values()))))

    log("[5/7] 三口径评估（A 全量 / B 可对齐子集 / C 领队合并口径）")
    evals = {}
    for name, out in evs_all.items():
        res = eval_detector(out, truth, oracle)
        orc = eval_oracle(out, oracle)
        res["oracle"] = orc
        evals[name] = res
        ca, cb, cc = res["caliber_A"], res["caliber_B"], res["caliber_C"]
        log("  %-22s n=%4d | A %.3f/%.3f/%.3f | B %.3f/%.3f/%.3f | C %.3f/%.3f/%.3f | oracle %.3f/%.3f/%.3f" % (
                name, sum(len(v) for v in out.values()),
                ca["precision"], ca["recall"], ca["f1"],
                cb["precision"], cb["recall"], cb["f1"],
                cc["precision"], cc["recall"], cc["f1"],
                orc["precision"], orc["recall"], orc["f1"]))

    # 官方 event_scores（口径A/B，直接调用 metrics.event_scores）
    for name, out in evs_all.items():
        for tag, mode, tol in (("A", "all", 90.0), ("B", "matched", 30.0)):
            dt_l, dd_l, rt_l, rd_l = [], [], [], []
            for sid in SIDS_TRUTH:
                evs = out[sid]
                dt_l.extend([e.t for e in evs])
                dd_l.extend([e.dp for e in evs])
                rt_l.extend([r["t"] for r in truth[sid][mode]])
                rd_l.extend([r["dp"] for r in truth[sid][mode]])
            # 逐会话求和在脚本里更合理；这里只记录逐会话结果
            per = []
            for sid in SIDS_TRUTH:
                evs = out[sid]
                r = truth[sid][mode]
                if not r:
                    continue
                sres = M.event_scores(np.array([e.t for e in evs]),
                                      np.array([e.dp for e in evs]),
                                      np.array([x["t"] for x in r]),
                                      np.array([x["dp"] for x in r]), tol_s=tol)
                per.append({k: sres[k] for k in ("tp", "fp", "fn", "precision",
                                                 "recall", "f1",
                                                 "latency_median_s", "latency_p90_s")})
            evals[name]["metrics_event_scores_" + tag] = per

    log("[6/7] 分段状态机 + 状态切换 + 支路状态序列（主配置 = mean_shift + 平台确认）")
    primary = "mean_shift"
    evs_state = {}
    seg_info = {}
    branch_states = {}
    for sid in SIDS_ALL:
        evs = evs_all[primary][sid]
        evs, info = PS.run_state_machine(evs, ser[sid])
        pairs = evals[primary]["_pairs"].get(sid, {}).get("pairs", [])
        annotate_truth(evs, pairs, truth[sid]["all"] if sid in truth else [])
        annotate_physics(evs, ser[sid], truth[sid]["all"] if sid in truth else [])
        evs_state[sid] = evs
        # 支路状态序列（每条支路单独重建电平运行段）
        runs = []
        trec = truth[sid]["all"] if sid in truth else []
        for c in range(1, 7):
            rr = PS.branch_state_runs(ser[sid], c, min_step_w=8.0, min_dwell_s=3.0)
            rr = PS.label_branch_states(rr, trec, branch=c)
            runs.extend(rr)
        branch_states[sid] = runs
        seg_info[sid] = {
            "n_events": len(evs),
            "types": {k: int(sum(1 for t in info["types"] if t == k))
                      for k in set(info["types"])},
            "n_cycles": len(info["cycles"]),
            "cycles": [{k: v for k, v in c.items() if k != "member_idx"}
                       for c in info["cycles"]],
            "n_branch_states": len(runs),
            "state_switch_events": int(sum(1 for e in evs if e.is_state_switch)),
            "confirmed_events": int(sum(1 for e in evs if e.meta.get("confirmed", 1))),
        }
        log("  %-16s n=%3d types=%s cycles=%d branch_states=%d switches=%d" % (
            sid, len(evs), seg_info[sid]["types"], seg_info[sid]["n_cycles"],
            len(runs), seg_info[sid]["state_switch_events"]))

    # 暂态时长统计（按真值类别）
    tr_stats = {}
    for sid in SIDS_TRUTH:
        st = E.transient_stats(evs_state[sid], truth[sid]["all"], tol_s=30.0, key="cls")
        for k, v in st.items():
            tr_stats.setdefault(k, []).append(v)
    tr_summary = {}
    for k, vs in tr_stats.items():
        n = sum(v["n"] for v in vs)
        if n == 0:
            continue
        med = float(np.median([v["median_s"] for v in vs]))
        tr_summary[k] = {"n": n, "median_s": med,
                         "p90_s": float(np.median([v["p90_s"] for v in vs]))}

    log("[7/7] 写出事件目录 / 事件窗 / 指标 / 图")
    det_out = {}
    df = events_to_frame(evs_state)
    csv_path = os.path.join(OUT_EV, "events_detected.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    log("  -> %s (%d 行)" % (csv_path, len(df)))
    npz_path = os.path.join(OUT_EV, "event_windows.npz")
    arrs = save_event_windows(evs_state, npz_path)
    log("  -> %s (%d 条)" % (npz_path, arrs["t_event"].size))

    meta = {"n_events": int(arrs["t_event"].size),
            "fields": {k: str(v.dtype) for k, v in arrs.items()},
            "sessions": list(evs_state),
            "primary_detector": primary,
            "recommended": {"high_recall": "mean_shift", "balanced": "cusum",
                            "high_precision": "cusum_confirmed"},
            "best_params": best_params,
            "gen_cmd": "python -X utf8 scripts/s03_event_detect.py",
            "note": "事件窗清单，供 T2/T3 使用；字段含义见 reports/sec_event.md §2.6"}
    with open(os.path.join(OUT_EV, "event_windows_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)

    # ---------------- 物理有效性（不依赖真值）与修正精确率 ----------------
    validity = {}
    for name, out in evs_all.items():
        if name.endswith("_confirmed"):
            continue
        all_ev = [e for v in out.values() for e in v]
        n_all = len(all_ev)
        n_val = int(sum(1 for e in all_ev if e.meta.get("confirmed") == 1))
        validity[name] = {"n_det": n_all, "n_valid": n_val,
                          "valid_event_rate": n_val / max(n_all, 1)}
    validity["_primary_" + primary] = {
        "n_det": int(arrs["t_event"].size),
        "n_valid": int(sum(1 for e in [x for v in evs_state.values() for x in v]
                           if e.meta.get("confirmed") == 1)),
        "note": "event_windows.npz 的主配置（每事件带 confirmed 标志，下游可自行过滤）"}
    det_out["validity"] = validity

    # ---------------- 未匹配事件审计（|ΔP| >= 50 W） ----------------
    audit = {}
    for name in ("mean_shift", "mean_shift_confirmed", "cusum_confirmed"):
        if name not in evals:
            continue
        items = []
        for sid in SIDS_TRUTH:
            src = evs_state[sid] if name == primary else evs_all[name][sid]
            pr = evals[name]["_pairs"][sid]
            got = E.audit_unmatched(src, pr["fp_idx"], pr["truth_all"], ser[sid], dp_min=50.0)
            for x in got:
                x["session"] = sid
            items.extend(got)
        from collections import Counter
        cnt = dict(Counter(x["reason"] for x in items))
        n_aud = len(items)
        n_invalid = cnt.get("invalid_channel", 0) + cnt.get("transient_only", 0) + cnt.get("unexplained", 0)
        ca = evals[name]["caliber_A"]
        fp_all = ca["fp"]
        # 用审计到的"无效比例"估计全部 FP 中的无效数（小 ΔP 按同比例外推，属估计）
        inv_ratio = n_invalid / max(n_aud, 1)
        fp_invalid_est = inv_ratio * fp_all
        p_est = ca["tp"] / max(ca["tp"] + fp_invalid_est, 1e-9)
        n_real_unlabeled = cnt.get("real_sustained", 0) + cnt.get("simultaneous", 0)
        audit[name] = {
            "n_fp_total": int(fp_all),
            "n_audited_dp_ge_50": n_aud,
            "reason_counts": cnt,
            "share_real_of_audited": (cnt.get("real_sustained", 0) + cnt.get("simultaneous", 0))
                                     / max(sum(v for k, v in cnt.items()
                                               if k in ("real_sustained", "simultaneous",
                                                        "transient_only", "unexplained",
                                                        "invalid_channel")), 1),
            "precision_measured": ca["precision"],
            "precision_est_after_audit": p_est,
            "assumption": "|ΔP|<50 W 的未匹配事件按 |ΔP|>=50 W 审计样本的无效比例外推（估计值）",
            "samples": items[:40],
        }
    det_out["audit_unmatched"] = audit
    for k, v in audit.items():
        log("  审计[%s] |ΔP|>=50 未匹配=%d  %s  P=%.3f->P_est=%.3f" % (
            k, v["n_audited_dp_ge_50"], v["reason_counts"],
            v["precision_measured"], v["precision_est_after_audit"]))

    # ---------------- 支路级检测 ----------------
    bl = eval_branch_level(ser, truth, best_params["mean_shift"], tol_s=30.0)
    det_out["branch_level"] = bl
    log("  支路级 P/R/F1 = %.3f/%.3f/%.3f (tol 30s)" % (bl["precision"], bl["recall"], bl["f1"]))
    bus_b = evals["mean_shift"]["caliber_B"]
    det_out["bus_vs_branch"] = {
        "bus": {"P": bus_b["precision"], "R": bus_b["recall"], "F1": bus_b["f1"]},
        "branch": {"P": bl["precision"], "R": bl["recall"], "F1": bl["f1"]},
        "note": "总线级按口径B（113 条可对齐真值，tol 30s）；支路级同样 tol 30s，逐支路单跑",
    }

    # ---------------- 基线对比 ----------------
    bline = load_baseline()
    if bline:
        det_out["baseline_compare"] = {
            "baseline_aggregate": bline.get("aggregate"),
            "baseline_method": bline.get("method"),
            "ours": {name: {"C": evals[name]["caliber_C"],
                            "A": evals[name]["caliber_A"],
                            "oracle": evals[name]["oracle"]}
                     for name in ("mean_shift", "cusum", "transient",
                                  "mean_shift_confirmed", "ensemble") if name in evals},
        }
        agg0 = bline.get("aggregate", {})
        log("  基线(领队) P/R/F1 = %.3f/%.3f/%.3f（合并真值 %d 条）" % (
            agg0.get("precision", 0), agg0.get("recall", 0), agg0.get("f1", 0),
            agg0.get("n_truth", 0)))
        for name in ("mean_shift", "mean_shift_confirmed", "cusum_confirmed"):
            if name in evals:
                cc = evals[name]["caliber_C"]
                log("    我方法[%s] 同口径C P/R/F1 = %.3f/%.3f/%.3f" % (
                    name, cc["precision"], cc["recall"], cc["f1"]))

    # ---------------- 状态序列 ----------------
    seq_summary = summarize_branch_states(branch_states)
    seg_out = {"transient_stats_by_class": tr_summary, "sessions": seg_info,
               "state_sequences": seq_summary,
               "branch_states": {sid: runs for sid, runs in branch_states.items()}}
    with open(os.path.join(C.METRIC_ROOT, "event_segments.json"), "w", encoding="utf-8") as fh:
        json.dump(seg_out, fh, ensure_ascii=False, indent=1)
    log("  状态序列覆盖设备 %d 类: %s" % (
        len(seq_summary), ", ".join(list(seq_summary)[:8])))

    for name, res in evals.items():
        det_out[name] = public_metrics(res)
    det_out["_meta"] = {
        "best_params": best_params,
        "objective": cal.get("objective") if isinstance(cal, dict) else "",
        "caliber_A": "全部真值事件（已对齐用 t_event，未对齐用校正 t_truth），tol=90s",
        "caliber_B": "仅支路可对齐真值（113 条），t_event，tol=30s",
        "oracle": "支路级同一统计量检测后跨支路合并的总线可观测事件参考，tol=6s",
        "fp_reasons": {},
    }
    # FP/FN 归因（主检测器）
    fp_list, fn_list = [], []
    for sid in SIDS_TRUTH:
        pr = evals[primary]["_pairs"][sid]
        cyc = {i: bool(evs_state[sid][i].meta.get("cycle", False))
               for i in range(len(evs_state[sid]))}
        fps = E.classify_fp(evs_state[sid], pr["fp_idx"], pr["truth_all"], ser[sid],
                            tol_s=90.0, cycle_flag=cyc)
        fns = E.fn_reason(pr["truth_all"], pr["fn_idx"], tol_s=90.0)
        for x in fps:
            x["session"] = sid
        for x in fns:
            x["session"] = sid
        fp_list.extend(fps)
        fn_list.extend(fns)
    from collections import Counter
    det_out["_meta"]["fp_reasons"] = dict(Counter(x["reason"] for x in fp_list))
    det_out["_meta"]["fn_reasons"] = dict(Counter(x["reason"] for x in fn_list))
    det_out["fp_list"] = fp_list
    det_out["fn_list"] = fn_list
    det_out["primary"] = primary
    with open(os.path.join(C.METRIC_ROOT, "event_detection.json"), "w", encoding="utf-8") as fh:
        json.dump(det_out, fh, ensure_ascii=False, indent=1)
    log("  FP 原因: %s" % det_out["_meta"]["fp_reasons"])
    log("  FN 原因: %s" % det_out["_meta"]["fn_reasons"])

    make_figures(ser, evs_state, evs_all, truth, evals, tr_summary, oracle)
    log("完成，用时 %.1fs" % (time.time() - t_start))
    return evs_state, evs_all, evals, truth, ser


# ================================================================ 图

def _pick_typical(evs_by_sid, truth_by_sid):
    """从匹配到真值的事件中挑 大/中/小 ΔP 各一条（优先带真值标签）。"""
    cand = []
    for sid, evs in evs_by_sid.items():
        tb = truth_by_sid.get(sid, {}).get("all", [])
        if not tb:
            continue
        tt = np.array([r["t"] for r in tb])
        for ev in evs:
            if ev.meta.get("matched_truth") != 1:
                continue
            if not (np.isfinite(ev.transient_s) and np.isfinite(ev.steady_power)):
                continue
            k = int(np.argmin(np.abs(tt - ev.t)))
            cand.append((abs(ev.dp), sid, ev, tb[k]))
    if not cand:
        return []
    cand.sort(key=lambda x: x[0])
    small = cand[0]
    mid = cand[len(cand) // 2]
    large = cand[-1]
    return [large, mid, small]


def make_figures(ser, evs_state, evs_all, truth, evals, tr_summary, oracle):
    log("  [fig1] 典型事件（大/中/小 ΔP）+ 暂态/稳态分段")
    picks = _pick_typical(evs_state, truth)
    ims = []
    for dtp, sid, ev, tr in picks:
        s = ser[sid]
        t5, p5 = np.asarray(s["t_fine"]), np.asarray(s["p_bus_fine"])
        t0, t1 = ev.t - 30, ev.t + 60
        m = (t5 >= t0) & (t5 <= t1)
        if m.sum() < 5:
            continue
        x = t5[m] - ev.t
        y = p5[m]
        im = PL.line_plot([(x, y, {"label": "P_bus (5Hz)", "color": (31, 119, 180)})],
                          title="%s  %s  ΔP=%+.1f W" % (sid, tr["device"], ev.dp),
                          xlabel="t - t_event (s)", ylabel="W", size=(1000, 380))
        box = _axbox((1000, 380), (70, 46, 24, 56))
        xlim = (float(x.min()), float(x.max()))
        ylim = (float(y.min()) * 1.05, float(y.max()) * 1.05 + 1e-9)
        # 暂态带
        _bands(im, box, xlim, ylim, [(ev.t_transient_start - ev.t, ev.t_transient_end - ev.t)],
               (255, 200, 150))
        _vlines(im, box, xlim, ylim, [0.0], (214, 39, 40), width=2, dash=False)
        _vlines(im, box, xlim, ylim, [ev.t_transient_end - ev.t], (44, 160, 44), width=2, dash=False)
        _label(im, (box[0] + 6, box[1] + 4),
               "transient=%.1fs  steady=%.0fW" % (ev.transient_s, ev.steady_power), (60, 60, 60), 13)
        ims.append(im)
    if ims:
        PL.save(PL.grid(ims, cols=1), os.path.join(FIG_DIR, "fig1_typical_events.png"))

    log("  [fig2] 分桶召回")
    buckets = evals["mean_shift"]["buckets"]
    if buckets:
        labels = [b["bucket"] for b in buckets]
        rec = [b["recall"] for b in buckets]
        prec = [b["precision"] for b in buckets]
        im1 = PL.bar_plot(rec, labels=labels, title="Recall vs ΔP bucket (mean_shift, caliber A)",
                          xlabel="|ΔP| (W)", ylabel="recall", size=(820, 360))
        im2 = PL.bar_plot(prec, labels=labels, title="Precision vs ΔP bucket",
                          xlabel="|ΔP| (W)", ylabel="precision", size=(820, 360))
        PL.save(PL.grid([im1, im2], cols=1), os.path.join(FIG_DIR, "fig2_recall_by_dp.png"))

    log("  [fig3] 时延分布")
    lat = []
    for sid in evals["mean_shift"]["_pairs"]:
        pr = evals["mean_shift"]["_pairs"][sid]
        for i, j, dv in pr["pairs"]:
            lat.append(pr["evs"][i].t - pr["ref_a"][j])
    if lat:
        lat = np.array(lat)
        im = PL.histogram(lat, bins=40, title="Detection latency (detected - truth), mean_shift",
                          xlabel="latency (s)", ylabel="count", size=(860, 380))
        PL.save(im, os.path.join(FIG_DIR, "fig3_latency_hist.png"))

    log("  [fig4] PM_1127_A 全会话：检测 vs 真值")
    sid = "PM_1127_A"
    s = ser[sid]
    t = s["t"] - s["t"][0]
    p = s["p_bus"]
    im = PL.line_plot([(t, p, {"label": "P_bus (1Hz)", "color": (31, 119, 180)})],
                      title="%s  检出事件(蓝) vs 真值(红)" % sid,
                      xlabel="t (s)", ylabel="W", size=(1200, 460))
    box = _axbox((1200, 460), (70, 46, 24, 56))
    xlim = (float(t.min()), float(t.max()))
    ylim = (float(p.min()), float(p.max()) * 1.05 + 1e-9)
    det_x = [e.t - s["t"][0] for e in evs_state[sid]]
    tr_x = [r["t"] - s["t"][0] for r in truth[sid]["all"]]
    _vlines(im, box, xlim, ylim, det_x, (31, 119, 180), width=1, dash=False)
    _vlines(im, box, xlim, ylim, tr_x, (214, 39, 40), width=1, dash=True)
    _label(im, (box[0] + 8, box[1] + 4), "blue=detected  red=truth(%d)" % len(tr_x), (80, 80, 80), 13)
    PL.save(im, os.path.join(FIG_DIR, "fig4_session_detected_vs_truth.png"))

    log("  [fig5] 状态切换序列（电饭煲 加热→保温）")
    make_fig5(evs_state, truth, ser)


def make_fig5(evs_state, truth, ser):
    """优先用单负载「电饭煲」片段展示 加热→保温 状态切换；退化时用总线片段。"""
    from nilm_jx.preprocess import series as PSE
    try:
        segs = L.list_single_load_segments()
    except Exception:  # noqa: BLE001
        segs = []
    target = [d for d in segs if d["cls"] == "电饭煲"]
    ims = []
    if target:
        sg = max(target, key=lambda d: d["duration_hint_s"] or 0)
        try:
            s = PSE.build_single_load_series(sg["path"])
        except Exception:  # noqa: BLE001
            s = None
        if s is not None and s["t"].size > 60:
            evs = PE.MeanShiftDetector(win_s=5, lag_s=2, k_sigma=4.0,
                                       abs_floor=12.0, min_gap_s=10.0).detect(s)
            evs, info = PS.run_state_machine(evs, s)
            t = s["t"] - s["t"][0]
            p = s["p_bus"]
            im = PL.line_plot([(t, p, {"label": "电饭煲 P", "color": (31, 119, 180)})],
                              title="单负载片段「%s」状态切换序列（%s）" % (sg["label"], sg["path"].split("\\")[-1]),
                              xlabel="t (s)", ylabel="W", size=(1200, 420))
            box = _axbox((1200, 420), (70, 46, 24, 56))
            xlim = (float(t.min()), float(t.max()))
            ylim = (float(p.min()), float(p.max()) * 1.06 + 1e-9)
            _vlines(im, box, xlim, ylim, [e.t - s["t"][0] for e in evs],
                    (214, 39, 40), width=1, dash=False)
            for e in evs:
                if e.t - s["t"][0] < xlim[0] or e.t - s["t"][0] > xlim[1]:
                    continue
                _label(im, (box[0] + 8, box[1] + 6 + 18 * (evs.index(e) % 6)),
                       "%s %+.0fW" % (e.state_label, e.dp), (120, 60, 20), 12)
            ims.append(im)
    if not ims:
        # 退化：用 PM_1126_batch1 总线在 电饭煲 开→转保温 区间
        sid = "PM_1126_batch1"
        s = ser[sid]
        evs = evs_state[sid]
        rel = [e for e in evs if e.meta.get("device_truth", "").startswith("电饭煲")]
        if len(rel) >= 2:
            t0 = rel[0].t - 20
            t1 = rel[1].t + 40
            m = (s["t"] >= t0) & (s["t"] <= t1)
            t = s["t"][m] - s["t"][0]
            p = s["p_bus"][m]
            im = PL.line_plot([(t, p, {"label": "P_bus", "color": (31, 119, 180)})],
                              title="%s 电饭煲 开→转保温（总线）" % sid,
                              xlabel="t (s)", ylabel="W", size=(1100, 400))
            box = _axbox((1100, 400), (70, 46, 24, 56))
            _vlines(im, box, (float(t.min()), float(t.max())), (float(p.min()), float(p.max())),
                    [e.t - s["t"][0] for e in rel], (214, 39, 40), width=1, dash=False)
            ims.append(im)
    if ims:
        PL.save(PL.grid(ims, cols=1), os.path.join(FIG_DIR, "fig5_state_sequence.png"))
        log("     fig5 ok")


if __name__ == "__main__":
    main()