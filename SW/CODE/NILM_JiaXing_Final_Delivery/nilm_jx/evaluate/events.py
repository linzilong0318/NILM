# -*- coding: utf-8 -*-
"""事件检测评估工具（T1）：真值装载/分组、匹配、分桶召回、时延、误报归因。

设计口径（与 Lead 的对齐真值表一致）
------------------------------------
* 口径 A（all）    : 全部真值事件（173 条）。已对齐的用 t_event（信号真实阶跃），
                    未对齐的用校正后的人工时刻 t_truth。容差 90 s。
* 口径 B（matched）: 仅支路上可对齐的 113 条，时刻 t_event，容差 30 s（检测能力上限）。
* 口径 G（grouped）: 同一时刻（±5 s）多条真值合并为"总线可观测事件"，ΔP 求和。
                    用于解释"多设备同时动作被合并成一个阶跃"造成的 FN/FP。

所有比较都用 metrics.match_events 的 ΔP 一致性判据（容差 = 0.5|ΔP_ref| + 10 W）。
"""
from __future__ import annotations

import numpy as np

from .. import config as C
from ..io import events_truth as T
from ..io import loader as L
from . import metrics as M


# ---------------------------------------------------------------- 真值装载

def load_truth_records(session_id: str, mode: str = "all"):
    """返回真值事件列表（dict），字段：session/device/cls/action/cid/t/dp/matched/verdict。

    mode: all | matched
    """
    recs = []
    for r in T.align_truth_events(session_id):
        matched = bool(r.get("matched"))
        if mode == "matched" and not matched:
            continue
        t = r.get("t_event") if matched else r.get("t_truth")
        if t is None:
            continue
        dp = r.get("dp_actual") if (matched and r.get("dp_actual") is not None) else r.get("dp_truth")
        cls = (r.get("tokens") or [r.get("device")])[0]
        recs.append({
            "session": session_id,
            "device": r.get("device"),
            "cls": cls,
            "action": r.get("action"),
            "cid": r.get("cid"),
            "t": float(t),
            "dp": float(dp) if dp is not None else float("nan"),
            "dp_truth": float(r.get("dp_truth") or float("nan")),
            "matched": matched,
            "verdict": r.get("verdict"),
        })
    recs.sort(key=lambda x: x["t"])
    return recs


def load_all_truth_records(mode: str = "all"):
    out = {}
    for sid in C.TRUTH_FILES:
        recs = load_truth_records(sid, mode=mode)
        if recs:
            out[sid] = recs
    return out


def group_simultaneous(recs, gap_s: float = 5.0):
    """把同一时刻（间隔 <= gap_s）的真值事件合并成"总线可观测事件"。

    返回 list[dict]：{t, dp, n, devices, cid, members}
    """
    if not recs:
        return []
    rs = sorted(recs, key=lambda x: x["t"])
    groups = []
    cur = [rs[0]]
    for r in rs[1:]:
        if r["t"] - cur[-1]["t"] <= gap_s:
            cur.append(r)
        else:
            groups.append(cur)
            cur = [r]
    groups.append(cur)
    out = []
    for g in groups:
        dps = np.array([x["dp"] for x in g], float)
        out.append({
            "t": float(np.mean([x["t"] for x in g])),
            "dp": float(np.nansum(dps)),
            "n": len(g),
            "devices": [x["device"] for x in g],
            "cid": [x["cid"] for x in g],
            "members": g,
        })
    return out


# ---------------------------------------------------------------- 匹配

def match_ext(det_t, det_dp, ref_t, ref_dp, tol_s=60.0, dp_tol_ratio=0.5, dp_abs=10.0):
    """扩展匹配：时间容差 + ΔP 一致性，按 (时间差, ΔP差) 贪心配对。"""
    det_t = np.asarray(det_t, float)
    det_dp = np.asarray(det_dp, float)
    ref_t = np.asarray(ref_t, float)
    ref_dp = np.asarray(ref_dp, float)
    used_d = np.zeros(det_t.size, bool)
    used_r = np.zeros(ref_t.size, bool)
    pairs = []
    for j in np.argsort(ref_t):
        lo, hi = ref_t[j] - tol_s, ref_t[j] + tol_s
        cand = np.where((~used_d) & (det_t >= lo) & (det_t <= hi))[0]
        if cand.size == 0:
            continue
        cand = sorted(cand.tolist(), key=lambda i: (abs(det_t[i] - ref_t[j]), abs(det_dp[i] - ref_dp[j])))
        tol = dp_tol_ratio * abs(ref_dp[j]) + dp_abs
        for i in cand:
            if abs(det_dp[i] - ref_dp[j]) <= tol:
                used_d[i] = True
                used_r[j] = True
                pairs.append((i, j, float(det_t[i] - ref_t[j])))
                break
    return {
        "pairs": pairs,
        "fp": np.where(~used_d)[0],
        "fn": np.where(~used_r)[0],
    }


def eval_detection(det_t, det_dp, ref_t, ref_dp, tol_s=90.0):
    """汇总 P/R/F1 + 时延。"""
    m = match_ext(det_t, det_dp, ref_t, ref_dp, tol_s=tol_s)
    tp, fp, fn = len(m["pairs"]), int(m["fp"].size), int(m["fn"].size)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    dts = np.array([p[2] for p in m["pairs"]], float)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": float(prec), "recall": float(rec), "f1": float(f1),
        "latency_median_s": float(np.median(np.abs(dts))) if dts.size else None,
        "latency_p90_s": float(np.percentile(np.abs(dts), 90)) if dts.size else None,
        "latency_signed_median_s": float(np.median(dts)) if dts.size else None,
        "n_det": int(det_t.size), "n_ref": int(ref_t.size),
        "fp_idx": m["fp"].tolist(), "fn_idx": m["fn"].tolist(),
        "pairs": [(int(i), int(j), float(dt)) for i, j, dt in m["pairs"]],
        "matches": m,
    }


# ---------------------------------------------------------------- 分桶 / 时延 / 误报归因

DP_BUCKETS = [(0, 30), (30, 100), (100, 500), (500, 1500), (1500, 1e9)]


def dp_bucket_name(v):
    a = abs(float(v))
    edges = ["<30", "30-100", "100-500", "500-1500", ">1500"]
    for (lo, hi), nm in zip(DP_BUCKETS, edges):
        if lo <= a < hi:
            return nm
    return edges[-1]


def bucket_recall(det_t, det_dp, ref_t, ref_dp, tol_s=90.0, buckets=None):
    """按真值 |ΔP| 分桶统计召回/精确率。返回 list[dict]。"""
    m = match_ext(det_t, det_dp, ref_t, ref_dp, tol_s=tol_s)
    matched_ref = np.zeros(np.asarray(ref_t).size, bool)
    matched_det = np.zeros(np.asarray(det_t).size, bool)
    for i, j, dt in m["pairs"]:
        matched_ref[j] = True
        matched_det[i] = True
    ref_dp = np.asarray(ref_dp, float)
    det_dp = np.asarray(det_dp, float)
    out = []
    for lo, hi in (buckets or DP_BUCKETS):
        rmask = (np.abs(ref_dp) >= lo) & (np.abs(ref_dp) < hi)
        dmask = (np.abs(det_dp) >= lo) & (np.abs(det_dp) < hi)
        n_ref = int(rmask.sum())
        n_hit = int((rmask & matched_ref).sum())
        n_det = int(dmask.sum())
        n_tp = int((dmask & matched_det).sum())
        out.append({
            "bucket": dp_bucket_name(lo + 1e-6),
            "n_truth": n_ref,
            "n_matched": n_hit,
            "recall": float(n_hit / n_ref) if n_ref else None,
            "n_det": n_det,
            "n_det_tp": n_tp,
            "precision": float(n_tp / n_det) if n_det else None,
        })
    return out


def latency_list(det_t, det_dp, ref_t, ref_dp, tol_s=90.0):
    m = match_ext(det_t, det_dp, ref_t, ref_dp, tol_s=tol_s)
    det_t = np.asarray(det_t, float)
    return np.array([det_t[i] - np.asarray(ref_t, float)[j] for i, j, _ in m["pairs"]], float)


def classify_fp(det_events, fp_idx, truth_recs, series, tol_s=90.0,
                branch_step_w=8.0, cycle_flag=None, near_s: float = 10.0):
    """误报归因（优先级从高到低）：
        1) cycle               — 属于检测到的周期状态（恒温循环等），真实物理事件
        2) dp_mismatch         — 时间上紧贴真值（<= near_s）但 ΔP 差太多（多设备合并/口径差异）
        3) unlabeled_on_branch — 该时刻某支路出现【持续】台阶，但真值没记录（内部状态切换/未记录动作）
        4) transient_unlabeled — 只有暂态尖峰、无持续台阶（inrush/电弧）
        5) noise               — 支路也无明显变化，属噪声/测量波动
    """
    t5 = series.get("t_fine")
    pf = series.get("p_fine")
    out = []
    truth_t = np.array([r["t"] for r in truth_recs], float) if truth_recs else np.zeros(0)
    out_has_pf = t5 is not None and pf is not None and np.asarray(pf).size > 0
    for i in fp_idx:
        ev = det_events[int(i)]
        info = {}
        if cycle_flag is not None and cycle_flag.get(int(i)):
            reason = "cycle"
        elif truth_t.size and abs(float(truth_t[int(np.argmin(np.abs(truth_t - ev.t)))]) - ev.t) <= near_s:
            k = int(np.argmin(np.abs(truth_t - ev.t)))
            reason = "dp_mismatch"
            info = {"near_truth": truth_recs[k]["device"],
                    "ref_dp": float(truth_recs[k]["dp"])}
        elif out_has_pf:
            dk = branch_deltas(series, ev.t)
            kb = int(np.argmax(np.abs(dk)))
            sus = sustained_branch_change(series, ev.t, kb)
            if sus[0]:
                reason = "unlabeled_on_branch"
                info = {"branch": kb + 1, "branch_dp": float(dk[kb]),
                        "pre": sus[1], "post": sus[2]}
            elif abs(dk[kb]) >= branch_step_w:
                reason = "transient_unlabeled"
                info = {"branch": kb + 1, "branch_dp": float(dk[kb])}
            else:
                reason = "noise"
        else:
            reason = "noise"
        out.append({"idx": int(i), "t": float(ev.t), "dp": float(ev.dp),
                    "reason": reason, **info})
    return out


def fn_reason(ref_recs, fn_idx, tol_s=90.0):
    """漏检归因：verdict 非 PASS / 未对齐（真值本身不可观测）/ 已对齐但未检出。"""
    out = []
    for j in fn_idx:
        r = ref_recs[int(j)]
        if r["verdict"] != "PASS":
            why = "verdict_" + str(r["verdict"])
        elif not r["matched"]:
            why = "truth_unmatched"
        else:
            why = "missed"
        out.append({"idx": int(j), "t": float(r["t"]), "dp": float(r["dp"]),
                    "device": r["device"], "verdict": r["verdict"],
                    "matched": bool(r["matched"]), "reason": why})
    return out


# ---------------------------------------------------------------- 暂态时长统计

def transient_stats(events, truth_recs, tol_s=30.0, key="cls"):
    """按真值设备类别统计暂态持续时间（只统计能匹配上且稳态已到达的事件）。"""
    if not truth_recs:
        return {}
    tt = np.array([r["t"] for r in truth_recs], float)
    groups = {}
    for ev in events:
        if not np.isfinite(ev.transient_s):
            continue
        if not ev.meta.get("steady_reached", True):
            continue
        k = int(np.argmin(np.abs(tt - ev.t)))
        if abs(tt[k] - ev.t) > tol_s:
            continue
        lab = truth_recs[k].get(key) or "unknown"
        groups.setdefault(lab, []).append(ev.transient_s)
    out = {}
    for lab, vals in groups.items():
        a = np.asarray(vals, float)
        out[lab] = {
            "n": int(a.size),
            "median_s": float(np.median(a)),
            "p10_s": float(np.percentile(a, 10)),
            "p90_s": float(np.percentile(a, 90)),
            "max_s": float(a.max()),
        }
    return out

# ---------------------------------------------------------------- 总线可观测事件参考集
#
# 人工真值只记录"人的动作"，不记录负荷自身的内部状态切换（加热元件通断、档位、
# 除霜、风扇启停等）。因此用【6 条支路 5 Hz 功率阶跃】合并出"总线可观测事件参考集"
# R_bus：它独立于人工记录，作为检测器灵敏度/误报的客观参考。
#   - 支路阶跃检测：3 点平滑 + 3 步差分，阈值 max(thr_w, 4*MAD)，6 s 非极大抑制
#   - 跨支路同刻阶跃合并（<= merge_s），总线 ΔP = 各支路台阶之和

def build_bus_reference(series, thr_w: float = 8.0, nms_s: float = 6.0,
                        merge_s: float = 2.0):
    """由 6 条支路 5 Hz 功率序列构造"总线可观测事件参考集"。"""
    t5 = series.get("t_fine")
    pf = series.get("p_fine")
    if t5 is None or pf is None or np.asarray(pf).size == 0:
        return []
    pf = np.asarray(pf, float)
    steps = []
    for c in range(pf.shape[1]):
        for ts, dp in T._detect_steps_on_branch(pf[:, c], t5, thr_w=thr_w, nms_s=nms_s):
            steps.append((float(ts), float(dp), c + 1))
    steps.sort(key=lambda x: x[0])
    groups = []
    cur = []
    for st in steps:
        if cur and st[0] - cur[-1][0] > merge_s:
            groups.append(cur)
            cur = []
        cur.append(st)
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        out.append({
            "t": float(np.mean([x[0] for x in g])),
            "dp": float(np.sum([x[1] for x in g])),
            "n": len(g),
            "branches": [x[2] for x in g],
            "branch_dp": [x[1] for x in g],
        })
    return out


def eval_vs_reference(det_events, ref, tol_s: float = 2.5, dp_tol_ratio: float = 0.4,
                      dp_abs: float = 8.0):
    """检测结果 vs 总线可观测参考集的 P/R/F1（严格时间容差）。"""
    if not ref:
        return {"tp": 0, "fp": len(det_events), "fn": 0, "precision": 0.0,
                "recall": 0.0, "f1": 0.0, "n_det": len(det_events), "n_ref": 0,
                "fp_idx": list(range(len(det_events))), "fn_idx": [], "pairs": []}
    det_t = np.array([e.t for e in det_events], float)
    det_dp = np.array([e.dp for e in det_events], float)
    ref_t = np.array([r["t"] for r in ref], float)
    ref_dp = np.array([r["dp"] for r in ref], float)
    res = eval_detection(det_t, det_dp, ref_t, ref_dp, tol_s=tol_s)
    # 用更严的 ΔP 判据重算
    m = match_ext(det_t, det_dp, ref_t, ref_dp, tol_s=tol_s,
                  dp_tol_ratio=dp_tol_ratio, dp_abs=dp_abs)
    tp, fp, fn = len(m["pairs"]), int(m["fp"].size), int(m["fn"].size)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    out = {
        "tp": tp, "fp": fp, "fn": fn, "precision": float(prec),
        "recall": float(rec), "f1": float(f1), "n_det": int(det_t.size),
        "n_ref": int(ref_t.size), "fp_idx": m["fp"].tolist(),
        "fn_idx": m["fn"].tolist(),
        "pairs": [(int(i), int(j), float(dt)) for i, j, dt in m["pairs"]],
    }
    return out

# ---------------------------------------------------------------- 领队口径（真值合并）+ 审计

def load_truth_grouped(session_id: str, gap_s: float = 5.0):
    """真值按 ±gap_s 合并（总线只看到一个台阶），ΔP 求和。用于与基线同口径对比。"""
    recs = load_truth_records(session_id, "all")
    if not recs:
        return []
    gs = group_simultaneous(recs, gap_s=gap_s)
    out = []
    for g in gs:
        vs = [m["verdict"] for m in g["members"]]
        out.append({
            "session": session_id,
            "t": g["t"], "dp": g["dp"], "n": g["n"],
            "devices": g["devices"],
            "device": " + ".join([m["device"] for m in g["members"]]),
            "cls": g["members"][0]["cls"],
            "cid": g["members"][0]["cid"],
            "verdict": "PASS" if all(v == "PASS" for v in vs) else (vs[0] if vs else ""),
            "members": g["members"],
        })
    return out


def match_lead(det_t, det_dp, ref_t, ref_dp, tol_s: float = 90.0, rel_tol: float = 0.8,
               abs_floor: float = 10.0):
    """领队基线口径：容差 tol_s、ΔP 同号、|ΔP_det-ΔP_ref| < rel_tol*|ΔP_ref| + abs_floor。"""
    det_t = np.asarray(det_t, float)
    det_dp = np.asarray(det_dp, float)
    ref_t = np.asarray(ref_t, float)
    ref_dp = np.asarray(ref_dp, float)
    used_d = np.zeros(det_t.size, bool)
    used_r = np.zeros(ref_t.size, bool)
    pairs = []
    for j in np.argsort(ref_t):
        cand = np.where((~used_d) & (det_t >= ref_t[j] - tol_s) & (det_t <= ref_t[j] + tol_s))[0]
        if cand.size == 0:
            continue
        cand = sorted(cand.tolist(), key=lambda i: (abs(det_t[i] - ref_t[j]), abs(det_dp[i] - ref_dp[j])))
        for i in cand:
            if np.sign(det_dp[i]) != np.sign(ref_dp[j]):
                continue
            tol = rel_tol * abs(ref_dp[j]) + abs_floor
            if abs(det_dp[i] - ref_dp[j]) <= tol:
                used_d[i] = True
                used_r[j] = True
                pairs.append((i, j, float(det_t[i] - ref_t[j])))
                break
    return {"pairs": pairs, "fp": np.where(~used_d)[0], "fn": np.where(~used_r)[0]}


def eval_lead(det_events, refs, tol_s: float = 90.0):
    det_t = np.array([e.t for e in det_events], float)
    det_dp = np.array([e.dp for e in det_events], float)
    ref_t = np.array([r["t"] for r in refs], float)
    ref_dp = np.array([r["dp"] for r in refs], float)
    m = match_lead(det_t, det_dp, ref_t, ref_dp, tol_s=tol_s)
    tp, fp, fn = len(m["pairs"]), int(m["fp"].size), int(m["fn"].size)
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r,
            "f1": 2 * p * r / max(p + r, 1e-9), "n_det": int(det_t.size),
            "n_ref": int(ref_t.size), "pairs": m["pairs"],
            "fp_idx": m["fp"].tolist(), "fn_idx": m["fn"].tolist()}


def branch_deltas(series, t_event, lag_s: float = 1.0, win_s: float = 1.0):
    """事件时刻 6 条支路的稳态台阶（用于支路归因/未匹配事件审计）。"""
    t5 = series.get("t_fine")
    pf = series.get("p_fine")
    if t5 is None or pf is None:
        return np.zeros(6)
    pf = np.asarray(pf, float)
    t5 = np.asarray(t5, float)
    res = float(np.median(np.diff(t5)))
    j = int(np.searchsorted(t5, t_event))
    la = max(1, int(round(lag_s / res)))
    w = max(2, int(round(win_s / res)))
    j = min(max(j, la + w + 1), pf.shape[0] - la - w - 1)
    out = np.zeros(pf.shape[1])
    for c in range(pf.shape[1]):
        post = np.median(pf[j + la:j + la + w, c])
        pre = np.median(pf[j - la - w:j - la, c])
        out[c] = post - pre
    return out


def sustained_branch_change(series, t_event, branch: int, hold_s: float = 15.0,
                            min_w: float = 8.0):
    """判断某支路在事件后是否形成【持续】台阶（而不是暂态尖峰）。

    返回 (bool, level_before, level_after, dwell_s)
    """
    t5 = series.get("t_fine")
    pf = series.get("p_fine")
    if t5 is None or pf is None:
        return False, np.nan, np.nan, 0.0
    pf = np.asarray(pf, float)
    t5 = np.asarray(t5, float)
    res = float(np.median(np.diff(t5)))
    j = int(np.searchsorted(t5, t_event))
    w = max(2, int(round(2.0 / res)))
    h = max(2, int(round(hold_s / res)))
    if j + h + w >= pf.shape[0] or j - w < 0:
        # 靠近结尾：只用可得窗口
        h = max(2, min(h, pf.shape[0] - j - w - 1))
    if h < 2:
        return False, np.nan, np.nan, 0.0
    pre = np.median(pf[j - w:j, branch])
    post = np.median(pf[j + w:j + w + h, branch])
    post_std = float(np.std(pf[j + w:j + w + h, branch]))
    ok = abs(post - pre) >= min_w and post_std <= max(5.0, 0.5 * abs(post - pre))
    return bool(ok), float(pre), float(post), float(h * res)


def audit_unmatched(det_events, fp_idx, refs, series, dp_min: float = 50.0,
                    tol_s: float = 90.0):
    """未匹配检测事件审计（|ΔP| >= dp_min）。

    分类
        real_sustained   : 某支路出现持续台阶（稳态意义上真事件，多为未记录的内部状态切换）
        invalid_channel  : 该时刻主导支路 valid=0（未接入/标定偏置，假事件）
        simultaneous     : 事件时刻有多条支路同时动作（总线台阶=多条之和）
        transient_only   : 只有暂态尖峰、无持续台阶（inrush/电弧，不算稳态事件）
        unexplained      : 以上都不是（噪声/未知）
    """
    det_t = np.array([e.t for e in det_events], float)
    rt = np.array([r["t"] for r in refs], float) if refs else np.zeros(0)
    valid = series.get("valid")
    out = []
    for i in fp_idx:
        ev = det_events[int(i)]
        if abs(ev.dp) < dp_min:
            continue
        dk = branch_deltas(series, ev.t)
        k = int(np.argmax(np.abs(dk)))
        # 是否多条支路同时动作
        n_multi = int(np.sum(np.abs(dk) >= max(8.0, 0.15 * abs(ev.dp))))
        sustained = sustained_branch_change(series, ev.t, k)
        # 通道有效性
        invalid = False
        if valid is not None:
            t = np.asarray(series["t"], float)
            j = int(np.searchsorted(t, ev.t))
            j = min(max(j, 0), len(t) - 1)
            invalid = bool(np.asarray(valid)[j, k] == 0)
        if invalid:
            reason = "invalid_channel"
        elif n_multi >= 2:
            reason = "simultaneous"
        elif sustained[0]:
            reason = "real_sustained"
        elif abs(dk[k]) >= max(15.0, 0.3 * abs(ev.dp)):
            reason = "transient_only"
        else:
            reason = "unexplained"
        out.append({"idx": int(i), "session": "", "t": float(ev.t), "dp": float(ev.dp),
                    "branch": k + 1, "branch_dp": float(dk[k]),
                    "n_branch_moving": n_multi,
                    "pre": sustained[1], "post": sustained[2],
                    "reason": reason})
    return out


def dp_error_stats(det_events, pairs, refs_actual, min_dp: float = 20.0):
    """|ΔP_det - ΔP_actual| / |ΔP_actual| 分布（只用 |ΔP_actual| >= min_dp 的匹配对）。"""
    errs = []
    for i, j, _ in pairs:
        a = float(refs_actual[j])
        if not np.isfinite(a) or abs(a) < min_dp:
            continue
        d = float(det_events[i].dp)
        errs.append(abs(d - a) / abs(a))
    if not errs:
        return {"n": 0}
    e = np.asarray(errs, float)
    return {"n": int(e.size), "median": float(np.median(e)),
            "p90": float(np.percentile(e, 90)),
            "mean": float(np.mean(e)),
            "frac_within_30pct": float(np.mean(e <= 0.3)),
            "frac_within_50pct": float(np.mean(e <= 0.5))}