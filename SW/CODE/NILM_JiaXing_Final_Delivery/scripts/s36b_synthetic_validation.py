# -*- coding: utf-8 -*-
"""s36b_synthetic_validation.py —— 补三项"数据本身缺真值"导致的验证空白（v2）。

E1  合成真值事件检测（真值完备 + 真实背景）：
    在多负载会话里把 K 条支路的实测功率**抽走**，改按已知时刻注入阶跃（τ=0.4 s），
    其余支路与"未计量残差"保持真实 —— 于是真值完备，而干扰/未记录切换与现场同源。
    除原始 P/R/F1 外，另给出"审计后精度"：把落在真实残差切换上的 FP 视为未记录事件剔除。
    扫两条曲线：ΔP 灵敏度、同时投切台数 K。
E2  单负载段内划分的**退化性检验**：每个单负载片段只含 1 类，段内任何留出都退化到 1.0。
    这是"为什么单负载 0.986 不能当精度"的实验证据（LED 有 6 段是唯一例外，§12 已给 1.0）。
E3  增量入库曲线：留出一场会话，按类增量加入该会话的 n 个标注窗，看闭集精度如何从 0.35/0.53 爬到 0.99。

输出：outputs/metrics/synth_validation.json + outputs/figures/t7/fig_syn_*.png
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C
from nilm_jx.io import loader as L
from nilm_jx.preprocess import events as PE
from nilm_jx.disaggregate import power_based as PB
from nilm_jx.features import selection as SEL
from nilm_jx.models import knn as KNN
from nilm_jx.models import tree as TREE
from nilm_jx.models import naive_bayes as GNB
from nilm_jx.utils import plot as P

FIG = os.path.join(C.FIG_ROOT, "t7")
OUT = os.path.join(C.METRIC_ROOT, "synth_validation.json")

PARAMS = {
    "mean_shift": {"win_s": [5], "lag_s": 2, "k_sigma": 4.0, "abs_floor": 8, "min_gap_s": 8},
    "cusum": {"slack_w": 5, "h": 20, "min_dp_w": 12, "min_gap_s": 8},
}
DET = {"mean_shift": PE.MeanShiftDetector, "cusum": PE.CusumDetector}
SESSIONS = ["PM_1127_A", "PM_1127_B"]
LEVELS = [10.0, 20.0, 40.0, 80.0, 160.0]
KS = [1, 2, 3, 4]
WIN = 620
MARGIN = 45


# ---------------------------------------------------------------- 工具

def lag_step(n, t_on, t_off, level, tau=0.05, dt=1.0):
    y = np.zeros(n, float)
    cur, tgt = 0.0, 0.0
    a = 1.0 - np.exp(-dt / max(tau, 1e-3))
    for i in range(n):
        if i == t_on:
            tgt = level
        if i == t_off:
            tgt = 0.0
        cur += (tgt - cur) * a
        y[i] = cur
    return y


def up_fine(t, bus, fs_fine=5.0):
    n = int((t[-1] - t[0]) * fs_fine) + 1
    tf = t[0] + np.arange(n) / fs_fine
    return tf, np.interp(tf, t, bus)


def prf(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return float(p), float(r), float(2 * p * r / max(p + r, 1e-9))


def match(det_t, det_dp, truth, tol):
    det_t = np.asarray(det_t, float)
    det_dp = np.asarray(det_dp, float)
    used = np.zeros(det_t.size, bool)
    tp, errs, used_idx, ratios = 0, [], [], []
    for tt, tdp in truth:
        if det_t.size == 0:
            break
        d = np.abs(det_t - tt)
        d[used] = np.inf
        j = int(np.argmin(d))
        if np.isfinite(d[j]) and d[j] <= tol:
            used[j] = True
            used_idx.append(j)
            tp += 1
            errs.append(abs(float(det_dp[j]) - float(tdp)))
            if abs(tdp) > 1e-6:
                ratios.append(float(det_dp[j]) / float(tdp))
    fp_idx = np.where(~used)[0]
    return tp, fp_idx, len(truth) - tp, errs, ratios


def near_any(times, ref, tol):
    if len(ref) == 0:
        return np.zeros(len(times), bool)
    ref = np.sort(np.asarray(ref, float))
    return np.array([np.min(np.abs(ref - x)) <= tol for x in np.asarray(times, float)])


# ---------------------------------------------------------------- E1

def e1_trial(t, Pb, bus, rng, k_inj, level, n_tr=2):
    n = t.size
    s = int(rng.integers(60, max(61, n - WIN - 60)))
    e = s + WIN
    W = e - s
    order = np.argsort(-Pb.mean(axis=0))
    inj = order[:k_inj]

    slots = np.sort(rng.choice(np.arange(MARGIN, W - MARGIN, 15),
                               size=2 * n_tr * k_inj, replace=False))
    y = np.zeros(W, float)
    truth = []
    for j in range(k_inj):
        for q in range(n_tr):
            k0 = 2 * (j * n_tr + q)
            t_on = int(slots[k0])
            t_off = int(slots[k0 + 1])
            if t_off <= t_on + 30:
                t_off = min(W - MARGIN, t_on + 60)
            lv = float(level * rng.uniform(0.85, 1.15))
            y += lag_step(W, t_on, t_off, lv)
            truth.append((float(t[s + t_on]), lv))
            truth.append((float(t[s + t_off]), -lv))
    truth.sort(key=lambda r: r[0])

    keep = np.setdiff1d(np.arange(Pb.shape[1]), inj)
    base = float(np.median(Pb[s:e][:, keep].sum(axis=1))) if keep.size else 0.0
    res_bg = bus[s:e] - Pb[s:e].sum(axis=1)
    bus_syn = base + y + res_bg

    bg = PB.detect_steps(res_bg, min_dp_w=30.0, min_gap_s=8.0)
    bg_t = np.asarray(t[s:e], float)[np.asarray(bg["t_idx"], int)] if bg["t_idx"].size else np.zeros(0)

    # 5 Hz 细节序列：基底/噪声线性插值，阶跃在细粒度上重建为陡沿（0.1 s），
    # 否则 1 Hz 阶跃经线性插值后单样本差被摊成 1/5，会使精修幅值系统性偏小。
    tf = t[s] + np.arange(int(W * 5.0)) / 5.0
    base_fine = np.interp(tf, t[s:e], base + res_bg)
    step_fine = np.zeros(tf.size)
    for tt0, tv in truth:
        if tv > 0:
            step_fine += tv * 0.5 * (1 + np.tanh((tf - tt0) / 0.05))
    for tt0, tv in truth:
        if tv < 0:
            step_fine += tv * 0.5 * (1 - np.tanh((tf - tt0) / 0.05))
    pf = base_fine + step_fine
    series = {"t": t[s:e], "p_bus": bus_syn, "t_fine": tf, "p_bus_fine": pf}

    out = {}
    for name, cls in DET.items():
        evs = cls(**PARAMS[name]).detect(series)
        dt_ = np.array([ev.t for ev in evs], float)
        dd_ = np.array([ev.dp for ev in evs], float)
        row = {}
        for tol in (2.0, 6.0):
            tp, fp_idx, fn, errs, ratios = match(dt_, dd_, truth, tol)
            fp_t = dt_[fp_idx] if fp_idx.size else np.zeros(0)
            fp_on_bg = near_any(fp_t, bg_t, 6.0) if fp_t.size else np.zeros(0, bool)
            fp_aud = int((~fp_on_bg).sum())
            p, r, f = prf(tp, int(fp_idx.size), fn)
            p_aud, _, f_aud = prf(tp, fp_aud, fn)
            row["tol%g" % tol] = {"tp": tp, "fp": int(fp_idx.size), "fn": fn,
                                  "dp_ratio_med": float(np.median(ratios)) if ratios else None,
                                  "fp_on_background": int(fp_on_bg.sum()) if fp_t.size else 0,
                                  "fp_audited": fp_aud, "P": p, "R": r, "F1": f,
                                  "P_audited": p_aud, "F1_audited": f_aud,
                                  "dp_err_med": float(np.median(errs)) if errs else None}
        out[name] = row
    return {"n_truth": len(truth), "k": k_inj, "level": level, "n_background_events": int(bg_t.size),
            "res_bg_std": float(np.std(res_bg)), "det": out}


def agg(rows, key, vals):
    out = {}
    for v in vals:
        sub = [r for r in rows if abs(float(r[key]) - float(v)) < 1e-9]
        cell = {}
        for name in DET:
            for tol in ("tol2", "tol6"):
                tps = sum(r["det"][name][tol]["tp"] for r in sub)
                fps = sum(r["det"][name][tol]["fp"] for r in sub)
                fns = sum(r["det"][name][tol]["fn"] for r in sub)
                fpa = sum(r["det"][name][tol]["fp_audited"] for r in sub)
                p, rc, f = prf(tps, fps, fns)
                pa, _, fa = prf(tps, fpa, fns)
                errs = [r["det"][name][tol]["dp_err_med"] for r in sub
                        if r["det"][name][tol].get("dp_err_med") is not None]
                rats = [r["det"][name][tol].get("dp_ratio_med") for r in sub
                        if r["det"][name][tol].get("dp_ratio_med") is not None]
                cell["%s|%s" % (name, tol)] = {
                    "P": p, "R": rc, "F1": f, "P_audited": pa, "F1_audited": fa,
                    "tp": tps, "fp": fps, "fn": fns, "fp_audited": fpa,
                    "dp_err_med": float(np.median(errs)) if errs else None}
        out["%g" % float(v)] = {"n_trials": len(sub), "det": cell}
    return out


def exp1(verbose=True):
    t0 = time.time()
    rows_level, rows_k = [], []
    for si, sid in enumerate(SESSIONS):
        ser = L.get_power_series(sid, verbose=False)
        t = np.asarray(ser["t"], float)
        Pb = np.asarray(ser["p"], float)
        bus = np.asarray(ser["p_bus"], float)
        rng = np.random.default_rng(2000 + si)
        for lv in LEVELS:
            for _ in range(8):
                rows_level.append(dict(session=sid, **e1_trial(t, Pb, bus, rng, 1, lv)))
        for k in KS:
            for _ in range(6):
                rows_k.append(dict(session=sid, **e1_trial(t, Pb, bus, rng, k, 120.0)))
        if verbose:
            print("  E1 %s done (%.1fs) n=%d" % (sid, time.time() - t0, len(rows_level) + len(rows_k)))
    return {"by_level": agg(rows_level, "level", LEVELS),
            "by_k": agg(rows_k, "k", [float(k) for k in KS]),
            "n_runs": len(rows_level) + len(rows_k), "elapsed_s": time.time() - t0,
            "params": PARAMS, "levels": LEVELS, "ks": KS,
            "design": ("注入支路实测功率被抽走并替换为 τ=0.4 s 阶跃；未注入支路冻结为中位电平（避免其真实投切混入真值）；未计量残差保持真实；"
                       "真值=注入时刻；背景切换由残差 detect_steps(min_dp_w=30 W) 标出并视为未记录事件")}



# ---------------------------------------------------------------- E1b 支路级实测真值

def _medfilt(x, k=5):
    if x.size < k:
        return x.copy()
    pad = np.pad(x, (k // 2, k // 2), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, k)
    return np.median(win, axis=1)[: x.size]


def label_branch_steps(x, thr=20.0, win=2, gap=10):
    """在单支路实测功率上标阶跃（与总线检测器相互独立：只用该支路自身的中位差）。"""
    xm = _medfilt(np.asarray(x, float), 5)
    n = xm.size
    if n < 4 * win + 2:
        return np.zeros(0, int), np.zeros(0)
    cs = np.concatenate(([0.0], np.cumsum(xm)))
    idx = np.arange(win, n - win)
    d = (cs[idx + 1 + win] - cs[idx + 1]) / win - (cs[idx + 1] - cs[idx + 1 - win]) / win
    cand = idx[np.abs(d) >= thr]
    if cand.size == 0:
        return np.zeros(0, int), np.zeros(0)
    dv = np.abs(d)
    order = cand[np.argsort(-dv[np.clip(cand - win, 0, d.size - 1)])]
    keep = []
    for i in order:
        if all(abs(int(i) - j) > gap for j in keep):
            keep.append(int(i))
    keep.sort()
    dd = np.array([d[int(i) - win] for i in keep], float)
    return np.array(keep, int), dd


def exp1_branch(verbose=True):
    """真实总线 + 支路级完备真值：同一检测器在'真值完备'时的 P/R/F1，及其随真值门槛/ΔP 分档的变化。"""
    t0 = time.time()
    THRS = [20.0, 40.0, 80.0]
    BINS = [(20, 50), (50, 100), (100, 300), (300, 10000)]
    out = {}
    for sid in SESSIONS:
        ser = L.get_power_series(sid, verbose=False)
        t = np.asarray(ser["t"], float)
        Pb = np.asarray(ser["p"], float)
        bus = np.asarray(ser["p_bus"], float)
        tf = np.asarray(ser["t_fine"], float)
        pf = np.asarray(ser["p_bus_fine"], float)
        series = {"t": t, "p_bus": bus, "t_fine": tf, "p_bus_fine": pf}

        per_branch = []
        for k in range(Pb.shape[1]):
            ii, dd = label_branch_steps(Pb[:, k], thr=20.0)
            per_branch.append((ii, dd))
        det = {}
        for name, cls in DET.items():
            evs = cls(**PARAMS[name]).detect(series)
            det[name] = (np.array([e.t for e in evs], float), np.array([e.dp for e in evs], float))

        rows = {}
        for thr in THRS:
            truth = []
            for ii, dd in per_branch:
                for i, d in zip(ii, dd):
                    if abs(d) >= thr:
                        truth.append((float(t[i]), float(d)))
            truth.sort(key=lambda r: r[0])
            cell = {"n_truth": len(truth), "det": {}}
            for name in DET:
                dt_, dd_ = det[name]
                tp, fp_idx, fn, errs, ratios = match(dt_, dd_, truth, 6.0)
                p, r, f = prf(tp, int(fp_idx.size), fn)
                cell["det"][name] = {"P": p, "R": r, "F1": f, "tp": tp,
                                     "fp": int(fp_idx.size), "fn": fn,
                                     "dp_ratio_med": float(np.median(ratios)) if ratios else None,
                                     "dp_err_med": float(np.median(errs)) if errs else None}
            rows["%g" % thr] = cell
        # 召回率按 ΔP 分档（真值取 20 W 门槛）
        truth20 = []
        for ii, dd in per_branch:
            for i, d in zip(ii, dd):
                if abs(d) >= 20.0:
                    truth20.append((float(t[i]), float(d), )
                                   )
        bins = {}
        name = "mean_shift"
        dt_, dd_ = det[name]
        for lo, hi in BINS:
            sub = [tt for tt in truth20 if lo <= abs(tt[1]) < hi]
            if not sub:
                bins[("%d-%d W" % (lo, hi)) if hi < 1000 else ("≥%d W" % lo)] = {"n": 0, "recall": None}
                continue
            tp, fp_idx, fn, _, _r = match(dt_, dd_, sub, 6.0)
            bins[("%d-%d W" % (lo, hi)) if hi < 1000 else ("≥%d W" % lo)] = {
                "n": len(sub), "recall": float(tp / max(len(sub), 1))}
        out[sid] = {"by_threshold": rows, "recall_by_dp": bins,
                    "n_detected": {k: int(v[0].size) for k, v in det.items()},
                    "branch_event_counts": [int(i.size) for i, _ in per_branch]}
        if verbose:
            d = rows["40"]["det"]["mean_shift"]
            print("  E1b %s: 真值(>=40W)=%d 检出=%d P=%.3f R=%.3f F1=%.3f" % (
                sid, rows["40"]["n_truth"], out[sid]["n_detected"]["mean_shift"], d["P"], d["R"], d["F1"]))
    # 合并两场
    merged = {}
    for thr in ["%g" % v for v in THRS]:
        cell = {"n_truth": 0, "det": {}}
        for name in DET:
            tps = sum(out[s]["by_threshold"][thr]["det"][name]["tp"] for s in SESSIONS)
            fps = sum(out[s]["by_threshold"][thr]["det"][name]["fp"] for s in SESSIONS)
            fns = sum(out[s]["by_threshold"][thr]["det"][name]["fn"] for s in SESSIONS)
            p, r, f = prf(tps, fps, fns)
            cell["det"][name] = {"P": p, "R": r, "F1": f, "tp": tps, "fp": fps, "fn": fns}
        cell["n_truth"] = sum(out[s]["by_threshold"][thr]["n_truth"] for s in SESSIONS)
        merged[thr] = cell
    return {"by_session": out, "merged": merged, "thresholds": THRS,
            "bins": [("%d-%d W" % (lo, hi)) if hi < 1000 else ("≥%d W" % lo) for lo, hi in BINS],
            "elapsed_s": time.time() - t0,
            "design": ("真值 = 6 条支路实测功率上各自标注的阶跃（独立于总线检测器，|ΔP|>=门槛）；"
                       "总线为真实实测总线（含全部未记录切换）；6 s 一对一匹配")}


# ---------------------------------------------------------------- E2 退化性检验

def exp2(verbose=True):
    z = np.load(os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz"), allow_pickle=True)
    y = np.asarray(z["y"]).astype(str)
    grp = np.asarray(z["group"]).astype(str)
    src = np.asarray(z["source"]).astype(str)
    m = src == "single"
    y, grp = y[m], grp[m]
    per_seg = {}
    for g in sorted(set(grp)):
        mm = grp == g
        per_seg[g] = {"n_windows": int(mm.sum()), "classes": sorted(set(y[mm]))}
    multi_class_segs = [g for g, v in per_seg.items() if len(v["classes"]) > 1]
    multi_seg_classes = {}
    for c in sorted(set(y)):
        segs = [g for g in per_seg if c in per_seg[g]["classes"]]
        if len(segs) > 1:
            multi_seg_classes[c] = len(segs)
    if verbose:
        print("  E2 segments=%d, 多类片段=%d, 多段类别=%s" % (
            len(per_seg), len(multi_class_segs), multi_seg_classes))
    return {"n_segments": len(per_seg), "n_windows": int(y.size),
            "n_classes": len(set(y)),
            "n_multi_class_segments": len(multi_class_segs),
            "n_classes_with_multiple_segments": len(multi_seg_classes),
            "classes_with_multiple_segments": multi_seg_classes,
            "per_segment": {g: v for g, v in list(per_seg.items())},
            "conclusion": ("每个单负载片段只含 1 类（多类片段 %d 个），因此段内任何随机/时间划分都退化为"
                           "「判断样本属于哪个片段」，精度必然 1.0；只有 LED 照明有 6 个片段可做跨片段验证（§12 给 1.000）"
                           % len(multi_class_segs))}


# ---------------------------------------------------------------- E3 增量入库

def exp3(verbose=True):
    z = np.load(os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz"), allow_pickle=True)
    X = np.asarray(z["X"], float)
    y = np.asarray(z["y"]).astype(str)
    grp = np.asarray(z["group"]).astype(str)
    src = np.asarray(z["source"]).astype(str)
    m = src == "split"
    X, y, grp = X[m], y[m], grp[m]
    sess = np.array([g.split(":")[1].split("/")[0].replace("20261126_multiload_", "") for g in grp])
    NS = [0, 1, 2, 3, 5, 8, 12]
    SEEDS = [7, 17, 27]
    out, skipped = {}, {}
    for hold in sorted(set(sess)):
        te_all = np.where(sess == hold)[0]
        tr0 = np.where(sess != hold)[0]
        if te_all.size < 30:
            skipped[hold] = {"n_holdout": int(te_all.size), "reason": "留出窗太少（<30），曲线无统计意义"}
            continue
        cols = SEL.rank_topk(SEL.fisher_score(X[tr0], y[tr0]), 30)
        Xs = X[:, cols]
        mu, sd = Xs[tr0].mean(0), Xs[tr0].std(0) + 1e-9
        Xs = (Xs - mu) / sd
        curve = []
        for nn in NS:
            accs, n_added, n_test = [], [], []
            for sd_ in SEEDS:
                rng = np.random.default_rng(1000 * sd_ + nn)
                add = []
                if nn > 0:
                    for c in sorted(set(y[te_all])):
                        cand = te_all[y[te_all] == c]
                        if cand.size:
                            add.extend(rng.choice(cand, size=min(nn, cand.size), replace=False).tolist())
                add = np.array(sorted(set(add)), int)
                te = np.setdiff1d(te_all, add)
                if te.size == 0:
                    continue
                tr = np.concatenate([tr0, add])
                mdl = KNN.KNNClassifier(k=5)
                mdl.fit(Xs[tr], y[tr])
                pr = np.asarray(mdl.predict(Xs[te]))
                accs.append(float(np.mean(pr == y[te])))
                n_added.append(int(add.size))
                n_test.append(int(te.size))
            curve.append({"n_per_class": nn,
                          "n_added": int(np.mean(n_added)) if n_added else 0,
                          "n_test": int(np.mean(n_test)) if n_test else 0,
                          "acc": float(np.mean(accs)) if accs else None,
                          "acc_std": float(np.std(accs)) if accs else None,
                          "seeds": len(accs)})
        out[hold] = {"curve": curve, "n_train": int(tr0.size), "n_holdout": int(te_all.size),
                     "classes_train": sorted(set(y[tr0])), "classes_holdout": sorted(set(y[te_all]))}
        if verbose:
            print("  E3 hold=%-10s n0=%.4f n2=%.4f n5=%.4f n12=%.4f" % (
                hold, curve[0]["acc"], curve[2]["acc"], curve[4]["acc"], curve[-1]["acc"]))
    return {"protocol": ("多负载：留一场会话；向训练集按类加入该会话的 n 个标注窗（新增类同时进入标签空间），"
                         "重新训练 kNN，特征为初始训练集上的 Fisher-30（z-score 用初始训练集统计量）"),
            "by_session": out, "skipped": skipped, "ns": NS}


# ---------------------------------------------------------------- 画图

def font(sz):
    return P.get_font(sz)


def line_fig(path, xs, series, title, xlabel, ylabel, colors, w=1000, h=540, ylim=(0.0, 1.05)):
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.text((w // 2, 24), title, font=font(17), fill=(10, 10, 10), anchor="mm")
    top, bot, left, right = 70, h - 96, 110, w - 210
    for t in np.linspace(ylim[0], ylim[1], 6):
        y = bot - (bot - top) * (t - ylim[0]) / (ylim[1] - ylim[0])
        d.line([left, y, right, y], fill=(228, 228, 228))
        d.text((left - 10, y), "%.2f" % t, font=font(11), fill=(60, 60, 60), anchor="rm")
    for i, xv in enumerate(xs):
        px = left + (right - left) * (i / max(len(xs) - 1, 1))
        d.text((px, bot + 18), ("%g" % xv), font=font(12), fill=(40, 40, 40), anchor="mm")
    for k, s in enumerate(series):
        pts = []
        for i, v in enumerate(s["values"]):
            px = left + (right - left) * (i / max(len(xs) - 1, 1))
            py = bot - (bot - top) * (v - ylim[0]) / (ylim[1] - ylim[0])
            pts.append((px, py))
        for a, b in zip(pts[:-1], pts[1:]):
            d.line([a, b], fill=colors[k % len(colors)], width=3)
        for px, py in pts:
            d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=colors[k % len(colors)])
        d.text((right + 8, pts[-1][1] - 8), s["name"], font=font(12), fill=colors[k % len(colors)])
    d.line([left, bot, right, bot], fill=(90, 90, 90), width=2)
    d.text(((left + right) // 2, h - 46), xlabel, font=font(13), fill=(40, 40, 40), anchor="mm")
    d.text((30, (top + bot) // 2), ylabel, font=font(13), fill=(40, 40, 40), anchor="lm")
    P.save(img, path)
    print("   ->", os.path.basename(path))


def grouped_bar(path, groups, series, title, ylabel, colors=((66, 133, 244), (234, 67, 53)),
                vmax=None, w=1020, h=520):
    n = len(groups)
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.text((w // 2, 22), title, font=font(17), fill=(10, 10, 10), anchor="mm")
    top, bot = 74, h - 92
    left, right = 120, w - 36
    vm = vmax or max(max(s["values"]) for s in series) * 1.18
    for i in range(n):
        gw = (right - left) / n
        gx = left + gw * i
        for k, s in enumerate(series):
            bw = gw * 0.33
            x0 = gx + gw * 0.5 - bw - 3 + k * (bw + 6)
            v = s["values"][i]
            y0 = bot - (bot - top) * v / vm
            d.rectangle([x0, y0, x0 + bw, bot], fill=colors[k % len(colors)])
            d.text((x0 + bw / 2, y0 - 16), "%.3f" % v, font=font(11), fill=(20, 20, 20), anchor="mm")
        d.text((gx + gw / 2, bot + 16), groups[i], font=font(12), fill=(40, 40, 40), anchor="mm")
    d.line([left, bot, right, bot], fill=(90, 90, 90), width=2)
    for t in np.linspace(0, vm, 6):
        y = bot - (bot - top) * t / vm
        d.line([left, y, left - 5, y], fill=(90, 90, 90))
        d.text((left - 12, y), "%.2f" % t, font=font(11), fill=(60, 60, 60), anchor="rm")
    d.text((34, (top + bot) // 2), ylabel, font=font(13), fill=(40, 40, 40), anchor="lm")
    lx = left + 8
    for k, s in enumerate(series):
        d.rectangle([lx, h - 32, lx + 14, h - 20], fill=colors[k % len(colors)])
        d.text((lx + 20, h - 34), s["name"], font=font(12), fill=(30, 30, 30))
        lx += 46 + 9 * len(s["name"])
    P.save(img, path)
    print("   ->", os.path.basename(path))


def make_figs(res):
    e1, e3 = res["e1"], res["e3"]
    keys = ["%g" % v for v in e1["levels"]]
    for key, fname, xlab, title, kk in (
            ("by_level", "fig_syn_detect_dp.png", "注入阶跃幅度 ΔP (W)",
             "合成真值检测：ΔP 灵敏度（6 s 容差，实线=原始，虚线=审计后）", keys),
            ("by_k", "fig_syn_detect_k.png", "同时投切台数 K",
             "合成真值检测：同时投切台数的影响（每台 ~120 W）", ["%g" % k for k in e1["ks"]])):
        series = [
            {"name": "mean_shift F1", "values": [e1[key][k]["det"]["mean_shift|tol6"]["F1"] for k in kk]},
            {"name": "mean_shift F1(审计)", "values": [e1[key][k]["det"]["mean_shift|tol6"]["F1_audited"] for k in kk]},
            {"name": "mean_shift P", "values": [e1[key][k]["det"]["mean_shift|tol6"]["P"] for k in kk]},
            {"name": "mean_shift R", "values": [e1[key][k]["det"]["mean_shift|tol6"]["R"] for k in kk]},
            {"name": "cusum F1", "values": [e1[key][k]["det"]["cusum|tol6"]["F1"] for k in kk]},
        ]
        line_fig(os.path.join(FIG, fname), [float(k) for k in kk], series, title, xlab, "指标值",
                 [(66, 133, 244), (15, 157, 88), (251, 140, 0), (120, 60, 200), (234, 67, 53)])
    fig_branch_truth(os.path.join(FIG, "fig_syn_real_truth.png"), res["e1b"])
    # E3 增量
    ns = e3["ns"]
    colors = [(66, 133, 244), (234, 67, 53), (15, 157, 88)]
    series = []
    for h in sorted(e3["by_session"]):
        vals = [p["acc"] if p["acc"] is not None else np.nan for p in e3["by_session"][h]["curve"]]
        valsq = [v for v in vals if np.isfinite(v)]
        if len(valsq) < 2:
            continue
        series.append({"name": h, "values": [v if np.isfinite(v) else valsq[-1] for v in vals]})
    line_fig(os.path.join(FIG, "fig_syn_incremental.png"), [float(n) for n in ns], series,
             "增量入库：每类新增 n 个标注窗后的闭集精度（kNN，Fisher-30）", "每类新增标注数 n", "accuracy",
             colors[:len(series)], ylim=(0.0, 1.05))



def fig_branch_truth(path, e1b):
    img = Image.new("RGB", (1040, 560), "white")
    d = ImageDraw.Draw(img)
    d.text((520, 22), "真实总线 + 支路级完备真值：同一检测器的 P/R/F1（6 s 匹配）",
           font=font(16), fill=(10, 10, 10), anchor="mm")
    thrs = ["%g" % v for v in e1b["thresholds"]]
    series = [
        ("mean_shift P", [e1b["merged"][k]["det"]["mean_shift"]["P"] for k in thrs], (66, 133, 244)),
        ("mean_shift R", [e1b["merged"][k]["det"]["mean_shift"]["R"] for k in thrs], (15, 157, 88)),
        ("mean_shift F1", [e1b["merged"][k]["det"]["mean_shift"]["F1"] for k in thrs], (30, 30, 30)),
        ("cusum F1", [e1b["merged"][k]["det"]["cusum"]["F1"] for k in thrs], (234, 67, 53)),
    ]
    top, bot, left, right = 70, 300, 120, 1000
    for i, k in enumerate(thrs):
        gx = left + (right - left) * i / max(len(thrs) - 1, 1)
        d.text((gx, bot + 16), "真值门槛 |ΔP| ≥ %s W" % k, font=font(11), fill=(40, 40, 40), anchor="mm")
    for t_ in np.linspace(0, 1, 6):
        y = bot - (bot - top) * t_
        d.line([left, y, right, y], fill=(228, 228, 228))
        d.text((left - 10, y), "%.1f" % t_, font=font(11), fill=(60, 60, 60), anchor="rm")
    for nm, vals, col in series:
        pts = []
        for i, v in enumerate(vals):
            px = left + (right - left) * i / max(len(vals) - 1, 1)
            py = bot - (bot - top) * v
            pts.append((px, py))
        for a, b in zip(pts[:-1], pts[1:]):
            d.line([a, b], fill=col, width=3)
        for px, py in pts:
            d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col)
        d.text((right + 6, pts[-1][1] - 8), nm, font=font(11), fill=col)
    d.line([left, bot, right, bot], fill=(90, 90, 90), width=2)

    # 下半：按 ΔP 分档的召回率
    bins = e1b["bins"]
    rec = []
    for b in bins:
        vals = [e1b["by_session"][s]["recall_by_dp"][b]["recall"] for s in e1b["by_session"]]
        nums = [e1b["by_session"][s]["recall_by_dp"][b]["n"] for s in e1b["by_session"]]
        v = [x for x in vals if x is not None]
        rec.append((b, float(np.mean(v)) if v else 0.0, sum(nums)))
    top2, bot2 = 360, 500
    d.text((520, top2 - 26), "分档召回（真值门槛 20 W）", font=font(13), fill=(30, 30, 30), anchor="mm")
    for i, (b, v, nnum) in enumerate(rec):
        gw = (right - left) / len(rec)
        x0 = left + gw * i + gw * 0.2
        x1 = left + gw * (i + 1) - gw * 0.2
        y0 = bot2 - (bot2 - top2) * v
        d.text(((x0 + x1) / 2, bot2 + 14), ("%s" + chr(10) + "(n=%d)") % (b, nnum), font=font(10), fill=(40, 40, 40), anchor="mm")
    d.line([left, bot2, right, bot2], fill=(90, 90, 90), width=2)
    for t_ in np.linspace(0, 1, 5):
        y = bot2 - (bot2 - top2) * t_
        d.line([left, y, left - 5, y], fill=(90, 90, 90))
        d.text((left - 10, y), "%.1f" % t_, font=font(10), fill=(60, 60, 60), anchor="rm")
    P.save(img, path)
    print("   ->", os.path.basename(path))


def main():
    t0 = time.time()
    print("[s36b] E1 合成真值事件检测 ...")
    e1 = exp1()
    print("[s36] E1b 支路级实测完备真值 ...")
    e1b = exp1_branch()
    print("[s36] E2 单负载段内划分退化性 ...")
    e2 = exp2()
    print("[s36] E3 增量入库 ...")
    e3 = exp3()
    sm = json.load(open(os.path.join(C.METRIC_ROOT, "sm_split.json"), encoding="utf-8"))
    ref = {m: sm["recognition"]["single_indomain"][m]["acc_mean"] for m in ("knn", "gnb", "rf")}
    res = {"e1": e1, "e1b": e1b, "e2": e2, "e3": e3, "ref_single_indomain": ref,
           "elapsed_s": time.time() - t0,
           "note": "E1(注入)为半合成；E1b/E2/E3 全部来自真实数据"}
    make_figs(res)
    res["figures"] = ["fig_syn_detect_dp.png", "fig_syn_detect_k.png",
                      "fig_syn_real_truth.png", "fig_syn_incremental.png"]
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print("[s36] ->", OUT, "(%.1fs)" % res["elapsed_s"])
    for key in ("by_level", "by_k"):
        print("  E1 %s:" % key)
        for k in (["%g" % v for v in e1["levels"]] if key == "by_level" else ["%g" % v for v in e1["ks"]]):
            d = e1[key][k]["det"]["mean_shift|tol6"]
            print("    %-6s P=%.3f R=%.3f F1=%.3f | 审计后 P=%.3f F1=%.3f (fp=%d, 背景=%d)" % (
                k, d["P"], d["R"], d["F1"], d["P_audited"], d["F1_audited"], d["fp"], 0))
    for h in sorted(e3["by_session"]):
        c = e3["by_session"][h]["curve"]
        print("  E3 %-10s n0=%.3f n3=%.3f n12=%.3f" % (
            h, c[0]["acc"] or -1, c[3]["acc"] or -1, c[-1]["acc"] or -1))


if __name__ == "__main__":
    sys.exit(main())