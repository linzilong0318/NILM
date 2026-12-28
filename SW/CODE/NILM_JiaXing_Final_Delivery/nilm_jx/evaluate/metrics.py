# -*- coding: utf-8 -*-
"""评价指标（纯 numpy）：分类、事件匹配、回归/电量误差、分组交叉验证划分。"""
from __future__ import annotations

import numpy as np


# ------------------------------------------------------------------ 分类

def confusion_matrix(y_true, y_pred, labels=None):
    """返回 (matrix, labels)。行=真实，列=预测。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        labels = np.array(sorted(set(y_true.tolist()) | set(y_pred.tolist())), dtype=object)
    else:
        labels = np.asarray(labels, dtype=object)
    idx = {lab: i for i, lab in enumerate(labels)}
    m = np.zeros((labels.size, labels.size), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            m[idx[t], idx[p]] += 1
    return m, labels


def accuracy(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.size == 0:
        return 0.0
    return float((y_true == y_pred).mean())


def classification_report(y_true, y_pred, labels=None):
    """每类 precision/recall/f1/support + 总体。"""
    m, labs = confusion_matrix(y_true, y_pred, labels)
    rows = []
    for i, lab in enumerate(labs):
        tp = int(m[i, i])
        fn = int(m[i, :].sum() - tp)
        fp = int(m[:, i].sum() - tp)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"label": str(lab), "precision": prec, "recall": rec, "f1": f1,
                     "support": int(m[i, :].sum())})
    total = int(m.sum())
    acc = float(np.trace(m) / total) if total else 0.0
    macro = float(np.mean([r["f1"] for r in rows])) if rows else 0.0
    weighted = (float(np.sum([r["f1"] * r["support"] for r in rows]) / total) if total else 0.0)
    return {"per_class": rows, "accuracy": acc, "macro_f1": macro,
            "weighted_f1": weighted, "n": total, "labels": [str(x) for x in labs],
            "matrix": m.tolist()}


def macro_f1(y_true, y_pred) -> float:
    return classification_report(y_true, y_pred)["macro_f1"]


def cv_group_split(groups, n_splits=5, shuffle=True, seed=0):
    """按组（片段 id）分组交叉验证划分，避免同一片段泄漏到训练/测试。"""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    if shuffle:
        uniq = rng.permutation(uniq)
    folds = np.array_split(uniq, n_splits)
    out = []
    for k in range(n_splits):
        test_g = set(folds[k].tolist())
        test_mask = np.array([g in test_g for g in groups])
        out.append((np.where(~test_mask)[0], np.where(test_mask)[0]))
    return out


# ------------------------------------------------------------------ 事件

def match_events(det_t, det_dp, ref_t, ref_dp, tol_s=60.0, dp_tol=None, dp_tol_ratio=0.5):
    """事件匹配：在容差内一一配对，返回匹配结果。

    参数
    ----
    det_t, det_dp : 检出事件时刻（秒）与功率阶跃
    ref_t, ref_dp : 真值事件时刻与功率阶跃
    tol_s         : 时间容差（秒）
    dp_tol        : 功率容差（绝对，W）；None 时用 dp_tol_ratio*|ref_dp| + 10
    返回 dict: pairs[(i,j,dt)], fp[det indices], fn[ref indices]
    """
    det_t = np.asarray(det_t, float)
    ref_t = np.asarray(ref_t, float)
    det_dp = np.asarray(det_dp, float)
    ref_dp = np.asarray(ref_dp, float)
    used_det = np.zeros(det_t.size, bool)
    used_ref = np.zeros(ref_t.size, bool)
    pairs = []
    order = np.argsort(ref_t)
    for j in order:
        lo, hi = ref_t[j] - tol_s, ref_t[j] + tol_s
        cand = [i for i in range(det_t.size)
                if not used_det[i] and lo <= det_t[i] <= hi]
        if not cand:
            continue
        if dp_tol is not None:
            tol = float(dp_tol[j] if hasattr(dp_tol, "__len__") else dp_tol)
        else:
            tol = dp_tol_ratio * abs(ref_dp[j]) + 10.0
        cand.sort(key=lambda i: (abs(det_t[i] - ref_t[j]), abs(det_dp[i] - ref_dp[j])))
        for i in cand:
            if abs(det_dp[i] - ref_dp[j]) <= tol:
                used_det[i] = True
                used_ref[j] = True
                pairs.append((i, j, float(det_t[i] - ref_t[j])))
                break
    fp = np.where(~used_det)[0]
    fn = np.where(~used_ref)[0]
    return {"pairs": pairs, "fp": fp, "fn": fn}


def event_scores(det_t, det_dp, ref_t, ref_dp, tol_s=60.0, **kw):
    """事件检测综合指标：precision/recall/F1 + 时延统计。"""
    m = match_events(det_t, det_dp, ref_t, ref_dp, tol_s=tol_s, **kw)
    tp = len(m["pairs"])
    fp = m["fp"].size
    fn = m["fn"].size
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    dts = np.array([p[2] for p in m["pairs"]], float)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": prec, "recall": rec, "f1": f1,
        "latency_median_s": float(np.median(np.abs(dts))) if dts.size else None,
        "latency_p90_s": float(np.percentile(np.abs(dts), 90)) if dts.size else None,
        "latency_signed_median_s": float(np.median(dts)) if dts.size else None,
        "matches": m,
    }


# ------------------------------------------------------------------ 回归 / 电量

def regression_metrics(y_true, y_pred):
    """MAE / RMSE / MAPE / R2。"""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[m], y_pred[m]
    if y_true.size == 0:
        return {"mae": None, "rmse": None, "mape": None, "r2": None, "n": 0}
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = np.maximum(np.abs(y_true), 1e-9)
    mape = float(np.mean(np.abs(err) / denom) * 100)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2, "n": int(y_true.size)}


def energy_error(p_true_w, p_pred_w, dt_s=1.0):
    """电量分解误差：输入功率序列（W），返回电量（kWh）与相对误差。"""
    p_true_w = np.asarray(p_true_w, float)
    p_pred_w = np.asarray(p_pred_w, float)
    e_true = float(np.sum(p_true_w) * dt_s / 3.6e6)
    e_pred = float(np.sum(p_pred_w) * dt_s / 3.6e6)
    rel = (e_pred - e_true) / e_true * 100 if e_true > 0 else None
    return {"e_true_kwh": e_true, "e_pred_kwh": e_pred, "rel_error_pct": rel}
