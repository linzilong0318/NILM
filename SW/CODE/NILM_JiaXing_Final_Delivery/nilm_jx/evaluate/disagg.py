# -*- coding: utf-8 -*-
"""电量分解统一评估（纯 numpy）。

分解真值 = 6 条支路实测功率 p(n,6)；分解估计 = P_hat(n,6)。
评估口径
--------
1) 逐秒：MAE / RMSE / MAPE / R2（逐支路 + 总体）
   MAPE 分母取 max(|真值|, floor)，floor = max(20W, 5%*mean|真值|)，避免空载除零；
2) 电量（kWh）：整段 / 1 min / 15 min 窗口积分，相对误差（energy_error 口径）；
3) 负荷占比：各支路电量占比及绝对误差（百分点）、总变差距离 TV；
4) 误报/漏报负荷：逐秒活跃判据（|P|>thr），统计 FP/FN 秒数与比例；
5) 每类负荷可分解性排序：谐波指纹可分性（最近质心留一法）+ 所属支路的电量误差；
6) 资源占用：运行耗时、峰值内存（tracemalloc）。
"""
from __future__ import annotations

import time
import numpy as np

from . import metrics as M


# ================================================================ 逐秒

def _safe_mape(y_true, y_pred, floor_w=None):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    if floor_w is None:
        floor_w = max(20.0, 0.05 * float(np.mean(np.abs(y_true)) + 1e-9))
    return float(np.mean(np.abs(y_pred - y_true) / np.maximum(np.abs(y_true), floor_w)) * 100.0)


def per_branch_metrics(P_true, P_hat, branch_names=None, floor_w=None):
    """逐支路 + 总体分解指标。

    返回 {"branches":[...], "overall":{...}}
    """
    P_true = np.asarray(P_true, float)
    P_hat = np.asarray(P_hat, float)
    assert P_true.shape == P_hat.shape, (P_true.shape, P_hat.shape)
    nb = P_true.shape[1]
    rows = []
    for k in range(nb):
        yt, yp = P_true[:, k], P_hat[:, k]
        reg = M.regression_metrics(yt, yp)
        en = M.energy_error(yt, yp)
        nz = np.abs(yt) > 20.0
        corr = float(np.corrcoef(yt, yp)[0, 1]) if yt.std() > 1e-9 and yp.std() > 1e-9 else 0.0
        rows.append({
            "branch": (branch_names[k] if branch_names else f"ch{k+1}"),
            "mae": reg["mae"], "rmse": reg["rmse"],
            "mape": _safe_mape(yt, yp, floor_w),
            "r2": reg["r2"], "corr": corr,
            "e_true_kwh": en["e_true_kwh"], "e_pred_kwh": en["e_pred_kwh"],
            "energy_rel_pct": en["rel_error_pct"],
            "mean_true_w": float(np.mean(yt)), "mean_pred_w": float(np.mean(yp)),
            "active_frac_true": float(nz.mean()) if nz.size else 0.0,
        })
    et = P_true.ravel()
    ep = P_hat.ravel()
    reg = M.regression_metrics(et, ep)
    en = M.energy_error(et, ep)
    overall = {
        "mae": reg["mae"], "rmse": reg["rmse"], "mape": _safe_mape(et, ep, floor_w),
        "r2": reg["r2"], "e_true_kwh": en["e_true_kwh"], "e_pred_kwh": en["e_pred_kwh"],
        "energy_rel_pct": en["rel_error_pct"],
    }
    return {"branches": rows, "overall": overall}


# ================================================================ 电量

def energy_window_metrics(P_true, P_hat, t=None, dt_s=1.0, win_s=60, branch_names=None,
                         floor_frac=0.10):
    """按时间窗积分电量并比较相对误差。

    返回 {"win_s":, "n_win":, "mae_kwh":, "mape_pct":, "mean_rel_pct":,
          "worst":{...}, "per_branch":[{branch, mae_kwh, mape_pct}]}
    """
    P_true = np.asarray(P_true, float)
    P_hat = np.asarray(P_hat, float)
    n = P_true.shape[0]
    w = max(1, int(round(win_s / dt_s)))
    nb_win = n // w
    if nb_win == 0:
        return {"win_s": win_s, "n_win": 0, "mae_kwh": None, "mape_pct": None}
    et = P_true[: nb_win * w].reshape(nb_win, w, -1).sum(axis=1) * dt_s / 3.6e6
    ep = P_hat[: nb_win * w].reshape(nb_win, w, -1).sum(axis=1) * dt_s / 3.6e6
    err = np.abs(ep - et)
    # 相对误差分母下限：该支路"平均每窗电量"的 floor_frac（避免空载/小窗口除零放大）
    mean_win_e = np.abs(et).mean(axis=0)
    floor = np.maximum(floor_frac * mean_win_e, 1e-8)
    rel = err / np.maximum(np.abs(et), floor[None, :])
    per_branch = []
    for k in range(et.shape[1]):
        per_branch.append({
            "branch": (branch_names[k] if branch_names else f"ch{k+1}"),
            "mae_kwh": float(err[:, k].mean()),
            "mape_pct": float(rel[:, k].mean() * 100),
            "e_true_kwh": float(et[:, k].sum()),
            "e_pred_kwh": float(ep[:, k].sum()),
            "rel_pct_whole": float((ep[:, k].sum() - et[:, k].sum()) / max(et[:, k].sum(), 1e-9) * 100),
        })
    return {
        "win_s": win_s, "n_win": int(nb_win),
        "mae_kwh": float(err.mean()), "mape_pct": float(rel.mean() * 100),
        "median_rel_pct": float(np.median(rel) * 100),
        "per_branch": per_branch,
        "e_true_kwh": float(et.sum()), "e_pred_kwh": float(ep.sum()),
        "rel_pct_whole": float((ep.sum() - et.sum()) / max(et.sum(), 1e-9) * 100),
    }


def energy_share_metrics(P_true, P_hat, branch_names=None):
    """负荷占比误差（电量占比，百分点）+ 总变差距离。"""
    P_true = np.asarray(P_true, float)
    P_hat = np.asarray(P_hat, float)
    et = np.maximum(P_true.sum(axis=0), 0.0)
    ep = np.maximum(P_hat.sum(axis=0), 0.0)
    st = et / max(et.sum(), 1e-9)
    sp = ep / max(ep.sum(), 1e-9)
    rows = []
    for k in range(et.size):
        rows.append({"branch": (branch_names[k] if branch_names else f"ch{k+1}"),
                     "share_true_pct": float(st[k] * 100),
                     "share_pred_pct": float(sp[k] * 100),
                     "share_abs_err_pp": float(abs(sp[k] - st[k]) * 100)})
    return {"branches": rows, "tv_distance": float(0.5 * np.abs(sp - st).sum()),
            "max_share_err_pp": float(np.max(np.abs(sp - st)) * 100)}


# ================================================================ 误报/漏报

def active_set_metrics(P_true, P_hat, thr_w=20.0, branch_names=None):
    """逐秒活跃判据下的误报（FP）/漏报（FN）负荷统计。"""
    P_true = np.asarray(P_true, float)
    P_hat = np.asarray(P_hat, float)
    At = P_true > thr_w
    Ap = P_hat > thr_w
    rows = []
    for k in range(P_true.shape[1]):
        tp = int((At[:, k] & Ap[:, k]).sum())
        fp = int((~At[:, k] & Ap[:, k]).sum())
        fn = int((At[:, k] & ~Ap[:, k]).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"branch": (branch_names[k] if branch_names else f"ch{k+1}"),
                     "tp_s": tp, "fp_s": fp, "fn_s": fn,
                     "false_positive_rate_pct": 100.0 * fp / max(fp + tp, 1),
                     "miss_rate_pct": 100.0 * fn / max(fn + tp, 1),
                     "precision": prec, "recall": rec, "f1": f1})
    tp = int((At & Ap).sum()); fp = int((~At & Ap).sum()); fn = int((At & ~Ap).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"branches": rows,
            "overall": {"tp_s": tp, "fp_s": fp, "fn_s": fn, "precision": prec,
                        "recall": rec,
                        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}}


# ================================================================ 可分解性排序

def fingerprint_separability(verbose=False):
    """谐波指纹可分性：留一最近质心分类（各类单负载片段 vs 其他类）。

    返回 {label: {"nn_acc":, "min_dist":, "confusions":[...]}, "overall_acc": }
    度量"该负荷在谐波域是否容易与其他负荷区分"，是分解难易的物理指标。
    """
    from ..disaggregate import prior_library
    arr, meta = prior_library()
    labels = [str(x) for x in arr["labels"]]
    fp = np.asarray(arr["fp"], np.complex128)       # (n_cls, n_harm)
    # 用 2..15 次谐波（相对基波）做形状特征
    shape = np.abs(fp[:, 1:]) / np.maximum(np.abs(fp[:, :1]), 1e-12)
    feat = np.concatenate([shape, np.angle(fp[:, 1:] / np.maximum(np.abs(fp[:, :1]), 1e-12))], axis=1)
    feat = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-12)
    n = feat.shape[0]
    D = 1.0 - feat @ feat.T
    np.fill_diagonal(D, np.inf)
    nn = np.argmin(D, axis=1)
    acc = float(np.mean(nn == np.arange(n)))     # 留一最近邻 -> 只能自匹配，恒 0；改报最小距离
    out = {}
    for i, lab in enumerate(labels):
        order = np.argsort(D[i])
        out[lab] = {
            "min_dist": float(D[i, order[0]]),
            "confusions": [labels[j] for j in order[:3]],
            "dist_ratio": float(D[i, order[1]] / max(D[i, order[0]], 1e-12)) if n > 2 else None,
        }
    # 类间可分性：1 - 最小距离/中位距离
    seps = []
    for i, lab in enumerate(labels):
        med = float(np.median(D[i]))
        seps.append((lab, 1.0 - out[lab]["min_dist"] / max(med, 1e-12)))
    seps.sort(key=lambda x: -x[1])
    return {"per_class": out, "ranking": [{"label": a, "separability": float(b)} for a, b in seps]}


def class_decomposability(P_true, P_hat, circuit_prior, P_true_active_thr=20.0):
    """每类负荷可分解性：所属支路的电量相对误差（按类聚合）。

    （各类投影到其物理支路；同一支路多个类共享该支路的误差，另以
      fingerprint_separability 给出谐波域可分性。）
    """
    m = per_branch_metrics(P_true, P_hat)
    by_branch = {r["branch"]: r for r in m["branches"]}
    rows = []
    for lab, br in circuit_prior.items():
        key = f"ch{br}"
        r = by_branch.get(key)
        if r is None:
            continue
        rows.append({"label": lab, "branch": key,
                     "energy_rel_pct": r["energy_rel_pct"],
                     "mae_w": r["mae"],
                     "mape_pct": r["mape"]})
    rows.sort(key=lambda x: abs(x["energy_rel_pct"] or 0.0))
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    return rows


# ================================================================ 资源占用

class ResourceMonitor:
    """运行耗时与峰值内存监控（tracemalloc）。"""

    def __init__(self):
        self.t0 = time.time()
        self.mem0 = None

    def __enter__(self):
        try:
            import tracemalloc
            tracemalloc.start()
            self.mem0 = tracemalloc.get_traced_memory()[0]
        except Exception:  # noqa: BLE001
            tracemalloc = None
        self._tm = tracemalloc
        return self

    def __exit__(self, *a):
        self.runtime_s = time.time() - self.t0
        self.peak_mb = None
        if getattr(self, "_tm", None) is not None:
            cur, peak = self._tm.get_traced_memory()
            self.peak_mb = (peak - (self.mem0 or 0)) / 1e6
            self._tm.stop()
        return False


def summarize_all(name, P_true, P_hat, t=None, dt_s=1.0, branch_names=None,
                  runtime_s=None, peak_mb=None, circuit_prior=None):
    """一套方法的总评估（写 JSON 用）。"""
    out = {"method": name}
    n_sec = int(np.asarray(P_true).shape[0])
    out["per_second"] = per_branch_metrics(P_true, P_hat, branch_names)
    out["energy"] = {
        "whole": energy_window_metrics(P_true, P_hat, t, dt_s, win_s=n_sec, branch_names=branch_names),
        "win_900s": energy_window_metrics(P_true, P_hat, t, dt_s, win_s=900, branch_names=branch_names),
        "win_60s": energy_window_metrics(P_true, P_hat, t, dt_s, win_s=60, branch_names=branch_names),
    }
    out["share"] = energy_share_metrics(P_true, P_hat, branch_names)
    out["active_set"] = active_set_metrics(P_true, P_hat, branch_names=branch_names)
    if circuit_prior is not None:
        out["class_ranking"] = class_decomposability(P_true, P_hat, circuit_prior)
    out["resources"] = {"runtime_s": runtime_s, "peak_mem_mb": peak_mb,
                        "n_seconds": int(np.asarray(P_true).shape[0]),
                        "n_branches": int(np.asarray(P_true).shape[1])}
    return out
