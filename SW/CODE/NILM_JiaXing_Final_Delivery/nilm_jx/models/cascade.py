# -*- coding: utf-8 -*-
"""级联识别（暂态预识别 early-exit -> 稳态精判 / 融合打分）（T3）。

四条对比基线（同一 CV 划分，公平可比）
------------------------------------
    A 只用稳态特征        steady
    B 只用暂态特征        transient
    C 特征直接拼接        concat
    D 级联（早退 + 融合） cascade

cascade 规则：
    暂态 proba 的 top1 概率 p1 与间隔 margin = p1 - p2
        p1 >= τ 且 margin >= δ  ->  直接输出暂态判类（early-exit，跳过稳态通道）
        否则                    ->  输出融合概率 argmax(α·p_t + (1-α)·p_s)

对外接口
--------
    run_cv(X, y, n_cls, kind, k, repeats, seed0)   -> oof proba (repeats,n,C)
    arm_metrics(oof, y)                            -> 准确率/宏F1 的均值±std
    fusion_proba(p_t, p_s, alpha)
    cascade_predict(p_t, p_s, tau, delta, alpha)
    cost_model(coverage, t)                        -> 时延/算力节省
"""
from __future__ import annotations

import numpy as np

from .transient_prefilter import (SoftmaxRegression, MLPNet, stratified_folds,
                                  zscore_fit, zscore_apply, early_exit_curve)


# ================================================================ 交叉验证
def _inner_val(ytr, seed, frac=0.18):
    rng = np.random.default_rng(seed + 7919)
    idx = np.arange(ytr.size)
    val = []
    for c in np.unique(ytr):
        ii = idx[ytr == c]
        if ii.size >= 3:
            val.append(rng.choice(ii, size=max(1, int(round(ii.size * frac))), replace=False))
    if not val:
        return idx, idx[:0]
    v = np.concatenate(val)
    tr = np.setdiff1d(idx, v)
    return tr, v


def run_cv(X, y, n_cls, kind="mlp", k=5, repeats=5, seed0=0, **kw):
    """返回 (oof[repeats, n, C], models_last_repeat)。logreg 时训练快、可解释。"""
    X = np.asarray(X, np.float64)
    y = np.asarray(y, int)
    n = y.size
    oof = np.zeros((repeats, n, n_cls))
    for r in range(repeats):
        folds = stratified_folds(y, k, seed=seed0 + r)
        for fi, (tr, te) in enumerate(folds):
            if kind == "logreg":
                mu, sd = zscore_fit(X[tr])
                m = SoftmaxRegression(n_cls, seed=seed0 + r * 17 + fi, **kw)
                m.fit(zscore_apply(X[tr], mu, sd), y[tr])
                oof[r, te] = m.predict_proba(zscore_apply(X[te], mu, sd))
            else:
                itr, iva = _inner_val(y[tr], seed0 + r * 31 + fi)
                m = MLPNet(X.shape[1], n_cls, seed=seed0 + r * 17 + fi, **kw)
                m.fit(X[tr][itr], y[tr][itr], X[tr][iva], y[tr][iva])
                oof[r, te] = m.predict_proba(X[te])
    return oof


def arm_metrics(oof, y):
    """对每个 repeat 计算 acc / macro_f1，返回均值±std。"""
    from ..evaluate import metrics as M
    accs, f1s = [], []
    for r in range(oof.shape[0]):
        pred = oof[r].argmax(axis=1)
        accs.append(M.accuracy(y, pred))
        f1s.append(M.macro_f1(y, pred))
    return {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
            "macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s)),
            "acc_per_repeat": [round(a, 4) for a in accs]}


# ================================================================ 融合 / 级联
def fusion_proba(p_t, p_s, alpha=0.5):
    return alpha * np.asarray(p_t, np.float64) + (1.0 - alpha) * np.asarray(p_s, np.float64)


def _top_margin(p):
    s = np.sort(np.asarray(p, np.float64), axis=1)
    p1 = s[:, -1]
    p2 = s[:, -2] if s.shape[1] > 1 else np.zeros(p1.size)
    return p1, p1 - p2


def cascade_predict(p_t, p_s, tau=0.8, delta=0.5, alpha=0.5):
    """返回 (pred, early_mask)。"""
    p_t = np.asarray(p_t, np.float64)
    p_s = np.asarray(p_s, np.float64)
    p1, mg = _top_margin(p_t)
    early = (p1 >= tau) & (mg >= delta)
    pred = np.where(early, p_t.argmax(axis=1),
                    fusion_proba(p_t, p_s, alpha).argmax(axis=1))
    return pred, early


def cascade_oof(p_t_oof, p_s_oof, y, taus, deltas, alphas):
    """在 OOF proba 上做 (τ,δ,α) 网格搜索，返回行列表。"""
    y = np.asarray(y, int)
    rows = []
    for tau in taus:
        for delta in deltas:
            for a in alphas:
                accs, covs = [], []
                for r in range(p_t_oof.shape[0]):
                    pred, early = cascade_predict(p_t_oof[r], p_s_oof[r], tau, delta, a)
                    accs.append(float((pred == y).mean()))
                    covs.append(float(early.mean()))
                rows.append({"tau": float(tau), "delta": float(delta), "alpha": float(a),
                             "coverage": float(np.mean(covs)),
                             "acc_mean": float(np.mean(accs)),
                             "acc_std": float(np.std(accs))})
    return rows


# ================================================================ 算力 / 时延模型
def cost_model(coverage, t, n=1):
    """按覆盖率折算端侧平均时延与节省比例。

    t: dict(t_trans_feat, t_steady_feat, t_trans_infer, t_steady_infer)  单位 ms/样本
    """
    full = t["t_trans_feat"] + t["t_steady_feat"] + t["t_trans_infer"] + t["t_steady_infer"]
    casc = (t["t_trans_feat"] + t["t_trans_infer"]
            + (1.0 - coverage) * (t["t_steady_feat"] + t["t_steady_infer"]))
    # 纯稳态方案（不算暂态特征）：作为另一个参照
    steady_only = t["t_steady_feat"] + t["t_steady_infer"]
    return {
        "t_full_ms": full,
        "t_cascade_ms": casc,
        "t_steady_only_ms": steady_only,
        "save_vs_full_pct": (1.0 - casc / full) * 100.0 if full > 0 else 0.0,
        "save_vs_steady_pct": (1.0 - casc / steady_only) * 100.0 if steady_only > 0 else 0.0,
        "speedup_vs_full": full / casc if casc > 0 else None,
    }

# ================================================================ 数据装配（三档口径）
import os
import csv
import numpy as np

from .. import config as C

FEAT_NPZ = os.path.join(C.OUTPUT_ROOT, "features", "transient", "transient_feats.npz")
SAMP_NPZ = os.path.join(C.CACHE_ROOT, "t3", "transient_samples.npz")
ALIGN_CSV = os.path.join(C.OUTPUT_ROOT, "events", "truth_events_aligned.csv")

SCOPES = {
    "all": "全部事件（开 + 关 + 模式切换）",
    "on": "单设备【开机】事件（NILM 常规口径）",
    "on_single": "单设备开机且 ±5 s 内无其它设备动作（本数据与 on 等价）",
    "off": "单设备【关机】事件（对照：与开机是不同物理过程）",
}


def load_dataset():
    """装配全部事件样本及口径标记。返回 dict（numpy 数组）。"""
    z = np.load(FEAT_NPZ, allow_pickle=True)
    s = np.load(SAMP_NPZ, allow_pickle=True)
    src = np.array([str(x) for x in s["source"]])
    sess = np.array([str(x) for x in s["sess"]])
    tev = s["t_event"].astype(np.float64)
    is_on = s["is_on"].astype(int)
    lab = np.array([str(x) for x in z["label"]])
    use = z["use_cls"].astype(int)
    # 真值 action（多负载来源）；单负载来源用检测到的 ΔP 符号
    act_of = {}
    single_dev = {}
    if os.path.exists(ALIGN_CSV):
        recs = list(csv.DictReader(open(ALIGN_CSV, encoding="utf-8-sig")))
        matched = [r for r in recs if str(r.get("matched", "0")).strip() == "1"]
        by_sess = {}
        for r in matched:
            try:
                by_sess.setdefault(r["session"], []).append(float(r["t_event"]))
            except (TypeError, ValueError):
                pass
        for r in matched:
            try:
                k = (r["session"], round(float(r["t_event"]), 2))
            except (TypeError, ValueError):
                continue
            act_of[k] = r.get("action", "").strip()
            t = float(r["t_event"])
            others = [tt for tt in by_sess.get(r["session"], [])
                      if abs(tt - t) <= 5.0 and abs(tt - t) > 1e-6]
            single_dev[k] = int(len(others) == 0)
    action = np.array([
        (act_of.get((sess[j], round(float(tev[j]), 2)), "") if src[j] == "multi"
         else ("ON" if is_on[j] == 1 else "OFF"))
        for j in range(lab.size)])
    sdev = np.array([
        single_dev.get((sess[j], round(float(tev[j]), 2)), 1) if src[j] == "multi" else 1
        for j in range(lab.size)])
    return dict(X_trans=z["X_trans"].astype(np.float64),
                X_steady=z["X_steady"].astype(np.float64),
                label=lab, use=use, src=src, action=action, single_dev=sdev,
                names_t=[str(x) for x in z["names_trans"]],
                names_s=[str(x) for x in z["names_steady"]],
                sess=sess, t_event=tev, is_on=is_on)


def scope_mask(d, scope):
    m = d["use"] == 1
    if scope == "all":
        return m
    if scope == "on":
        return m & (d["action"] == "ON")
    if scope == "on_single":
        return m & (d["action"] == "ON") & (d["single_dev"] == 1)
    if scope == "off":
        return m & (d["action"] == "OFF")
    raise ValueError(f"未知口径 {scope}")


def build_task(d, scope="on", min_count=4, which="transient"):
    """按口径 + 最小类样本数构造任务。返回 dict。"""
    m = scope_mask(d, scope)
    idx = np.where(m)[0]
    uniq, cnt = np.unique(d["label"][idx], return_counts=True)
    keep = set(uniq[cnt >= min_count].tolist())
    idx = np.array([i for i in idx if d["label"][i] in keep], int)
    classes = sorted(set(d["label"][idx].tolist()))
    c2i = {c: i for i, c in enumerate(classes)}
    y = np.array([c2i[d["label"][i]] for i in idx], int)
    Xt = d["X_trans"][idx]
    Xs = d["X_steady"][idx]
    X = {"transient": Xt, "steady": Xs, "concat": np.hstack([Xt, Xs])}[which]
    return dict(idx=idx, X=X, X_trans=Xt, X_steady=Xs, y=y, classes=classes,
                src=d["src"][idx], action=d["action"][idx],
                names=(d["names_t"] if which == "transient"
                       else d["names_s"] if which == "steady"
                       else d["names_t"] + d["names_s"]),
                n=len(classes),
                counts={classes[c]: int((y == c).sum()) for c in range(len(classes))})
