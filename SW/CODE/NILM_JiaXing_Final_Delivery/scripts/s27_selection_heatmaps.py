# -*- coding: utf-8 -*-
"""s27_selection_heatmaps.py —— §11 用的可视化与指标：
1) 特征选择：Fisher / 互信息排序，方法选择掩码热力图，维度-精度曲线；
2) 热力图：特征相关性、类-特征 z 分数、四个模型的混淆矩阵；
3) 模型性能对比：P2 分组口径下精度柱状图与"延迟-精度"散点。
输出：outputs/figures/t7/*.png 与 outputs/metrics/t7_analysis.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image, ImageDraw

from nilm_jx import config as C
from nilm_jx.models.knn import KNNClassifier
from nilm_jx.models.mlp import MLPClassifier
from nilm_jx.models.naive_bayes import GaussianNBClassifier
from nilm_jx.evaluate.metrics import cv_group_split
from nilm_jx.models.tree import RandomForestClassifier
from nilm_jx.utils import plot as P

FIG = os.path.join(C.FIG_ROOT, "t7")
OUT = os.path.join(C.METRIC_ROOT, "t7_analysis.json")


def load(name):
    p = os.path.join(C.METRIC_ROOT, name)
    if not os.path.exists(p):
        return {}
    return json.load(open(p, encoding="utf-8"))



def scatter_labeled(xs, ys, labels, title="", xlabel="", ylabel="", size=(980, 620), fs=13):
    """带模型名标注的散点图（延迟-精度权衡用）。"""
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    W, H = size
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    box = (76, 46, W - 30, H - 60)
    xpad = (xs.max() - xs.min()) * 0.06 + 1e-6
    ypad = (ys.max() - ys.min()) * 0.08 + 1e-6
    ax = P.Axes(d, box, (xs.min() - xpad, xs.max() + xpad), (ys.min() - ypad, ys.max() + ypad))
    P._draw_axes(d, ax, xlabel, ylabel, title, fs=fs)
    for x, y, lab in zip(xs.tolist(), ys.tolist(), labels):
        pxa, pya = ax.px(x, y)
        px = float(np.asarray(pxa).ravel()[0])
        py = float(np.asarray(pya).ravel()[0])
        d.ellipse([px - 3.5, py - 3.5, px + 3.5, py + 3.5], fill=(214, 39, 40))
        d.text((px + 6, py - 7), str(lab), font=P.get_font(fs - 3), fill=(30, 30, 30))
    return img


def grouped_folds(groups, k=5):
    gl = sorted(set(np.asarray(groups).tolist()))
    fold_of = {g: i % k for i, g in enumerate(gl)}
    return np.asarray([fold_of[g] for g in groups], int)


def main():
    t0 = time.time()
    z = np.load(os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz"), allow_pickle=True)
    X = z["X"].astype(np.float64)
    y = z["y"].astype(str)
    group = z["group"].astype(str)
    names = [str(n) for n in z["feat_names"]] if "feat_names" in z.files else ["f%d" % i for i in range(X.shape[1])]
    sel = load("steady_selection.json")
    dimc = load("steady_dim_curve.json")
    cmp_ = load("steady_model_compare.json")
    classes = sorted(set(y.tolist()))
    os.makedirs(FIG, exist_ok=True)
    res = {"n_samples": int(X.shape[0]), "n_features": int(X.shape[1]), "n_classes": len(classes),
           "n_groups": len(set(group.tolist())), "classes": classes, "figures": [], "warnings": []}

    def sv(img, fname):
        p = os.path.join(FIG, fname)
        P.save(img, p)
        res["figures"].append(os.path.basename(p))
        print("   ->", fname)

    # ---------------- 1. 特征选择
    fisher = [(t["name"], float(t["score"])) for t in (sel.get("fisher") or {}).get("top", [])]
    mi = [(t["name"], float(t["score"])) for t in (sel.get("mutual_info") or {}).get("top", [])]
    k = int(sel.get("k", 30))
    top_f = fisher[:20]
    if top_f:
        sv(P.bar_plot([v for _, v in top_f][::-1], labels=[n for n, _ in top_f][::-1],
                      title="Fisher 判别比前 20 名特征", xlabel="Fisher score", size=(900, 620),
                      horizontal=True, fs=12), "fig_sel_fisher.png")
    top_m = mi[:20]
    if top_m:
        sv(P.bar_plot([v for _, v in top_m][::-1], labels=[n for n, _ in top_m][::-1],
                      title="互信息前 20 名特征", xlabel="mutual information", size=(900, 620),
                      horizontal=True, fs=12), "fig_sel_mi.png")

    fn_f = [n for n, _ in fisher[:k]]
    fn_m = [n for n, _ in mi[:k]]
    idx_of = {n: i for i, n in enumerate(names)}
    def vec(sel_names):
        v = np.zeros(len(names), bool)
        for n in sel_names:
            if n in idx_of:
                v[idx_of[n]] = True
        return v
    inter = [n for n in fn_f if n in set(fn_m)]
    union = list(dict.fromkeys(fn_f + fn_m))
    rows = [("Fisher top%d" % k, vec(fn_f)), ("MI top%d" % k, vec(fn_m)),
            ("交集", vec(inter)), ("并集", vec(union))]
    # 只画被任一方法选中的列，避免 104 列过窄
    cols = np.where(np.any([r[1] for r in rows], axis=0))[0]
    mat = np.vstack([r[1][cols] for r in rows]).astype(float)
    sv(P.heatmap(mat, title="三种特征选择方法的选择掩码（1=选中）", size=(1100, 330),
                 xticklabels=[names[i] for i in cols], yticklabels=[r[0] for r in rows],
                 cmap="Blues", colorbar=False, fs=11), "fig_sel_mask.png")

    dim_rows = (dimc.get("rows") or [])
    if dim_rows:
        series = []
        for model, col in (("knn", (31, 119, 180)), ("mlp", (214, 39, 40))):
            rr = [r for r in dim_rows if r.get("model") == model]
            if not rr:
                continue
            ks = np.array([r["k"] for r in rr], float)
            mu = np.array([r["acc_mean"] for r in rr], float)
            sd = np.array([r.get("acc_std", 0) for r in rr], float)
            series.append((ks, mu, {"label": model + " 均值", "color": col}))
            series.append((ks, mu + sd, {"color": col, "dash": True, "width": 1}))
            series.append((ks, mu - sd, {"color": col, "dash": True, "width": 1}))
            res.setdefault("dim_curve", {})[model] = {
                "k": ks.tolist(), "acc_mean": np.round(mu, 4).tolist(),
                "acc_std": np.round(sd, 4).tolist(),
                "best_k": int(ks[int(np.argmax(mu))]), "best_acc": round(float(mu.max()), 4)}
        sv(P.line_plot(series, title="特征维度-精度曲线（分组 5 折）", xlabel="top-k 特征数",
                       ylabel="accuracy", size=(950, 500), fs=13), "fig_dim_curve.png")
    res["selection"] = {
        "k": k, "fisher_top10": [{"name": n, "score": round(s, 3)} for n, s in fisher[:10]],
        "mi_top10": [{"name": n, "score": round(s, 3)} for n, s in mi[:10]],
        "n_intersection": len(inter), "intersection": inter,
        "n_union": len(union), "union": union,
        "stability": sel.get("stability"),
    }

    # ---------------- 2. 热力图：相关性 / 类-特征
    sub = [names.index(n) for n, _ in fisher[:24] if n in idx_of]
    if len(sub) >= 8:
        Xs = X[:, sub]
        mu = Xs.mean(0)
        sd = Xs.std(0) + 1e-9
        Corr = np.corrcoef(((Xs - mu) / sd).T)
        sv(P.heatmap(Corr, title="Fisher 前 24 维特征相关系数矩阵", size=(760, 720), cmap="RdBu_r",
                     vmin=-1.0, vmax=1.0, xticklabels=[names[i] for i in sub],
                     yticklabels=[names[i] for i in sub], fs=9), "fig_feat_corr.png")
        iu = np.triu_indices(len(sub), k=1)
        pr = sorted([(abs(float(Corr[a, b])), names[sub[a]], names[sub[b]], float(Corr[a, b]))
                     for a, b in zip(*iu)], reverse=True)[:6]
        res["corr_top"] = {"features": [names[i] for i in sub],
                           "max_offdiag": round(float(np.max(np.abs(Corr - np.eye(len(sub))))), 3),
                           "pairs": [{"a": a, "b": b, "r": round(r, 3)} for _, a, b, r in pr]}

    sub20 = [names.index(n) for n, _ in fisher[:20] if n in idx_of]
    if len(sub20) >= 5:
        M = np.zeros((len(classes), len(sub20)))
        for i, c in enumerate(classes):
            M[i] = X[y == c][:, sub20].mean(0)
        M = (M - M.mean(0)) / (M.std(0) + 1e-9)
        sv(P.heatmap(M, title="类中心特征画像（按特征做 z 标准化）", size=(980, 760), cmap="RdBu_r",
                     vmin=-2.5, vmax=2.5, xticklabels=[names[i] for i in sub20],
                     yticklabels=classes, fs=10), "fig_class_feat.png")
        res["class_feat"] = {"features": [names[i] for i in sub20], "classes": classes,
                             "matrix": np.round(M, 3).tolist()}

    # ---------------- 3. 混淆矩阵（分组 5 折，统一用 Fisher-30）
    fidx = [names.index(n) for n in fn_f if n in idx_of] or list(range(min(30, X.shape[1])))
    Xf = X[:, fidx]
    folds = cv_group_split(group.tolist(), n_splits=5, shuffle=True, seed=0) if callable(cv_group_split) else grouped_folds(group, 5)
    if not isinstance(folds, list):
        folds = cv_group_split(group.tolist(), n_splits=5, shuffle=True, seed=0)
    models = {
        "knn": lambda: KNNClassifier(k=5),
        "gnb": lambda: GaussianNBClassifier(),
        "mlp": lambda: MLPClassifier(hidden=(64, 32), epochs=120, verbose=False),
        "rf": lambda: RandomForestClassifier(n_estimators=120, max_depth=10, random_state=0),
    }
    confs = {}
    for mname, ctor in models.items():
        cm = np.zeros((len(classes), len(classes)))
        t1 = time.time()
        for f, (tr_raw, te_raw) in enumerate(folds):
            tr = np.zeros(len(y), bool)
            te = np.zeros(len(y), bool)
            tr[np.asarray(tr_raw, int)] = True
            te[np.asarray(te_raw, int)] = True
            clf = ctor()
            clf.fit(Xf[tr], y[tr])
            pred = clf.predict(Xf[te])
            for a, b in zip(y[te], np.asarray(pred).astype(str)):
                cm[classes.index(a), classes.index(b)] += 1
        acc = float(np.trace(cm) / max(cm.sum(), 1))
        row = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        confs[mname] = {"acc": round(acc, 4), "matrix": np.round(row, 3).tolist(),
                        "support": [int(v) for v in cm.sum(1)], "elapsed_s": round(time.time() - t1, 1)}
        # macro F1
        f1s = []
        for i in range(len(classes)):
            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            pr = tp / max(tp + fp, 1e-9)
            rc = tp / max(tp + fn, 1e-9)
            f1s.append(2 * pr * rc / max(pr + rc, 1e-9))
        confs[mname]["macro_f1"] = round(float(np.mean(f1s)), 4)
        off = [(row[i, j], classes[i], classes[j]) for i in range(len(classes))
               for j in range(len(classes)) if i != j and row[i, j] > 0]
        off.sort(reverse=True)
        confs[mname]["top_confusions"] = [{"true": a, "pred": b, "rate": round(float(v), 3)}
                                          for v, a, b in off[:5]]
        print("   [conf]", mname, "acc=%.3f" % acc)
        sv(P.heatmap(row, title="混淆矩阵（行归一化）：" + mname, size=(900, 820), cmap="Blues",
                     vmin=0.0, vmax=1.0, xticklabels=classes, yticklabels=classes, fs=9),
           "fig_conf_" + mname + ".png")
    res["confusions"] = confs
    res["conf_feature_set"] = [names[i] for i in fidx]

    # ---------------- 4. 模型对比（P2 分组口径）
    rows2 = [r for r in (cmp_.get("rows") or []) if r.get("protocol") == "P2_group"]
    order = sorted(rows2, key=lambda r: r["acc"])
    if order:
        sv(P.bar_plot([r["acc"] for r in order],
                      labels=["%s:%s" % (r["model"], r.get("variant", "")) for r in order],
                      title="P2 分组口径下 13 个（模型, 特征集）组合的精度",
                      xlabel="accuracy", size=(1000, 700), horizontal=True, fs=11),
           "fig_model_bar.png")
        xs = [max(float(r.get("infer_ms_per_sample", 0.01)), 1e-3) for r in order]
        ys = [r["acc"] for r in order]
        lo = np.log10(min(xs))
        hi = np.log10(max(xs))
        img = scatter_labeled(np.log10(np.asarray(xs)), np.asarray(ys),
                              ["%s:%s" % (r["model"], r.get("variant", "")) for r in order],
                              title="延迟-精度权衡（P2 分组口径，点旁为 模型:特征集）",
                              xlabel="log10(单样本推理 ms)", ylabel="accuracy", size=(1000, 620))
        sv(img, "fig_model_scatter.png")
        res["model_compare"] = {
            "n_rows": len(order),
            "n_models": len(set(r["model"] for r in order)),
            "log10_latency_range": [round(lo, 3), round(hi, 3)],
            "protocols": sorted(set(r.get("protocol") for r in (cmp_.get("rows") or []))),
            "rows": [{"model": r["model"], "variant": r.get("variant"), "n_features": r.get("n_features"),
                      "acc": round(r["acc"], 4), "macro_f1": round(r.get("macro_f1", 0), 4),
                      "infer_ms": r.get("infer_ms_per_sample"), "fit_s": r.get("fit_s")} for r in order]}
    else:
        res["warnings"].append("steady_model_compare.json 无 P2_group 行")

    res["elapsed_s"] = round(time.time() - t0, 1)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("[t7] ->", OUT, "elapsed", res["elapsed_s"], "s")


if __name__ == "__main__":
    sys.exit(main())
