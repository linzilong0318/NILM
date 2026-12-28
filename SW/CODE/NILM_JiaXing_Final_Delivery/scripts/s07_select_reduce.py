# -*- coding: utf-8 -*-
"""s07：特征选择 + 降维（PCA/LDA）+ 可视化。

产物
----
outputs/metrics/steady_selection.json      选择结果（方差/Fisher/互信息/RFE/稳定性/维度）
outputs/metrics/steady_selection_accuracy.json  选择前后精度对比（5 折分组 CV，选择只在训练折内做）
outputs/metrics/steady_dimreduce.json      PCA 解释方差、LDA 判别维度
outputs/figures/t2/sel_fisher_top20.png     Fisher 判别比 Top20
outputs/figures/t2/sel_mi_top20.png         互信息 Top20
outputs/figures/t2/sel_compare.png          不同选择方案的 CV 精度对比
outputs/figures/t2/pca_variance.png         PCA 解释方差曲线
outputs/figures/t2/pca_scatter.png          PCA 2D 类别散点
outputs/figures/t2/lda_scatter.png          LDA 2D 类别散点

可独立重跑：python scripts/s07_select_reduce.py
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image, ImageDraw

from nilm_jx import config as C
from nilm_jx import models as MD
from nilm_jx.evaluate import metrics as M
from nilm_jx.features import selection as SEL
from nilm_jx.features import steady as ST
from nilm_jx.utils import plot as PL

FIG_DIR = os.path.join(C.FIG_ROOT, "t2")
FEAT_NPZ = os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz")


# ---------------------------------------------------------------- 多类散点

def multi_scatter(x, y, title="", xlabel="", ylabel="", size=(860, 680), radius=3):
    """按类别着色的二维散点（PIL 自绘，替代 matplotlib）。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    classes = sorted(set(np.asarray(y).astype(str).tolist()))
    W, H = size
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    box = (70, 56, W - 190, H - 60)
    pad_x = (x.max() - x.min()) * 0.05 + 1e-9
    pad_y = (y.max() - y.min()) * 0.05 + 1e-9
    ax = PL.Axes(d, box, (float(x.min() - pad_x), float(x.max() + pad_x)),
                 (float(y.min() - pad_y), float(y.max() + pad_y)))
    PL._draw_axes(d, ax, xlabel, ylabel, title, fs=12)
    px, py = ax.px(x, y)
    colmap = {}
    for i, c in enumerate(classes):
        colmap[c] = PL.PALETTE[i % len(PL.PALETTE)]
    ystr = np.asarray(y).astype(str)
    for c in classes:
        m = ystr == c
        col = colmap[c]
        for a, b in zip(px[m].tolist(), py[m].tolist()):
            d.ellipse([a - radius, b - radius, a + radius, b + radius], fill=col)
    # 图例（右侧两列）
    f = PL.get_font(11)
    lx = W - 175
    for i, c in enumerate(classes):
        colx = lx + (i % 2) * 85
        row = i // 2
        yy = 56 + row * 22
        d.rectangle([colx, yy + 3, colx + 9, yy + 12], fill=colmap[c])
        d.text((colx + 13, yy), str(c), font=f, fill=(30, 30, 30))
    return img


# ---------------------------------------------------------------- 选择方案（训练折内计算）

def make_mask_makers(k: int = 30):
    """返回 {方案名: fn(Xtr, ytr) -> bool mask}；全部只用训练折数据。"""
    from nilm_jx.models.tree import DecisionTreeClassifier

    def _fisher(Xtr, ytr):
        return SEL.rank_topk(SEL.fisher_score(Xtr, ytr), k)

    def _mi(Xtr, ytr):
        return SEL.rank_topk(SEL.mutual_information(Xtr, ytr, n_bins=8), k)

    def _rfe(Xtr, ytr):
        est = DecisionTreeClassifier(max_depth=10, min_samples_leaf=3,
                                     max_features="sqrt", random_state=0)
        r = SEL.rfe(Xtr, ytr, lambda: est, n_features_to_select=k, step=8)
        return r["selected_mask"]

    def _inter(Xtr, ytr):
        return _fisher(Xtr, ytr) & _mi(Xtr, ytr) & _rfe(Xtr, ytr)

    def _union(Xtr, ytr):
        return _fisher(Xtr, ytr) | _mi(Xtr, ytr) | _rfe(Xtr, ytr)

    return {"fisher_topk": _fisher, "mi_topk": _mi, "rfe": _rfe,
            "intersection3": _inter, "union3": _union}


def cv_selection_accuracy(X, y, groups, k=30, n_splits=5, seed=0):
    """在 5 折分组 CV 内**只用训练折**做选择，比较选择前后精度（kNN / MLP）。"""
    folds = M.cv_group_split(groups, n_splits=n_splits, seed=seed)
    makers = make_mask_makers(k)
    rows = []
    # 基线：全特征
    for model_name in ("knn", "mlp"):
        accs, f1s = [], []
        t0 = time.time()
        for tr, te in folds:
            if model_name == "knn":
                mdl = MD.KNNClassifier(k=5)
            else:
                mdl = MD.MLPClassifier(hidden=(128, 64), epochs=300, patience=25, seed=seed)
            mdl.fit(X[tr], y[tr])
            pred = mdl.predict(X[te])
            rep = M.classification_report(y[te], pred)
            accs.append(rep["accuracy"]); f1s.append(rep["macro_f1"])
        rows.append({"scheme": "all", "model": model_name, "n_features": int(X.shape[1]),
                     "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
                     "macro_f1_mean": float(np.mean(f1s)), "elapsed_s": round(time.time() - t0, 1)})
    # 各选择方案（每折单独选择）
    for scheme, maker in makers.items():
        for model_name in ("knn", "mlp"):
            accs, f1s, dims = [], [], []
            t0 = time.time()
            for tr, te in folds:
                mask = maker(X[tr], y[tr])
                dims.append(int(mask.sum()))
                if model_name == "knn":
                    mdl = MD.KNNClassifier(k=5)
                else:
                    mdl = MD.MLPClassifier(hidden=(128, 64), epochs=300, patience=25, seed=seed)
                mdl.fit(X[tr][:, mask], y[tr])
                pred = mdl.predict(X[te][:, mask])
                rep = M.classification_report(y[te], pred)
                accs.append(rep["accuracy"]); f1s.append(rep["macro_f1"])
            rows.append({"scheme": scheme, "model": model_name,
                         "n_features": int(np.mean(dims)),
                         "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
                         "macro_f1_mean": float(np.mean(f1s)),
                         "elapsed_s": round(time.time() - t0, 1)})
    # PCA-20 方案
    for model_name in ("knn", "mlp"):
        accs, f1s = [], []
        t0 = time.time()
        for tr, te in folds:
            pca = MD.PCA(n_components=20).fit(X[tr])
            if model_name == "knn":
                mdl = MD.KNNClassifier(k=5)
            else:
                mdl = MD.MLPClassifier(hidden=(128, 64), epochs=300, patience=25, seed=seed)
            mdl.fit(pca.transform(X[tr]), y[tr])
            pred = mdl.predict(pca.transform(X[te]))
            rep = M.classification_report(y[te], pred)
            accs.append(rep["accuracy"]); f1s.append(rep["macro_f1"])
        rows.append({"scheme": "pca20", "model": model_name, "n_features": 20,
                     "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
                     "macro_f1_mean": float(np.mean(f1s)), "elapsed_s": round(time.time() - t0, 1)})
    return rows


def dim_curve(X, y, groups, ks=(5, 10, 20, 30, 50, 104), n_splits=5, seed=0):
    """特征数-精度曲线：每折只用训练折做 Fisher 排序取 top-k，再看 CV 精度。"""
    folds = M.cv_group_split(groups, n_splits=n_splits, seed=seed)
    rows = []
    for k in ks:
        k = int(min(k, X.shape[1]))
        for model_name in ("knn", "mlp"):
            accs, f1s = [], []
            t0 = time.time()
            for tr, te in folds:
                mask = SEL.rank_topk(SEL.fisher_score(X[tr], y[tr]), k)
                if model_name == "knn":
                    mdl = MD.KNNClassifier(k=5)
                else:
                    mdl = MD.MLPClassifier(hidden=(128, 64), epochs=300, patience=25, seed=seed)
                mdl.fit(X[tr][:, mask], y[tr])
                rep = M.classification_report(y[te], mdl.predict(X[te][:, mask]))
                accs.append(rep["accuracy"]); f1s.append(rep["macro_f1"])
            rows.append({"k": k, "model": model_name,
                         "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
                         "macro_f1_mean": float(np.mean(f1s)),
                         "elapsed_s": round(time.time() - t0, 1)})
            print(f"[维度] {model_name:4s} k={k:>3d} acc={np.mean(accs):.3f}+-{np.std(accs):.3f} "
                  f"F1={np.mean(f1s):.3f}")
    return rows


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    t_all = time.time()
    d = ST.load_dataset(FEAT_NPZ)
    X, y, groups = d["X"], d["y"], d["group"]
    names = d["feat_names"]
    print("=" * 78)
    print(f"s07 特征选择 + 降维   X={X.shape}  类别={len(set(y.tolist()))}  分组={len(set(groups.tolist()))}")
    print("=" * 78)

    # ---------------- 1) 选择分析（全量数据，用于解释与稳定性）
    t0 = time.time()
    sel_res = SEL.select_features(X, y, names, k=30, seeds=(0, 1, 2, 3, 4), rfe_step=8)
    sel_res["elapsed_s"] = round(time.time() - t0, 1)
    print(f"[选择] 耗时 {sel_res['elapsed_s']}s  summary={sel_res['summary']}")
    print(f"[选择] 稳定性 {sel_res['stability']}")
    sel_path = os.path.join(C.METRIC_ROOT, "steady_selection.json")
    with open(sel_path, "w", encoding="utf-8") as fh:
        json.dump(sel_res, fh, ensure_ascii=False, indent=1)
    print(f"[选择] -> {C.rel(sel_path)}")

    # ---------------- 2) 选择前后精度（训练折内选择，5 折分组 CV）
    t0 = time.time()
    acc_rows = cv_selection_accuracy(X, y, groups, k=30, n_splits=5, seed=0)
    acc_json = {"protocol": "5 折分组 CV（group=片段），选择/降维只在训练折内拟合",
                "k": 30, "rows": acc_rows, "elapsed_s": round(time.time() - t0, 1)}
    with open(os.path.join(C.METRIC_ROOT, "steady_selection_accuracy.json"), "w",
              encoding="utf-8") as fh:
        json.dump(acc_json, fh, ensure_ascii=False, indent=1)
    for r in acc_rows:
        print(f"[精度] {r['model']:4s} {r['scheme']:14s} dim={r['n_features']:>3d} "
              f"acc={r['acc_mean']:.3f}+-{r['acc_std']:.3f} F1={r['macro_f1_mean']:.3f}")
    print(f"[精度] 耗时 {acc_json['elapsed_s']}s")

    # ---------------- 2b) 特征数-精度曲线
    t0 = time.time()
    dc_rows = dim_curve(X, y, groups, ks=(5, 10, 20, 30, 50, 104), n_splits=5, seed=0)
    dc_json = {"protocol": "5 折分组 CV（group=片段），每折训练折内 Fisher 排序取 top-k",
               "rows": dc_rows, "elapsed_s": round(time.time() - t0, 1)}
    with open(os.path.join(C.METRIC_ROOT, "steady_dim_curve.json"), "w",
              encoding="utf-8") as fh:
        json.dump(dc_json, fh, ensure_ascii=False, indent=1)
    print(f"[维度] 曲线耗时 {dc_json['elapsed_s']}s -> steady_dim_curve.json")

    # ---------------- 3) PCA / LDA 降维
    t0 = time.time()
    pca = MD.PCA(n_components=min(60, X.shape[1])).fit(X)
    cum = pca.cumulative_ratio()
    n90 = int(np.searchsorted(cum, 0.90) + 1)
    n95 = int(np.searchsorted(cum, 0.95) + 1)
    n99 = int(np.searchsorted(cum, 0.99) + 1)
    lda = MD.LDA().fit(X, y)
    Zp = pca.transform(X)[:, :2]
    Zl = lda.transform(X)[:, :2]
    dim_json = {
        "pca": {"n_components": int(pca.components_.shape[0]),
                "explained_variance_ratio": [round(float(v), 6)
                                             for v in pca.explained_variance_ratio_],
                "cumulative": [round(float(v), 6) for v in cum],
                "n_for_90": n90, "n_for_95": n95, "n_for_99": n99,
                "ratio_first10": round(float(cum[min(9, cum.size - 1)]), 4)},
        "lda": {"n_components": int(lda.components_.shape[0]),
                "explained_variance_ratio": [round(float(v), 6)
                                             for v in lda.explained_variance_ratio_],
                "cumulative_first2": round(float(lda.explained_variance_ratio_[:2].sum()), 4)},
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(C.METRIC_ROOT, "steady_dimreduce.json"), "w", encoding="utf-8") as fh:
        json.dump(dim_json, fh, ensure_ascii=False, indent=1)
    print(f"[PCA] 90%->{n90}维 95%->{n95}维 99%->{n99}维; 前10维累计 {cum[min(9, cum.size - 1)]:.4f}")
    print(f"[LDA] 判别维度 {lda.components_.shape[0]}, 前2维解释 {dim_json['lda']['cumulative_first2']:.4f}")

    # ---------------- 4) 图
    # Fisher / MI Top20
    fr = sel_res["fisher"]["top"][:20]
    fn = [r["name"] for r in fr][::-1]
    fv = [r["score"] for r in fr][::-1]
    PL.save(PL.bar_plot(fv, labels=fn, title="Fisher 判别比 Top20", xlabel="score",
                        horizontal=True, size=(820, 640)),
            os.path.join(FIG_DIR, "sel_fisher_top20.png"))
    mr = sel_res["mutual_info"]["top"][:20]
    mn = [r["name"] for r in mr][::-1]
    mv = [r["score"] for r in mr][::-1]
    PL.save(PL.bar_plot(mv, labels=mn, title="归一化互信息 Top20", xlabel="MI",
                        horizontal=True, size=(820, 640)),
            os.path.join(FIG_DIR, "sel_mi_top20.png"))
    # 选择方案对比（kNN / MLP 两组）
    schemes = []
    for r in acc_rows:
        if r["scheme"] not in schemes:
            schemes.append(r["scheme"])
    knn_vals = [next(r["acc_mean"] for r in acc_rows
                     if r["scheme"] == s and r["model"] == "knn") for s in schemes]
    mlp_vals = [next(r["acc_mean"] for r in acc_rows
                     if r["scheme"] == s and r["model"] == "mlp") for s in schemes]
    # 用折线图对比两组
    im = PL.line_plot([(np.arange(len(schemes)), knn_vals,
                        {"label": "kNN", "color": (31, 119, 180)}),
                       (np.arange(len(schemes)), mlp_vals,
                        {"label": "MLP", "color": (214, 39, 40)})],
                      title="不同特征选择方案的 5 折分组 CV 精度",
                      xlabel="方案（0=all, 1=fisher, 2=mi, 3=rfe, 4=inter, 5=union, 6=pca20）",
                      ylabel="accuracy", size=(980, 460),
                      ylim=(min(knn_vals + mlp_vals) - 0.05, max(knn_vals + mlp_vals) + 0.05))
    PL.save(im, os.path.join(FIG_DIR, "sel_compare.png"))
    # 特征数-精度曲线
    ks = [r["k"] for r in dc_rows if r["model"] == "knn"]
    kv = [r["acc_mean"] for r in dc_rows if r["model"] == "knn"]
    mv = [r["acc_mean"] for r in dc_rows if r["model"] == "mlp"]
    PL.save(PL.line_plot([(np.arange(len(ks)), kv,
                           {"label": "kNN", "color": (31, 119, 180)}),
                          (np.arange(len(ks)), mv,
                           {"label": "MLP", "color": (214, 39, 40)})],
                         title="特征数-精度曲线（Fisher top-k，5 折分组 CV）",
                         xlabel="特征数 k（0->5, 1->10, 2->20, 3->30, 4->50, 5->104）",
                         ylabel="accuracy", size=(980, 460),
                         ylim=(min(kv + mv) - 0.05, max(kv + mv) + 0.05)),
            os.path.join(FIG_DIR, "sel_dim_curve.png"))

    # PCA 方差曲线
    ks = np.arange(1, pca.explained_variance_ratio_.size + 1)
    PL.save(PL.line_plot([(ks, cum, {"label": "累计解释方差", "color": (44, 160, 44)})],
                         title="PCA 累计解释方差曲线", xlabel="主成分数", ylabel="cumulative ratio",
                         size=(900, 440), ylim=(0, 1.02)),
            os.path.join(FIG_DIR, "pca_variance.png"))
    # 散点
    PL.save(multi_scatter(Zp[:, 0], Zp[:, 1], title="PCA 前两主成分（按类别着色）",
                          xlabel="PC1", ylabel="PC2"),
            os.path.join(FIG_DIR, "pca_scatter.png"))
    PL.save(multi_scatter(Zl[:, 0], Zl[:, 1], title="LDA 前两判别方向（按类别着色）",
                          xlabel="LD1", ylabel="LD2"),
            os.path.join(FIG_DIR, "lda_scatter.png"))
    print("[图] sel_fisher_top20 / sel_mi_top20 / sel_compare / pca_variance / "
          "pca_scatter / lda_scatter 已保存")

    # ---------------- 5) 汇总
    summary = {
        "n_samples": int(X.shape[0]), "n_features": int(X.shape[1]),
        "n_classes": int(len(set(y.tolist()))), "n_groups": int(len(set(groups.tolist()))),
        "selection": {"summary": sel_res["summary"], "stability": sel_res["stability"],
                      "elapsed_s": sel_res["elapsed_s"]},
        "dimreduce": dim_json,
        "selection_accuracy": acc_rows,
        "dim_curve": dc_rows,
        "best_scheme": max(acc_rows, key=lambda r: r["acc_mean"]),
        "total_elapsed_s": round(time.time() - t_all, 1),
    }
    with open(os.path.join(C.METRIC_ROOT, "steady_selection_summary.json"), "w",
              encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print(f"s07 完成，总耗时 {summary['total_elapsed_s']}s")


if __name__ == "__main__":
    main()