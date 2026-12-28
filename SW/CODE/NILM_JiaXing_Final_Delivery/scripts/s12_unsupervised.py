# -*- coding: utf-8 -*-
"""s12: 无监督聚类（KMeans/GMM/层次）+ 半监督（self-training/伪标签/标签传播）。

数据：优先复用 T2 稳态特征库 outputs/cache/t2/steady_feats.npz
      （X 104 维 / 2133 样本 / 21 类 / 121 片段组）；
      不存在时用本脚本内置的 30 维稳态特征兜底（单负载 25 片段 + 多负载单设备片段）。

产出
----
outputs/metrics/unsup_cluster.json   聚类结果（选 k 曲线、纯度/ARI/NMI、簇-类对应表）
outputs/metrics/unsup_semi.json      半监督标签效率曲线
outputs/figures/t5/cluster_*.png     聚类图
outputs/figures/t5/semi_*.png        半监督图

运行
----
& $py -X utf8 scripts/s12_unsupervised.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE = os.path.dirname(_HERE)
if _CODE not in sys.path:
    sys.path.insert(0, _CODE)

from nilm_jx import config as C
from nilm_jx.models import cluster as CL
from nilm_jx.models import semi_supervised as SS
from nilm_jx.utils import plot as PL

OUT_METRIC = os.path.join(C.METRIC_ROOT, "unsup_cluster.json")
OUT_SEMI = os.path.join(C.METRIC_ROOT, "unsup_semi.json")
FIG = os.path.join(C.FIG_ROOT, "t5")
T2_FEATS = os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz")
T5_CACHE = os.path.join(C.CACHE_ROOT, "t5")
os.makedirs(FIG, exist_ok=True)
os.makedirs(T5_CACHE, exist_ok=True)

CFG = {
    "ks": [5, 8, 10, 12, 15, 18, 20, 21, 25, 30],
    "methods": ["kmeans", "gmm", "hier"],
    "pca_dims": 20,
    "silhouette_sample": 600,
    "ks_upper": [35, 40, 50],
    "semi_ratios": [0.05, 0.1, 0.2, 0.3, 0.5, 1.0],
    "semi_ratios_grouped": [0.05, 0.1, 0.2, 1.0],
    "semi_seeds": [0, 1, 2],
    "semi_test_ratio": 0.35,
    "semi_conf_thr": 0.9,
    "semi_clf": "softmax",
}


# ============================================================ 数据

def load_feature_bank(verbose=True):
    """优先 T2 特征库，否则现场构建 30 维兜底特征。返回 dict。"""
    if os.path.exists(T2_FEATS):
        z = np.load(T2_FEATS, allow_pickle=True)
        d = {k: z[k] for k in z.keys()}
        d["source_file"] = T2_FEATS
        if verbose:
            print(f"[data] 复用 T2 特征库 {C.rel(T2_FEATS)}")
            print(f"        X={d['X'].shape}, classes={len(set(d['y'].tolist()))}, "
                  f"groups={len(set(d['group'].tolist()))}")
        return d
    if verbose:
        print("[data] T2 特征库不存在，构建 30 维兜底稳态特征 ...")
    return build_fallback_features(verbose=verbose)


def build_fallback_features(verbose=True):
    """兜底：单负载片段 + 多负载单设备片段，各切非重叠 2 s 窗提 30 维稳态特征。"""
    from nilm_jx.io import loader as L
    from nilm_jx.utils import signal as SIG

    win = 2 * C.FS
    rows_X, rows_y, rows_g = [], [], []
    task = []
    for seg in L.list_single_load_segments():
        task.append((seg["path"], seg["cls"], seg["channel"], f"single:{seg['label']}"))
    for seg in L.list_multiload_split_segments():
        lab = seg["label"]
        if "+" in lab or "~" in lab:
            continue
        cls = C.SINGLE_LOAD_CLASSES.get(lab, lab)
        task.append((seg["path"], cls, seg["channel"], f"split:{seg['session']}/{seg['stem']}"))
    for path, cls, ch, gid in task:
        d = L.load_npz(path, keys=[f"MCB{ch}_V", f"MCB{ch}_I"])
        v = d.get(f"MCB{ch}_V")
        i = d.get(f"MCB{ch}_I")
        if v is None or i is None or v.size < win:
            continue
        n = (v.size // win)
        # 只保留"设备在运行"的窗：窗功率 > max(5W, 0.2*片段 p90)
        for k in range(n):
            sl = slice(k * win, (k + 1) * win)
            vv, ii = v[sl], i[sl]
            if not np.isfinite(vv).all() or np.sqrt(np.mean(vv ** 2)) < 20:
                continue
            feats = _window30(vv, ii, SIG)
            if feats is None:
                continue
            rows_X.append(feats)
            rows_y.append(cls)
            rows_g.append(gid)
    X = np.asarray(rows_X, np.float64)
    y = np.asarray(rows_y, dtype=object)
    group = np.asarray(rows_g, dtype=object)
    # 运行态门限：按类内窗功率分位数剔除关机窗
    p_w = X[:, 0].copy()
    keep = np.zeros(X.shape[0], bool)
    for c in set(y.tolist()):
        m = y == c
        thr = max(5.0, 0.25 * np.percentile(p_w[m], 90))
        keep |= m & (p_w >= thr)
    X, y, group = X[keep], y[keep], group[keep]
    if verbose:
        print(f"        兜底特征库 X={X.shape}, classes={len(set(y.tolist()))}, "
              f"groups={len(set(group.tolist()))}")
    names = _feature_names30()
    np.savez_compressed(os.path.join(T5_CACHE, "fallback_steady_feats.npz"),
                        X=X, y=y, group=group, feat_names=np.array(names, dtype=object))
    return {"X": X, "y": y, "group": group, "feat_names": np.array(names, dtype=object),
            "source": np.array(["fallback"] * X.shape[0]), "p_w": p_w[keep],
            "source_file": "fallback"}


def _feature_names30():
    n = ["P", "Q", "S", "PF", "I_rms", "V_rms"]
    n += [f"h{k}_ratio" for k in range(2, 11)]
    n += ["thd_i", "thd_v", "crest_i", "form_i", "h1_rms"]
    n += [f"w_d{k}" for k in range(1, 7)]
    n += ["sc_centroid", "sc_flat", "sc_rolloff", "env_cv", "q_over_p", "p_rel_std"]
    return n[:30]


def _window30(v, i, SIG):
    """单个稳态窗的 30 维稳态特征（兜底实现）。"""
    try:
        amps_i, _ph, _hz = SIG.harmonic_phasors(i, C.FS, C.F_MAINS, n_harm=10)
        amps_v, _phv, _ = SIG.harmonic_phasors(v, C.FS, C.F_MAINS, n_harm=10)
        P, Q, S = SIG.power_dq(v, i)
        ir = SIG.rms(i)
        vr = SIG.rms(v)
        pf = P / S if S > 1e-9 else 0.0
        h = np.where(amps_i[0] > 1e-9, amps_i / amps_i[0], 0.0)
        thd_i = SIG.thd(amps_i)
        thd_v = SIG.thd(amps_v)
        ipk = float(np.max(np.abs(i)))
        crest = ipk / (ir + 1e-9)
        form = ir / (np.mean(np.abs(i)) + 1e-9)
        wbands, _ = SIG.wavelet_energy(i, level=5)
        freqs, amp = SIG.spectrum(i, C.FS)
        sh = SIG.spectral_shape(amp, freqs)
        env = SIG.env_stats(i)
        psub = np.array([np.mean(v[k:k + C.SPC] * i[k:k + C.SPC])
                         for k in range(0, max(1, v.size - C.SPC), C.SPC)])
        p_std = float(np.std(psub) / (abs(np.mean(psub)) + 1e-9)) if psub.size else 0.0
        f = np.array([np.log1p(abs(P)), abs(Q), abs(S), pf, ir, vr,
                      *h[1:10], thd_i, thd_v, crest, form, amps_i[0],
                      *wbands, sh["sc_centroid"], sh["sc_flat"], sh["sc_rolloff"],
                      env["env_cv"], Q / (abs(P) + 1e-9), p_std], dtype=np.float64)
        if f.size < 30 or not np.isfinite(f).all():
            return None
        return f[:30]
    except Exception:  # noqa: BLE001
        return None


# ============================================================ 预处理

def preprocess(X, pca_dims=None, verbose=True):
    """清洗 + 标准化 +（可选）PCA。返回 dict(Xz, Xp, evr, mean, std)。"""
    X = np.asarray(X, dtype=np.float64)
    X = np.where(np.isfinite(X), X, 0.0)
    Xz, mean, std = CL.standardize(X)
    out = {"Xz": Xz, "mean": mean, "std": std, "evr": None, "Xp": None}
    if pca_dims:
        kk = int(min(pca_dims, Xz.shape[1], Xz.shape[0] - 1))
        scores, comps, evr = CL.pca(Xz, n_comp=kk)
        out.update({"Xp": scores, "components": comps, "evr": evr,
                    "evr_cum": float(np.cumsum(evr)[-1])})
        if verbose:
            print(f"[prep] PCA {kk} 维，累计解释方差 {out['evr_cum']*100:.1f}%")
    return out


# ============================================================ 聚类实验

def run_cluster_suite(tag, X, y, groups, ks, methods, seed=0, pca_dims=None, verbose=True):
    """一套聚类实验：多方法 × 多 k，返回 rows + 每个 k 的簇标签（用于图表）。"""
    prep = preprocess(X, pca_dims=pca_dims, verbose=verbose)
    Xz = prep["Xp"] if prep["Xp"] is not None else prep["Xz"]
    t0 = time.perf_counter()
    rows = CL.scan_k(Xz, ks, methods=tuple(methods), seed=seed,
                     silhouette_sample=CFG["silhouette_sample"], y_true=y)
    dt = time.perf_counter() - t0
    if verbose:
        print(f"[cluster:{tag}] {len(rows)} 组配置，用时 {dt:.1f}s")
    return {"tag": tag, "rows": rows, "prep": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                               for k, v in prep.items() if k != "components"},
            "X_use": Xz, "y": y, "groups": groups, "n_samples": int(X.shape[0]),
            "n_features_used": int(Xz.shape[1]), "scan_time_s": dt}


def summarize_cluster(res, tag="full"):
    """选最优 k + 簇-类对应表 + 纯度分解。"""
    rows = res["rows"]
    X = res["X_use"]
    y = res["y"]
    out = {"tag": tag, "n_samples": res["n_samples"],
           "n_features_used": res["n_features_used"],
           "n_classes": int(len(set(y.tolist()))),
           "ks": sorted({r["k"] for r in rows}),
           "scan_time_s": res["scan_time_s"],
           "rows": rows}
    # 内部指标选 k
    out["best_by_silhouette"] = {}
    out["best_by_ch"] = {}
    for m in sorted({r["method"] for r in rows}):
        b = CL.best_k_by(rows, "silhouette", method=m)
        if b:
            out["best_by_silhouette"][m] = {"k": b["k"], "silhouette": b["silhouette"],
                                            "ari": b.get("ari"), "purity": b.get("purity"),
                                            "nmi": b.get("nmi")}
        b2 = CL.best_k_by(rows, "calinski_harabasz", method=m)
        if b2:
            out["best_by_ch"][m] = {"k": b2["k"], "calinski_harabasz": b2["calinski_harabasz"]}
    # 各方法在"有真值"指标上的最优 k
    out["best_by_ari"] = {}
    out["best_by_purity"] = {}
    for m in sorted({r["method"] for r in rows}):
        ra = [r for r in rows if r["method"] == m and r.get("ari") is not None]
        if ra:
            b = sorted(ra, key=lambda r: -r["ari"])[0]
            out["best_by_ari"][m] = {"k": b["k"], "ari": b["ari"], "nmi": b["nmi"],
                                     "purity": b["purity"]}
        rp = [r for r in rows if r["method"] == m and r.get("purity") is not None]
        if rp:
            b = sorted(rp, key=lambda r: -r["purity"])[0]
            out["best_by_purity"][m] = {"k": b["k"], "purity": b["purity"],
                                        "ari": b["ari"]}
    # 最优纯度（oracle，用真实标签挑）—— 作为算法上限参考
    cand_p = [r for r in rows if r.get("purity") is not None]
    best_p = sorted(cand_p, key=lambda r: -r["purity"])[0]
    out["best_oracle_purity"] = {k: best_p[k] for k in
                                 ("k", "method", "purity", "ari", "nmi", "silhouette")}
    # 簇-类对应表：用"最优纯度的 kmeans"重训一次拿标签
    k_best = int(best_p["k"]) if best_p["method"] == "kmeans" else int(best_p["k"])
    km = CL.kmeans(X, k_best, n_init=10, seed=0)
    out["cluster_class_table"] = CL.cluster_class_table(y, km["labels"])
    classes_sorted = sorted(set(y.tolist()))
    out["contingency"] = {
        "class_order": classes_sorted,
        "cluster_order": sorted(set(km["labels"].tolist())),
        "matrix": CL._contingency(y, km["labels"]).tolist(),
    }
    out["final_metrics"] = {"k": k_best,
                            "ari": CL.ari(y, km["labels"]),
                            "nmi": CL.nmi(y, km["labels"]),
                            "purity": CL.purity(y, km["labels"]),
                            "silhouette": CL.silhouette(X, km["labels"],
                                                        sample_size=CFG["silhouette_sample"]),
                            "cluster_sizes": np.bincount(km["labels"]).tolist()}
    out["_labels"] = km["labels"].tolist()
    out["_centers"] = km["centers"].tolist()
    return out


def label_group_note(y, groups):
    """数据说明：类别数、组数、单组类数量。"""
    import collections
    cnt = collections.Counter(y.tolist())
    gset = collections.defaultdict(set)
    for c, g in zip(y, groups):
        gset[c].add(g)
    return {"n_classes": len(cnt), "n_groups": len(set(groups.tolist())),
            "class_counts": dict(cnt),
            "groups_per_class": {k: len(v) for k, v in gset.items()},
            "single_group_classes": [k for k, v in gset.items() if len(v) == 1]}


# ============================================================ 半监督实验

def run_semi(X, y, groups, verbose=True):
    """半监督标签效率曲线 + 分组协议说明。"""
    X = np.asarray(X, np.float64)
    y = np.asarray(y)
    res = SS.label_efficiency_experiment(
        X, y, ratios=tuple(CFG["semi_ratios"]),
        methods=("supervised", "self_training", "pseudo_label",
                 "lp_transductive", "lp_then_softmax", "all_labels"),
        clf_name=CFG["semi_clf"], test_ratio=CFG["semi_test_ratio"],
        seeds=tuple(CFG["semi_seeds"]), conf_thr=CFG["semi_conf_thr"], verbose=verbose)
    # 严格分组协议（防同片段泄漏）——只跑少量方法/比例做对照
    if verbose:
        print("[semi] 严格分组协议（group_holdout）...")
    res_grp = SS.label_efficiency_experiment(
        X, y, ratios=tuple(CFG["semi_ratios_grouped"]),
        methods=("supervised", "self_training", "pseudo_label", "all_labels"),
        clf_name=CFG["semi_clf"], test_ratio=CFG["semi_test_ratio"],
        seeds=tuple(CFG["semi_seeds"]), conf_thr=CFG["semi_conf_thr"],
        verbose=verbose, groups=groups)
    res["group_protocol"] = {"rows": res_grp["rows"], "meta": res_grp["meta"],
                             "curve": semi_curve_table(res_grp)}
    if verbose:
        print("[semi] 完成", len(res["rows"]), "条记录（分组协议", len(res_grp["rows"]), "条）")
    return res


def semi_curve_table(res):
    """把 rows 聚成 {method: {ratio: (acc_mean, acc_std, n_labeled, n_pseudo)}}。"""
    import collections
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    meta = {}
    for r in res["rows"]:
        agg[r["method"]][r["ratio"]].append(r)
    out = {}
    for m, per_ratio in agg.items():
        out[m] = {}
        for ratio, rs in sorted(per_ratio.items()):
            accs = np.array([r["acc"] for r in rs], float)
            f1s = np.array([r["macro_f1"] for r in rs], float)
            out[m][f"{ratio:g}"] = {
                "acc_mean": float(accs.mean()), "acc_std": float(accs.std()),
                "macro_f1_mean": float(f1s.mean()),
                "n_labeled_mean": float(np.mean([r["n_labeled"] for r in rs])),
                "n_pseudo_mean": float(np.mean([r.get("n_pseudo", 0) for r in rs])),
                "eval_on": rs[0]["eval_on"],
                "n_runs": len(rs),
            }
    return out


# ============================================================ 绘图辅助

def categorical_scatter(x, y, cats, title="", xlabel="", ylabel="", size=(760, 600), radius=2):
    """按类别着色的散点图（plot.py 只有单色 scatter，这里补一个多色版本）。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    cats = np.asarray(cats)
    uniq = sorted(set(cats.tolist()))
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    ml, mt, mr, mb = 80, 56, 24, 70
    box = (ml, mt, size[0] - mr, size[1] - mb)
    xlim = (float(x.min()), float(x.max()))
    ylim = (float(y.min()), float(y.max()))
    if xlim[1] == xlim[0]:
        xlim = (xlim[0] - 1, xlim[1] + 1)
    if ylim[1] == ylim[0]:
        ylim = (ylim[0] - 1, ylim[1] + 1)
    padx = (xlim[1] - xlim[0]) * 0.03 + 1e-9
    pady = (ylim[1] - ylim[0]) * 0.03 + 1e-9
    xlim = (xlim[0] - padx, xlim[1] + padx)
    ylim = (ylim[0] - pady, ylim[1] + pady)
    ax = PL.Axes(d, box, xlim, ylim)
    PL._draw_axes(d, ax, xlabel, ylabel, title)
    px, py = ax.px(x, y)
    for i, c in enumerate(cats):
        col = PL.PALETTE[uniq.index(c) % len(PL.PALETTE)]
        d.ellipse([px[i] - radius, py[i] - radius, px[i] + radius, py[i] + radius], fill=col)
    # 图例（两列）
    f = PL.get_font(11)
    ncol = 2
    for i, c in enumerate(uniq):
        col = PL.PALETTE[i % len(PL.PALETTE)]
        lx = box[0] + (i % ncol) * 260
        ly = box[3] + 26 + (i // ncol) * 16
        d.rectangle([lx, ly + 2, lx + 9, ly + 11], fill=col)
        d.text((lx + 13, ly), str(c), font=f, fill=(0, 0, 0))
    return img


def fig_k_selection(res, path, title="聚类数选择"):
    """silhouette / CH / ARI 三条选 k 曲线（每种方法一列）。"""
    rows = res["rows"]
    methods = sorted({r["method"] for r in rows})
    imgs = []
    for metric, ylab in (("silhouette", "silhouette ↑"), ("calinski_harabasz", "CH ↑"),
                         ("ari", "ARI vs 真值 ↑"), ("purity", "purity vs 真值 ↑")):
        series = []
        for m in methods:
            rs = [r for r in rows if r["method"] == m and r.get(metric) is not None]
            rs.sort(key=lambda r: r["k"])
            if rs:
                series.append(([r["k"] for r in rs], [r[metric] for r in rs],
                               {"label": m}))
        if series:
            imgs.append(PL.line_plot(series, title=f"{title} - {metric}", xlabel="k",
                                     ylabel=ylab, size=(620, 380)))
    return PL.grid(imgs, cols=min(3, len(imgs)))


def fig_dendrogram(res, path, title="层次聚类合并距离"):
    """层次聚类 merge distance 随合并序号的变化（类肘部图）。"""
    X = res["X_use"]
    n = X.shape[0]
    r = CL.agglomerative(X, 2, linkage="ward", seed=0)
    md = np.asarray(r["merge_dist"], float)
    # 截断前段（压缩最相似的合并）便于观察
    step = max(1, md.size // 1500)
    xs = np.arange(md.size)[::step]
    return PL.line_plot((xs, md[::step], {"label": "merge distance"}),
                        title=title, xlabel="合并序号", ylabel="合并距离", size=(760, 380))


def fig_cluster_scatter(res, summary, path):
    """PCA 二维：真实类（左）vs 聚类结果（右）。"""
    X = res["X_use"]
    y = res["y"]
    scores, comps, evr = CL.pca(X, n_comp=2)
    lab = np.asarray(summary["_labels"])
    left = categorical_scatter(scores[:, 0], scores[:, 1], y,
                               title=f"真实类别（PC1 {evr[0]*100:.0f}% / PC2 {evr[1]*100:.0f}%）",
                               xlabel="PC1", ylabel="PC2", size=(820, 640))
    right = categorical_scatter(scores[:, 0], scores[:, 1],
                                np.array([f"C{v}" for v in lab]),
                                title=f"KMeans 聚类结果 k={summary['final_metrics']['k']}"
                                      f"（purity={summary['final_metrics']['purity']:.3f}）",
                                xlabel="PC1", ylabel="PC2", size=(820, 640))
    return PL.grid([left, right], cols=2)


def fig_contingency(summary, y):
    """簇-类列联表热力图。"""
    classes = sorted(set(y.tolist()))
    clusters = [r["cluster"] for r in summary["cluster_class_table"]]
    rows = summary["cluster_class_table"]
    mat = np.zeros((len(rows), len(classes)))
    full = CL._contingency(y, np.asarray(summary["_labels"]))
    # full 行=真实类（排序同 classes），列=簇编号排序
    cl_sorted = sorted(set(summary["_labels"]))
    for i, r in enumerate(rows):
        j = cl_sorted.index(r["cluster"])
        mat[i, :] = full[:, j]
    return PL.heatmap(mat, title=f"簇-类列联表（k={summary['final_metrics']['k']}）",
                      xlabel="真实类别", ylabel="簇（按样本数排序）",
                      xticklabels=classes, yticklabels=[f"C{r['cluster']}" for r in rows],
                      size=(980, 620))


def fig_semi(agg, path, title="半监督标签效率曲线"):
    """精度 vs 标签比例。"""
    methods = list(agg.keys())
    xs = None
    series = []
    for m in methods:
        pts = sorted((float(k), v["acc_mean"], v["acc_std"]) for k, v in agg[m].items()
                     if np.isfinite(v["acc_mean"]))
        if not pts:
            continue
        xs = [p[0] * 100 for p in pts]
        series.append((xs, [p[1] for p in pts], {"label": m}))
    return PL.line_plot(series, title=title, xlabel="每类标签比例 (%)",
                        ylabel="测试准确率", size=(900, 480))


def fig_semi_pseudo(agg, path, title="伪标签/传播新增样本数"):
    xs = None
    series = []
    for m in ("self_training", "pseudo_label", "lp_then_softmax"):
        if m not in agg:
            continue
        pts = sorted((float(k), v["n_pseudo_mean"]) for k, v in agg[m].items())
        xs = [p[0] * 100 for p in pts]
        series.append((xs, [p[1] for p in pts], {"label": m}))
    if not series:
        return None
    return PL.line_plot(series, title=title, xlabel="每类标签比例 (%)",
                        ylabel="伪标签样本数", size=(900, 440))


# ============================================================ 主流程

def main():
    t_all = time.perf_counter()
    print("=" * 78)
    print("s12: 无监督聚类 + 半监督学习")
    print("=" * 78)
    bank = load_feature_bank()
    X = np.asarray(bank["X"], np.float64)
    y = np.asarray(bank["y"])
    groups = np.asarray(bank["group"])
    meta = label_group_note(y, groups)
    print(f"[data] 样本 {X.shape[0]}，特征 {X.shape[1]}，类别 {meta['n_classes']}，"
          f"片段组 {meta['n_groups']}；单组类 {len(meta['single_group_classes'])} 个")

    datasets = {"all": (X, y, groups)}
    src = np.asarray(bank.get("source", np.array(["?"] * y.size)))
    if (src == "single").sum() > 50:
        m = src == "single"
        datasets["single_only"] = (X[m], y[m], groups[m])
        print(f"[data] 子集 single_only: {m.sum()} 样本 / "
              f"{len(set(y[m].tolist()))} 类")

    cluster_out = {"meta": {"cfg": CFG, "data": meta,
                            "feature_bank": bank.get("source_file"),
                            "n_features": int(X.shape[1])}, "datasets": {}}
    figs = []
    for tag, (Xs, ys, gs) in datasets.items():
        print(f"\n--- 聚类数据集 [{tag}] ---")
        # (a) 原始 104 维标准化空间
        res_raw = run_cluster_suite(tag + "/raw", Xs, ys, gs, CFG["ks"], CFG["methods"],
                                    pca_dims=None)
        # k 上限扫描（kmeans/hier，k>30 时 GMM 的 O(k·n·d) 成本已不划算）
        t_up = time.perf_counter()
        up_rows = CL.scan_k(res_raw["X_use"], CFG["ks_upper"], methods=("kmeans", "hier"),
                            seed=0, silhouette_sample=CFG["silhouette_sample"], y_true=ys)
        res_raw["rows"].extend(up_rows)
        res_raw["scan_time_s"] += time.perf_counter() - t_up
        sum_raw = summarize_cluster(res_raw, tag + "/raw")
        # (b) PCA 降维空间（工程推荐配置）
        res_pca = run_cluster_suite(tag + "/pca", Xs, ys, gs, CFG["ks"], CFG["methods"],
                                    pca_dims=CFG["pca_dims"])
        t_up = time.perf_counter()
        up_rows = CL.scan_k(res_pca["X_use"], CFG["ks_upper"], methods=("kmeans", "hier"),
                            seed=0, silhouette_sample=CFG["silhouette_sample"], y_true=ys)
        res_pca["rows"].extend(up_rows)
        res_pca["scan_time_s"] += time.perf_counter() - t_up
        sum_pca = summarize_cluster(res_pca, tag + "/pca")
        cluster_out["datasets"][tag] = {
            "raw": {k: sum_raw[k] for k in sum_raw if not k.startswith("_")},
            "pca": {k: sum_pca[k] for k in sum_pca if not k.startswith("_")},
        }
        print(f"[{tag}/raw] 最优纯度 k={sum_raw['best_oracle_purity']['k']} "
              f"purity={sum_raw['best_oracle_purity']['purity']:.3f} "
              f"ARI={sum_raw['best_oracle_purity']['ari']:.3f} "
              f"NMI={sum_raw['best_oracle_purity']['nmi']:.3f}")
        print(f"[{tag}/pca] 最优纯度 k={sum_pca['best_oracle_purity']['k']} "
              f"purity={sum_pca['best_oracle_purity']['purity']:.3f} "
              f"ARI={sum_pca['best_oracle_purity']['ari']:.3f}")
        print("[{}] 内部指标选 k: ".format(tag) +
              ", ".join(f"{m}→k={v['k']}(sil={v['silhouette']:.3f})"
                        for m, v in sum_raw["best_by_silhouette"].items()))
        if tag == "all":
            figs.append(PL.save(fig_k_selection(res_raw, None,
                                                title="原始标准化空间 k 选择"),
                                os.path.join(FIG, "cluster_k_selection_raw.png")))
            figs.append(PL.save(fig_k_selection(res_pca, None,
                                                title="PCA-20 空间 k 选择"),
                                os.path.join(FIG, "cluster_k_selection_pca.png")))
            figs.append(PL.save(fig_cluster_scatter(res_pca, sum_pca, None),
                                os.path.join(FIG, "cluster_pca_scatter.png")))
            figs.append(PL.save(fig_contingency(sum_pca, ys),
                                os.path.join(FIG, "cluster_contingency.png")))
            try:
                figs.append(PL.save(fig_dendrogram(res_pca, None),
                                    os.path.join(FIG, "cluster_hier_merge.png")))
            except Exception as e:  # noqa: BLE001
                print("[warn] 层次聚类图失败:", e)

    # 半监督
    print("\n--- 半监督标签效率曲线 ---")
    semi_res = run_semi(X, y, groups, verbose=True)
    agg = semi_curve_table(semi_res)
    for m, per in agg.items():
        line = ", ".join(f"{k}:{v['acc_mean']:.3f}" for k, v in sorted(
            per.items(), key=lambda kv: float(kv[0])))
        print(f"  {m:<18} {line}")
    figs.append(PL.save(fig_semi(agg, None), os.path.join(FIG, "semi_label_efficiency.png")))
    im = fig_semi_pseudo(agg, None)
    if im is not None:
        figs.append(PL.save(im, os.path.join(FIG, "semi_pseudo_count.png")))
    semi_out = {"meta": semi_res["meta"], "curve": agg,
                "rows": semi_res["rows"],
                "group_protocol": semi_res.get("group_protocol"),
                "data": meta}
    semi_out["summary"] = _semi_summary(agg)
    if semi_res.get("group_protocol"):
        semi_out["group_protocol_summary"] = _semi_summary(semi_res["group_protocol"]["curve"])

    cluster_out["meta"]["elapsed_s"] = time.perf_counter() - t_all
    from nilm_jx.evaluate import resource as R
    R.save_json(cluster_out, OUT_METRIC)
    R.save_json(semi_out, OUT_SEMI)
    print(f"\n[out] {C.rel(OUT_METRIC)}")
    print(f"[out] {C.rel(OUT_SEMI)}")
    print(f"[out] 图 x{len(figs)} -> {C.rel(FIG)}")
    print(f"总用时 {time.perf_counter() - t_all:.1f}s")


def _semi_summary(agg):
    """半监督关键结论：各比例下最优方法、相对全监督的差距。"""
    out = {}
    ratios = sorted({float(k) for v in agg.values() for k in v})
    for r in ratios:
        key = f"{r:g}"
        cand = [(m, v[key]["acc_mean"]) for m, v in agg.items() if key in v]
        if not cand:
            continue
        cand.sort(key=lambda t: -t[1])
        out[key] = {"best_method": cand[0][0], "best_acc": cand[0][1],
                    "per_method": {m: a for m, a in cand}}
    full = out.get("1", {})
    out["gain_vs_supervised"] = {}
    for r in ratios:
        key = f"{r:g}"
        if key in out and "supervised" in out[key]["per_method"]:
            base = out[key]["per_method"]["supervised"]
            best_m, best_a = out[key]["best_method"], out[key]["best_acc"]
            out["gain_vs_supervised"][key] = {"delta": best_a - base, "best": best_m}
    return out


# ============================================================ 阶段 2：补充分析

COARSE_GROUPS = {
    "纯阻性": ["烧水壶", "烤箱", "空气炸锅", "电取暖器"],
    "阻性-控温": ["电饭煲", "电压力锅"],
    "电机类": ["吸尘器", "电风扇", "水泵", "跑步机", "抽油烟机", "洗衣机", "洗碗机", "烘干机"],
    "压缩机": ["空调", "冰箱"],
    "电力电子": ["电磁炉", "微波炉"],
    "小功率电子/照明": ["LED照明", "电视"],
}


def coarse_label(c):
    for g, members in COARSE_GROUPS.items():
        if c in members:
            return g
    return "其他"


def fig_k_curve(rows, path, k_mark=21, title="聚类质量随簇数 k 变化"):
    """purity / ARI / NMI vs k（k=2..25），k=k_mark 处画竖线标注。"""
    imgs = []
    for metric, ylab in (("purity", "purity ↑（簇内多数类占比）"),
                         ("ari", "ARI ↑（调整兰德指数）"),
                         ("nmi", "NMI ↑（归一化互信息）")):
        rs = sorted([r for r in rows if r.get(metric) is not None], key=lambda r: r["k"])
        xs = [r["k"] for r in rs]
        ys = [r[metric] for r in rs]
        ymin, ymax = min(ys), max(ys)
        series = [(xs, ys, {"label": "kmeans"}),
                  ([k_mark, k_mark], [ymin, ymax], {"label": f"k={k_mark}（真实类数）",
                                                    "dash": True, "width": 1})]
        imgs.append(PL.line_plot(series, title=f"{title} - {metric}", xlabel="簇数 k",
                                 ylabel=ylab, size=(680, 400)))
    return PL.grid(imgs, cols=min(3, len(imgs)))


def stage2():
    """补充：k=2..25 密集曲线（k=21 标注）、粗粒度物理分组解读、分组协议的半监督曲线。"""
    from nilm_jx.evaluate import resource as R
    t_all = time.perf_counter()
    print("=" * 78)
    print("s12 stage2: 补充分析（k 密集曲线 / 粗粒度分组 / 分组协议半监督）")
    print("=" * 78)
    bank = load_feature_bank()
    X = np.asarray(bank["X"], np.float64)
    y = np.asarray(bank["y"])
    groups = np.asarray(bank["group"])
    X = np.where(np.isfinite(X), X, 0.0)
    figs = []

    # ---------- (1) k=2..25 密集扫描
    ks_dense = list(range(2, 26))
    prep_raw = preprocess(X, pca_dims=None, verbose=False)
    rows_raw = CL.scan_k(prep_raw["Xz"], ks_dense, methods=("kmeans",), seed=0,
                         silhouette_sample=CFG["silhouette_sample"], y_true=y)
    prep_pca = preprocess(X, pca_dims=CFG["pca_dims"], verbose=False)
    rows_pca = CL.scan_k(prep_pca["Xp"], ks_dense, methods=("kmeans",), seed=0,
                         silhouette_sample=CFG["silhouette_sample"], y_true=y)
    print(f"[stage2] k=2..25 密集扫描完成（raw {len(rows_raw)} 行 / pca {len(rows_pca)} 行）")
    # k=21 处的指标
    def at_k(rows, k):
        r = [x for x in rows if x["k"] == k]
        return r[0] if r else None
    k21 = {"raw": at_k(rows_raw, 21), "pca": at_k(rows_pca, 21)}
    print(f"[stage2] k=21: raw purity={k21['raw']['purity']:.3f} ARI={k21['raw']['ari']:.3f} "
          f"NMI={k21['raw']['nmi']:.3f}；pca purity={k21['pca']['purity']:.3f} "
          f"ARI={k21['pca']['ari']:.3f}")
    figs.append(PL.save(fig_k_curve(rows_raw, None), os.path.join(FIG, "cluster_k_curve.png")))

    out_c = {}
    pj = os.path.join(C.METRIC_ROOT, "unsup_cluster.json")
    if os.path.exists(pj):
        with open(pj, encoding="utf-8") as fh:
            out_c = json.load(fh)
    ds = out_c.setdefault("datasets", {}).setdefault("all", {})
    ds["dense_k"] = {"ks": ks_dense, "raw": rows_raw, "pca": rows_pca, "k21": k21,
                     "note": "kmeans 单方法密扫，用于画 k=2..25 曲线并在 k=21 处标注"}

    # ---------- (2) 粗粒度物理分组（k=4/5/6）
    y_group = np.array([coarse_label(c) for c in y])
    coarse = {}
    for k in (4, 5, 6):
        km = CL.kmeans(prep_raw["Xz"], k, n_init=10, seed=0)
        lab = km["labels"]
        coarse[str(k)] = {
            "purity_fine": CL.purity(y, lab), "ari_fine": CL.ari(y, lab),
            "nmi_fine": CL.nmi(y, lab),
            "purity_group": CL.purity(y_group, lab), "ari_group": CL.ari(y_group, lab),
            "nmi_group": CL.nmi(y_group, lab),
            "cluster_group_table": CL.cluster_class_table(y_group, lab),
            "cluster_fine_table": CL.cluster_class_table(y, lab),
            "cluster_sizes": np.bincount(lab).tolist(),
        }
        print(f"[stage2] k={k}: 细粒度 purity={coarse[str(k)]['purity_fine']:.3f} "
              f"ARI={coarse[str(k)]['ari_fine']:.3f} | 粗粒度(物理大类) "
              f"purity={coarse[str(k)]['purity_group']:.3f} "
              f"ARI={coarse[str(k)]['ari_group']:.3f} "
              f"NMI={coarse[str(k)]['nmi_group']:.3f}")
    ds["coarse_group"] = {"groups": COARSE_GROUPS, "n_groups": len(COARSE_GROUPS),
                          "results": coarse}
    # k=5 的簇-物理大类热力图
    km5 = CL.kmeans(prep_raw["Xz"], 5, n_init=10, seed=0)
    gnames = [g for g in COARSE_GROUPS]
    cl_sorted = sorted(set(km5["labels"].tolist()))
    mat = np.zeros((len(cl_sorted), len(gnames)))
    for i, cl in enumerate(cl_sorted):
        for j, g in enumerate(gnames):
            mat[i, j] = np.sum((km5["labels"] == cl) & (y_group == g))
    figs.append(PL.save(PL.heatmap(mat, title="k=5 聚类 vs 物理大类（样本数）",
                                   xlabel="物理大类", ylabel="簇",
                                   xticklabels=gnames, yticklabels=[f"C{c}" for c in cl_sorted],
                                   size=(980, 560)),
                        os.path.join(FIG, "cluster_coarse_group.png")))

    # ---------- (3) 分组协议半监督（6 个比例，与随机划分对比）
    print("[stage2] 分组协议半监督曲线（6 个标签比例）...")
    res_grp = SS.label_efficiency_experiment(
        X, y, ratios=tuple(CFG["semi_ratios"]),
        methods=("supervised", "self_training", "pseudo_label"),
        clf_name=CFG["semi_clf"], test_ratio=CFG["semi_test_ratio"],
        seeds=tuple(CFG["semi_seeds"]), conf_thr=CFG["semi_conf_thr"],
        groups=groups, verbose=False)
    grp_curve = semi_curve_table(res_grp)
    pj2 = os.path.join(C.METRIC_ROOT, "unsup_semi.json")
    out_s = {}
    if os.path.exists(pj2):
        with open(pj2, encoding="utf-8") as fh:
            out_s = json.load(fh)
    out_s["group_protocol_full"] = {"rows": res_grp["rows"], "curve": grp_curve,
                                    "meta": res_grp["meta"]}
    # 泄漏率对比
    leak_random = 1.0  # 随机划分：测试样本的片段一定在训练集中出现过
    leaks = [m["leak_ratio"] for m in res_grp["meta"]["split_meta"].values()]
    out_s["leakage_analysis"] = {
        "random_split_test_sample_leak_ratio": leak_random,
        "group_split_test_sample_leak_ratio_mean": float(np.mean(leaks)) if leaks else None,
        "group_split_leak_detail": res_grp["meta"]["split_meta"],
        "note": "泄漏率 = 测试集中'其片段组也出现在训练集'的样本占比；"
                "随机划分必然 =1.0，分组划分只剩单片段类（10 类）无法避免的部分",
    }
    # 对比图
    rand_curve = out_s.get("curve", {})
    def _curve_pts(curve, method):
        pts = sorted((float(k), v["acc_mean"]) for k, v in curve.get(method, {}).items())
        return [p[0] * 100 for p in pts], [p[1] for p in pts]
    # 一条图里画 4 条曲线
    series = []
    for curve, tag in ((rand_curve, "随机划分"), (grp_curve, "分组划分")):
        for method, mk in (("supervised", "o"), ("self_training", "s")):
            xs, ys = _curve_pts(curve, method)
            if xs:
                series.append((xs, ys, {"label": f"{method}/{tag}"}))
    figs.append(PL.save(PL.line_plot(series, title="半监督标签效率：随机划分 vs 分组划分",
                                     xlabel="每类标签比例 (%)", ylabel="测试准确率",
                                     size=(940, 500)),
                        os.path.join(FIG, "semi_random_vs_grouped.png")))

    out_c["meta"]["stage2_elapsed_s"] = time.perf_counter() - t_all
    R.save_json(out_c, pj)
    R.save_json(out_s, pj2)
    print(f"[out] {C.rel(pj)}")
    print(f"[out] {C.rel(pj2)}")
    print(f"[out] 图 x{len(figs)}")
    print(f"stage2 总用时 {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    if "--stage2" in sys.argv:
        stage2()
    else:
        main()
