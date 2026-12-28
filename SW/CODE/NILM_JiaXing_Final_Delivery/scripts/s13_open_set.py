# -*- coding: utf-8 -*-
"""s13: 开放集识别（未知类拒识）实验。

协议
----
留出 3 个类别不参与训练（闭集模型只见过剩余类别），在测试时把这些"未知类"
混入，评估拒识判据能否把它们识别为 unknown 而不是强行归到已知类。

判据（5 类）
    msp / entropy / energy      （基于闭集 softmax 回归 logits，无需额外模型）
    energy_mlp / msp_mlp        （基于 torch MLP logits，对比线性模型 vs 非线性）
    prototype（马氏距离到最近类原型）
    knn（到训练集 k 近邻平均距离）
    ae_recon / ae_entropy       （自编码器重构误差 / 重构残差弥散熵）

指标
    AUROC、TPR@FPR=5%、未知类召回（在 95% 已知接受率门限下的拒识率）、
    开集准确率（含拒识）、每类未知类召回。

产出
    outputs/metrics/unsup_openset.json
    outputs/figures/t5/openset_*.png
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE = os.path.dirname(_HERE)
if _CODE not in sys.path:
    sys.path.insert(0, _CODE)

from nilm_jx import config as C
from nilm_jx.models import cluster as CL
from nilm_jx.models import open_set as OS
from nilm_jx.models import semi_supervised as SS
from nilm_jx.evaluate import resource as R
from nilm_jx.utils import plot as PL

OUT = os.path.join(C.METRIC_ROOT, "unsup_openset.json")
FIG = os.path.join(C.FIG_ROOT, "t5")
T2_FEATS = os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz")
os.makedirs(FIG, exist_ok=True)

CFG = {
    "test_ratio": 0.35,
    "seed": 0,
    "target_tpr": 0.95,
    "unknown_configs": [
        {"name": "cfgA_大功率电机/压缩机",
         "unknown": ["洗衣机", "微波炉", "空调"]},
        {"name": "cfgB_小功率电子",
         "unknown": ["LED照明", "电风扇", "电视"]},
        {"name": "cfgC_少样本类",
         "unknown": ["烘干机", "烤箱", "电压力锅"]},
    ],
    "ae_hidden": [64, 16],
    "ae_epochs": 300,
    "mlp_hidden": [128, 64],
    "mlp_epochs": 250,
}


# ============================================================ 数据

def load_bank():
    if os.path.exists(T2_FEATS):
        z = np.load(T2_FEATS, allow_pickle=True)
        return {k: z[k] for k in z.keys()}, T2_FEATS
    sys.path.insert(0, _HERE)
    import s12_unsupervised as S12  # noqa: E402
    d = S12.build_fallback_features(verbose=True)
    return d, "fallback"


def stratified_split(y, test_ratio=0.35, seed=0):
    return SS.stratified_split(y, test_ratio=test_ratio, seed=seed)


# ============================================================ 单个判据评估

def eval_scorer(name, s_known, s_unknown, y_known, y_pred_known, thr_tpr=0.95):
    """按【设计方向】评估一个判据，同时报告反方向 AUROC（用于检查方向稳定性）。

    设计方向约定：分数越大 = 越像已知类。若反方向 AUROC 更高，说明该判据在本数据上
    方向与直觉相反（典型：线性模型的能量分数被输入幅值主导），需要标定后再用。
    """
    det = OS.detection_metrics(s_known, s_unknown, target_tpr=thr_tpr)
    osm = OS.open_set_metrics(s_known, y_known, y_pred_known, s_unknown, target_tpr=thr_tpr)
    a_flip = OS.auroc(-np.asarray(s_known, float), -np.asarray(s_unknown, float))
    out = {"scorer": name, **{f"det_{k}": v for k, v in det.items()},
           **{f"os_{k}": v for k, v in osm.items()},
           "auroc_design": det["auroc"], "auroc_flipped": a_flip,
           "auroc_best_direction": max(det["auroc"], a_flip),
           "orientation_stable": bool(det["auroc"] >= 0.5)}
    return out


def run_config(cfg, X, y, feat_names, verbose=True):
    unknown = list(cfg["unknown"])
    is_unk = np.isin(y, unknown)
    is_kn = ~is_unk
    Xk, yk = X[is_kn], y[is_kn]
    Xu, yu = X[is_unk], y[is_unk]
    tr_idx, te_idx = stratified_split(yk, test_ratio=CFG["test_ratio"], seed=CFG["seed"])
    Xtr, ytr = Xk[tr_idx], yk[tr_idx]
    Xte, yte = Xk[te_idx], yk[te_idx]
    # 标准化：只用已知类训练集统计量（部署时未知类不可见）
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    f = lambda A: (np.asarray(A, float) - mu) / sd  # noqa: E731
    Xtr_s, Xte_s, Xu_s = f(Xtr), f(Xte), f(Xu)

    res = {"name": cfg["name"], "unknown_classes": unknown,
           "n_known_train": int(Xtr.shape[0]), "n_known_test": int(Xte.shape[0]),
           "n_unknown_test": int(Xu.shape[0]),
           "unknown_class_counts": {str(c): int((yu == c).sum()) for c in unknown},
           "scorers": {}, "closed_set": {}}

    # ---------- 闭集 softmax 回归
    t0 = time.perf_counter()
    smx = SS.SoftmaxRegression(iters=300, l2=1e-3, lr=0.06, seed=CFG["seed"]).fit(Xtr_s, ytr)
    res["fit_time_smx_s"] = time.perf_counter() - t0
    lk = smx.predict_logits(Xte_s)
    lu = smx.predict_logits(Xu_s)
    pk = smx.predict(Xte_s)
    pu = smx.predict(Xu_s)
    res["closed_set"] = {
        "acc_on_known_test": SS.accuracy(yte, pk),
        "macro_f1_on_known_test": SS.macro_f1(yte, pk),
        "n_classes": int(len(smx.classes_)),
        "acc_if_unknown_forced": SS.accuracy(yu, pu),
        "note": "acc_if_unknown_forced = 不做拒识、把未知类强行判成已知类时的准确率（基线下限）",
    }
    # ---------- 判据：线性 logits
    for nm, fn in (("msp", OS.msp_score), ("entropy", OS.entropy_score),
                   ("energy", OS.energy_score), ("margin", OS.margin_score)):
        res["scorers"][nm] = eval_scorer(nm, fn(lk), fn(lu), yte, pk, CFG["target_tpr"])

    # ---------- 判据：MLP logits
    mlp = OS.TorchMLPClassifier(hidden=tuple(CFG["mlp_hidden"]), epochs=CFG["mlp_epochs"],
                                seed=CFG["seed"]).fit(Xtr_s, ytr)
    t0 = time.perf_counter()
    mlk = mlp.predict_logits(Xte_s)
    mlu = mlp.predict_logits(Xu_s)
    mpk = mlp.predict(Xte_s)
    res["mlp"] = {"n_params": mlp.n_params,
                  "acc_on_known_test": SS.accuracy(yte, mpk),
                  "infer_time_s": time.perf_counter() - t0}
    for nm, fn in (("energy_mlp", OS.energy_score), ("msp_mlp", OS.msp_score),
                   ("entropy_mlp", OS.entropy_score)):
        res["scorers"][nm] = eval_scorer(nm, fn(mlk), fn(mlu), yte, mpk, CFG["target_tpr"])

    # ---------- 判据：logit 校准后的能量/softmax（修正线性模型被输入幅值主导的问题）
    ztr = smx.predict_logits(Xtr_s)
    mu_z, sd_z = ztr.mean(axis=0), ztr.std(axis=0)
    sd_z = np.where(sd_z < 1e-9, 1.0, sd_z)
    calib = lambda Z: (Z - mu_z) / sd_z  # noqa: E731
    for nm, fn in (("energy_cal", lambda Z: OS.energy_score(calib(Z))),
                   ("msp_cal", lambda Z: OS.msp_score(calib(Z)))):
        res["scorers"][nm] = eval_scorer(nm, fn(lk), fn(lu), yte, pk, CFG["target_tpr"])
    res["logit_calibration"] = {"mu_z_abs_mean": float(np.abs(mu_z).mean()),
                                "sd_z_mean": float(sd_z.mean())}

    # ---------- 判据：原型距离 / kNN 距离
    classes, means, Cov = OS.class_prototypes(Xtr_s, ytr)
    sp = lambda A: OS.mahalanobis_scores(A, means, Cov)  # noqa: E731
    res["scorers"]["prototype"] = eval_scorer("prototype", sp(Xte_s), sp(Xu_s), yte, pk,
                                             CFG["target_tpr"])
    sk = lambda A: OS.knn_distance_score(A, Xtr_s, k=5)  # noqa: E731
    res["scorers"]["knn"] = eval_scorer("knn", sk(Xte_s), sk(Xu_s), yte, pk, CFG["target_tpr"])

    # ---------- 判据：自编码器重构
    t0 = time.perf_counter()
    ae = OS.TorchAE(hidden=tuple(CFG["ae_hidden"]), epochs=CFG["ae_epochs"],
                    seed=CFG["seed"]).fit(Xtr_s)
    res["ae"] = {"n_params": ae.n_params, "fit_time_s": time.perf_counter() - t0,
                 "train_mse": getattr(ae, "train_mse", None)}
    rec_k = OS.recon_error_score(ae, Xte_s)   # 内部已是"负重构误差" -> 越大越 ID
    rec_u = OS.recon_error_score(ae, Xu_s)
    res["scorers"]["ae_recon"] = eval_scorer("ae_recon", rec_k, rec_u, yte, pk,
                                             CFG["target_tpr"])
    hk = OS.recon_entropy(ae, Xte_s)
    hu = OS.recon_entropy(ae, Xu_s)
    a_hi = OS.auroc(hk, hu)     # 假设"熵越高越像已知类"
    a_lo = OS.auroc(-hk, -hu)   # 假设"熵越低越像已知类"
    # 设计取向：重构残差弥散熵【越低】说明误差集中在少数维 -> 越可能是未知类
    res["scorers"]["ae_entropy"] = eval_scorer("ae_entropy", -hk, -hu, yte, pk,
                                               CFG["target_tpr"])
    res["scorers"]["ae_entropy"]["auroc_higher_is_id"] = a_hi
    res["scorers"]["ae_entropy"]["auroc_lower_is_id"] = a_lo
    res["scorers"]["ae_entropy"]["entropy_known_mean"] = float(hk.mean())
    res["scorers"]["ae_entropy"]["entropy_unknown_mean"] = float(hu.mean())

    # ---------- 每类未知类召回（用 energy 判据的门限）
    thr = res["scorers"]["energy"]["os_threshold"]
    res["per_class_unknown_recall_energy"] = OS.per_class_unknown_recall(lu, yu, thr)
    res["per_class_unknown_recall_prototype"] = OS.per_class_unknown_recall(
        sp(Xu_s), yu, res["scorers"]["prototype"]["os_threshold"])
    # ---------- 分数分布存下来画图
    res["_scores"] = {"energy": (OS.energy_score(lk), OS.energy_score(lu)),
                      "prototype": (sp(Xte_s), sp(Xu_s)),
                      "ae_recon": (rec_k, rec_u),
                      "msp": (OS.msp_score(lk), OS.msp_score(lu))}
    if verbose:
        print(f"  [{cfg['name']}] 已知类 {len(smx.classes_)} 类 / 未知 {unknown}")
        for nm, d in sorted(res["scorers"].items(), key=lambda kv: -kv[1]["det_auroc"]):
            print(f"    {nm:<12} AUROC={d['det_auroc']:.3f}  "
                  f"TPR@FPR5={d['det_tpr_at_fpr5']:.3f}  未知召回={d['os_unknown_recall']:.3f}  "
                  f"开集准确率={d['os_open_set_accuracy']:.3f}")
        print(f"    闭集（不看未知）准确率={res['closed_set']['acc_on_known_test']:.3f}，"
              f"强行分类准确率（基线）={res['closed_set']['acc_if_unknown_forced']:.3f}")
    return res


# ============================================================ 图

def fig_roc(results, path):
    imgs = []
    for res in results:
        series = []
        for nm in ("energy", "prototype", "ae_recon", "msp", "knn", "ae_entropy"):
            if nm not in res["_scores"]:
                continue
            pos, neg = res["_scores"][nm]
            fpr, tpr, _ = OS.roc_curve(pos, neg, n_points=150)
            series.append((np.concatenate([[0.0], fpr, [1.0]]),
                           np.concatenate([[0.0], tpr, [1.0]]), {"label": nm}))
        imgs.append(PL.line_plot(series, title=f"ROC - {res['name']}",
                                 xlabel="FPR（未知类被误收）", ylabel="TPR（已知类被接受）",
                                 size=(560, 420)))
    return PL.grid(imgs, cols=min(3, len(imgs)))


def fig_score_dist(results, path, res_idx=0):
    res = results[res_idx]
    imgs = []
    for nm in ("energy", "prototype", "ae_recon", "msp"):
        pos, neg = res["_scores"][nm]
        lo = min(pos.min(), neg.min())
        hi = max(pos.max(), neg.max())
        bins = np.linspace(lo, hi, 41)
        hk, edges = np.histogram(pos, bins=bins, density=True)
        hu, _ = np.histogram(neg, bins=bins, density=True)
        c = (edges[:-1] + edges[1:]) / 2
        imgs.append(PL.line_plot([(c, hk, {"label": "已知类"}), (c, hu, {"label": "未知类"})],
                                 title=f"分数分布 - {nm}", xlabel=nm, ylabel="密度",
                                 size=(560, 400)))
    return PL.grid(imgs, cols=2)


def fig_auroc_bar(results, path):
    scorers = ("msp", "entropy", "energy", "margin", "energy_mlp", "msp_mlp",
               "prototype", "knn", "ae_recon", "ae_entropy")
    imgs = []
    for res in results:
        vals = [res["scorers"][s]["det_auroc"] for s in scorers if s in res["scorers"]]
        labs = [s for s in scorers if s in res["scorers"]]
        imgs.append(PL.bar_plot(vals, labels=labs, title=f"AUROC - {res['name']}",
                                ylabel="AUROC", size=(760, 420), horizontal=True))
    return PL.grid(imgs, cols=min(2, len(imgs)))


def fig_unknown_recall(results, path):
    """每类未知类在不同判据下的拒识率。"""
    imgs = []
    for res in results:
        for key, nm in (("per_class_unknown_recall_energy", "energy"),
                        ("per_class_unknown_recall_prototype", "prototype")):
            d = res.get(key) or {}
            if not d:
                continue
            labs = list(d.keys())
            vals = [d[k]["reject_rate"] for k in labs]
            imgs.append(PL.bar_plot(vals, labels=labs, title=f"未知类拒识率 - {nm} / {res['name']}",
                                    ylabel="拒识率", size=(620, 380), horizontal=True))
    return PL.grid(imgs, cols=min(2, len(imgs)))


# ============================================================ 主流程

def main():
    t_all = time.perf_counter()
    print("=" * 78)
    print("s13: 开放集识别（未知类拒识）")
    print("=" * 78)
    bank, src = load_bank()
    X = np.asarray(bank["X"], float)
    y = np.asarray(bank["y"])
    feat_names = list(bank["feat_names"]) if "feat_names" in bank else [f"f{i}" for i in range(X.shape[1])]
    X = np.where(np.isfinite(X), X, 0.0)
    print(f"[data] {src}  X={X.shape}  classes={len(set(y.tolist()))}")

    results = []
    for cfg in CFG["unknown_configs"]:
        dt = time.perf_counter()
        r = run_config(cfg, X, y, feat_names)
        r["elapsed_s"] = time.perf_counter() - dt
        results.append(r)

    out = {"meta": {"cfg": CFG, "feature_bank": src, "n_samples": int(X.shape[0]),
                    "classes": sorted(set(y.tolist())),
                    "elapsed_s": time.perf_counter() - t_all},
           "configs": [{k: v for k, v in r.items() if not k.startswith("_")}
                       for r in results]}
    # 汇总表：各判据在 3 个配置上的平均 AUROC
    agg = {}
    for r in results:
        for nm, d in r["scorers"].items():
            agg.setdefault(nm, []).append(d["det_auroc"])
    out["summary_auroc"] = {k: {"mean": float(np.mean(v)), "per_config": [float(x) for x in v]}
                            for k, v in sorted(agg.items(), key=lambda kv: -np.mean(kv[1]))}
    R.save_json(out, OUT)

    figs = []
    figs.append(PL.save(fig_roc(results, None), os.path.join(FIG, "openset_roc.png")))
    figs.append(PL.save(fig_score_dist(results, None), os.path.join(FIG, "openset_score_dist.png")))
    figs.append(PL.save(fig_auroc_bar(results, None), os.path.join(FIG, "openset_auroc_bar.png")))
    im = fig_unknown_recall(results, None)
    figs.append(PL.save(im, os.path.join(FIG, "openset_unknown_recall.png")))

    print("\n[汇总] 各判据平均 AUROC:")
    for k, v in out["summary_auroc"].items():
        print(f"  {k:<14} {v['mean']:.3f}   {['%.3f' % x for x in v['per_config']]}")
    print(f"\n[out] {C.rel(OUT)}")
    print(f"[out] 图 x{len(figs)} -> {C.rel(FIG)}")
    print(f"总用时 {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
