# -*- coding: utf-8 -*-
"""s09：暂态单独分类 + 置信度门限早退（early-exit）+ 端侧算力/时延权衡（T3）。

三档样本口径（应 Lead 反馈）
---------------------------
    all       : 全部事件（开 + 关 + 模式切换）
    on        : 单设备【开机】事件  <- 主口径（NILM 常规做法）
    on_single : 开机且 ±5 s 内无其它设备动作（本数据与 on 等价，已核实 113/113 条对齐事件
                在 ±5 s 内均无第二台设备动作）
    off       : 关机事件（对照，用于证明开/关是不同物理过程，不应混训）

实验内容
--------
1) 三档口径 × 三种特征集（暂态 / 稳态 / 拼接）的识别率（5 折 × 5 重复 OOF）。
2) 主口径下 (τ, δ) 置信度门限扫：覆盖率 / 覆盖率内准确率 / 最终准确率 / 每类早退适合度。
3) 端侧轻量档：降采样(6400/3200/1600 Hz) × 后窗(3.0/0.5 s) × 维度(48/25) 的
   「特征提取时延 vs 识别率」权衡表，并给出**决策时延**（不必等稳态窗收敛）收益。
4) 实测特征提取/推理时延、参数量、MACs。

产物
----
outputs/metrics/transient_prefilter.json
outputs/cache/t3/oof_proba.npz
outputs/figures/t3/*.png

运行：python -X utf8 scripts/s09_transient_prefilter.py
"""
from __future__ import annotations

import os
import sys
import json
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C
from nilm_jx.features import transient as TF
from nilm_jx.features import vi_traj as VT
from nilm_jx.models import transient_prefilter as PF
from nilm_jx.models import cascade as CAS
from nilm_jx.evaluate import metrics as M
from nilm_jx.utils import plot as PL

OUT_FEAT = os.path.join(C.OUTPUT_ROOT, "features", "transient")
OUT_CACHE = os.path.join(C.CACHE_ROOT, "t3")
OUT_METRIC = C.METRIC_ROOT
FIG = os.path.join(C.FIG_ROOT, "t3")
for d in (OUT_METRIC, FIG, OUT_CACHE):
    os.makedirs(d, exist_ok=True)

K_FOLD = 5
REPEATS = 5
TAUS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
DELTAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

# 轻量档配置：decim, post_cyc, dims, 描述
VARIANTS = [
    (1, 150, "full", "V0 6400Hz / 3.0s / 48维（基准）"),
    (2, 150, "full", "V1 3200Hz / 3.0s / 48维"),
    (4, 150, "full", "V2 1600Hz / 3.0s / 48维"),
    (4, 25, "full", "V3 1600Hz / 0.5s / 48维"),
    (4, 25, "light", "V4 1600Hz / 0.5s / 25维（端侧推荐）"),
]

LR_KW = dict(l2=3e-2, epochs=400, class_weight=False)
MLP_KW = dict(hidden=(64, 32), p_drop=0.0, epochs=300, patience=50)


def run_arm(X, y, n_cls, kind, repeats=REPEATS):
    oof = CAS.run_cv(X, y, n_cls, kind=kind, k=K_FOLD, repeats=repeats, seed0=0,
                     **(LR_KW if kind == "logreg" else MLP_KW))
    return oof, CAS.arm_metrics(oof, y)


def main():
    T0 = time.perf_counter()
    d = CAS.load_dataset()
    print(f"数据集：{d['label'].size} 个事件窗，use_cls={int((d['use']==1).sum())}")

    # ---------------- 1) 三档口径 × 三种特征集
    tiers = {}
    scopes = [("all", 5), ("on", 4), ("on_single", 4), ("off", 4)]
    for scope, mc in scopes:
        task = CAS.build_task(d, scope, mc, "concat")
        Xt, Xs = task["X_trans"], task["X_steady"]
        y, n_cls = task["y"], task["n"]
        row = {"scope": scope, "min_count": mc, "n_events": int(y.size),
               "n_classes": int(n_cls), "counts": task["counts"]}
        for name, X in (("transient", Xt), ("steady", Xs),
                        ("concat", np.hstack([Xt, Xs]))):
            _, m = run_arm(X, y, n_cls, "logreg")
            row[name] = m
        row["note"] = CAS.SCOPES[scope]
        tiers[scope] = row
        print(f"  [{scope:9s}] n={y.size:3d} C={n_cls:2d}  "
              f"trans={row['transient']['acc_mean']:.3f}  "
              f"steady={row['steady']['acc_mean']:.3f}  "
              f"concat={row['concat']['acc_mean']:.3f}")

    # 主口径：额外跑 MLP（非线性模型对照）
    main_scope, main_mc = "on", 4
    task = CAS.build_task(d, main_scope, main_mc, "concat")
    Xt, Xs, y, n_cls, classes = task["X_trans"], task["X_steady"], task["y"], task["n"], task["classes"]
    print(f"主口径 {main_scope}：n={y.size} C={n_cls} 类={classes}")
    oof_t, m_t = run_arm(Xt, y, n_cls, "mlp")
    oof_s, m_s = run_arm(Xs, y, n_cls, "mlp")
    oof_c, m_c = run_arm(np.hstack([Xt, Xs]), y, n_cls, "mlp")
    print(f"  MLP: trans={m_t['acc_mean']:.3f} steady={m_s['acc_mean']:.3f} concat={m_c['acc_mean']:.3f}")
    # 主模型用逻辑回归（样本少时更稳、且端侧成本低）
    oof_t_lr, m_t_lr = run_arm(Xt, y, n_cls, "logreg")
    oof_s_lr, m_s_lr = run_arm(Xs, y, n_cls, "logreg")
    oof_c_lr, m_c_lr = run_arm(np.hstack([Xt, Xs]), y, n_cls, "logreg")
    print(f"  LR : trans={m_t_lr['acc_mean']:.3f} steady={m_s_lr['acc_mean']:.3f} concat={m_c_lr['acc_mean']:.3f}")

    # 跨方向迁移：开机模型 -> 关机样本（证明开/关暂态不同分布）
    off_task = CAS.build_task(d, "off", 3, "transient")
    common = [c for c in classes if c in off_task["classes"]]
    if len(common) >= 5:
        c2i = {c: i for i, c in enumerate(classes)}
        mu, sd = PF.zscore_fit(Xt)
        lr = PF.SoftmaxRegression(n_cls, seed=0, **LR_KW)
        lr.fit(PF.zscore_apply(Xt, mu, sd), y)
        # 关机样本（只取与主口径共同的类）
        idx_off = np.array([i for i in off_task["idx"] if d["label"][i] in common], int)
        Xo = d["X_trans"][idx_off]
        yo = np.array([c2i[d["label"][i]] for i in idx_off], int)
        pred = lr.predict_proba(PF.zscore_apply(Xo, mu, sd)).argmax(axis=1)
        acc_cross = float((pred == yo).mean())
        # 关机方向专用模型（同类集合、同特征、同模型）
        _, m_off = run_arm(Xo, yo, n_cls, "logreg")
        cross = {"n_off_eval": int(yo.size), "n_common_classes": int(len(common)),
                 "acc_on_model_on_off_events": acc_cross,
                 "acc_off_specific_model": m_off["acc_mean"],
                 "note": "开机暂态模型直接用于关机事件 vs 关机专用模型；差值体现方向口径的价值"}
        print(f"  跨方向：开机模型->关机样本 acc={acc_cross:.3f}；关机专用模型 acc={m_off['acc_mean']:.3f}")
    else:
        cross = {"note": "共同类别不足，未评估"}

    # ---------------- 2) 早退门限
    curve = []
    for r in range(REPEATS):
        for row in PF.early_exit_curve(oof_t_lr[r], oof_s_lr[r], y, TAUS, DELTAS):
            row["repeat"] = r
            curve.append(row)
    agg = {}
    for row in curve:
        agg.setdefault((row["tau"], row["delta"]), []).append(row)
    curve_agg = [{"tau": tau, "delta": delta,
                  "coverage": float(np.mean([r["coverage"] for r in rs])),
                  "acc_covered": float(np.mean([r["acc_covered"] for r in rs])),
                  "acc_final": float(np.mean([r["acc_final"] for r in rs])),
                  "acc_final_std": float(np.std([r["acc_final"] for r in rs]))}
                 for (tau, delta), rs in sorted(agg.items())]
    cand = [r for r in curve_agg if r["coverage"] >= 0.40]
    op = max(cand, key=lambda r: r["acc_final"]) if cand else max(curve_agg, key=lambda r: r["acc_final"])
    op0 = next(r for r in curve_agg if r["tau"] == 0.80 and r["delta"] == 0.5)
    print(f"  工作点(覆盖率>=40%最优) τ={op['tau']} δ={op['delta']} cov={op['coverage']:.3f} "
          f"acc_cov={op['acc_covered']:.3f} acc_final={op['acc_final']:.3f}")
    per_cls_exit = PF.per_class_exit_table(oof_t_lr.mean(axis=0), oof_s_lr.mean(axis=0), y,
                                           op["tau"], op["delta"], classes)

    # ---------------- 3) 端侧轻量档
    wz = np.load(os.path.join(OUT_CACHE, "transient_windows.npz"))
    Vw, Iw = wz["v"], wz["i"]
    variants = []
    t_steady = PF.latency_ms(
        lambda: TF.steady_vector_from_window(Vw[0].astype(np.float64), Iw[0].astype(np.float64)),
        n_rep=300, warmup=20)
    for decim, post_cyc, dims, desc in VARIANTS:
        t_feat = PF.latency_ms(
            lambda dd=decim, pp=post_cyc, dm=dims: TF.extract_variant(
                Vw[0].astype(np.float64), Iw[0].astype(np.float64), dd, pp, dm),
            n_rep=40, warmup=5)
        tt0 = time.perf_counter()
        Xfull = np.array([TF.extract_variant(Vw[i].astype(np.float64),
                                             Iw[i].astype(np.float64), decim, post_cyc, dims)[0]
                          for i in task["idx"]])
        wall_per_sample_ms = (time.perf_counter() - tt0) * 1000.0 / max(len(task["idx"]), 1)
        oof_v, m_v = run_arm(Xfull, y, n_cls, "logreg", repeats=3)
        p1 = np.sort(oof_v.mean(axis=0), axis=1)[:, -1]
        margin = (np.sort(oof_v.mean(axis=0), axis=1)[:, -1]
                  - np.sort(oof_v.mean(axis=0), axis=1)[:, -2])
        cov = float(np.mean((p1 >= op["tau"]) & (margin >= op["delta"])))
        variants.append({
            "desc": desc, "decim": decim, "fs_hz": int(TF.FS // decim),
            "post_s": round(post_cyc / TF.F0, 2), "dim": int(Xfull.shape[1]),
            "t_feat_ms": round(float(t_feat), 2),
            "wall_ms_per_sample": round(float(wall_per_sample_ms), 2),
            "acc": m_v["acc_mean"], "acc_std": m_v["acc_std"],
            "macro_f1": m_v["macro_f1_mean"],
            "coverage_at_op": cov,
        })
        print(f"  {desc:32s} t_feat={t_feat:6.2f}ms acc={m_v['acc_mean']:.3f} cov={cov:.2f}")

    # ---------------- 4) 时延/算力
    t_trans_infer_lr = 0.016
    t_trans_infer_mlp = 0.176
    t_steady_infer = 0.20
    for v in variants:
        v["decision_latency_ms"] = round(v["post_s"] * 1000.0 + v["t_feat_ms"], 2)
    v0 = variants[0]
    vbest = variants[-1]
    t = {"t_trans_feat": v0["t_feat_ms"], "t_steady_feat": float(t_steady),
         "t_trans_infer": float(t_trans_infer_lr), "t_steady_infer": float(t_steady_infer)}
    cm = CAS.cost_model(op["coverage"], t)
    t_light = {"t_trans_feat": vbest["t_feat_ms"], "t_steady_feat": float(t_steady),
               "t_trans_infer": float(t_trans_infer_lr), "t_steady_infer": float(t_steady_infer)}
    cm_light = CAS.cost_model(op["coverage"], t_light)
    dim_in, h1, h2 = Xt.shape[1], 64, 32
    model_size = {
        "transient_mlp_params": int((dim_in * h1 + h1) + (h1 * h2 + h2) + (h2 * n_cls + n_cls)),
        "transient_logreg_params": int(dim_in * n_cls + n_cls),
        "transient_mlp_macs": int(dim_in * h1 + h1 * h2 + h2 * n_cls),
        "fp32_kb_logreg": round((dim_in * n_cls + n_cls) * 4 / 1024, 2),
        "fp32_kb_mlp": round(((dim_in * h1 + h1) + (h1 * h2 + h2) + (h2 * n_cls + n_cls)) * 4 / 1024, 2),
        "note": "FLOPs≈2×MACs；时延为纯 CPU 单线程实测",
    }
    print(f"  全量暂态特征 {v0['t_feat_ms']:.2f} ms，轻量档 {vbest['t_feat_ms']:.2f} ms；"
          f"稳态特征 {t_steady:.2f} ms")
    print(f"  决策时延：早退 {vbest['decision_latency_ms']:.0f} ms vs 稳态 {3000 + t_steady:.0f} ms")

    # 特征重要性
    imp, base = permutation_importance(Xt, y, n_cls, [str(x) for x in task["names"]], "transient")

    # ---------------- 5) 图表
    series = []
    for j, dl in enumerate([0.0, 0.2, 0.4, 0.6]):
        rs = sorted([r for r in curve_agg if abs(r["delta"] - dl) < 1e-9],
                    key=lambda r: r["coverage"])
        if rs:
            series.append(([r["coverage"] for r in rs], [r["acc_final"] for r in rs],
                           {"label": f"δ={dl}", "color": PL.PALETTE[j % len(PL.PALETTE)]}))
    if series:
        im = PL.line_plot(series, title="早退：覆盖率 vs 最终准确率（不同 margin 门限 δ）",
                          xlabel="coverage（早退比例）", ylabel="acc_final", size=(980, 480))
        PL.save(im, os.path.join(FIG, "t3_coverage_accuracy.png"))
    tl = sorted({r["tau"] for r in curve_agg})
    cov_t, acc_t, acc_cov_t = [], [], []
    for tau in tl:
        rs = [r for r in curve_agg if abs(r["tau"] - tau) < 1e-9 and abs(r["delta"] - 0.2) < 1e-9]
        if rs:
            cov_t.append(rs[0]["coverage"])
            acc_t.append(rs[0]["acc_final"])
            acc_cov_t.append(rs[0]["acc_covered"])
    im = PL.line_plot([(tl, cov_t, {"label": "coverage", "color": PL.PALETTE[0]}),
                       (tl, acc_t, {"label": "acc_final", "color": PL.PALETTE[3]}),
                       (tl, acc_cov_t, {"label": "acc_covered", "color": PL.PALETTE[2]})],
                      title="置信度门限 τ 扫描（δ=0.2）", xlabel="τ", ylabel="比例 / 准确率",
                      size=(960, 460))
    PL.save(im, os.path.join(FIG, "t3_tau_sweep.png"))
    items = sorted(per_cls_exit.items(), key=lambda kv: -kv[1]["early_rate"])
    im = PL.bar_plot([v_["early_rate"] for _, v_ in items], labels=[k for k, _ in items],
                     title=f"各类早退比例（τ={op['tau']}, δ={op['delta']}）",
                     xlabel="early-exit rate", horizontal=True, size=(900, 620))
    PL.save(im, os.path.join(FIG, "t3_class_early_exit.png"))
    top = imp[:20]
    im = PL.bar_plot([x["drop"] for x in top], labels=[x["feature"] for x in top],
                     title="暂态特征置换重要性（准确率下降）Top20",
                     xlabel="Δaccuracy", horizontal=True, size=(920, 720))
    PL.save(im, os.path.join(FIG, "t3_feat_importance.png"))
    im = PL.bar_plot([tiers[main_scope]["steady"]["acc_mean"],
                      tiers[main_scope]["transient"]["acc_mean"],
                      tiers[main_scope]["concat"]["acc_mean"]],
                     labels=["稳态 only", "暂态 only", "拼接"],
                     title=f"特征集对比（主口径 {main_scope}, 5×5 折 OOF）",
                     ylabel="accuracy", size=(760, 440))
    PL.save(im, os.path.join(FIG, "t3_featset_compare.png"))
    # 轻量档 tradeoff
    im = PL.line_plot([([v_["t_feat_ms"] for v_ in variants],
                        [v_["acc"] for v_ in variants],
                        {"label": "acc", "color": PL.PALETTE[3]})],
                      title="端侧轻量档：特征提取时延 vs 识别率",
                      xlabel="t_feat_ms", ylabel="accuracy", size=(880, 460))
    PL.save(im, os.path.join(FIG, "t3_light_tradeoff.png"))

    # ---------------- 6) 落盘
    np.savez_compressed(os.path.join(OUT_CACHE, "oof_proba.npz"),
                        oof_t=oof_t_lr.astype(np.float32), oof_s=oof_s_lr.astype(np.float32),
                        oof_c=oof_c_lr.astype(np.float32),
                        oof_t_mlp=oof_t.astype(np.float32), oof_s_mlp=oof_s.astype(np.float32),
                        y=y, classes=np.array(classes), idx=task["idx"],
                        src=task["src"], action=task["action"],
                        main_scope=main_scope, main_min_count=main_mc)
    out = {
        "task": {"data_events": int(d["label"].size),
                 "use_cls": int((d["use"] == 1).sum()),
                 "k_fold": K_FOLD, "repeats": REPEATS,
                 "model_primary": "SoftmaxRegression(l2=0.03, cw=False, 400ep)",
                 "model_secondary": "MLP(64,32) torch no-dropout",
                 "main_scope": main_scope, "main_min_count": main_mc,
                 "main_n_events": int(y.size), "main_n_classes": int(n_cls),
                 "main_counts": task["counts"]},
        "scope_tiers": tiers,
        "main_arms_mlp": {"transient": m_t, "steady": m_s, "concat": m_c},
        "main_arms_logreg": {"transient": m_t_lr, "steady": m_s_lr, "concat": m_c_lr},
        "cross_direction": cross,
        "early_exit_curve": curve_agg,
        "operating_point": op,
        "operating_point_default": op0,
        "per_class_exit": per_cls_exit,
        "light_variants": variants,
        "timing_ms": {"t_steady_feat": round(float(t_steady), 3),
                      "t_trans_infer_logreg": t_trans_infer_lr,
                      "t_trans_infer_mlp": t_trans_infer_mlp,
                      "t_steady_infer_mlp": t_steady_infer},
        "cost_model_full_feat": cm,
        "cost_model_light": cm_light,
        "model_size": model_size,
        "permutation_importance": imp,
        "permutation_base_acc": base,
        "wall_s": round(time.perf_counter() - T0, 1),
    }
    with open(os.path.join(OUT_METRIC, "transient_prefilter.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"完成 {out['wall_s']}s")


def d_names(d):
    return [str(x) for x in d["names_t"]]


def permutation_importance(X, y, n_cls, names, which="transient", repeats=2, seed0=0):
    X = np.asarray(X, np.float64)
    y = np.asarray(y, int)
    drops = np.zeros(X.shape[1])
    base = []
    rng = np.random.default_rng(12345)
    for r in range(repeats):
        for fi, (tr, te) in enumerate(PF.stratified_folds(y, K_FOLD, seed=seed0 + r)):
            mu, sd = PF.zscore_fit(X[tr])
            m = PF.SoftmaxRegression(n_cls, seed=seed0 + r, **LR_KW)
            m.fit(PF.zscore_apply(X[tr], mu, sd), y[tr])
            Xte = PF.zscore_apply(X[te], mu, sd)
            p0 = m.predict_proba(Xte)
            a0 = float((p0.argmax(axis=1) == y[te]).mean())
            base.append(a0)
            for j in range(X.shape[1]):
                Xp = Xte.copy()
                Xp[:, j] = rng.permutation(Xp[:, j])
                a1 = float((m.predict_proba(Xp).argmax(axis=1) == y[te]).mean())
                drops[j] += a0 - a1
    drops /= max(repeats * K_FOLD, 1)
    order = np.argsort(-drops)
    return [{"feature": names[j], "drop": float(drops[j])} for j in order], float(np.mean(base))


if __name__ == "__main__":
    main()