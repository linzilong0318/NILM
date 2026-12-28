# -*- coding: utf-8 -*-
"""s46_generalization.py —— 训练/验证/测试全流程泛化能力增强实验。

泛化诉求落地为 5 个可复现实验（指标 outputs/metrics/generalization.json）：
  1) 嵌套分组交叉验证（外层 5 折测试、内层 3 折选参）：k∈{1,3,5,7,11}、Fisher topk∈{15,30,50}；
     所有特征选择与标准化只拟合在训练折，避免泄漏；对比固定 k=5/top30。
  2) 特征噪声鲁棒性：测试折加入不同强度高斯噪声（相对特征标准差 5%/10%/15%），
     对比普通训练 vs 训练期高斯抖动增强（5%/10% 两份副本）。
  3) 留一会话泛化：多负载 3 场会话留一（严格跨会话），同时报告样本加权与最差会话，
     并汇总开放集拒识与每类 2 窗增量入库（s45）的结果。
  4) 跨域泛化：单负载→多负载 / 多负载→单负载（引用 s31 既有口径）。
  5) 泛化检查清单：数据划分、特征选择、标准化、超参选择、拒识门限、入库评估的防泄漏约束。

输出：outputs/metrics/generalization.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from nilm_jx import config as C
from nilm_jx.evaluate.metrics import cv_group_split
from nilm_jx.features import selection as SEL
from nilm_jx.models import knn as KNN

OUT = os.path.join(C.METRIC_ROOT, "generalization.json")
FEAT = os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz")
GRID_K = [1, 3, 5, 7, 11]
GRID_TOPK = [15, 30, 50]
BASE_K, BASE_TOPK = 5, 30


def load_feats():
    z = np.load(FEAT, allow_pickle=True)
    return (np.asarray(z["X"], float), np.asarray(z["y"]).astype(str),
            np.asarray(z["group"]).astype(str), np.asarray(z["source"]).astype(str))


def fit_knn(Xtr, ytr, k=5, topk=30, rng=None, aug_sigma=0.0, aug_copies=0):
    """在训练折内完成 Fisher 选特征、标准化（由 KNN 内部）与可选抖动增强；返回 (model, cols, mu, sd)。"""
    sc = SEL.fisher_score(Xtr, ytr)
    cols = np.where(SEL.rank_topk(sc, min(topk, Xtr.shape[1])))[0]
    A = Xtr[:, cols]
    yv = ytr.copy()
    if aug_sigma > 0 and aug_copies > 0:
        sd = A.std(axis=0) + 1e-9
        blocks = [A]
        yblocks = [yv]
        for _ in range(aug_copies):
            blocks.append(A + rng.normal(0.0, aug_sigma * sd, size=A.shape))
            yblocks.append(yv)
        A = np.vstack(blocks)
        yv = np.concatenate(yblocks)
    mdl = KNN.KNNClassifier(k=k)
    mdl.fit(A, yv)
    return mdl, cols, A.mean(axis=0), A.std(axis=0) + 1e-9


def pred_noisy(mdl, cols, mu, sd, Xte, sigma=0.0, rng=None):
    A = Xte[:, cols]
    if sigma > 0:
        A = A + rng.normal(0.0, sigma * sd, size=A.shape)
    return np.asarray(mdl.predict(A)).astype(str)


def nested_group_cv(X, y, groups, n_outer=5, n_inner=3, seed=0, grid_k=None, grid_topk=None):
    grid_k = grid_k or GRID_K
    grid_topk = grid_topk or GRID_TOPK
    outer = cv_group_split(groups, n_splits=n_outer, shuffle=True, seed=seed)
    outer_accs, chosen, fixed_accs = [], [], []
    for fi, (tr, te) in enumerate(outer):
        # 固定基线
        mdl0, c0, m0, s0 = fit_knn(X[tr], y[tr], BASE_K, BASE_TOPK)
        p0 = np.asarray(mdl0.predict(X[te][:, c0])).astype(str)
        fixed_accs.append(float((p0 == y[te]).mean()))
        # 内层选参
        inner = cv_group_split(groups[tr], n_splits=n_inner, shuffle=True, seed=seed + 1 + fi)
        rows = []
        rng = np.random.default_rng(seed + 100 + fi)
        for k in grid_k:
            for tk in grid_topk:
                accs = []
                for itr, iva in inner:
                    m_i, c_i, _, _ = fit_knn(X[tr][itr], y[tr][itr], k, tk, rng=rng)
                    p_i = np.asarray(m_i.predict(X[tr][iva][:, c_i])).astype(str)
                    accs.append(float((p_i == y[tr][iva]).mean()))
                rows.append({"k": int(k), "topk": int(tk), "inner_acc": float(np.mean(accs))})
        rows.sort(key=lambda r: (-r["inner_acc"], r["k"], r["topk"]))
        best = rows[0]
        # 外层重训（无泄漏：Fisher/标准化仅在外层训练集）
        m1, c1, _, _ = fit_knn(X[tr], y[tr], best["k"], best["topk"], rng=rng)
        p1 = np.asarray(m1.predict(X[te][:, c1])).astype(str)
        acc = float((p1 == y[te]).mean())
        outer_accs.append(acc)
        chosen.append({"fold": fi, "chosen_k": best["k"], "chosen_topk": best["topk"],
                       "inner_acc": round(best["inner_acc"], 4), "outer_acc": round(acc, 4),
                       "fixed_outer_acc": round(fixed_accs[-1], 4),
                       "inner_top3": rows[:3]})
    return {
        "n_outer": n_outer, "n_inner": n_inner,
        "fixed": {"k": BASE_K, "topk": BASE_TOPK,
                  "outer_acc_mean": round(float(np.mean(fixed_accs)), 4),
                  "outer_acc_std": round(float(np.std(fixed_accs)), 4),
                  "outer_acc_min": round(float(np.min(fixed_accs)), 4),
                  "per_fold": [round(a, 4) for a in fixed_accs]},
        "nested": {"grid_k": grid_k, "grid_topk": grid_topk,
                   "outer_acc_mean": round(float(np.mean(outer_accs)), 4),
                   "outer_acc_std": round(float(np.std(outer_accs)), 4),
                   "outer_acc_min": round(float(np.min(outer_accs)), 4),
                   "per_fold": [round(a, 4) for a in outer_accs],
                   "selected_params": chosen},
    }


def noise_robustness(X, y, groups, n_outer=5, seed=0):
    outer = cv_group_split(groups, n_splits=n_outer, shuffle=True, seed=seed)
    sigmas = [0.0, 0.05, 0.10, 0.15]
    out = {"noise_levels": sigmas, "aug_mode": "训练集追加 σ=5%/10% 高斯抖动副本各 1 份",
           "baseline": {}, "augmented": {}}
    acc_b = {s: [] for s in sigmas}
    acc_a = {s: [] for s in sigmas}
    for fi, (tr, te) in enumerate(outer):
        rng = np.random.default_rng(seed + 500 + fi)
        m0, c0, m0mu, m0sd = fit_knn(X[tr], y[tr], BASE_K, BASE_TOPK)
        m1, c1, m1mu, m1sd = fit_knn(X[tr], y[tr], BASE_K, BASE_TOPK, rng=rng,
                                    aug_sigma=0.05, aug_copies=1)
        # 二次增强：再追加 10% 副本；直接构造 2 副本
        m2, c2, m2mu, m2sd = fit_knn(X[tr], y[tr], BASE_K, BASE_TOPK, rng=rng,
                                     aug_sigma=0.10, aug_copies=1)
        # 用 15% 副本？为简洁使用 5%+10% 拼接训练（重新构造）
        sc = SEL.fisher_score(X[tr], y[tr])
        cols = np.where(SEL.rank_topk(sc, BASE_TOPK))[0]
        A = X[tr][:, cols]; sd = A.std(axis=0) + 1e-9
        Aa = np.vstack([A, A + rng.normal(0, 0.05 * sd, A.shape),
                        A + rng.normal(0, 0.10 * sd, A.shape)])
        ya = np.concatenate([y[tr], y[tr], y[tr]])
        ma = KNN.KNNClassifier(k=BASE_K); ma.fit(Aa, ya)
        cols_a = cols; mu_a, sd_a = Aa.mean(0), Aa.std(0) + 1e-9
        for s in sigmas:
            r2 = np.random.default_rng(7000 + fi)
            p0 = pred_noisy(m0, c0, m0mu, m0sd, X[te], sigma=s, rng=r2)
            r3 = np.random.default_rng(7000 + fi)
            p1 = pred_noisy(ma, cols_a, mu_a, sd_a, X[te], sigma=s, rng=r3)
            acc_b[s].append(float((p0 == y[te]).mean()))
            acc_a[s].append(float((p1 == y[te]).mean()))
    for s in sigmas:
        key = "clean" if s == 0 else "noise_%d%%" % int(round(100 * s))
        out["baseline"][key] = {"acc_mean": round(float(np.mean(acc_b[s])), 4),
                                "acc_std": round(float(np.std(acc_b[s])), 4)}
        out["augmented"][key] = {"acc_mean": round(float(np.mean(acc_a[s])), 4),
                                 "acc_std": round(float(np.std(acc_a[s])), 4)}
    return out


def leave_session_eval(X, y, sess):
    sessions = sorted(set(sess.tolist()))
    per = {}
    tp = tot = seen_hit = seen_tot = 0
    for h in sessions:
        te = np.where(sess == h)[0]; tr = np.where(sess != h)[0]
        if te.size < 30:
            per[h] = {"n": int(te.size), "skipped": True}
            continue
        mdl, cols, _, _ = fit_knn(X[tr], y[tr], BASE_K, BASE_TOPK)
        p = np.asarray(mdl.predict(X[te][:, cols])).astype(str)
        seen = np.isin(y[te], list(set(y[tr].tolist())))
        acc = float((p == y[te]).mean())
        closed = float((p[seen] == y[te][seen]).mean()) if seen.any() else None
        per[h] = {"n": int(te.size), "acc_micro": round(acc, 4),
                  "closed_set_acc": round(closed, 4) if closed is not None else None,
                  "n_seen": int(seen.sum()), "n_unseen": int((~seen).sum())}
        tp += int((p == y[te]).sum()); tot += te.size
        seen_hit += int((p[seen] == y[te][seen]).sum()); seen_tot += int(seen.sum())
    return {"per_session": per, "acc_micro": round(tp / max(tot, 1), 4),
            "closed_set_acc": round(seen_hit / max(seen_tot, 1), 4)}


def main():
    t0 = time.time()
    X, y, grp, src = load_feats()
    m_multi = src == "split"
    Xm, ym, gm = X[m_multi], y[m_multi], grp[m_multi]
    sess = np.array([g.split(":")[1].split("/")[0].replace("20261126_multiload_", "") for g in gm])
    print("[gen] multi n=%d classes=%d | all n=%d classes=%d" % (
        len(ym), len(set(ym.tolist())), len(y), len(set(y.tolist()))))
    res = {"generated_by": "scripts/s46_generalization.py", "elapsed_s": None,
           "design": "分组/留会话防泄漏；Fisher 选特征与标准化位于每折训练集内；内层 3 折选参、外层 5 折测试"}

    print("[gen] 1) 嵌套分组 CV（多负载 11 类）...")
    res["nested_cv_multi"] = nested_group_cv(Xm, ym, gm, 5, 3, seed=0)
    print("   fixed %.3f±%.3f | nested %.3f±%.3f" % (
        res["nested_cv_multi"]["fixed"]["outer_acc_mean"], res["nested_cv_multi"]["fixed"]["outer_acc_std"],
        res["nested_cv_multi"]["nested"]["outer_acc_mean"], res["nested_cv_multi"]["nested"]["outer_acc_std"]))

    print("[gen] 2) 嵌套分组 CV（全部 21 类混合）...")
    res["nested_cv_all21"] = nested_group_cv(X, y, grp, 5, 3, seed=0)
    print("   fixed %.3f±%.3f | nested %.3f±%.3f" % (
        res["nested_cv_all21"]["fixed"]["outer_acc_mean"], res["nested_cv_all21"]["fixed"]["outer_acc_std"],
        res["nested_cv_all21"]["nested"]["outer_acc_mean"], res["nested_cv_all21"]["nested"]["outer_acc_std"]))

    print("[gen] 3) 噪声鲁棒性与训练增强...")
    res["noise_robustness_multi"] = noise_robustness(Xm, ym, gm, 5, seed=0)
    print("   clean base/aug %.3f/%.3f | 10%% noise base/aug %.3f/%.3f" % (
        res["noise_robustness_multi"]["baseline"]["clean"]["acc_mean"],
        res["noise_robustness_multi"]["augmented"]["clean"]["acc_mean"],
        res["noise_robustness_multi"]["baseline"]["noise_10%"]["acc_mean"],
        res["noise_robustness_multi"]["augmented"]["noise_10%"]["acc_mean"]))

    print("[gen] 4) 留会话跨场泛化...")
    res["leave_session_multi"] = leave_session_eval(Xm, ym, sess)
    for h, v in res["leave_session_multi"]["per_session"].items():
        if not v.get("skipped"):
            print("   %-10s n=%4d full=%.3f closed=%.3f unseen=%d" % (
                h, v["n"], v["acc_micro"], v["closed_set_acc"], v["n_unseen"]))
    # 汇总 s45 开放集 + 2 窗入库与 s31 跨域既有口径
    p45 = os.path.join(C.METRIC_ROOT, "open_set_enroll.json")
    if os.path.exists(p45):
        d45 = json.load(open(p45, encoding="utf-8"))
        res["open_set_enroll"] = {
            "weighted_acc": d45["weighted"],
            "verify_target": d45["verify_target"],
            "folds": {h: {"open_set_before": v["open_set_before"], "acc_2": v.get("acc_2"),
                          "acc_2_std": v.get("acc_2_std")} for h, v in d45["folds"].items()},
        }
    p31 = os.path.join(C.METRIC_ROOT, "sm_split.json")
    if os.path.exists(p31):
        d31 = json.load(open(p31, encoding="utf-8"))
        res["cross_domain_from_s31"] = d31["recognition"].get("cross", {})
        res["single_indomain_from_s31"] = {
            k: {kk: vv for kk, vv in v.items() if kk != "matrix"}
            for k, v in d31["recognition"]["single_indomain"].items()}
    res["protocol_checklist"] = [
        "划分：按片段/会话分组，同一片段/会话的窗口绝不同时出现在训练与测试（cv_group_split / 留一会话）",
        "特征选择：Fisher-30 仅在该折训练集计算；测试折与新会话不参与选特征（避免选择偏差泄漏）",
        "标准化：均值/方差只用训练集统计量，KNN 内部 scaler 与外部标准化均在训练折拟合",
        "超参选择：外层 5 折测试，内层 3 折选 k/topk；不根据外层测试结果回头调参",
        "开放集门限：用训练集 LOO 距离分位标定（已知接受率目标），不使用测试会话标签",
        "增量入库：标注窗从测试集剔除；新类进入标签空间后重训，报告剩余未见窗上的全样本准确率",
        "评估口径：同时报告 micro/宏平均/最差会话/闭集与全样本/未知拒识率，避免等权平均被小会话抬高",
        "模型鲁棒：训练期高斯抖动增强可选（若噪声场景精度提升且干净精度不降），并报告干净与含噪两套结果",
    ]
    res["elapsed_s"] = round(time.time() - t0, 1)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("[gen] ->", OUT, "elapsed", res["elapsed_s"], "s")


if __name__ == "__main__":
    sys.exit(main())
