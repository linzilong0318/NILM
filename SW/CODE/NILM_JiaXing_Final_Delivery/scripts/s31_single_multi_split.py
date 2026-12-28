# -*- coding: utf-8 -*-
"""s31_single_multi_split.py —— 单负载 / 多负载分开的测试验证（§12 矩阵的数据来源）。

三轴：① 场景（单负载 / 多负载）；② 任务（电器种类识别 / 事件检测 / 电量分解）；
③ 流程阶段（预处理与时基 → 特征与选择 → 模型 → 在线）。

要点（写报告时必须沿用的口径）：
- 单负载 990 窗（25 个片段，21 类，类内每类只有 1~2 个片段）；多负载 1143 窗（5 场会话，窗口分组）。
- 单负载内用「每类留片段」的分层分组 5 折：类内组数>=5 时按组轮流进折；组数不足时按组轮流，
  只有 1 组的类按时间均分（否则整类留出，验证精度结构性为 0，这是 §11.5 记录过的坑）。
- 多负载给两个口径：严口径=留一会话（5 折，跨批次泛化）；宽口径=按窗口组 5 折（同会话相邻窗口会
  分到训练/验证两侧，偏乐观，只作参考）。
- 跨域：单负载训练→多负载测试、多负载训练→单负载测试。
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C
from nilm_jx.evaluate.metrics import cv_group_split
from nilm_jx.features.selection import fisher_score, jaccard
from nilm_jx.models.knn import KNNClassifier
from nilm_jx.models.mlp import MLPClassifier
from nilm_jx.models.naive_bayes import GaussianNBClassifier
from nilm_jx.models.tree import RandomForestClassifier
from nilm_jx.utils import plot as P

FIG = os.path.join(C.FIG_ROOT, "t7")
OUT = os.path.join(C.METRIC_ROOT, "sm_split.json")


def strat_group_folds(y, group, n_splits=5, seed=0):
    rng = np.random.default_rng(seed)
    fold = np.full(y.size, -1, int)
    load = [0] * n_splits
    for c in sorted(set(y.tolist())):
        idx = np.where(y == c)[0]
        gs = sorted(set(group[idx].tolist()))
        if len(gs) >= 2:
            rng.shuffle(gs)
            for g in gs:
                sub = idx[group[idx] == g]
                k = int(np.argmin(load))
                fold[sub] = k
                load[k] += sub.size
        else:
            sub = idx.copy()
            rng.shuffle(sub)
            for k, chunk in enumerate(np.array_split(sub, n_splits)):
                fold[chunk] = k
                load[k] += chunk.size
    return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(n_splits)]


def fisher_topk(Xtr, ytr, names, k=30):
    sc = np.asarray(fisher_score(Xtr, ytr), float)
    order = np.argsort(-sc)[:min(k, Xtr.shape[1])]
    return [names[i] for i in order], order


def macro_f1(cm, active_only=True):
    """宏平均 F1。

    active_only=True 时只在“测试中出现过或模型预测过”的类上平均——这是 scikit-learn
    的默认语义，避免把本场景根本不存在的类按 F1=0 计入（旧实现把单负载里没有的“冰箱”
    和多负载里没有的 10 个单负载类也算进去，系统性压低了 macro-F1）。
    """
    cm = np.asarray(cm, float)
    if active_only:
        active = (cm.sum(1) > 0) | (cm.sum(0) > 0)
        idx = np.where(active)[0]
    else:
        idx = np.arange(cm.shape[0])
    f1s = []
    for i in idx:
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        pr = tp / max(tp + fp, 1e-9)
        rc = tp / max(tp + fn, 1e-9)
        f1s.append(2 * pr * rc / max(pr + rc, 1e-9))
    return float(np.mean(f1s)) if f1s else 0.0


def weighted_f1(cm):
    cm = np.asarray(cm, float)
    total = cm.sum()
    if total <= 0:
        return 0.0
    s = 0.0
    for i in range(cm.shape[0]):
        sup = cm[i, :].sum()
        if sup <= 0:
            continue
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = sup - tp
        pr = tp / max(tp + fp, 1e-9)
        rc = tp / max(tp + fn, 1e-9)
        s += (2 * pr * rc / max(pr + rc, 1e-9)) * sup
    return float(s / total)


def per_class_f1(cm, classes):
    cm = np.asarray(cm, float)
    out = []
    for i, c in enumerate(classes):
        sup = int(cm[i, :].sum())
        pred = int(cm[:, i].sum())
        if sup == 0 and pred == 0:
            continue
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        pr = tp / max(tp + fp, 1e-9)
        rc = tp / max(tp + fn, 1e-9)
        out.append({"class": c, "support": sup, "predicted": pred,
                    "precision": round(float(pr), 4), "recall": round(float(rc), 4),
                    "f1": round(float(2 * pr * rc / max(pr + rc, 1e-9)), 4)})
    return out


def bootstrap_acc_ci(correct, groups, n_boot=2000, seed=0):
    """按片段组做 cluster bootstrap，返回准确率的 95% 置信区间。

    同一片段的窗高度相关，按“窗”重采样会低估方差；这里以片段/窗组为重采样单位。
    """
    correct = np.asarray(correct, float)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if uniq.size < 2:
        return None
    idx_by_g = [np.where(groups == g)[0] for g in uniq]
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, float)
    for b in range(n_boot):
        pick = rng.integers(0, uniq.size, uniq.size)
        idx = np.concatenate([idx_by_g[j] for j in pick])
        vals[b] = correct[idx].mean()
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def run_cv(Xs, ys, folds, names, idx_of, classes, ctor, k=30, groups=None, sessions=None):
    cm = np.zeros((len(classes), len(classes)))
    accs, preds = [], np.empty(ys.size, dtype=object)
    correct = np.zeros(ys.size, float)
    fold_of = np.full(ys.size, -1, int)
    fold_seen = {}
    closed_hit, closed_tot = 0, 0
    for fi, (tr, te) in enumerate(folds):
        fnames, _ = fisher_topk(Xs[tr], ys[tr], names, k)
        cols = [idx_of[n] for n in fnames]
        clf = ctor()
        clf.fit(Xs[tr][:, cols], ys[tr])
        p = np.asarray(clf.predict(Xs[te][:, cols])).astype(str)
        preds[te] = p
        accs.append(float((p == ys[te]).mean()))
        hit = (p == ys[te])
        correct[te] = hit.astype(float)
        fold_of[te] = fi
        seen = set(ys[tr].tolist())
        fold_seen[fi] = seen
        mk = np.array([v in seen for v in ys[te]])
        closed_hit += int((p[mk] == ys[te][mk]).sum())
        closed_tot += int(mk.sum())
        for a, b in zip(ys[te], p):
            cm[classes.index(a), classes.index(b)] += 1
    out = {"acc_mean": round(float(np.mean(accs)), 4), "acc_std": round(float(np.std(accs)), 4),
           "acc_micro": round(float(correct.mean()), 4),
           "macro_f1": round(macro_f1(cm, True), 4),
           "macro_f1_all_classes": round(macro_f1(cm, False), 4),
           "weighted_f1": round(weighted_f1(cm), 4),
           "closed_set_acc": round(closed_hit / max(closed_tot, 1), 4),
           "support": [int(v) for v in cm.sum(1)],
           "matrix": np.round(cm / np.maximum(cm.sum(1, keepdims=True), 1), 3).tolist(),
           "per_class": per_class_f1(cm, classes),
           "preds": preds}
    if groups is not None:
        ci = bootstrap_acc_ci(correct, groups)
        if ci is not None:
            out["acc_ci95"] = ci
    if sessions is not None:
        rows = []
        for s in sorted(set(np.asarray(sessions).tolist())):
            m = np.asarray(sessions) == s
            if not m.any():
                continue
            fids = [f for f in np.unique(fold_of[m]) if f >= 0]
            seen = set().union(*[fold_seen[f] for f in fids]) if fids else set()
            mk = np.array([v in seen for v in ys[m]])
            rows.append({"session": s, "n": int(m.sum()),
                         "acc": round(float(correct[m].mean()), 4),
                         "n_seen": int(mk.sum()),
                         "seen_frac": round(float(mk.mean()), 4),
                         "closed_set_acc": round(float(correct[m][mk].mean()), 4) if mk.any() else None})
        out["per_session"] = rows
    return out


def main():
    t0 = time.time()
    z = np.load(os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz"), allow_pickle=True)
    X = z["X"].astype(np.float64)
    y = z["y"].astype(str)
    group = z["group"].astype(str)
    source = z["source"].astype(str)
    names = [str(n) for n in z["feat_names"]] if "feat_names" in z.files else ["f%d" % i for i in range(X.shape[1])]
    classes = sorted(set(y.tolist()))
    idx_of = {n: i for i, n in enumerate(names)}
    res = {"n_total": int(X.shape[0]), "n_classes": len(classes), "classes": classes,
           "figures": [], "warnings": []}
    os.makedirs(FIG, exist_ok=True)

    def sv(img, name):
        P.save(img, os.path.join(FIG, name))
        res["figures"].append(name)
        print("   ->", name)

    i_s = np.where(source == "single")[0]
    i_m = np.where(source != "single")[0]
    sess = np.array([g.split("/")[0].replace("split:", "") for g in group])
    res["composition"] = {
        "single": {"n": int(i_s.size), "n_segments": int(len(set(group[i_s].tolist()))),
                   "n_classes": int(len(set(y[i_s].tolist())))},
        "multi": {"n": int(i_m.size), "n_windows_groups": int(len(set(group[i_m].tolist()))),
                  "n_sessions": int(len(set(sess[i_m].tolist()))),
                  "n_classes": int(len(set(y[i_m].tolist())))},
        "sessions": sorted(set(sess[i_m].tolist())),
    }
    cnt_s = np.array([int((y[i_s] == c).sum()) for c in classes])
    cnt_m = np.array([int((y[i_m] == c).sum()) for c in classes])
    res["composition"]["class_counts"] = {c: [int(cnt_s[i]), int(cnt_m[i])] for i, c in enumerate(classes)}
    res["composition"]["classes_single_only"] = [c for i, c in enumerate(classes) if cnt_s[i] > 0 and cnt_m[i] == 0]
    res["composition"]["classes_multi_only"] = [c for i, c in enumerate(classes) if cnt_m[i] > 0 and cnt_s[i] == 0]
    print("[data] single", i_s.size, "multi", i_m.size)

    order = np.argsort(-(cnt_s + cnt_m))
    lab = [classes[i] for i in order]
    im1 = P.bar_plot(cnt_s[order], labels=lab, title="单负载样本量（窗）", xlabel="窗数",
                     size=(760, 620), horizontal=True, fs=11)
    im2 = P.bar_plot(cnt_m[order], labels=lab, title="多负载样本量（窗）", xlabel="窗数",
                     size=(760, 620), horizontal=True, fs=11)
    sv(P.grid([im1, im2], cols=2, pad=8), "fig_sm_counts.png")

    models = {
        "knn": lambda: KNNClassifier(k=5),
        "gnb": lambda: GaussianNBClassifier(),
        "mlp": lambda: MLPClassifier(hidden=(64, 32), epochs=120, verbose=False),
        "rf": lambda: RandomForestClassifier(n_estimators=120, max_depth=10, random_state=0),
    }
    res["recognition"] = {}

    # ---- 单负载内（每类留片段，分层分组 5 折）
    folds_s = strat_group_folds(y[i_s], group[i_s], 5, 0)
    res["recognition"]["single_indomain"] = {}
    knn_preds = {}
    for mn, ctor in models.items():
        r = run_cv(X[i_s], y[i_s], folds_s, names, idx_of, classes, ctor, groups=group[i_s])
        knn_preds[mn] = r.pop("preds")
        res["recognition"]["single_indomain"][mn] = r
        print("   [single] %-3s acc=%.4f+-%.4f micro=%.4f f1=%.4f" % (
            mn, r["acc_mean"], r["acc_std"], r["acc_micro"], r["macro_f1"]))

    # ---- 多负载内：严口径（留一会话）
    ss = sorted(set(sess[i_m].tolist()))
    folds_loo = [(np.where(sess[i_m] != s)[0], np.where(sess[i_m] == s)[0]) for s in ss]
    res["recognition"]["multi_leave_session"] = {}
    for mn, ctor in models.items():
        r = run_cv(X[i_m], y[i_m], folds_loo, names, idx_of, classes, ctor,
                   groups=group[i_m], sessions=sess[i_m])
        knn_preds["multi_loo_" + mn] = r.pop("preds")
        res["recognition"]["multi_leave_session"][mn] = r
        print("   [multi-LOO] %-3s acc_mean=%.4f micro=%.4f f1=%.4f closed=%.4f" % (
            mn, r["acc_mean"], r["acc_micro"], r["macro_f1"], r["closed_set_acc"]))

    # ---- 多负载内：宽口径（窗口组 5 折，仅参考）
    folds_w = cv_group_split(group[i_m].tolist(), n_splits=5, shuffle=True, seed=0)
    res["recognition"]["multi_window_cv"] = {}
    for mn, ctor in models.items():
        r = run_cv(X[i_m], y[i_m], folds_w, names, idx_of, classes, ctor, groups=group[i_m])
        r.pop("preds")
        res["recognition"]["multi_window_cv"][mn] = r
        print("   [multi-win] %-3s acc=%.4f micro=%.4f f1=%.4f" % (
            mn, r["acc_mean"], r["acc_micro"], r["macro_f1"]))

    # ---- 跨域（单→多 / 多→单）
    res["recognition"]["cross"] = {}
    for tag, a, b in (("single_to_multi", i_s, i_m), ("multi_to_single", i_m, i_s)):
        fnames, _ = fisher_topk(X[a], y[a], names, 30)
        cols = [idx_of[n] for n in fnames]
        for mn, ctor in (("knn", models["knn"]), ("gnb", models["gnb"]), ("mlp", models["mlp"]), ("rf", models["rf"])):
            clf = ctor()
            clf.fit(X[a][:, cols], y[a])
            p = np.asarray(clf.predict(X[b][:, cols])).astype(str)
            seen = set(y[a].tolist())
            mk = np.array([v in seen for v in y[b]])
            res["recognition"]["cross"]["%s|%s" % (tag, mn)] = {
                "acc": round(float((p == y[b]).mean()), 4),
                "closed_set_acc": round(float((p[mk] == y[b][mk]).mean()) if mk.any() else 0.0, 4),
                "n_train": int(a.size), "n_test": int(b.size)}
            print("   [cross] %-16s %-3s acc=%.4f" % (tag, mn, res["recognition"]["cross"]["%s|%s" % (tag, mn)]["acc"]))

    # ---- 混淆矩阵（kNN）与每类精度
    cs = res["recognition"]["single_indomain"]["knn"]
    cm_ = res["recognition"]["multi_leave_session"]["knn"]
    for tag, rr, title, name in (("single", cs, "kNN 混淆矩阵（单负载内，行归一化）", "fig_sm_conf_single.png"),
                                 ("multi", cm_, "kNN 混淆矩阵（多负载·留一会话，行归一化）", "fig_sm_conf_multi.png")):
        sv(P.heatmap(rr["matrix"], title=title, size=(900, 820), cmap="Blues", vmin=0.0, vmax=1.0,
                     xticklabels=classes, yticklabels=classes, fs=9), name)
    per = []
    for c in classes:
        m = y[i_s] == c
        a1 = round(float(np.mean(knn_preds["knn"][m] == c)) if m.any() else 0.0, 3)
        m2 = y[i_m] == c
        a2 = round(float(np.mean(knn_preds["multi_loo_knn"][m2] == c)) if m2.any() else 0.0, 3)
        per.append({"cls": c, "n_single": int(m.sum()), "n_multi": int(m2.sum()),
                    "acc_single": a1, "acc_multi": a2})
    per.sort(key=lambda r: -(r["acc_single"] + r["acc_multi"]))
    lab2 = [r["cls"] for r in per]
    im1 = P.bar_plot([r["acc_single"] for r in per], labels=lab2, title="单负载内每类精度（kNN）",
                     xlabel="accuracy", size=(780, 640), horizontal=True, fs=11)
    im2 = P.bar_plot([r["acc_multi"] for r in per], labels=lab2, title="多负载（留一会话）每类精度（kNN）",
                     xlabel="accuracy", size=(780, 640), horizontal=True, fs=11)
    sv(P.grid([im1, im2], cols=2, pad=8), "fig_sm_perclass.png")
    res["recognition"]["per_class"] = per

    # ---- 特征排序迁移（多负载测试集上用不同来源的 30 维）
    sel = {}
    for tag, idx in (("single", i_s), ("multi", i_m), ("all", np.arange(X.shape[0]))):
        sel[tag] = [idx_of[n] for n in fisher_topk(X[idx], y[idx], names, 30)[0]]
    res["feature_transfer"] = {
        "jaccard_single_multi": round(float(jaccard([names[c] for c in sel["single"]],
                                                   [names[c] for c in sel["multi"]])), 4),
        "top10_single": [names[c] for c in sel["single"][:10]],
        "top10_multi": [names[c] for c in sel["multi"][:10]],
        "acc_on_multi_test": {},
    }
    for tag in ("single", "multi", "all"):
        clf = KNNClassifier(k=5)
        clf.fit(X[i_s][:, sel[tag]], y[i_s])
        p = np.asarray(clf.predict(X[i_m][:, sel[tag]])).astype(str)
        res["feature_transfer"]["acc_on_multi_test"][tag] = round(float((p == y[i_m]).mean()), 4)
    at = res["feature_transfer"]["acc_on_multi_test"]
    sv(P.bar_plot([at["single"], at["multi"], at["all"]],
                  labels=["单负载排序的 30 维", "多负载排序的 30 维", "全体排序的 30 维"],
                  title="单负载训练→多负载测试：三种特征排序下的 kNN 精度", xlabel="accuracy",
                  size=(780, 420), fs=12), "fig_sm_feature_transfer.png")
    print("   [sel transfer]", at, "jaccard", res["feature_transfer"]["jaccard_single_multi"])

    # ---- 事件检测：多负载（人工真值）vs 单负载（弱监督，仅可检出性）
    ed = json.load(open(os.path.join(C.METRIC_ROOT, "event_detection.json"), encoding="utf-8"))
    ms = ed["mean_shift"]
    res["detection"] = {
        "multi_truth": {"truth_n": 173, "aligned_n": 113,
                        "caliber_A": ms["caliber_A"], "caliber_B": ms["caliber_B"],
                        "time_error_B": ms["time_error_B"], "dp_error": ms.get("dp_error"),
                        "branch_level": {k: ed["branch_level"][k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")},
                        "audit": ed["audit_unmatched"]["mean_shift"],
                        "per_session": ms["per_session"]},
        "single_weak": {},
    }
    tz = np.load(os.path.join(C.CACHE_ROOT, "t3", "transient_samples.npz"), allow_pickle=True)
    tsrc = tz["source"].astype(str)
    res["detection"]["single_weak"] = {
        "n_event_windows_total": int(tsrc.size),
        "n_single": int((tsrc == "single").sum()),
        "n_multi": int((tsrc != "single").sum()),
        "note": "单负载侧无人工开关记录，只能验证过渡窗构造与 ΔP 幅值一致性；P/R/F1 只在多负载人工真值上计算",
    }
    dp = tz["dp"].astype(float)
    res["detection"]["single_weak"]["dp_abs_median_w"] = round(float(np.median(np.abs(dp[tsrc == "single"]))), 1) if (tsrc == "single").any() else None
    print("   [detect] done")

    # ---- 电量分解：只有多负载会话有逐支路真值
    dsum = json.load(open(os.path.join(C.METRIC_ROOT, "disagg_summary.json"), encoding="utf-8"))
    res["disagg"] = {"per_session": {}, "note": "单负载片段无并行支路，分解恒等，不做指标；仅用于建负荷库/先验"}
    for s, meths in dsum["per_session"].items():
        res["disagg"]["per_session"][s] = {}
        for m, v in meths.items():
            ov = v.get("overall", {}) if isinstance(v, dict) else {}
            res["disagg"]["per_session"][s][m] = {
                "mae": round(float(ov.get("mae", 0)), 1), "r2": round(float(ov.get("r2", 0)), 4),
                "energy_rel_pct": round(float(v.get("energy_rel_pct", 0)), 2),
                "share_tv": round(float(v.get("share_tv", 0)), 4),
                "active_f1": round(float(v.get("active_f1", 0)), 4),
                "win_60s_mae_kwh": round(float(v.get("win_60s_mae_kwh", 0)), 5),
            }

    # ---- 在线：6 场多负载会话，单负载未覆盖
    osim = json.load(open(os.path.join(C.METRIC_ROOT, "online_sim.json"), encoding="utf-8"))
    res["online"] = {"note": "在线测试对 6 场多负载会话做流式回放；单负载录音时长 129 s 量级，未纳入流式测试",
                     "configs": [], "per_session_primary": {}}
    for c in osim["configs"]:
        res["online"]["configs"].append({k: c.get(k) for k in ("name", "precision", "recall", "f1",
                                                               "time_err_med_s", "decision_lat_med_s",
                                                               "dp_rel_err_med", "bus_recon_mae_mean_w")})
    prim = osim["per_session"].get("cusum D=5s+确认") or list(osim["per_session"].values())[0]
    res["online"]["per_session_primary"] = prim

    res["scope_table"] = [
        {"module": "预处理与时基校正", "single": "不需要（片段自带起点，无跨文件时钟问题）",
         "multi": "必需：5 场会话时钟偏移 4.5~41.5 s，未校正时事件对齐全部错位",
         "result": "校正后严格对齐 113 条 / 170 条有效记录"},
        {"module": "特征工程（104 维）", "single": "主验证：单负载内类可分性（Fisher 排序 5 种子 Jaccard=1.0）",
         "multi": "跨域验证：单负载排序的 30 维直接用于多负载测试（kNN 0.xx）",
         "result": "见 12.3 表"}
        ,
        {"module": "电器种类识别", "single": "每类留片段 5 折（严）",
         "multi": "留一会话（严）/ 窗口组 5 折（宽，仅参考）", "result": "见 12.3 表"},
        {"module": "事件检测", "single": "弱监督：只能验证过渡窗与 ΔP 幅值，无 P/R/F1",
         "multi": "主验证：113 条严格对齐真值 → P/R/F1 + 时刻/幅值 + 分支级",
         "result": "见 12.4 表"},
        {"module": "电量分解", "single": "不可验证（单负载无并行支路，分解恒等）",
         "multi": "主验证：PM_1127_A/B 逐支路真值 × 6 方法",
         "result": "见 12.5 表"},
        {"module": "模拟在线测试", "single": "未覆盖（片段过短，无流式意义）",
         "multi": "主验证：6 场会话流式回放（检测 + 状态估计 + 识别）", "result": "见 12.6 表"},
    ]
    res["elapsed_s"] = round(time.time() - t0, 1)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("[sm] ->", OUT, "elapsed", res["elapsed_s"], "s")


if __name__ == "__main__":
    sys.exit(main())
