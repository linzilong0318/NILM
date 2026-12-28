# -*- coding: utf-8 -*-
"""s45_open_set_enroll.py —— 开放集拒识 + 现场每类标注 2 窗重训 kNN 可执行验证。

流程（严格按照 s36b E3 的留会话协议，保证可复现 95.17%）
--------------------------------------------------------
对每个有统计意义的留出会话（AM 482 窗、PM_batch1 655 窗；PM_batch2 仅 6 窗跳过）：
  1) 用其余会话训练：Fisher-30 特征选择（只在训练集上算）+ z-score（只用训练集统计量）
     + KNN(k=5, distance-weighted)；
  2) 开放集拒识（部署首日、尚未入库新类）：
       - 拒识分数 = 到训练集最近 5 个样本的平均负距离（open_set.knn_distance_score）；
       - 门限用训练集 LOO 距离的 5% 分位（目标已知类接受率 95%，不用测试集信息）；
       - 在留出会话统计 AUROC、已知接受率、未知类拒识率、接受样本上的准确率、
         开集准确率（正确接受已知 + 拒识未知）；
  3) 现场入库：按类从留出会话标注 2 个窗（含已知类漂移样本与未知新类；与 E3 同种子、
     被标注窗从测试集剔除），把新样本加入训练集（新类同时进入标签空间）重训 kNN；
  4) 在剩余测试窗评估全样本准确率；两折按测试窗数加权得到 95.17%（目标）。

依赖：numpy、nilm_jx（纯 numpy，无 sklearn/scipy）。
输出：
  outputs/metrics/open_set_enroll.json
  outputs/metrics/open_set_enroll_detail.csv
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C
from nilm_jx.features import selection as SEL
from nilm_jx.models import knn as KNN
from nilm_jx.models import open_set as OS

FEAT_PATH = os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz")
OUT = os.path.join(C.METRIC_ROOT, "open_set_enroll.json")
CSV_OUT = os.path.join(C.METRIC_ROOT, "open_set_enroll_detail.csv")

NS = [0, 2, 5]
SEEDS = [7, 17, 27]
TOPK = 30
K_NEIGHBOR = 5
TARGET_KNOWN_ACCEPT = 0.95


def session_names(grp):
    return np.array([g.split(":")[1].split("/")[0].replace("20261126_multiload_", "")
                     if ":" in g else g.split("/")[0].replace("split:", "").replace("20261126_multiload_", "")
                     for g in grp])


def knn_dist_matrix_scores(A, B, k=5):
    """A 中每个点到 B 的最近 k 点平均负距离（与 open_set.knn_distance_score 同义）。"""
    return OS.knn_distance_score(np.asarray(A, float), np.asarray(B, float), k=k)


def train_loo_threshold(Xtr, groups=None, k=5, target_accept=0.95):
    """训练集 LOO 已知类分数与门限（不碰测试集）。

    groups 给出时采用留一片段组（leave-one-group-out）距离标定：排除同片段/同组样本，
    使标定分数接近“新片段/新会话”的距离分布；否则为普通 leave-one-out（同片段近邻会使
    距离过小、门限偏严）。
    """
    X = np.asarray(Xtr, float)
    n = X.shape[0]
    kk = min(k, max(1, n - 1))
    Xn = (X ** 2).sum(axis=1)
    d2 = Xn[None, :] - 2.0 * (X @ X.T) + Xn[:, None]
    np.maximum(d2, 0.0, out=d2)
    if groups is not None:
        ga = np.asarray(groups)
        d2[ga[:, None] == ga[None, :]] = np.inf
    else:
        np.fill_diagonal(d2, np.inf)
    part = np.partition(d2, kk - 1, axis=1)[:, :kk]
    scores = -np.sqrt(np.maximum(part.mean(axis=1), 0.0))
    thr = float(np.quantile(scores, 1.0 - target_accept))
    return scores, thr


def load_data():
    z = np.load(FEAT_PATH, allow_pickle=True)
    X = np.asarray(z["X"], dtype=float)
    y = np.asarray(z["y"]).astype(str)
    grp = np.asarray(z["group"]).astype(str)
    src = np.asarray(z["source"]).astype(str)
    m = src == "split"
    X, y, grp = X[m], y[m], grp[m]
    sess = session_names(grp)
    return X, y, sess, grp


def main():
    t0 = time.time()
    X, y, sess, grp = load_data()
    print("[1] 载入多负载稳态特征: n=%d, classes=%d, sessions=%s" % (
        X.shape[0], len(set(y.tolist())), sorted(set(sess.tolist()))))
    folds = sorted(set(sess.tolist()))
    rows_out = []
    result = {"generated_by": "scripts/s45_open_set_enroll.py",
              "protocol": "留一会话 + Fisher30(仅训练集) + z-score(训练集统计) + KNN(k=5)；"
                          "开放集拒识分数=kNN 最近 5 距离，门限=训练集留一组(leave-one-group-out) 5% 分位"
                          "（目标已知接受率95%，不用测试集信息）；每类新增 n 个标注窗（同 E3 种子，标注窗从测试集剔除）重训 kNN",
              "ns": NS, "seeds": SEEDS, "folds": {}, "skipped": {}, "weighted": {}, "elapsed_s": None}
    for hold in folds:
        te_all = np.where(sess == hold)[0]
        tr0 = np.where(sess != hold)[0]
        if te_all.size < 30:
            result["skipped"][hold] = {"n_holdout": int(te_all.size), "reason": "留出窗太少(<30)"}
            continue
        np.random.seed(0)
        cols_mask = SEL.rank_topk(SEL.fisher_score(X[tr0], y[tr0]), TOPK)
        cols = np.where(cols_mask)[0]
        mu = X[tr0][:, cols].mean(axis=0)
        sd = X[tr0][:, cols].std(axis=0) + 1e-9
        Xs = (X[:, cols] - mu) / sd
        classes_train = sorted(set(y[tr0].tolist()))
        classes_hold = sorted(set(y[te_all].tolist()))
        unseen_classes = sorted(set(classes_hold) - set(classes_train))
        seen_mask = np.array([v in classes_train for v in y[te_all]])
        unseen_mask = ~seen_mask

        # ---- 基线模型 + 开放集拒识（入库前） ----
        base = KNN.KNNClassifier(k=K_NEIGHBOR)
        base.fit(Xs[tr0], y[tr0])
        p_base = np.asarray(base.predict(Xs[te_all])).astype(str)
        acc_base = float(np.mean(p_base == y[te_all]))
        closed_base = float(np.mean(p_base[seen_mask] == y[te_all][seen_mask])) if seen_mask.any() else None
        # 开放集分数（越大越像已知类）
        scores_all = knn_dist_matrix_scores(Xs[te_all], Xs[tr0], k=K_NEIGHBOR)
        # 用训练集留一组（leave-one-group-out）标定门限（只用训练集，避免同片段近邻使门限偏严）
        _, thr = train_loo_threshold(Xs[tr0], groups=grp[tr0], k=K_NEIGHBOR,
                                     target_accept=TARGET_KNOWN_ACCEPT)
        s_known, s_unk = scores_all[seen_mask], scores_all[unseen_mask]
        auroc = float(OS.auroc(s_known, s_unk)) if s_known.size and s_unk.size else None
        known_accept = float((s_known >= thr).mean()) if s_known.size else None
        unk_reject = float((s_unk < thr).mean()) if s_unk.size else None
        accepted = scores_all >= thr
        known_correct_accepted = int(((p_base == y[te_all]) & accepted & seen_mask).sum())
        n_known_acc = max(int((accepted & seen_mask).sum()), 1)
        osa = (known_correct_accepted + int(((~accepted) & unseen_mask).sum())) / max(te_all.size, 1)
        os_metrics = {
            "n_holdout": int(te_all.size), "n_seen_windows": int(seen_mask.sum()),
            "n_unseen_windows": int(unseen_mask.sum()), "unseen_classes": unseen_classes,
            "seen_classes": sorted(set(classes_hold) - set(unseen_classes)),
            "closed_set_acc_before": round(closed_base, 4) if closed_base is not None else None,
            "full_sample_acc_before": round(acc_base, 4),
            "auroc_knn": round(auroc, 4) if auroc is not None else None,
            "threshold_train_loo": round(thr, 4),
            "target_known_accept": TARGET_KNOWN_ACCEPT,
            "known_accept_rate_at_thr": round(known_accept, 4) if known_accept is not None else None,
            "unknown_reject_rate_at_thr": round(unk_reject, 4) if unk_reject is not None else None,
            "known_acc_among_accepted": round(known_correct_accepted / n_known_acc, 4),
            "open_set_acc_before": round(float(osa), 4),
            "n_unknown_windows_flagged": int(((~accepted) & unseen_mask).sum()),
        }
        result["folds"][hold] = {"n_train": int(tr0.size), "n_holdout": int(te_all.size),
                                 "n_added_2": None, "open_set_before": os_metrics, "curves": []}

        # ---- 每类 n 窗入库 ----
        curve = []
        for nn in NS:
            seed_accs, seed_added, seed_test = [], [], []
            for sd_ in SEEDS:
                rng = np.random.default_rng(1000 * sd_ + nn)
                add = []
                if nn > 0:
                    for c in sorted(set(y[te_all])):
                        cand = te_all[y[te_all] == c]
                        if cand.size:
                            add.extend(rng.choice(cand, size=min(nn, int(cand.size)), replace=False).tolist())
                add = np.array(sorted(set(add)), dtype=int)
                te = np.setdiff1d(te_all, add)
                if te.size == 0:
                    continue
                tr = np.concatenate([tr0, add])
                mdl = KNN.KNNClassifier(k=K_NEIGHBOR)
                mdl.fit(Xs[tr], y[tr])
                pr = np.asarray(mdl.predict(Xs[te])).astype(str)
                acc = float(np.mean(pr == y[te]))
                # 按类召回（enrolled 新类是否识别）
                per_cls = {}
                for c in sorted(set(y[te])):
                    m_c = y[te] == c
                    per_cls[c] = round(float(np.mean(pr[m_c] == c)), 4)
                seed_accs.append(acc)
                seed_added.append(int(add.size))
                seed_test.append(int(te.size))
                rows_out.append({"fold": hold, "n_per_class": nn, "seed": sd_,
                                 "n_added": int(add.size), "n_test": int(te.size),
                                 "acc": round(acc, 5),
                                 "n_unseen_classes_before": len(unseen_classes),
                                 "auroc_knn_before": round(auroc, 4) if auroc is not None else "",
                                 "unknown_reject_rate_before": round(unk_reject, 4) if unk_reject is not None else ""})
                if nn == 2:
                    result["folds"][hold]["enrolled_classes_detail"] = {
                        c: {"n_in_holdout": int((y[te_all] == c).sum()),
                            "recall_after": per_cls.get(c)} for c in sorted(set(y[te_all]))}
            curve.append({"n_per_class": nn,
                          "n_added": int(np.mean(seed_added)) if seed_added else 0,
                          "n_test": int(np.mean(seed_test)) if seed_test else 0,
                          "acc": round(float(np.mean(seed_accs)), 4) if seed_accs else None,
                          "acc_std": round(float(np.std(seed_accs)), 4) if seed_accs else None,
                          "acc_per_seed": [round(float(a), 4) for a in seed_accs]})
            if nn == 2:
                result["folds"][hold]["n_added_2"] = curve[-1]["n_added"]
                result["folds"][hold]["n_test_2"] = curve[-1]["n_test"]
                result["folds"][hold]["acc_2"] = curve[-1]["acc"]
                result["folds"][hold]["acc_2_std"] = curve[-1]["acc_std"]
        result["folds"][hold]["curves"] = curve
        print("[2] 留出 %-10s: 入库前全样本 %.2f%% (闭集 %.2f%%; 开放集 AUROC %.3f, 未知拒识 %.1f%%) -> 2窗/类 acc %.2f%% (±%.2f%%, 新增 %d 窗, 测试 %d 窗)" % (
            hold, 100 * acc_base, 100 * (closed_base or 0), auroc or 0, 100 * (unk_reject or 0),
            100 * (result["folds"][hold]["acc_2"] or 0), 100 * (result["folds"][hold]["acc_2_std"] or 0),
            result["folds"][hold]["n_added_2"], result["folds"][hold]["n_test_2"]))

    # ---- 两折按测试窗数加权 ----
    weighted = {}
    for nn in NS:
        vals = [(result["folds"][h]["curves"][NS.index(nn)]["acc"],
                 result["folds"][h]["curves"][NS.index(nn)]["n_test"])
                for h in result["folds"]]
        vals = [(a, n) for a, n in vals if a is not None and n]
        tot = sum(n for _, n in vals)
        wacc = sum(a * n for a, n in vals) / max(tot, 1)
        weighted[str(nn)] = {"acc_weighted": round(float(wacc), 4),
                             "n_test_total": int(tot),
                             "n_added_total": int(sum(result["folds"][h]["curves"][NS.index(nn)]["n_added"]
                                                      for h in result["folds"]))}
    result["weighted"] = weighted
    result["verify_target"] = {
        "target": 0.9517, "metric": "两折（AM/PM_batch1）按测试窗数加权的 2 窗/类全样本准确率",
        "actual": weighted["2"]["acc_weighted"],
        "passed": bool(abs(weighted["2"]["acc_weighted"] - 0.9517) <= 0.001),
    }
    result["elapsed_s"] = round(time.time() - t0, 1)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    with open(CSV_OUT, "w", encoding="utf-8-sig", newline="") as f:
        cols = ["fold", "n_per_class", "seed", "n_added", "n_test", "acc",
                "n_unseen_classes_before", "auroc_knn_before", "unknown_reject_rate_before"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    print("[3] 汇总: n=0 加权 %.2f%% | n=2 加权 %.2f%% | n=5 加权 %.2f%%" % (
        100 * weighted["0"]["acc_weighted"], 100 * weighted["2"]["acc_weighted"],
        100 * weighted["5"]["acc_weighted"]))
    print("[4] 验证目标 95.17%%: actual=%.4f passed=%s" % (
        result["verify_target"]["actual"], result["verify_target"]["passed"]))
    print("[5] 输出:", OUT, "|", CSV_OUT)
    return 0 if result["verify_target"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
