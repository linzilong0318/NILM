# -*- coding: utf-8 -*-
"""s36_feature_ablation.py —— 特征组消融（104 维 = 8 个物理域）。

回答一个此前报告没有单独量化的问题：**哪一类特征真正支撑识别，哪一类是冗余的？**
做法：
- 8 个特征域（power / current / harm / tf / shape / wave / env / vi），逐域单独训练；
- 再按固定顺序做累积消融（power → +current → +harm → … → 全 104 维）；
- 统一用 P2 分组 5 折（按切分片段分组，无同片段泄漏），模型 kNN(k=5) 与随机森林(120)；
- 组内不做 Fisher 选择（否则测到的是“选择后的残余信息”，不是该域本身的信息量）。

产物：
    outputs/metrics/feature_ablation.json
    outputs/figures/t7/fig_feat_ablation.png
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C
from nilm_jx.evaluate.metrics import cv_group_split
from nilm_jx.models.knn import KNNClassifier
from nilm_jx.models.tree import RandomForestClassifier
from nilm_jx.utils import plot as P

OUT = os.path.join(C.METRIC_ROOT, "feature_ablation.json")
FIG = os.path.join(C.FIG_ROOT, "t7", "fig_feat_ablation.png")
SPEC = os.path.join(C.OUTPUT_ROOT, "features", "steady_feature_spec.md")
GROUP_ORDER = ["power", "current", "harm", "tf", "shape", "wave", "env", "vi"]
GROUP_CN = {"power": "功率", "current": "电流/电压", "harm": "谐波",
            "tf": "频带/时频", "shape": "谱形", "wave": "波形", "env": "包络", "vi": "V-I 轨迹"}


def load_groups():
    g = {}
    for line in open(SPEC, encoding="utf-8"):
        m = re.match(r"\|\s*\d+\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|", line)
        if m:
            g[m.group(1).strip()] = m.group(2).strip()
    return g


def macro_f1(cm):
    cm = np.asarray(cm, float)
    f1s = []
    for i in range(cm.shape[0]):
        if cm[i, :].sum() == 0 and cm[:, i].sum() == 0:
            continue
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        pr = tp / max(tp + fp, 1e-9)
        rc = tp / max(tp + fn, 1e-9)
        f1s.append(2 * pr * rc / max(pr + rc, 1e-9))
    return float(np.mean(f1s)) if f1s else 0.0


def run_set(X, y, folds, classes, cols, ctor):
    cm = np.zeros((len(classes), len(classes)))
    correct = np.zeros(y.size, float)
    for tr, te in folds:
        clf = ctor()
        clf.fit(X[tr][:, cols], y[tr])
        p = np.asarray(clf.predict(X[te][:, cols])).astype(str)
        correct[te] = (p == y[te]).astype(float)
        for a, b in zip(y[te], p):
            cm[classes.index(a), classes.index(b)] += 1
    return {"acc": round(float(correct.mean()), 4),
            "macro_f1": round(macro_f1(cm), 4),
            "n_features": int(len(cols))}


def main():
    t0 = time.time()
    z = np.load(os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz"), allow_pickle=True)
    X = z["X"].astype(np.float64)
    y = z["y"].astype(str)
    group = z["group"].astype(str)
    names = [str(n) for n in z["feat_names"]]
    classes = sorted(set(y.tolist()))
    folds = cv_group_split(group.tolist(), n_splits=5, shuffle=True, seed=0)
    gmap = load_groups()
    idx_of = {n: i for i, n in enumerate(names)}

    # 校验：每个特征都有域，且 8 个域齐全
    missing = [n for n in names if n not in gmap]
    if missing:
        raise SystemExit("特征缺少域标签：%s" % missing[:10])
    cols_by_g = {g: [idx_of[n] for n in names if gmap[n] == g] for g in GROUP_ORDER}
    for g in GROUP_ORDER:
        if not cols_by_g[g]:
            raise SystemExit("空特征域：%s" % g)

    models = {"knn": lambda: KNNClassifier(k=5),
              "rf": lambda: RandomForestClassifier(n_estimators=120, max_depth=10, random_state=0)}
    res = {"n_samples": int(X.shape[0]), "n_classes": len(classes), "n_features": int(X.shape[1]),
           "groups": {g: {"cn": GROUP_CN[g], "n_features": len(cols_by_g[g])} for g in GROUP_ORDER},
           "protocol": "P2 分组 5 折（group=切分片段，seed=0）",
           "single": {}, "cumulative": {}, "note": "组内不做 Fisher 选择；累积顺序按 GROUP_ORDER"}

    for mn, ctor in models.items():
        res["single"][mn] = {}
        for g in GROUP_ORDER:
            r = run_set(X, y, folds, classes, cols_by_g[g], ctor)
            res["single"][mn][g] = r
            print("  [single] %-3s %-8s dim=%3d acc=%.4f f1=%.4f" % (mn, g, r["n_features"], r["acc"], r["macro_f1"]))

    for mn, ctor in models.items():
        res["cumulative"][mn] = {}
        cols = []
        for g in GROUP_ORDER:
            cols = cols + cols_by_g[g]
            r = run_set(X, y, folds, classes, cols, ctor)
            res["cumulative"][mn][g] = r
            print("  [cum]    %-3s +%-8s dim=%3d acc=%.4f f1=%.4f" % (mn, g, r["n_features"], r["acc"], r["macro_f1"]))

    # 全量基线（与 §3.5 P2 的 full 结果应一致；这里不选特征）
    for mn, ctor in models.items():
        r = run_set(X, y, folds, classes, list(range(X.shape[1])), ctor)
        res.setdefault("all_features", {})[mn] = r
        print("  [all]    %-3s dim=%3d acc=%.4f f1=%.4f" % (mn, r["n_features"], r["acc"], r["macro_f1"]))

    # 图：单域精度 / 累积精度
    labels = [GROUP_CN[g] for g in GROUP_ORDER]
    im1 = P.bar_plot([res["single"]["knn"][g]["acc"] for g in GROUP_ORDER], labels=labels,
                     title="单域特征 kNN 精度（P2 分组 5 折）", xlabel="accuracy",
                     size=(760, 460), horizontal=True, fs=11)
    im2 = P.bar_plot([res["single"]["rf"][g]["acc"] for g in GROUP_ORDER], labels=labels,
                     title="单域特征 随机森林 精度（P2 分组 5 折）", xlabel="accuracy",
                     size=(760, 460), horizontal=True, fs=11)
    P.save(P.grid([im1, im2], cols=2, pad=8), FIG)
    res["figure"] = os.path.relpath(FIG, C.OUTPUT_ROOT).replace("\\", "/")
    res["elapsed_s"] = round(time.time() - t0, 1)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("[ablation] ->", OUT, "elapsed", res["elapsed_s"], "s")


if __name__ == "__main__":
    sys.exit(main())
