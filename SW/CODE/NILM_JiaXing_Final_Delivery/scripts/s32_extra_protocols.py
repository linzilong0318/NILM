# -*- coding: utf-8 -*-
"""s32_extra_protocols.py —— 补齐 §12 需要的两个补充口径，并合并回 sm_split.json。

为什么需要：
- 单负载里 21 类中 20 类只有 1 个片段，唯一有 6 个片段的是 LED 照明 → “留片段”严格口径只能在
  LED 上做；其余类只能做“同片段时间划分”，因此单负载指标只能当**同分布上限**看。
- 多负载只有 3 场会话进入稳态集（AM 482 窗 / PM_batch1 655 窗 / PM_batch2 6 窗），留一会话时
  AM 的洗衣机/冰箱等类在训练集中不存在 → 全样本 acc 会被“未见类”拖到 0.63，必须同时给闭集 acc
  与未见类占比，并补“会话内时间外推（前 70% 训练 / 后 30% 测试）”。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C
from nilm_jx.features.selection import fisher_score
from nilm_jx.models.knn import KNNClassifier
from nilm_jx.models.mlp import MLPClassifier
from nilm_jx.models.naive_bayes import GaussianNBClassifier
from nilm_jx.models.tree import RandomForestClassifier

OUT = os.path.join(C.METRIC_ROOT, "sm_split.json")
MODELS = {
    "knn": lambda: KNNClassifier(k=5),
    "gnb": lambda: GaussianNBClassifier(),
    "mlp": lambda: MLPClassifier(hidden=(64, 32), epochs=120, verbose=False),
    "rf": lambda: RandomForestClassifier(n_estimators=120, max_depth=10, random_state=0),
}


def fisher_cols(Xtr, ytr, k=30):
    sc = np.asarray(fisher_score(Xtr, ytr), float)
    return np.argsort(-sc)[:min(k, Xtr.shape[1])]


def measure_fit(clf, Xtr, cols, ytr, Xte, yte):
    clf.fit(Xtr[:, cols], ytr)
    p = np.asarray(clf.predict(Xte[:, cols])).astype(str)
    seen = set(ytr.tolist())
    mk = np.array([v in seen for v in yte])
    closed = float((p[mk] == yte[mk]).mean()) if mk.any() else 0.0
    return round(float((p == yte).mean()), 4), round(closed, 4), int(mk.sum()), int(yte.size), p


def main():
    res = json.load(open(os.path.join(C.METRIC_ROOT, "sm_split.json"), encoding="utf-8"))
    z = np.load(os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz"), allow_pickle=True)
    X = z["X"].astype(np.float64)
    y = z["y"].astype(str)
    group = z["group"].astype(str)
    source = z["source"].astype(str)
    t_center = z["t_center"].astype(float)
    sess = np.array([g.split("/")[0].replace("split:", "") for g in group])
    i_s = np.where(source == "single")[0]
    i_m = np.where(source != "single")[0]
    extra = {}

    # ---- ① 单负载里唯一有多个片段的类（LED 照明）：留片段 5 折
    cls_multi = []
    for c in sorted(set(y[i_s].tolist())):
        nseg = len(set(group[i_s][y[i_s] == c].tolist()))
        if nseg >= 2:
            cls_multi.append((c, nseg))
    extra["single_leave_segment"] = {"classes": cls_multi, "rows": {}}
    if cls_multi:
        c = cls_multi[0][0]
        sub = i_s[y[i_s] == c]
        segs = sorted(set(group[sub].tolist()))
        accs = []
        for s in segs:
            te = sub[group[sub] == s]
            tr = sub[group[sub] != s]
            cols = fisher_cols(X[tr], y[tr])
            clf = MODELS["knn"]()
            clf.fit(X[tr][:, cols], y[tr])
            p = np.asarray(clf.predict(X[te][:, cols])).astype(str)
            accs.append(float((p == y[te]).mean()))
        extra["single_leave_segment"]["rows"][c] = {
            "n_segments": len(segs), "acc_mean": round(float(np.mean(accs)), 4),
            "acc_std": round(float(np.std(accs)), 4), "folds": [round(a, 4) for a in accs]}

    # ---- ② 多负载：会话内时间外推（每场按 t_center 前 70% 训练 / 后 30% 测试，合并测试）
    tr_all, te_all = [], []
    per_sess = {}
    for se in sorted(set(sess[i_m].tolist())):
        sub = i_m[sess[i_m] == se]
        order = np.argsort(t_center[sub])
        sub = sub[order]
        cut = max(1, int(round(sub.size * 0.7)))
        tr_all.extend(sub[:cut].tolist())
        te_all.extend(sub[cut:].tolist())
        per_sess[se] = {"n": int(sub.size), "n_train": int(cut), "n_test": int(sub.size - cut)}
    tr_all = np.asarray(sorted(tr_all))
    te_all = np.asarray(sorted(te_all))
    extra["multi_time_holdout"] = {"per_session": per_sess,
                                   "n_train": int(tr_all.size), "n_test": int(te_all.size), "rows": {}}
    for mn, ctor in MODELS.items():
        cols = fisher_cols(X[tr_all], y[tr_all])
        acc, closed, nclosed, nte, _ = measure_fit(ctor(), X[tr_all], cols, y[tr_all], X[te_all], y[te_all])
        extra["multi_time_holdout"]["rows"][mn] = {"acc": acc, "closed_set_acc": closed,
                                                   "n_closed": nclosed, "n_test": nte}
        print("  [multi-time] %-3s acc=%.4f closed=%.4f (closed %d/%d)" % (mn, acc, closed, nclosed, nte))

    # ---- ③ 留一会话：未见类占比与闭集 acc（kNN 代表）
    ss = sorted(set(sess[i_m].tolist()))
    unseen_frac, fold_accs, closed_pairs = [], [], []
    rows = []
    hit_all, n_all = 0, 0
    for se in ss:
        te = i_m[sess[i_m] == se]
        tr = i_m[sess[i_m] != se]
        cols = fisher_cols(X[tr], y[tr])
        clf = MODELS["knn"]()
        clf.fit(X[tr][:, cols], y[tr])
        p = np.asarray(clf.predict(X[te][:, cols])).astype(str)
        seen = set(y[tr].tolist())
        mk = np.array([v in seen for v in y[te]])
        unseen_frac.append(round(1.0 - float(mk.mean()), 4))
        fold_accs.append(round(float((p == y[te]).mean()), 4))
        hit_all += int((p == y[te]).sum())
        n_all += int(y[te].size)
        ch = int((p[mk] == y[te][mk]).sum()) if mk.any() else 0
        ct = int(mk.sum())
        if mk.any():
            closed_pairs.append((ch, ct))
        rows.append({"session": se, "n": int(y[te].size),
                     "n_seen": ct, "n_unseen": int((~mk).sum()),
                     "unseen_frac": round(1.0 - float(mk.mean()), 4),
                     "acc": round(float((p == y[te]).mean()), 4),
                     "closed_set_acc": round(ch / ct, 4) if ct else None})
    tot_hit = sum(a for a, _ in closed_pairs)
    tot_n = sum(b for _, b in closed_pairs)
    extra["multi_leave_session_detail"] = {
        "sessions": ss, "fold_acc": fold_accs, "unseen_frac": unseen_frac,
        "acc_micro": round(hit_all / max(n_all, 1), 4),
        "acc_session_mean": round(float(np.mean(fold_accs)), 4),
        "closed_set_acc": round(tot_hit / max(tot_n, 1), 4), "n_closed": int(tot_n),
        "per_session": rows,
        "note": "acc_micro 为按样本加权（全样本真实准确率）；acc_session_mean 为三场会话等权平均，"
                "其中 PM_batch2 仅 6 窗，会把均值抬高——正文主口径用 acc_micro",
    }
    print("  [LOO] folds", fold_accs, "micro", extra["multi_leave_session_detail"]["acc_micro"],
          "unseen", unseen_frac, "closed", extra["multi_leave_session_detail"]["closed_set_acc"])

    # ---- ④ 单负载内“同片上时间划分”的上限已由 s31 给出（-1 折标准差），这里补类内留片段的结论
    res["extra"] = extra
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("[extra] ->", OUT)


if __name__ == "__main__":
    sys.exit(main())
