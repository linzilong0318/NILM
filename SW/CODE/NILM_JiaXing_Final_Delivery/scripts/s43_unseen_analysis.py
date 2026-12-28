# -*- coding: utf-8 -*-
"""s43_unseen_analysis.py —— 组合负载留会话全样本 45.76% 的未见类归因与改进方案。

数据
----
  outputs/cache/t2/steady_feats.npz（多负载 1143 窗 × 11 类 × 3 会话）
  outputs/metrics/sm_split.json（留会话识别结果，closed_set_acc / per_session）
  outputs/metrics/synth_validation.json（§14.4 增量入库曲线 e3）
  outputs/metrics/unsup_openset.json（开放集拒识 AUROC）

输出
----
  outputs/metrics/unseen_analysis.json
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C

OUT = os.path.join(C.METRIC_ROOT, "unseen_analysis.json")
SHORT = {
    "20261126_multiload_AM": "AM",
    "20261126_multiload_PM_batch1": "PM_batch1",
    "20261126_multiload_PM_batch2": "PM_batch2",
}


def load(name):
    with open(os.path.join(C.METRIC_ROOT, name), encoding="utf-8") as f:
        return json.load(f)


def main():
    z = np.load(os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz"), allow_pickle=True)
    X = z["X"].astype(np.float64)
    y = z["y"].astype(str)
    group = z["group"].astype(str)
    source = z["source"].astype(str)
    im = source != "single"
    sess_raw = np.array([g.split("/")[0].replace("split:", "") for g in group])
    sess = np.array([SHORT.get(s, s) for s in sess_raw])
    sessions = sorted(set(sess[im].tolist()))
    sm = load("sm_split.json")
    sv = load("synth_validation.json")
    op = load("unsup_openset.json")

    # ---- 1. 每会话类别/窗数/片段数 ----
    per_session = {}
    class_sessions = {}
    for s in sessions:
        m = im & (sess == s)
        cnt = Counter(y[m].tolist())
        grp = {c: len(set(group[m][y[m] == c].tolist())) for c in cnt}
        per_session[s] = {
            "n_windows": int(m.sum()),
            "n_classes": len(cnt),
            "n_groups": int(len(set(group[m].tolist()))),
            "class_counts": {c: int(cnt[c]) for c in sorted(cnt, key=lambda k: -cnt[k])},
            "class_groups": grp,
        }
        for c in cnt:
            class_sessions.setdefault(c, []).append(s)

    # ---- 2. 留一会话：未见类窗数/占比/贡献 ----
    all_multi_classes = sorted(set(y[im].tolist()))
    class_session_count = {c: len(class_sessions.get(c, [])) for c in all_multi_classes}
    for s in sessions:
        others = set(y[im & (sess != s)].tolist())
        m = im & (sess == s)
        unseen_mask = np.array([v not in others for v in y[m]])
        cnt_unseen = Counter(y[m][unseen_mask].tolist())
        n = int(m.sum())
        n_unseen = int(unseen_mask.sum())
        p_sm = None
        for row in sm["recognition"]["multi_leave_session"]["knn"]["per_session"]:
            if SHORT.get(row["session"], row["session"]) == s:
                p_sm = row
                break
        per_session[s].update({
            "n_seen": n - n_unseen,
            "n_unseen": n_unseen,
            "unseen_frac": round(n_unseen / max(n, 1), 4),
            "unseen_classes": sorted(cnt_unseen.keys(), key=lambda c: -cnt_unseen[c]),
            "unseen_class_windows": {c: int(cnt_unseen[c]) for c in sorted(cnt_unseen, key=lambda k: -cnt_unseen[k])},
            "seen_classes": sorted(others & set(y[m].tolist())),
            "acc_from_sm_split": p_sm["acc"] if p_sm else None,
            "closed_set_acc_from_sm_split": p_sm["closed_set_acc"] if p_sm else None,
        })

    # ---- 3. 类别-会话重叠结构 ----
    overlap = {}
    for i, a in enumerate(sessions):
        for b in sessions[i + 1:]:
            sa = set(y[im & (sess == a)].tolist())
            sb = set(y[im & (sess == b)].tolist())
            overlap["%s|%s" % (a, b)] = {
                "n_common_classes": len(sa & sb),
                "common_classes": sorted(sa & sb),
                "jaccard": round(len(sa & sb) / max(len(sa | sb), 1), 4),
                "shared_windows_in_%s" % b: int(((sess == b) & im & np.array([v in sa for v in y])).sum()),
            }
    all_inter = sorted(set.intersection(*[set(y[im & (sess == s)].tolist()) for s in sessions]))
    only_one = [c for c in all_multi_classes if class_session_count[c] == 1]
    only_two = [c for c in all_multi_classes if class_session_count[c] == 2]
    in_all = [c for c in all_multi_classes if class_session_count[c] == len(sessions)]

    # ---- 4. 整体未见贡献 ----
    unseen_contrib = Counter()
    for s in sessions:
        unseen_contrib.update(per_session[s]["unseen_class_windows"])
    n_total = int(im.sum())
    n_unseen_total = int(sum(unseen_contrib.values()))
    top_contrib = [{"class": c, "windows": int(v), "share_of_unseen": round(v / max(n_unseen_total, 1), 4)}
                   for c, v in unseen_contrib.most_common()]
    top3_windows = int(sum(v for _, v in unseen_contrib.most_common(3)))
    knn_ls = sm["recognition"]["multi_leave_session"]["knn"]
    acc_micro = knn_ls["acc_micro"]
    closed_acc = knn_ls["closed_set_acc"]
    seen_frac = 1.0 - n_unseen_total / max(n_total, 1)
    decomp = round(seen_frac * closed_acc, 4)
    e3_curves = {}
    for key in ("AM", "PM_batch1"):
        if key in sv.get("e3", {}).get("by_session", {}):
            e3_curves[key] = sv["e3"]["by_session"][key]["curve"]

    def weighted_curve(n_per_class):
        vals = []
        for k, curve in e3_curves.items():
            for x in curve:
                if x["n_per_class"] == n_per_class:
                    vals.append((x["acc"], x["n_test"], x["n_added"]))
        if not vals:
            return None
        tot = sum(v[1] for v in vals)
        return {
            "acc_weighted": round(sum(v[0] * v[1] for v in vals) / max(tot, 1), 4),
            "n_test_total": int(tot),
            "n_added_total": int(sum(v[2] for v in vals)),
            "per_session": {k: next(({"acc": x["acc"], "acc_std": x["acc_std"],
                                      "n_added": x["n_added"], "n_test": x["n_test"]}
                                     for x in curve if x["n_per_class"] == n_per_class), None)
                            for k, curve in e3_curves.items()},
        }

    enrollment = {str(n): weighted_curve(n) for n in (0, 1, 2, 3, 5, 8, 12)}

    res = {
        "generated_by": "scripts/s43_unseen_analysis.py",
        "n_multi_windows": n_total,
        "n_multi_classes": len(all_multi_classes),
        "sessions": sessions,
        "per_session": per_session,
        "overall": {
            "n_seen": n_total - n_unseen_total,
            "n_unseen": n_unseen_total,
            "unseen_frac": round(n_unseen_total / max(n_total, 1), 4),
            "seen_frac": round(seen_frac, 4),
            "acc_micro": acc_micro,
            "closed_set_acc": closed_acc,
            "decomposition": "acc_micro = seen_frac * closed_set_acc + unseen_frac * 0 = %.4f * %.4f = %.4f" % (
                seen_frac, closed_acc, decomp),
            "top_unseen_contributions": top_contrib,
            "top3_share_of_unseen": round(top3_windows / max(n_unseen_total, 1), 4),
            "n_classes_only_one_session": len(only_one),
            "classes_only_one_session": only_one,
            "n_classes_two_sessions": len(only_two),
            "classes_two_sessions": only_two,
            "n_classes_all_sessions": len(in_all),
            "classes_all_sessions": in_all,
            "class_session_count": class_session_count,
            "overlap": overlap,
        },
        "enrollment_from_synth_validation": enrollment,
        "open_set_auroc_ae_recon": round(float(op["summary_auroc"]["ae_recon"]["mean"]), 4),
        "closed_set_reference": {
            "multi_window_cv_acc": sm["recognition"]["multi_window_cv"]["knn"]["acc_micro"],
            "multi_leave_session_closed_acc": closed_acc,
            "multi_leave_session_acc_micro": acc_micro,
            "multi_leave_session_acc_session_mean": knn_ls["acc_mean"],
            "note": "session_mean 0.6275 被仅 6 窗/1 类的 PM_batch2（acc=1.0）抬高；主口径为 acc_micro",
        },
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("[unseen] ->", OUT)
    print(" overall unseen_frac=%.4f acc_micro=%.4f closed=%.4f" % (
        res["overall"]["unseen_frac"], acc_micro, closed_acc))
    for s in sessions:
        p = per_session[s]
        print("  %-10s n=%4d classes=%d unseen=%3d (%.2f%%) unseen_classes=%s" % (
            s, p["n_windows"], p["n_classes"], p["n_unseen"], 100 * p["unseen_frac"], p["unseen_classes"]))
    print("  top unseen:", [(x["class"], x["windows"], x["share_of_unseen"]) for x in top_contrib[:4]])
    print("  enrollment 2/5:", enrollment["2"]["acc_weighted"], enrollment["5"]["acc_weighted"])


if __name__ == "__main__":
    sys.exit(main())
