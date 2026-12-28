# -*- coding: utf-8 -*-
"""s09：从 s08 的混淆矩阵中提取 Top-10 易混类对与每类主要误判方向。"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from nilm_jx import config as C


def top_pairs(matrix, labels, k=10):
    m = np.asarray(matrix, dtype=float)
    row = m.sum(axis=1, keepdims=True)
    out = []
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if i == j or m[i, j] == 0:
                continue
            out.append({
                "true": labels[i], "pred": labels[j],
                "n": int(m[i, j]),
                "rate_of_true": round(float(m[i, j] / max(row[i, 0], 1)), 4),
                "rate_of_pred": round(float(m[i, j] / max(m[:, j].sum(), 1)), 4),
                "sym_n": int(m[i, j] + m[j, i]) if i < j else int(m[i, j] + m[j, i]),
            })
    # 按对称误判总数排序（双向合计更能反映"这两类难分"）
    seen = set()
    uniq = []
    for r in sorted(out, key=lambda r: -(r["n"] + r["sym_n"])):
        key = tuple(sorted([r["true"], r["pred"]]))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    return uniq[:k]


def main():
    p = os.path.join(C.METRIC_ROOT, "steady_cv_details.json")
    if not os.path.exists(p):
        print("缺少 steady_cv_details.json，请先跑 s08")
        return
    d = json.load(open(p, encoding="utf-8"))
    out = {}
    for proto in ("P1_random", "P2_group", "P3_session"):
        sub = d.get(proto, {})
        if not sub:
            continue
        # 取 macro-F1 最高的模型
        best_key, best_f1 = None, -1.0
        for key, v in sub.items():
            f1 = float(v["report"]["macro_f1"])
            if f1 > best_f1:
                best_key, best_f1 = key, f1
        v = sub[best_key]
        rep = v.get("report_seen") or v["report"]
        scope = "seen_only" if v.get("report_seen") else "all_labels"
        out[proto] = {"model": best_key, "macro_f1": round(best_f1, 4), "scope": scope,
                      "top_confusions": top_pairs(rep["matrix"], rep["labels"], k=12)}
        print(f"[{proto}] {best_key} top 易混对:")
        for r in out[proto]["top_confusions"][:10]:
            print(f"   {r['true']:>6s} -> {r['pred']:<6s} n={r['n']:3d} "
                  f"占该类{r['rate_of_true']*100:5.1f}% 反向{r['sym_n']-r['n']:3d}")
    q = os.path.join(C.METRIC_ROOT, "steady_event_eval.json")
    if os.path.exists(q):
        ev = json.load(open(q, encoding="utf-8"))
        if ev.get("models"):
            b = max(ev["models"], key=lambda r: r["macro_f1"])
            out["P4_event"] = {"model": b["model"], "variant": b["variant"],
                               "macro_f1": b["macro_f1"],
                               "top_confusions": top_pairs(b["matrix"], b["labels"], k=12)}
            print(f"[P4_event] {b['model']} top 易混对:")
            for r in out["P4_event"]["top_confusions"][:10]:
                print(f"   {r['true']:>6s} -> {r['pred']:<6s} n={r['n']:3d} "
                      f"占该类{r['rate_of_true']*100:5.1f}%")
    op = os.path.join(C.METRIC_ROOT, "steady_confusions.json")
    with open(op, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("->", C.rel(op))


if __name__ == "__main__":
    main()
