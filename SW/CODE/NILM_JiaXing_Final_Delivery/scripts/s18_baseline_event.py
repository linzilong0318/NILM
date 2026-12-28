# -*- coding: utf-8 -*-
"""S18 · 独立基线事件检测（Lead 侧交叉校验，非 T1 主线实现）。

目的：给出一条与被测实现无关的最小基线（总线功率双边滑窗均值差 + 自适应阈值），
      用于校验 T1 主检测器的量级是否合理，并作为"检测能力下限"参照。

产物：
  outputs/metrics/event_baseline.json
  outputs/events/baseline_events.csv
"""
from __future__ import annotations

import os
import sys
import csv
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from nilm_jx import config as C  # noqa: E402
from nilm_jx.io import loader as L  # noqa: E402
from nilm_jx.io import events_truth as T  # noqa: E402


def detect(p, t, win_s=3.0, thr_w=15.0, nms_s=10.0):
    """双边滑窗均值差 + 自适应阈值 + 非极大抑制。t 单位 s，p 单位 W。"""
    dt = float(np.median(np.diff(t))) if t.size > 2 else 1.0
    h = max(1, int(round(win_s / dt)))
    if p.size < 4 * h + 4:
        return []
    # 因果积分加速：前后 h 点均值
    c = np.concatenate([[0.0], np.cumsum(p)])
    n = p.size
    idx = np.arange(h, n - h)
    before = (c[idx] - c[idx - h]) / h
    after = (c[idx + h] - c[idx]) / h
    d = after - before
    noise = 1.4826 * float(np.median(np.abs(d - np.median(d))))
    thr = max(thr_w, 5.0 * noise)
    cand = np.where(np.abs(d) > thr)[0]
    if cand.size == 0:
        return []
    order = cand[np.argsort(-np.abs(d[cand]))]
    taken = []
    for k in order:
        if any(abs(idx[k] - idx[j]) < nms_s / dt for j in taken):
            continue
        taken.append(k)
    out = []
    for k in sorted(taken):
        out.append({"t": float(t[idx[k]]), "dp": float(d[k])})
    return out


def eval_session(sid, tol_s=90.0):
    ser = L.get_power_series(sid, verbose=False)
    t, p = ser["t"], ser["p_bus"]
    det = detect(p, t)
    truth = [e for e in T.load_truth_events(sid) if e.step_w is not None]
    # 真值汇总到总线：同一时刻 ±5 s 内的多条合并为一条（总线只看到一个台阶）
    truth_sorted = sorted(truth, key=lambda e: e.t_rec)
    merged = []
    for e in truth_sorted:
        if merged and abs(e.t_rec - merged[-1]["t"]) <= 5.0:
            merged[-1]["dp"] += e.step_w
            merged[-1]["n"] += 1
        else:
            merged.append({"t": e.t_rec, "dp": e.step_w, "n": 1})
    # 匹配（按时间贪心，容差 tol_s，符号一致，幅值相对差 <60% 或绝对差<25 W）
    used = [False] * len(det)
    tp = 0
    for m in merged:
        best, best_cost = None, None
        for i, d in enumerate(det):
            if used[i]:
                continue
            dt = abs(d["t"] - m["t"])
            if dt > tol_s or np.sign(d["dp"]) != np.sign(m["dp"]):
                continue
            rel = abs(d["dp"] - m["dp"]) / max(abs(m["dp"]), 25.0)
            if rel > 0.8:
                continue
            cost = dt / tol_s + rel
            if best_cost is None or cost < best_cost:
                best, best_cost = i, cost
        if best is not None:
            used[best] = True
            tp += 1
    n_det = len(det)
    n_tru = len(merged)
    prec = tp / max(n_det, 1)
    rec = tp / max(n_tru, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {"session": sid, "n_det": n_det, "n_truth_merged": n_tru, "n_truth_raw": len(truth),
            "tp": tp, "precision": prec, "recall": rec, "f1": f1, "det": det,
            "truth_merged": merged}


def main():
    print("=" * 92)
    print("S18 基线事件检测（Lead 交叉校验）")
    print("=" * 92)
    res = []
    rows = []
    for sid in L.discover_sessions():
        r = eval_session(sid)
        res.append({k: v for k, v in r.items() if k not in ("det", "truth_merged")})
        for d in r["det"]:
            rows.append({"session": sid, "t": round(d["t"], 2), "dp": round(d["dp"], 1)})
        print(f"  {sid:16s} 检测={r['n_det']:3d} 真值(合并)={r['n_truth_merged']:3d} "
              f"TP={r['tp']:3d} P={r['precision']*100:5.1f}% R={r['recall']*100:5.1f}% "
              f"F1={r['f1']*100:5.1f}%")
    ev = [r for r in res if r["n_truth_merged"] > 0]
    if ev:
        tp = sum(r["tp"] for r in ev)
        nd = sum(r["n_det"] for r in ev)
        nt = sum(r["n_truth_merged"] for r in ev)
        P, R = tp / nd, tp / nt
        f1 = 2 * P * R / (P + R)
        print(f"\n  有真值会话汇总：P={P*100:.1f}% R={R*100:.1f}% F1={f1*100:.1f}% "
              f"(检测 {nd} / 真值 {nt})")
        agg = {"precision": P, "recall": R, "f1": f1, "n_det": nd, "n_truth": nt, "tp": tp}
    else:
        agg = {}
    p = os.path.join(C.METRIC_ROOT, "event_baseline.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump({"per_session": res, "aggregate": agg,
                   "method": "bus p: two-sided mean shift win=3s, thr=max(15W,5*MAD), NMS 10s; "
                             "match tol=90s, sign equal, rel dp<0.8"},
                  fh, ensure_ascii=False, indent=2)
    print(f"\n→ {p}")
    cp = os.path.join(C.OUTPUT_ROOT, "events", "baseline_events.csv")
    with open(cp, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["session", "t", "dp"])
        w.writeheader()
        w.writerows(rows)
    print(f"→ {cp} ({len(rows)} 个事件)")


if __name__ == "__main__":
    main()
