# -*- coding: utf-8 -*-
"""S02 · 基础库自检：功率计算正确性、事件真值对齐、总线口径一致性。

检查项：
  A) 支路功率 vs 采集方 steady 标注（analysis_*.json 的 steady[].p_w）是否一致
  B) 在每个真值事件时刻，对应支路的功率阶跃是否≈step_w
  C) 总线功率是否等于支路功率之和；1 Hz 与 5 Hz 序列是否自洽
产物：outputs/metrics/foundation_check.json + 控制台报告
"""
from __future__ import annotations

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from nilm_jx import config as C  # noqa: E402
from nilm_jx.io import loader as L  # noqa: E402
from nilm_jx.io import events_truth as T  # noqa: E402
from nilm_jx.utils import signal as S  # noqa: E402


def _plateaus(p, min_frac=0.002):
    """从功率序列里提取"平台"（直方图局部极大），返回平台功率值数组。"""
    if p.size < 50:
        return np.array([float(np.median(p))])
    lo, hi = float(np.percentile(p, 0.5)), float(np.percentile(p, 99.5))
    if hi <= lo:
        return np.array([lo])
    hist, edges = np.histogram(p, bins=120, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    peaks = []
    for i in range(1, hist.size - 1):
        if hist[i] >= hist[i - 1] and hist[i] >= hist[i + 1] and hist[i] > max(3, min_frac * p.size):
            # 抛物线插值细化
            y0, y1, y2 = hist[i - 1], hist[i], hist[i + 1]
            denom = (y0 - 2 * y1 + y2)
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
            peaks.append(centers[i] + delta * (edges[1] - edges[0]))
    return np.array(peaks) if peaks else np.array([float(np.median(p))])


def step_at(series, t_epoch, branch, win=3):
    """事件前后 win 秒的功率差。"""
    t = series["t"]
    j = int(np.searchsorted(t, t_epoch))
    j0 = max(0, j - win)
    j1 = min(len(t), j + win)
    if j1 - j < 2:
        return np.nan, np.nan, np.nan
    before = float(np.median(series["p"][j0:max(j0 + 1, j - 1), branch - 1]))
    after = float(np.median(series["p"][min(j1 - 1, j):j1, branch - 1]))
    return after - before, before, after


def main():
    out = {"checks": [], "summary": {}}
    print("=" * 92)
    print("S02 基础库自检")
    print("=" * 92)

    # ---------- A) 功率口径自检：时域 <v·i> vs 谐波相量重构
    print("\n[A] 功率口径自检：时域 mean(v·i) vs 谐波相量重构（应一致）")
    rows = []
    segs = L.list_single_load_segments()
    for s in segs:
        d = L.load_npz(s["path"])
        ch = s["channel"]
        v = d[f"MCB{ch}_V"]; i = d[f"MCB{ch}_I"]
        mid = v.size // 2
        w = slice(mid, mid + 6400 * 2)
        v2, i2 = v[w], i[w]
        p_td = float(np.mean(v2 * i2))
        va, vp, _ = S.harmonic_phasors(v2, n_harm=8)
        ia, ip, _ = S.harmonic_phasors(i2, n_harm=8)
        # P = Σ_h Vh*Ih*cos(φ_v,h − φ_i,h)；两路相位由同一谐波提取器给出，取差即可
        p_h = float(np.sum(va * ia * np.cos(vp - ip)))
        rows.append({"label": s["label"], "P_timedomain": p_td, "P_harmonic": p_h,
                     "rel_diff": (p_h - p_td) / max(abs(p_td), 1.0)})
    if rows:
        r = np.array([abs(x["rel_diff"]) for x in rows])
        print(f"  片段 {len(rows)} 个；|相对差| 中位={np.median(r)*100:.2f}% P90={np.percentile(r,90)*100:.2f}%")
        for x in sorted(rows, key=lambda z: -abs(z["rel_diff"]))[:5]:
            print(f"    {x['label']:12s} 时域={x['P_timedomain']:9.2f}W 谐波={x['P_harmonic']:9.2f}W "
                  f"相对差={x['rel_diff']*100:+6.2f}%")

    # ---------- A2) steady 标注平台匹配（弱校验）
    print("\n[A2] 支路功率 vs 采集方 steady 标注（平台匹配，弱校验）")
    rows = []
    for sid in C.TRUTH_FILES:
        labels = T.load_steady_labels(sid)
        if not labels:
            continue
        ser = L.get_power_series(sid, verbose=False)
        ev = T.load_truth_events(sid)
        for lab in labels:
            cid = lab.get("cid")
            p_ref = lab.get("p_w")
            if cid is None or p_ref is None:
                continue
            p = ser["p"][:, cid - 1]
            # 平台匹配：取功率直方图里所有局部峰，找与标注最接近的平台
            plat = _plateaus(p)
            near = float(plat[np.argmin(np.abs(plat - float(p_ref)))]) if plat.size else 0.0
            rows.append({"session": sid, "win": lab.get("win"), "cid": cid,
                         "p_ref": float(p_ref), "p_mode": near,
                         "diff": float(near - p_ref)})
    diffs = np.array([abs(r["diff"]) for r in rows])
    print(f"  比对 {len(rows)} 条标注；|Δp| 中位={np.median(diffs):.1f} W，"
          f"P90={np.percentile(diffs, 90):.1f} W，最大={diffs.max():.1f} W")
    worst = sorted(rows, key=lambda r: -abs(r["diff"]))[:5]
    for r in worst:
        print(f"    worst: {r['session']:14s} {str(r['win'])[:20]:22s} ch{r['cid']} "
              f"标注={r['p_ref']:8.1f} 众数={r['p_mode']:8.1f} Δ={r['diff']:+8.1f}")
    out["checks"].append({"name": "steady_labels", "n": len(rows),
                          "median_abs_diff_w": float(np.median(diffs)) if len(rows) else None,
                          "p90_abs_diff_w": float(np.percentile(diffs, 90)) if len(rows) else None})

    # ---------- B) 事件阶跃比对（±90 s 窗口内找同号最显著阶跃）
    print("\n[B] 真值事件 vs 支路实际阶跃（窗口±90 s 匹配）")
    allrel = []
    per_session = []
    for sid in C.TRUTH_FILES:
        ms = T.truth_event_matches(sid, tol_s=90.0, verbose=True)
        if not ms:
            continue
        errs = [abs((m["dp_actual"] - m["dp_truth"]) / max(abs(m["dp_truth"]), 30.0))
                for m in ms if m["matched"]]
        allrel += errs
        nm = sum(1 for m in ms if m["matched"])
        a = np.array(errs) if errs else np.array([np.nan])
        per_session.append({"session": sid, "n": len(ms), "n_matched": nm,
                            "match_ratio": nm / len(ms),
                            "median_abs_rel_err": float(np.nanmedian(a)),
                            "frac_within_30pct": float(np.nanmean(a < 0.3))})
        print(f"  {sid:16s} n={len(ms):3d} 可对齐={nm:3d} 中位相对误差={np.nanmedian(a)*100:5.1f}% "
              f"吻合(<30%)比例={np.nanmean(a<0.3)*100:5.1f}%")
    if allrel:
        a = np.array(allrel)
        print(f"  汇总：中位={np.median(a)*100:.1f}%  P90={np.percentile(a,90)*100:.1f}%")
    out["checks"].append({"name": "event_step", "per_session": per_session,
                          "median_abs_rel_err": float(np.median(allrel)) if allrel else None})

    # ---------- C) 总线一致性
    print("\n[C] 总线功率 = Σ 支路功率；1Hz/5Hz 自洽")
    for sid in L.discover_sessions():
        ser = L.get_power_series(sid, verbose=False)
        d = float(np.max(np.abs(ser["p"].sum(axis=1) - ser["p_bus"])))
        # 按时间插值比较 1Hz 与 5Hz（不能按索引比，文件边界 gap 会导致错位）
        if ser["p_bus_fine"].size > 10:
            f = np.interp(ser["t"], ser["t_fine"], ser["p_bus_fine"])
            good = np.isfinite(f)
            dm = float(np.mean(np.abs(f[good] - ser["p_bus"][good]))) if good.any() else float("nan")
        else:
            dm = float("nan")
        print(f"  {sid:16s} max|Σp−p_bus|={d:.2e} W   1Hz vs 5Hz 均值差={dm:.1f} W")
        out["checks"].append({"name": "bus_consistency", "session": sid,
                              "max_abs_diff_p": d, "mean_1hz_vs_5hz_diff": dm})

    # ---------- D) 支路有效性
    print("\n[D] 支路有效比例（V 有效判据）")
    for sid in L.discover_sessions():
        ser = L.get_power_series(sid, verbose=False)
        print(f"  {sid:16s} valid_ratio={np.round(ser['valid'].mean(axis=0), 3).tolist()}")

    path = os.path.join(C.METRIC_ROOT, "foundation_check.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"checks": out["checks"], "rows_A": rows}, fh, ensure_ascii=False, indent=2)
    print(f"\n→ {path}")


if __name__ == "__main__":
    main()
