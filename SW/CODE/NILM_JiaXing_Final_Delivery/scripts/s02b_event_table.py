# -*- coding: utf-8 -*-
"""S03 · 构建"已对齐"的事件真值表（供事件检测/识别/分解共用）。

为什么需要：人工记录的事件时刻与采集信号时刻存在系统性偏移（+4~+42 s）且
残余抖动 MAD≈10~30 s，直接按记录时刻取窗会错位。本脚本把每条真值事件对齐到
信号里真实发生的阶跃（按支路、全局最小代价分配），得到 t_event（信号时间）。

产物：
  outputs/events/truth_events_aligned.csv   全部真值事件（含对齐结果）
  outputs/events/truth_events_aligned.npz   数组形式（便于训练脚本直接读）
  outputs/metrics/event_alignment.json      对齐率统计

用法：python scripts/s03_build_event_table.py
"""
from __future__ import annotations

import os
import sys
import csv
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from nilm_jx import config as C  # noqa: E402
from nilm_jx.io import events_truth as T  # noqa: E402


def main():
    os.makedirs(os.path.join(C.OUTPUT_ROOT, "events"), exist_ok=True)
    all_rows = []
    stats = []
    print("=" * 92)
    print("S03 事件真值对齐表")
    print("=" * 92)
    print("\n时间偏移（信号时间 − 记录时间）：")
    for sid, off in T.get_time_offsets(force=True, verbose=True).items():
        print(f"  {sid:16s} {off:+7.1f} s")

    print("\n按支路对齐：")
    for sid in C.TRUTH_FILES:
        rows = T.align_truth_events(sid)
        if not rows:
            continue
        nm = sum(1 for r in rows if r["matched"])
        dts = [r["t_event"] - r["t_truth"] for r in rows if r["matched"]]
        errs = [abs(r["dp_actual"] - r["dp_truth"]) / max(abs(r["dp_truth"]), 20.0)
                for r in rows if r["matched"]]
        stats.append({
            "session": sid,
            "n_events": len(rows),
            "n_aligned": nm,
            "align_ratio": round(nm / len(rows), 3),
            "dt_median_s": round(float(np.median(dts)), 1) if dts else None,
            "dp_rel_err_median": round(float(np.median(errs)), 3) if errs else None,
        })
        print(f"  {sid:16s} {len(rows):3d} 条 → 对齐 {nm:3d} ({nm/len(rows)*100:4.0f}%)  "
              f"dt中位={np.median(dts) if dts else float('nan'):+6.1f}s  "
              f"ΔP相对误差中位={np.median(errs) if errs else float('nan')*100:5.1f}%")
        for r in rows:
            all_rows.append({
                "session": sid,
                "device": r["device"],
                "cls": "+".join(r["tokens"]),
                "action": r["action"],
                "cid": r["cid"],
                "t_truth": f"{r['t_truth']:.3f}",
                "t_event": "" if r["t_event"] is None else f"{r['t_event']:.3f}",
                "dp_truth": r["dp_truth"],
                "dp_actual": "" if r["dp_actual"] is None else round(r["dp_actual"], 1),
                "matched": int(r["matched"]),
                "verdict": r["verdict"],
            })

    csv_path = os.path.join(C.OUTPUT_ROOT, "events", "truth_events_aligned.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n→ {csv_path}  ({len(all_rows)} 条)")

    # npz 形式
    npz_path = os.path.join(C.OUTPUT_ROOT, "events", "truth_events_aligned.npz")
    np.savez_compressed(
        npz_path,
        session=np.array([r["session"] for r in all_rows]),
        device=np.array([r["device"] for r in all_rows]),
        cls=np.array([r["cls"] for r in all_rows]),
        action=np.array([r["action"] for r in all_rows]),
        cid=np.array([r["cid"] for r in all_rows], dtype=np.int32),
        t_event=np.array([float(r["t_event"]) if r["t_event"] else np.nan for r in all_rows]),
        t_truth=np.array([float(r["t_truth"]) for r in all_rows]),
        dp_truth=np.array([float(r["dp_truth"]) for r in all_rows]),
        dp_actual=np.array([float(r["dp_actual"]) if r["dp_actual"] != "" else np.nan for r in all_rows]),
        matched=np.array([r["matched"] for r in all_rows], dtype=np.int8),
        verdict=np.array([r["verdict"] for r in all_rows]),
    )
    print(f"→ {npz_path}")

    with open(os.path.join(C.METRIC_ROOT, "event_alignment.json"), "w", encoding="utf-8") as fh:
        json.dump({"offsets": T.get_time_offsets(), "per_session": stats}, fh,
                  ensure_ascii=False, indent=2)
    print(f"→ {os.path.join(C.METRIC_ROOT, 'event_alignment.json')}")


if __name__ == "__main__":
    main()
