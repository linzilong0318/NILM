# -*- coding: utf-8 -*-
"""S01 · 建立会话索引与功率序列缓存。

产物（outputs/）：
  inventory.json            已知（s00 生成）
  index_sessions.json       会话索引（文件级 t0/t1/rows/duration）
  index_single_load.json    单负载片段索引（含类别/时长/通道）
  index_split_segments.json 多负载稳态切分片段索引
  cache/series/*.npz        1Hz + 5Hz 功率序列（供特征/事件检测复用）

用法： python scripts/s01_build_index.py [--force]
"""
from __future__ import annotations

import os
import sys
import json
import argparse
import datetime as dt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from nilm_jx import config as C  # noqa: E402
from nilm_jx.io import loader as L  # noqa: E402
from nilm_jx.io import events_truth as T  # noqa: E402


def clock(epoch):
    return dt.datetime.fromtimestamp(float(epoch)).strftime("%Y-%m-%d %H:%M:%S")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="强制重算功率序列缓存")
    args = ap.parse_args()

    print("=" * 90)
    print("S01 会话索引与功率序列缓存")
    print("=" * 90)

    sessions = L.discover_sessions()
    summary = []
    for sid, sess in sessions.items():
        print(f"\n[{sid}] dir={os.path.relpath(sess.dirpath, C.DATA_ROOT)}")
        print(f"   files={len(sess.files)} rows={sess.total_rows} "
              f"dur={sess.duration_s/60:.1f}min  {clock(sess.t_start)} → {clock(sess.t_end)}")
        ser = L.get_power_series(sid, force=args.force, verbose=False)
        ev = T.load_truth_events(sid)
        print(f"   1Hz 序列 {ser['t'].size} 点；5Hz {ser['t_fine'].size} 点；真值事件 {len(ev)} 条")
        p_bus = ser["p_bus"]
        print(f"   总线功率 P: mean={p_bus.mean():.1f}W max={p_bus.max():.1f}W "
              f"p99={np.percentile(p_bus, 99):.1f}W；支路有效点数={ser['valid'].sum(axis=0).tolist()}")
        summary.append({
            "session": sid,
            "dir": os.path.relpath(sess.dirpath, C.DATA_ROOT),
            "n_files": len(sess.files),
            "rows": sess.total_rows,
            "duration_s": round(sess.duration_s, 1),
            "t_start": clock(sess.t_start),
            "t_end": clock(sess.t_end),
            "n_events_truth": len(ev),
            "n_events_pass": sum(1 for e in ev if e.verdict == "PASS"),
            "p_bus_mean_w": round(float(p_bus.mean()), 2),
            "p_bus_max_w": round(float(p_bus.max()), 2),
            "valid_ratio": [round(float(v), 3) for v in ser["valid"].mean(axis=0)],
        })

    with open(os.path.join(C.OUTPUT_ROOT, "index_sessions.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    single = L.list_single_load_segments()
    for s in single:
        s["path"] = os.path.relpath(s["path"], C.DATA_ROOT)
    with open(os.path.join(C.OUTPUT_ROOT, "index_single_load.json"), "w", encoding="utf-8") as fh:
        json.dump(single, fh, ensure_ascii=False, indent=2)
    print(f"\n单负载片段 {len(single)} 个，类别 {len(set(s['cls'] for s in single))} 类")

    splits = L.list_multiload_split_segments()
    for s in splits:
        s["path"] = os.path.relpath(s["path"], C.DATA_ROOT)
    with open(os.path.join(C.OUTPUT_ROOT, "index_split_segments.json"), "w", encoding="utf-8") as fh:
        json.dump(splits, fh, ensure_ascii=False, indent=2)
    print(f"多负载切分片段 {len(splits)} 个")

    # 真值汇总
    tsum = T.truth_summary()
    with open(os.path.join(C.METRIC_ROOT, "truth_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(tsum, fh, ensure_ascii=False, indent=2)
    print("\n真值汇总：")
    for r in tsum:
        print(f"  {r['session']:16s} events={r['n_events']:3d} PASS={r['n_pass']:3d} "
              f"classes={r['n_classes']:2d} span={r['duration_min']:.0f}min")

    print("\n完成。产物：outputs/index_*.json, outputs/cache/series/*.npz")


if __name__ == "__main__":
    main()
