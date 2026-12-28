# -*- coding: utf-8 -*-
"""s50_event_energy.py —— 基于事件检测记录 + 负荷种类识别结果的分类电量分解与周期平均。

功能
----
1) 读取事件检测记录 CSV（至少包含 session, t, dp, direction；类别列可由 --label-col 指定，
   或通过 --recognition 提供独立识别结果表，按 session+t 最近时刻合并）；
2) 对每条事件按“ON/OFF/MODE + 识别类别”维护分类活跃实例，积分得到各分类电量；
3) 按本地时区（默认 UTC+8）切分日/周/月/年日历周期，输出：
   - 逐事件归因表 event_attribution.csv
   - 逐周期分类电量长表 class_energy_periods.csv
   - 分类电量汇总（含日/周/月/年日历均值与时长折算均值）class_energy_summary.csv
   - summary.json（含监测窗口、事件统计、会话汇总、总线对比、合成自检）
4) 可选与实测总线功率（outputs/cache/series/*_p6400hz_v1.npz）对比，给出未归因残差。

用法
----
  python scripts/s50_event_energy.py
  python scripts/s50_event_energy.py --events outputs/events/events_detected.csv \
      --label-col cls_truth --out outputs/disagg_event_energy
  python scripts/s50_event_energy.py --recognition outputs/events/event_recognition.csv
  python scripts/s50_event_energy.py --filter-col verdict --filter-value PASS
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import logging
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C  # noqa: E402
from nilm_jx.disaggregate import event_energy as EE  # noqa: E402

PKG_ROOT = C.CODE_ROOT
DEFAULT_EVENTS = os.path.join(PKG_ROOT, "outputs", "events", "events_detected.csv")
SERIES_DIR = os.path.join(C.CACHE_ROOT, "series")
DEFAULT_OUT = os.path.join(C.OUTPUT_ROOT, "disagg_event_energy")


def read_csv_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows, fieldnames=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        with open(path, "w", encoding="utf-8-sig", newline="") as fh:
            if fieldnames:
                csv.DictWriter(fh, fieldnames=fieldnames).writeheader()
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_series_windows(series_dir, sessions):
    """从 outputs/cache/series/*_p6400hz_v1.npz 读取会话观测起止与总线功率。"""
    windows, bus = {}, {}
    for s in sessions:
        p = os.path.join(series_dir, "%s_p6400hz_v1.npz" % s)
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True)
        if "t" not in z or "p_bus" not in z:
            continue
        t = np.asarray(z["t"], float)
        pb = np.asarray(z["p_bus"], float)
        if t.size >= 2:
            windows[s] = (float(t[0]), float(t[-1]))
            bus[s] = {"t": t, "p_bus": pb}
    return windows, bus


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=DEFAULT_EVENTS)
    ap.add_argument("--recognition", default="", help="可选：独立识别结果 CSV（session,t,pred_class[,accepted] 或 event_id,pred_class）")
    ap.add_argument("--label-col", default="", help="事件表中作为识别类别的列名；留空则依次尝试 pred_class/recognized_class/class_label/cls_pred/top1_label/cls_truth")
    ap.add_argument("--recognition-tol", type=float, default=2.0)
    ap.add_argument("--filter-col", default="")
    ap.add_argument("--filter-value", default="")
    ap.add_argument("--series-dir", default=SERIES_DIR)
    ap.add_argument("--no-bus-compare", action="store_true")
    ap.add_argument("--tz-offset", type=float, default=8.0)
    ap.add_argument("--match-tol-rel", type=float, default=0.5)
    ap.add_argument("--match-tol-abs", type=float, default=20.0)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--off-match-policy", choices=("legacy", "safe"), default="safe",
                    help="OFF 匹配策略：safe(默认)=已知 OFF 仅匹配同类或未知实例，禁止跨类抢占其他已知类；legacy=旧行为(允许已知 OFF 跨类匹配)")
    ap.add_argument("--unknown-policy", choices=("track", "ignore"), default="ignore",
                    help="未知/拒识事件策略：ignore(默认)=不建实例不积分，仅记录日志/计数；track=建立未知实例并计入电量(旧行为)")
    ap.add_argument("--log-level", default="INFO", help="日志文件级别 DEBUG/INFO/WARNING/ERROR")
    ap.add_argument("--log-file", default="", help="日志文件路径；默认 <out>/event_energy.log")
    args = ap.parse_args(argv)
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    log_path = args.log_file or os.path.join(args.out, "event_energy.log")
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    logger = logging.getLogger("nilm.event_energy")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setLevel(getattr(logging, str(args.log_level).upper(), logging.INFO))
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(logging.WARNING)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    logger.propagate = False
    logger.info("[s50] events=%s recognition=%s filter=%s:%s label_cols=%s out=%s",
                args.events, args.recognition or "-", args.filter_col or "-", args.filter_value or "-",
                args.label_col or "auto", args.out)

    rows = read_csv_rows(args.events)
    if args.filter_col:
        rows = [r for r in rows if str(r.get(args.filter_col, "")).strip() == str(args.filter_value)]
    if args.recognition:
        rec_rows = read_csv_rows(args.recognition)
        rows = EE.merge_recognition(rows, rec_rows, tol_s=args.recognition_tol)
    label_cols = (args.label_col,) if args.label_col else ("pred_class", "recognized_class",
                                                          "class_label", "cls_pred",
                                                          "top1_label", "cls_truth", "label")
    events = EE.parse_event_rows(rows, label_cols=label_cols)
    sessions = sorted(set(e.session for e in events))
    windows, bus = load_series_windows(args.series_dir, sessions)
    result = EE.event_energy_disaggregate(events, windows=windows,
                                          tz_offset_hours=args.tz_offset,
                                          match_tol_rel=args.match_tol_rel,
                                          match_tol_abs=args.match_tol_abs,
                                          off_match_policy=args.off_match_policy,
                                          unknown_policy=args.unknown_policy)
    if not args.no_bus_compare and bus:
        EE.attach_bus_comparison(result, bus)

    # 合成自检（跨年 365 天、多实例/模式切换/跨日切分）
    syn = {} if args.skip_synthetic else EE.synthetic_validation()

    os.makedirs(args.out, exist_ok=True)
    write_csv(os.path.join(args.out, "event_attribution.csv"), result["event_rows"])
    write_csv(os.path.join(args.out, "class_energy_periods.csv"), result["period_rows"])
    write_csv(os.path.join(args.out, "class_energy_summary.csv"), result["class_summary"])

    summary = {
        "generated_by": "scripts/s50_event_energy.py",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "inputs": {
            "events": os.path.relpath(os.path.abspath(args.events), PKG_ROOT).replace("\\", "/"),
            "recognition": (os.path.relpath(os.path.abspath(args.recognition), PKG_ROOT).replace("\\", "/")
                            if args.recognition else None),
            "label_cols": list(label_cols),
            "filter": {"col": args.filter_col, "value": args.filter_value} if args.filter_col else None,
            "n_rows_input": len(rows),
        },
        "method": {
            "name": "event_driven_class_energy",
            "description": "ON/OFF/MODE 事件 + 识别类别维护分类活跃实例；区间积分得分类电量；按本地日历桶汇总日/周/月/年平均",
            "tz_offset_hours": args.tz_offset,
            "match_tol_rel": args.match_tol_rel,
            "match_tol_abs": args.match_tol_abs,
            "off_match_policy": args.off_match_policy,
            "unknown_policy": args.unknown_policy,
            "averaging": {
                "avg_kwh_per_day/week/month/year": "总电量 / 有监测覆盖的日历日/周/月/年桶数（平均每个日历周期的电量）",
                "norm_avg_kwh_per_day/week/month/year": "总电量 / 监测小时数 × 一天/一周/一月/一年的时长（短时段数据按功率速率折算）",
            },
        },
        "summary": result["summary"],
        "diagnostics": result.get("diagnostics", {}),
        "logs": {"info_log": os.path.relpath(os.path.abspath(log_path), PKG_ROOT).replace("\\", "/"),
                 "level": args.log_level},
        "sessions": result["sessions"],
        "class_summary": result["class_summary"],
        "open_instances": result["open_instances"],
        "period_counts": {p: len(result["summary"]["covered_buckets"][p]["keys"]) for p in EE.PERIODS},
        "synthetic_validation": syn,
        "artifacts": {
            "event_attribution_csv": os.path.relpath(os.path.join(args.out, "event_attribution.csv"), PKG_ROOT).replace("\\", "/"),
            "class_energy_periods_csv": os.path.relpath(os.path.join(args.out, "class_energy_periods.csv"), PKG_ROOT).replace("\\", "/"),
            "class_energy_summary_csv": os.path.relpath(os.path.join(args.out, "class_energy_summary.csv"), PKG_ROOT).replace("\\", "/"),
            "summary_json": os.path.relpath(os.path.join(args.out, "summary.json"), PKG_ROOT).replace("\\", "/"),
        },
        "elapsed_s": None,
    }
    summary["elapsed_s"] = round(time.time() - t0, 2)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)

    # 控制台摘要
    print("=" * 88)
    print("[s50_event_energy] events=%d sessions=%d monitored=%.2f h" % (
        len(events), len(result["sessions"]), result["summary"]["monitored_hours"]))
    print("  status:", result["summary"]["n_events_by_status"])
    print("  covered buckets:", result["summary"]["covered_buckets"]["day"]["count"], "day /",
          result["summary"]["covered_buckets"]["week"]["count"], "week /",
          result["summary"]["covered_buckets"]["month"]["count"], "month /",
          result["summary"]["covered_buckets"]["year"]["count"], "year")
    print("  total_kwh=%.4f known=%.4f unknown=%.4f (%.1f%%)" % (
        result["summary"]["total_kwh_attributed"],
        result["summary"]["total_kwh_known_classes"],
        result["summary"]["total_kwh_unknown"],
        result["summary"]["unknown_share_pct"]))
    if "attributed_share_of_bus_pct" in result["summary"]:
        print("  bus_total_kwh=%.4f attributed_share=%.1f%%" % (
            result["summary"]["bus_total_kwh"], result["summary"]["attributed_share_of_bus_pct"]))
    print("  class summary (avg calendar kWh/day | norm kWh/day | total kWh):")
    for r in sorted(result["class_summary"], key=lambda x: -x["total_kwh"])[:12]:
        print("    %-12s total=%9.4f  day=%8.4f  week=%7.3f  month=%7.3f  year=%8.2f  norm_day=%8.4f  events(on/off)=%d/%d" % (
            r["class"], r["total_kwh"], r["avg_kwh_per_day"], r["avg_kwh_per_week"],
            r["avg_kwh_per_month"], r["avg_kwh_per_year"], r["norm_avg_kwh_per_day"],
            r["events_on"], r["events_off"]))
    if syn:
        print("  synthetic_validation:", "PASS" if syn.get("all_pass") else "FAIL",
              syn.get("class_totals_kwh"))
    print("  -> %s" % os.path.join(args.out, "summary.json"))
    print("  -> log: %s" % log_path)
    ok = (not syn) or bool(syn.get("all_pass"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
