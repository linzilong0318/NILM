# -*- coding: utf-8 -*-
"""s02_eda.py —— T1 数据侧 EDA：总线噪声、真值分布、单负载与状态序列库。

运行
----
    python -X utf8 scripts/s02_eda.py             # 含单负载序列构建（首次较慢，之后走缓存）
    python -X utf8 scripts/s02_eda.py --no-single # 只做总线/真值 EDA

产物
----
    outputs/metrics/eda_bus.json        各会话功率/噪声统计
    outputs/metrics/eda_truth.json      真值分布（分桶/动作/判决）
    outputs/metrics/eda_singleload.json 单负载类别、稳态功率、状态序列库
    outputs/figures/t1/fig6_bus_noise.png
"""
from __future__ import annotations

import os
import sys
import json
import time
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C
from nilm_jx.io import loader as L
from nilm_jx.preprocess import events as PE
from nilm_jx.preprocess import segment as PS
from nilm_jx.preprocess import series as PSE
from nilm_jx.evaluate import events as E
from nilm_jx.utils import plot as PL

FIG_DIR = os.path.join(C.FIG_ROOT, "t1")
os.makedirs(FIG_DIR, exist_ok=True)


def log(msg):
    print(msg, flush=True)


def bus_stats(ser):
    out = {}
    for sid, s in ser.items():
        p = np.asarray(s["p_bus"], float)
        p5 = np.asarray(s["p_bus_fine"], float)
        d1 = np.diff(p)
        d5 = np.diff(p5)
        # 鲁棒局部噪声：41 点滚动 MAD 的中位数（剔除台阶段影响）
        def _robust_sigma(d, win=41):
            if d.size < win:
                return float(np.std(d) / np.sqrt(2.0))
            mad = []
            for i in range(0, d.size - win, max(1, win // 4)):
                seg = d[i:i + win]
                mad.append(1.4826 * np.median(np.abs(seg - np.median(seg))))
            return float(np.median(mad) / np.sqrt(2.0))
        out[sid] = {
            "n_1hz": int(p.size), "n_5hz": int(p5.size),
            "duration_s": float(np.asarray(s["t"])[-1] - np.asarray(s["t"])[0]),
            "p_min": float(np.min(p)), "p_max": float(np.max(p)),
            "p_median": float(np.median(p)), "p_mean": float(np.mean(p)),
            "sigma_diff_1hz": float(np.std(d1) / np.sqrt(2.0)),
            "sigma_diff_5hz": float(np.std(d5) / np.sqrt(2.0)),
            "sigma_local_1hz": _robust_sigma(d1),
            "sigma_local_5hz": _robust_sigma(d5),
            "mad_diff_1hz": float(1.4826 * np.median(np.abs(d1 - np.median(d1))) / np.sqrt(2.0)),
            "p99_999": float(np.percentile(p, 99.999)),
            "frac_negative": float(np.mean(p < 0)),
        }
    return out


def truth_stats():
    per = {}
    tot = {"n": 0, "by_bucket": {}, "by_action": {}, "by_verdict": {}, "by_cls": {}}
    for sid in C.TRUTH_FILES:
        if not os.path.exists(C.TRUTH_FILES[sid]):
            continue
        recs = E.load_truth_records(sid, "all")
        n = len(recs)
        buck = {}
        for r in recs:
            b = E.dp_bucket_name(abs(r["dp"]))
            buck[b] = buck.get(b, 0) + 1
            tot["by_bucket"][b] = tot["by_bucket"].get(b, 0) + 1
            act = r.get("action") or "?"
            tot["by_action"][act] = tot["by_action"].get(act, 0) + 1
            tot["by_verdict"][r["verdict"]] = tot["by_verdict"].get(r["verdict"], 0) + 1
            cls = r.get("cls") or "?"
            tot["by_cls"][cls] = tot["by_cls"].get(cls, 0) + 1
        tot["n"] += n
        per[sid] = {"n": n, "n_matched": int(sum(1 for r in recs if r["matched"])),
                    "buckets": buck,
                    "verdicts": {},
                    }
        for r in recs:
            per[sid]["verdicts"][r["verdict"]] = per[sid]["verdicts"].get(r["verdict"], 0) + 1
    return {"per_session": per, "total": tot}


def single_load_eda():
    segs = L.list_single_load_segments()
    log("  单负载片段 %d 个" % len(segs))
    out = {"n_segments": len(segs), "classes": {}, "state_library": {}}
    t0 = time.time()
    for i, sg in enumerate(segs):
        try:
            s = PSE.build_single_load_series(sg["path"])
        except Exception as exc:  # noqa: BLE001
            log("   [warn] %s %s" % (sg["label"], exc))
            continue
        p = np.asarray(s["p_bus"], float)
        dur = float(np.asarray(s["t"])[-1] - np.asarray(s["t"])[0]) if p.size else 0.0
        cls = sg["cls"]
        levels = [float(np.median(p[p > 20]))] if np.any(p > 20) else []
        rec = out["classes"].setdefault(cls, {"n_segments": 0, "labels": [],
                                             "p_on_median": [], "p_off_median": [],
                                             "duration_s": []})
        rec["n_segments"] += 1
        rec["labels"].append(sg["label"])
        rec["duration_s"].append(round(dur, 1))
        if levels:
            rec["p_on_median"].append(round(levels[0], 1))
        rec["p_off_median"].append(round(float(np.median(p)), 1))
        # 状态序列（电平运行段）
        runs = PS.branch_state_runs(s, 1, min_step_w=8.0, min_dwell_s=3.0)
        if len(runs) >= 2:
            lib = out["state_library"].setdefault(cls, [])
            lib.append({"segment": sg["label"], "duration_s": round(dur, 1),
                        "n_states": len(runs),
                        "powers_w": [round(float(r["power"]), 1) for r in runs],
                        "dwell_s": [round(float(r["dwell_s"]), 1) for r in runs]})
        if (i + 1) % 5 == 0:
            log("    %d/%d (%.0fs)" % (i + 1, len(segs), time.time() - t0))
    for cls, rec in out["classes"].items():
        for k in ("p_on_median", "p_off_median"):
            v = [x for x in rec[k] if np.isfinite(x)]
            rec[k] = {"median": round(float(np.median(v)), 1) if v else None, "n": len(v)}
        rec["duration_s"] = {"median": round(float(np.median(rec["duration_s"])), 1)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-single", action="store_true")
    args = ap.parse_args()
    log("=" * 70)
    log("T1 数据侧 EDA  s02_eda.py")
    log("=" * 70)

    log("[1/3] 总线功率与噪声")
    ser = {sid: L.get_power_series(sid, verbose=False) for sid in C.MULTILOAD_SESSIONS}
    bs = bus_stats(ser)
    for sid, v in bs.items():
        log("  %-16s dur=%.0fs  P=%.1f..%.1f  sigma局部 1Hz=%.2f 5Hz=%.2f" % (
            sid, v["duration_s"], v["p_min"], v["p_max"],
            v["sigma_local_1hz"], v["sigma_local_5hz"]))
    with open(os.path.join(C.METRIC_ROOT, "eda_bus.json"), "w", encoding="utf-8") as fh:
        json.dump(bs, fh, ensure_ascii=False, indent=1)

    log("[2/3] 真值分布")
    ts = truth_stats()
    log("  真值总计 %d 条；判决 %s" % (ts["total"]["n"], ts["total"]["by_verdict"]))
    log("  ΔP 分桶 %s" % ts["total"]["by_bucket"])
    log("  动作类型 %s" % ts["total"]["by_action"])
    with open(os.path.join(C.METRIC_ROOT, "eda_truth.json"), "w", encoding="utf-8") as fh:
        json.dump(ts, fh, ensure_ascii=False, indent=1)

    if args.no_single:
        return
    log("[3/3] 单负载片段与状态序列库")
    sl = single_load_eda()
    with open(os.path.join(C.METRIC_ROOT, "eda_singleload.json"), "w", encoding="utf-8") as fh:
        json.dump(sl, fh, ensure_ascii=False, indent=1)
    log("  类别 %d 个；有状态序列的类别 %d 个" % (
        len(sl["classes"]), len(sl["state_library"])))
    for cls, items in list(sl["state_library"].items())[:12]:
        best = max(items, key=lambda x: x["n_states"])
        log("    %-6s n_states=%d powers=%s dwell=%s" % (
            cls, best["n_states"], best["powers_w"][:6], best["dwell_s"][:6]))

    # 图：各会话噪声水平
    labels = list(bs)
    vals = [bs[k]["sigma_diff_1hz"] for k in labels]
    im = PL.bar_plot(vals, labels=[l.replace("PM_", "").replace("AM_", "") for l in labels],
                     title="Bus power noise sigma (1 Hz, W)", xlabel="session",
                     ylabel="W", size=(860, 360))
    PL.save(im, os.path.join(FIG_DIR, "fig6_bus_noise.png"))
    log("完成")


if __name__ == "__main__":
    main()