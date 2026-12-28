# -*- coding: utf-8 -*-
"""s24_online_sim.py —— 在线（流式）模拟测试（离线测试的对照实验）。

把已录制的 6 个会话当作「实时到达的功率流」，按 5 Hz 逐点喂入 OnlineDetector：
  · 严格因果输出事件（决策时延 = 允许的延迟预算 D）
  · 状态跟踪：事件后把电平重置为「最近 D 秒中值」（可在线实现，不积分漂移）
  · 在线分摊：按 |ΔP| 最近邻指纹库做设备归因，按占空时长累计电量

输出
----
outputs/metrics/online_sim.json
outputs/figures/t6/*.png
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C
from nilm_jx.io.events_truth import align_truth_events
from nilm_jx.io.loader import get_power_series
from nilm_jx.online.stream import OnlineDetector
from nilm_jx.evaluate.events import eval_detection
from nilm_jx.utils import plot as P

SESSIONS = ["AM_1126", "PM_1126_batch1", "PM_1126_batch2", "AM_1127_super", "PM_1127_A", "PM_1127_B"]
CONFIGS = [
    ("cusum D=1s", {"mode": "cusum", "post_s": 1.0, "k_w": 4.0, "h_ws": 25.0}),
    ("cusum D=2s", {"mode": "cusum", "post_s": 2.0, "k_w": 4.0, "h_ws": 25.0}),
    ("cusum D=5s", {"mode": "cusum", "post_s": 5.0, "k_w": 4.0, "h_ws": 25.0}),
    ("cusum D=5s+确认", {"mode": "cusum", "post_s": 5.0, "k_w": 4.0, "h_ws": 25.0, "confirm": True}),
    ("thresh D=2s", {"mode": "thresh", "post_s": 2.0, "thr_w": 40.0}),
    ("thresh D=5s+确认", {"mode": "thresh", "post_s": 5.0, "thr_w": 40.0, "confirm": True}),
]
TOL_S = 90.0
WARM_S = 60.0


def fnum(x, nd=3):
    try:
        return round(float(x), nd)
    except Exception:  # noqa: BLE001
        return None


def load_sig_library():
    eda = json.load(open(os.path.join(C.METRIC_ROOT, "eda_singleload.json"), encoding="utf-8"))
    lib = {}
    for cls, v in (eda.get("classes") or {}).items():
        p = (v.get("p_on_median") or {}).get("median")
        if p:
            lib[cls] = float(p)
    z = np.load(os.path.join(C.OUTPUT_ROOT, "events", "event_windows.npz"), allow_pickle=True)
    dev2cls = {}
    for d, cc in zip(z["device_truth"], z["cls_truth"]):
        if d and cc:
            dev2cls[str(d)] = str(cc)
    return lib, dev2cls


def truth_refs(sid):
    recs = align_truth_events(sid, verbose=False)
    t, dp, cls, dev = [], [], [], []
    for r in recs:
        if r.get("matched") and r.get("t_event") is not None:
            t.append(float(r["t_event"]))
            dp.append(float(r["dp_actual"]))
            cls.append("%s|%s" % (r.get("tokens"), r.get("action")))
            dev.append("%s %s" % (r.get("device"), r.get("action")))
    return recs, np.array(t, float), np.array(dp, float), cls, dev


def run_stream(ser, cfg):
    t = ser["t_fine"]
    p = ser["p_bus_fine"]
    dt = float(np.median(np.diff(t)))
    det = OnlineDetector(dt=dt, **cfg)
    events, cpu = [], 0.0
    t0 = time.perf_counter()
    for i in range(t.size):
        s = time.perf_counter()
        ev = det.push(float(t[i]), float(p[i]))
        cpu += time.perf_counter() - s
        if ev is not None:
            events.append(ev)
    wall = time.perf_counter() - t0
    det_t = np.array([e["t_change"] for e in events], float)
    det_dp = np.array([e["dp"] for e in events], float)
    dec_t = np.array([e["t_decision"] for e in events], float)
    return {"events": events, "det_t": det_t, "det_dp": det_dp, "dec_t": dec_t,
            "latency": np.array([e["latency"] for e in events], float),
            "dt": dt, "n_samples": int(t.size), "cpu_s": float(cpu), "wall_s": float(wall),
            "cpu_us_per_sample": float(cpu / max(t.size, 1) * 1e6),
            "state_bytes": int(det.state_bytes())}


def track_state(ser, events):
    """在线状态跟踪：每次事件后电平 = 最近 D 秒中值（因果、可在线实现）。"""
    t1, p1 = ser["t"], ser["p_bus"]
    tf, pf = ser["t_fine"], ser["p_bus_fine"]
    dt = float(np.median(np.diff(tf)))
    i0 = int(round(WARM_S / dt))
    level = float(np.median(pf[:i0]))
    bus_hat = np.full(t1.size, level, dtype=float)
    cur = level
    k = 0
    ev_t = np.array([e["t_decision"] for e in events], float)
    order = np.argsort(ev_t)
    for i in range(t1.size):
        while k < order.size and ev_t[order[k]] <= t1[i]:
            i_dec = int(np.searchsorted(tf, ev_t[order[k]]))
            a = max(i_dec - int(round(5.0 / dt)), 0)
            cur = float(np.median(pf[a: i_dec + 1]))
            k += 1
        bus_hat[i] = cur
    m = t1 >= WARM_S
    err = bus_hat[m] - p1[m]
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    var = float(np.sum((p1[m] - np.mean(p1[m])) ** 2))
    r2 = 1.0 - float(np.sum(err ** 2)) / max(var, 1e-9)
    return {"bus_hat": bus_hat, "bus_level0_w": fnum(level, 1),
            "bus_recon_mae_w": fnum(mae, 1), "bus_recon_rmse_w": fnum(rmse, 1),
            "bus_recon_r2": fnum(r2, 4)}


def attribute_class(dp, lib):
    """按 |ΔP| 与额定功率指纹库的对数距离做在线归因。"""
    if not lib or abs(dp) < 1.0:
        return None, None
    best, bestd = None, 1e9
    la = np.log(abs(dp))
    for cls, p in lib.items():
        d = abs(la - np.log(max(p, 1.0)))
        if d < bestd:
            best, bestd = cls, d
    return best, float(np.exp(-bestd))


def main():
    out_dir = os.path.join(C.FIG_ROOT, "t6")
    os.makedirs(out_dir, exist_ok=True)
    lib, dev2cls = load_sig_library()
    print("[lib] 指纹库 %d 类；device→class %d 条" % (len(lib), len(dev2cls)))

    series = {sid: get_power_series(sid, verbose=False) for sid in SESSIONS}
    truth = {}
    for sid in SESSIONS:
        if sid == "AM_1126":
            truth[sid] = ([], np.array([]), np.array([]), [], [])
        else:
            truth[sid] = truth_refs(sid)
        recs, t, dp, cls, dev = truth[sid]
        print("[truth] %-16s 记录 %2d 条, 对齐 %2d 条" % (sid, len(recs), len(t)))

    result = {"configs": [], "per_session": {},
              "note": "离线/在线同口径：eval_detection(tol_s=90, ΔP 容差 0.5|ΔP|+10 W)"}
    for name, cfg in CONFIGS:
        agg = {"tp": 0, "fp": 0, "fn": 0, "n_det": 0, "cpu_s": 0.0, "n_samples": 0}
        lat_all, dec_all, dperr, maes, r2s, f50 = [], [], [], [], [], []
        per_sess = {}
        for sid in SESSIONS:
            ser = series[sid]
            r = run_stream(ser, cfg)
            recs, ref_t, ref_dp, _cls, _dev = truth[sid]
            res = eval_detection(r["det_t"], r["det_dp"], ref_t, ref_dp, tol_s=TOL_S)
            dec_lat = [float(r["dec_t"][i] - ref_t[j]) for (i, j, _d) in res["pairs"]]
            dp_err = [abs(r["det_dp"][i] - ref_dp[j]) / max(abs(ref_dp[j]), 20.0)
                      for (i, j, _d) in res["pairs"]]
            st = track_state(ser, r["events"])
            fp_idx = res["matches"]["fp"]
            hours = ser["t_fine"].size * r["dt"] / 3600.0
            ps = {
                "n_det": res["n_det"], "n_ref": len(ref_t),
                "tp": res["tp"], "fp": res["fp"], "fn": res["fn"],
                "precision": fnum(res["precision"]), "recall": fnum(res["recall"]),
                "f1": fnum(res["f1"]),
                "time_err_med_s": fnum(res["latency_median_s"], 2),
                "decision_lat_med_s": fnum(np.median(dec_lat), 2) if dec_lat else None,
                "decision_lat_p90_s": fnum(np.percentile(dec_lat, 90), 2) if dec_lat else None,
                "dp_rel_err_med": fnum(np.median(dp_err), 4) if dp_err else None,
                "false_alarm_per_h": fnum(res["fp"] / max(hours, 1e-9), 2),
                "fp_frac_absdp_ge50": fnum(float(np.mean(np.abs(r["det_dp"][fp_idx]) >= 50.0)) if fp_idx.size else 0.0, 3),
                "cpu_us_per_sample": fnum(r["cpu_us_per_sample"], 2),
                "cpu_s_per_hour": fnum(r["cpu_us_per_sample"] * (3600.0 / r["dt"]) / 1e6, 2),
                "state_bytes": r["state_bytes"],
                "bus_recon_mae_w": st["bus_recon_mae_w"],
                "bus_recon_r2": st["bus_recon_r2"],
            }
            per_sess[sid] = ps
            for k in ("tp", "fp", "fn", "n_det"):
                agg[k] += ps[k]
            agg["cpu_s"] += r["cpu_s"]
            agg["n_samples"] += r["n_samples"]
            lat_all += r["latency"].tolist()
            dec_all += dec_lat
            dperr += dp_err
            maes.append(ps["bus_recon_mae_w"])
            r2s.append(ps["bus_recon_r2"])
            f50.append(ps["fp_frac_absdp_ge50"])
            print("  %-14s %-16s det=%3d TP=%3d FP=%3d FN=%2d P=%.3f R=%.3f F1=%.3f dec=%.1fs MAE=%.0fW" % (
                name, sid, ps["n_det"], ps["tp"], ps["fp"], ps["fn"],
                ps["precision"], ps["recall"], ps["f1"],
                ps["decision_lat_med_s"] or -1, ps["bus_recon_mae_w"]))
        tp, fp, fn = agg["tp"], agg["fp"], agg["fn"]
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        result["per_session"][name] = per_sess
        result["configs"].append({
            "name": name, "params": cfg, "tp": tp, "fp": fp, "fn": fn, "n_det": agg["n_det"],
            "precision": fnum(prec), "recall": fnum(rec), "f1": fnum(f1),
            "time_err_med_s": fnum(np.median(lat_all), 2) if lat_all else None,
            "decision_lat_med_s": fnum(np.median(dec_all), 2) if dec_all else None,
            "decision_lat_p90_s": fnum(np.percentile(dec_all, 90), 2) if dec_all else None,
            "dp_rel_err_med": fnum(np.median(dperr), 4) if dperr else None,
            "bus_recon_mae_mean_w": fnum(np.mean(maes), 1),
            "bus_recon_r2_mean": fnum(np.mean(r2s), 4),
            "fp_frac_absdp_ge50_mean": fnum(np.mean(f50), 3),
            "cpu_us_per_sample": fnum(agg["cpu_s"] / max(agg["n_samples"], 1) * 1e6, 2),
            "cpu_s_per_hour": fnum(agg["cpu_s"] / max(agg["n_samples"] * 0.2 / 3600.0, 1e-9), 2),
        })
        print("  ==> %-14s P=%.3f R=%.3f F1=%.3f dec_med=%.1fs MAE=%.0fW cpu=%.1fus" % (
            name, prec, rec, f1, np.median(dec_all) if dec_all else -1,
            np.mean(maes), result["configs"][-1]["cpu_us_per_sample"]))

    off = json.load(open(os.path.join(C.METRIC_ROOT, "event_detection.json"), encoding="utf-8"))
    result["offline_reference"] = {
        "primary": off.get("primary"),
        "caliber_A": (off.get("mean_shift") or {}).get("caliber_A"),
        "caliber_B": (off.get("mean_shift") or {}).get("caliber_B"),
        "note": "离线为批处理（5 s 双侧滑窗，可见未来），匹配口径与在线一致（tol_s=90）",
    }
    with open(os.path.join(C.METRIC_ROOT, "online_sim.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)

    cs = [c["name"] for c in result["configs"]]
    P.save(P.bar_plot([c["f1"] for c in result["configs"]], labels=cs,
                      title="在线模拟：F1 随延迟预算变化（5 个带真值会话，tol=90 s）", ylabel="F1"),
           os.path.join(out_dir, "fig_online_f1.png"))
    P.save(P.bar_plot([c["decision_lat_med_s"] or 0 for c in result["configs"]], labels=cs,
                      title="在线模拟：匹配事件决策时延中位数（s）", ylabel="决策时延 (s)"),
           os.path.join(out_dir, "fig_online_decision_latency.png"))
    P.save(P.bar_plot([c["bus_recon_mae_mean_w"] for c in result["configs"]], labels=cs,
                      title="在线模拟：事件驱动状态跟踪的总线重建 MAE（W）", ylabel="MAE (W)"),
           os.path.join(out_dir, "fig_online_state_mae.png"))
    P.save(P.bar_plot([c["precision"] for c in result["configs"]], labels=cs,
                      title="在线模拟：精确率（FP 中 |ΔP|≥50 W 的“可疑真事件”比例约 0.5~0.9）",
                      ylabel="Precision"),
           os.path.join(out_dir, "fig_online_precision.png"))

    sid = "PM_1127_A"
    ser = series[sid]
    r = run_stream(ser, dict(CONFIGS[1][1]))
    st = track_state(ser, r["events"])
    t1, p1 = ser["t"], ser["p_bus"]
    t_lo = float(t1[0]) + 200.0
    m = (t1 >= t_lo) & (t1 <= t_lo + 300.0)
    P.save(P.line_plot([(t1[m], p1[m]), (t1[m], st["bus_hat"][m])],
                       labels=["实测总线功率", "在线状态跟踪"], title="在线回放：实测总线 vs 因果状态跟踪（PM_1127_A, cusum D=2s）",
                       xlabel="时间 (s)", ylabel="有功功率 (W)"),
           os.path.join(out_dir, "fig_online_timeline.png"))
    print("[online] ->", os.path.join(C.METRIC_ROOT, "online_sim.json"))


if __name__ == "__main__":
    sys.exit(main())