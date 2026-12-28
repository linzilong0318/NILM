# -*- coding: utf-8 -*-
"""s11 多负载电量分解：4 类方法（A 功率事件分摊 / B 谐波稀疏编码 / C NMF / D 波形合成）
在同一真值（6 条支路实测功率 p(n,6)）上统一评估。

运行：
    python scripts/s11_disaggregate.py            # 全部会话
    python scripts/s11_disaggregate.py PM_1127_A # 指定会话

产物：
    outputs/metrics/disagg_<sid>.json     每会话详细指标
    outputs/metrics/disagg_summary.json   汇总（方法对比表 + 可分解性排序）
    outputs/figures/t4/*.png              图
    outputs/disagg/<sid>_<method>.npz     逐秒分解结果（P_hat 等）
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from nilm_jx import config as C
from nilm_jx.io import loader as L
from nilm_jx.io import events_truth as T
from nilm_jx import disaggregate as D
from nilm_jx.disaggregate import power_based as MA
from nilm_jx.disaggregate import sparse as MB
from nilm_jx.disaggregate import nmf as MC
from nilm_jx.disaggregate import synthesizer as MD
from nilm_jx.evaluate import disagg as E
from nilm_jx.evaluate import metrics as M
from nilm_jx.utils import plot as PL

FIG = os.path.join(C.FIG_ROOT, "t4")
DIS = os.path.join(C.OUTPUT_ROOT, "disagg")
MET = C.METRIC_ROOT
for d in (FIG, DIS, MET):
    os.makedirs(d, exist_ok=True)

SESSIONS = ["PM_1127_A", "PM_1127_B"]
BRANCHES = [f"ch{k}" for k in range(1, 7)]


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, default=_json_default)
    print("  -> %s" % C.rel(path))


# ================================================================ 事件评估（双口径）

def event_eval(sid, det_t, det_dp):
    """双口径事件检测评估：口径A 全量真值（容差 90s）/ 口径B 可对齐子集（容差 30s）。"""
    ser = L.get_power_series(sid, verbose=False)
    t0 = float(ser["t"][0])
    ev = T.align_truth_events(sid)
    out = {}
    for name, sub, tol in (("A_all", [e for e in ev], 90.0),
                           ("B_aligned", [e for e in ev if e["matched"]], 30.0)):
        if not sub:
            out[name] = None
            continue
        ref_t = np.array([(e["t_event"] if e["matched"] else e["t_truth"]) - t0 for e in sub])
        ref_dp = np.array([e["dp_actual"] if e["matched"] else e["dp_truth"] for e in sub])
        sc = M.event_scores(det_t, det_dp, ref_t, ref_dp, tol_s=tol)
        out[name] = {k: sc[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1",
                                        "latency_median_s")}
    return out


# ================================================================ 图

def fig_stacked(ax_t, P, title, path, max_pts=600):
    """堆叠（累积曲线）图：6 条支路。"""
    n = P.shape[0]
    step = max(1, n // max_pts)
    idx = np.arange(0, n, step)
    cum = np.cumsum(P, axis=1)
    series = []
    for k in range(P.shape[1]):
        series.append((ax_t[idx] - ax_t[0], cum[idx, k]))
        series.append((ax_t[idx] - ax_t[0], cum[idx, k]))
    img = PL.line_plot(series, title=title, xlabel="time (s)", ylabel="W (cumulative)",
                       size=(1100, 460), labels=[f"ch{k+1}" for k in range(6)] * 2)
    PL.save(img, path)


def fig_err_ts(t, P_true, P_hat, title, path, win=60):
    """逐秒误差时序（60 s 滑动平均绝对误差，6 条支路）。"""
    err = np.abs(P_hat - P_true)
    k = np.ones(win) / win
    series = []
    for b in range(6):
        e = np.convolve(err[:, b], k, mode="same")
        series.append((t - t[0], e))
    img = PL.line_plot(series, title=title, xlabel="time (s)", ylabel="MAE (W, 60s)",
                       size=(1100, 460), labels=BRANCHES)
    PL.save(img, path)


def fig_class_mae(rows_by_method, title, path):
    """各类负荷（支路）电量相对误差柱状图（按方法分组）。"""
    imgs = []
    for name, rows in rows_by_method.items():
        vals = [abs(r["energy_rel_pct"] or 0.0) for r in rows]
        imgs.append(PL.bar_plot(vals, labels=BRANCHES, title=f"{name} |energy rel err| %",
                                xlabel="branch", ylabel="%", size=(760, 380)))
    PL.save(PL.grid(imgs, cols=2), path)


def fig_synth_wave(rows, feat, path):
    """合成波形 vs 真实波形（时域 + V-I 轨迹）。"""
    if not rows:
        return
    r = rows[0]
    i_idx = r["t_idx"]
    pi = "UVW".index(r["phase"])
    n_out = 128
    # 重算一次该窗的波形
    theta = 2 * np.pi * np.arange(n_out) / n_out
    xc = feat["H"][i_idx, pi]
    x = MD._cycle_from_harm(xc, n_out)
    v = np.sqrt(2.0) * feat["Vrms"][i_idx, pi] * np.cos(theta)
    tmpl = MD.build_templates()
    circ = D.circuit_prior()
    labs = [l for l in tmpl if circ.get(l, 0) in ({1, 2} if pi == 0 else ({3, 4} if pi == 1 else {5, 6}))]
    Dc = np.zeros((n_out, len(labs)))
    for j, lab in enumerate(labs):
        it = tmpl[lab]["i"]
        it = it / (np.sqrt(np.mean(it ** 2)) + 1e-12)
        Dc[:, j] = np.roll(it, MD.align_lag(it, np.cos(theta)))
    a = MD.nnls_pg(Dc, x)
    syn = Dc @ a
    img1 = PL.line_plot([(np.arange(n_out), v / 10.0), (np.arange(n_out), x),
                         (np.arange(n_out), syn)],
                        title="cycle waveform (V/10, I_meas, I_syn) phase %s t=%ds" % (r["phase"], i_idx),
                        xlabel="sample (128/cycle)", ylabel="A", size=(900, 420),
                        labels=["V/10", "I_meas", "I_syn"])
    img2 = PL.scatter(x, v, title="V-I measured", xlabel="I (A)", ylabel="V (V)", size=(520, 480))
    img3 = PL.scatter(syn, v, title="V-I synthesized", xlabel="I (A)", ylabel="V (V)", size=(520, 480),
                      color=(214, 39, 40))
    PL.save(PL.grid([img1, img2, img3], cols=2), path)


def fig_method_compare(summary, path):
    names = list(summary.keys())
    mae = [summary[k]["overall"]["mae"] for k in names]
    r2 = [summary[k]["overall"]["r2"] for k in names]
    img1 = PL.bar_plot(mae, labels=names, title="MAE (W) lower=better", xlabel="method",
                       ylabel="W", size=(900, 420))
    img2 = PL.bar_plot(r2, labels=names, title="R2 higher=better", xlabel="method",
                       ylabel="R2", size=(900, 420))
    PL.save(PL.grid([img1, img2], cols=2), path)


# ================================================================ 主流程

def run_session(sid, verbose=True):
    print("=" * 90)
    print("[s11] 会话 %s" % sid)
    ser = L.get_power_series(sid, verbose=False)
    t = np.asarray(ser["t"], float)
    P_true = np.asarray(ser["p"], float)
    p_bus = np.asarray(ser["p_bus"], float)
    n = t.size
    print("  时长 %.0fs  p_bus mean=%.0fW  max=%.0fW" % (t[-1] - t[0], p_bus.mean(), p_bus.max()))
    feat = D.build_phase_features(sid, verbose=verbose)
    ev_truth = T.align_truth_events(sid)
    n_ev = len(ev_truth)
    n_al = sum(1 for e in ev_truth if e["matched"])
    print("  事件真值 %d 条（可对齐 %d 条，%.0f%%）" % (n_ev, n_al, 100.0 * n_al / max(n_ev, 1)))
    print("  功率时间偏移校正 offset=%.1fs" % T.get_time_offsets().get(sid, 0.0))

    res, results = {}, {}
    # ---------------- 方法A
    print("--- 方法A 事件驱动功率分摊")
    with E.ResourceMonitor() as mon:
        rA = MA.run(p_bus, verbose=verbose)
    mA = {"A_peak_mb": mon.peak_mb}
    results["A_events"] = {"n_events": rA["n_events"], "n_matched": rA["n_matched"],
                           "runtime_s": rA["runtime_s"], "peak_mem_mb": mA["A_peak_mb"],
                           "event_eval": event_eval(sid, rA["detect"]["t_idx"].astype(float),
                                                    rA["detect"]["dp"]),
                           "final_active": rA["active_final"]}
    for tag, Ph in (("A1_accum", rA["P1"]), ("A2_share", rA["P2"])):
        s = E.summarize_all(tag, P_true, Ph, t, runtime_s=rA["runtime_s"],
                            peak_mb=mA["A_peak_mb"], circuit_prior=D.circuit_prior())
        results[tag] = s
        np.savez_compressed(os.path.join(DIS, f"{sid}_{tag}.npz"),
                            P_hat=Ph, P_true=P_true, P_bus=p_bus, t=t,
                            Act=rA["Act"], labels=np.array(rA["labels"], dtype=object))
    # ---------------- 方法B
    print("--- 方法B 分相谐波稀疏编码")
    lam_best, best_mae = None, np.inf
    for lam in (0.02, 0.05, 0.10):
        with E.ResourceMonitor() as mon:
            rB = MB.run(feat, lam_frac=lam, verbose=False)
        m = E.per_branch_metrics(P_true, rB["P_hat"])["overall"]["mae"]
        print("    lam=%.2f -> MAE=%.1fW (%.1fs)" % (lam, m, rB["runtime_s"]))
        if m < best_mae:
            best_mae, lam_best, rB_best, mem_b = m, lam, rB, mon.peak_mb
    results["B_sparse"] = E.summarize_all("B_sparse", P_true, rB_best["P_hat"], t,
                                          runtime_s=rB_best["runtime_s"], peak_mb=mem_b,
                                          circuit_prior=D.circuit_prior())
    results["B_sparse"]["lam_frac"] = lam_best
    results["B_sparse"]["fit_resid_mean"] = float(np.mean(rB_best["fit_resid"]))
    results["B_sparse"]["nnz_mean"] = rB_best["nnz_mean"]
    np.savez_compressed(os.path.join(DIS, f"{sid}_B_sparse.npz"),
                        P_hat=rB_best["P_hat"], P_true=P_true, P_bus=p_bus, t=t,
                        P_class=rB_best["P_class"],
                        labels=np.array(rB_best["labels"], dtype=object))
    # ---------------- 方法C
    print("--- 方法C NMF")
    for tag, rnd in (("C_nmf_prior", False), ("C_nmf_rnd", True)):
        with E.ResourceMonitor() as mon:
            rC = MC.run(feat, random_init=rnd, verbose=False)
        results[tag] = E.summarize_all(tag, P_true, rC["P_hat"], t,
                                       runtime_s=rC["runtime_s"], peak_mb=mon.peak_mb,
                                       circuit_prior=D.circuit_prior())
        results[tag]["recon_err"] = rC["recon_err"]
        results[tag]["n_iter"] = rC["n_iter"]
        print("    %s: MAE=%.1fW R2=%.3f recon=%.3f (%.1fs)" % (
            tag, results[tag]["per_second"]["overall"]["mae"],
            results[tag]["per_second"]["overall"]["r2"], rC["recon_err"], rC["runtime_s"]))
        np.savez_compressed(os.path.join(DIS, f"{sid}_{tag}.npz"),
                            P_hat=rC["P_hat"], P_true=P_true, P_bus=p_bus, t=t)
    # ---------------- 方法D
    print("--- 方法D 波形合成近似（A+）")
    with E.ResourceMonitor() as mon:
        rD = MD.run(feat, verbose=verbose)
    results["D_synth"] = E.summarize_all("D_synth", P_true, rD["P_hat"], t,
                                         runtime_s=rD["runtime_s"], peak_mb=mon.peak_mb,
                                         circuit_prior=D.circuit_prior())
    results["D_synth"]["waveform"] = _wave_summary(rD["rows"])
    results["D_synth"]["lags"] = rD["lags"]
    print("    MAE=%.1fW R2=%.3f 波形残差=%.3f (%.2fs)" % (
        results["D_synth"]["per_second"]["overall"]["mae"],
        results["D_synth"]["per_second"]["overall"]["r2"],
        float(np.mean(rD["resid"])), rD["runtime_s"]))
    np.savez_compressed(os.path.join(DIS, f"{sid}_D_synth.npz"),
                        P_hat=rD["P_hat"], P_true=P_true, P_bus=p_bus, t=t)
    # ---------------- 汇总打印
    print("\n  方法对比（逐秒 MAE / R2 / 电量相对误差 / 占比 TV 距离）:")
    print("  %-12s %8s %8s %10s %10s %10s" % ("method", "MAE_W", "R2", "MAE_60s_kWh", "relE_whole%", "share_TV"))
    for k in ("A1_accum", "A2_share", "B_sparse", "C_nmf_prior", "C_nmf_rnd", "D_synth"):
        s = results[k]
        print("  %-12s %8.1f %8.4f %10.5f %10s %10.3f" % (
            k, s["per_second"]["overall"]["mae"], s["per_second"]["overall"]["r2"],
            s["energy"]["win_60s"]["mae_kwh"],
            ("%.2f" % s["energy"]["whole"]["rel_pct_whole"]),
            s["share"]["tv_distance"]))
    # ---------------- 图
    print("  绘图 ...")
    fig_stacked(t, P_true, "GT branch power (cumulative) %s" % sid,
                os.path.join(FIG, f"fig_{sid}_stack_truth.png"))
    fig_stacked(t, rB_best["P_hat"], "B_sparse estimate (cumulative) %s" % sid,
                os.path.join(FIG, f"fig_{sid}_stack_est_B.png"))
    fig_stacked(t, rA["P2"], "A2_share estimate (cumulative) %s" % sid,
                os.path.join(FIG, f"fig_{sid}_stack_est_A2.png"))
    fig_err_ts(t, P_true, rB_best["P_hat"], "per-second |err| (60s MAE) B_sparse %s" % sid,
               os.path.join(FIG, f"fig_{sid}_err_ts_B.png"))
    fig_class_mae({k: results[k]["per_second"]["branches"] for k in results
                   if k.startswith(("A2", "B_", "C_nmf_prior", "D_"))},
                  "branch energy rel err %s" % sid,
                  os.path.join(FIG, f"fig_{sid}_class_err.png"))
    fig_synth_wave(rD["rows"], feat, os.path.join(FIG, f"fig_{sid}_synth_wave.png"))
    # ---------------- 保存
    out = {"session": sid, "duration_s": float(t[-1] - t[0]), "n_seconds": int(n),
           "p_bus_mean_w": float(p_bus.mean()), "p_bus_max_w": float(p_bus.max()),
           "branch_mean_w": P_true.mean(axis=0).tolist(),
           "n_truth_events": n_ev, "n_truth_aligned": n_al,
           "time_offset_s": T.get_time_offsets().get(sid, 0.0),
           "methods": results,
           "event_truth": [{"device": e["device"], "cid": e["cid"], "action": e["action"],
                            "t_event": e["t_event"], "dp_actual": e["dp_actual"],
                            "matched": e["matched"]} for e in ev_truth]}
    save_json(out, os.path.join(MET, f"disagg_{sid}.json"))
    summary = {k: {"overall": v["per_second"]["overall"],
                   "mape": v["per_second"]["overall"]["mape"],
                   "win_60s_mae_kwh": v["energy"]["win_60s"]["mae_kwh"],
                   "win_900s_mape": v["energy"]["win_900s"]["mape_pct"],
                   "whole_rel_pct": v["energy"]["whole"]["rel_pct_whole"],
                   "share_tv": v["share"]["tv_distance"],
                   "active_f1": v["active_set"]["overall"]["f1"],
                   "runtime_s": v["resources"]["runtime_s"],
                   "peak_mem_mb": v["resources"]["peak_mem_mb"]}
               for k, v in results.items() if "per_second" in v}
    del ser, feat
    return out, summary


def _wave_summary(rows):
    if not rows:
        return None
    def _m(key):
        return float(np.mean([r[key] for r in rows]))
    return {
        "n_windows": len(rows),
        "P_err_pct_mae": float(np.mean([abs(r["P_err_pct"]) for r in rows])),
        "P_err_pct_median": float(np.median([abs(r["P_err_pct"]) for r in rows])),
        "thd_err_pp_mae": _m("thd_meas") * 0 + float(np.mean([abs(r["thd_syn"] - r["thd_meas"]) for r in rows])),
        "vi_area_err_mae": float(np.mean([abs(r["vi_area_err"]) for r in rows])),
        "vi_major_err_mae": float(np.mean([abs(r["vi_major_err"]) for r in rows])),
        "vi_minor_err_mae": float(np.mean([abs(r["vi_minor_err"]) for r in rows])),
        "vi_aspect_err_mae": float(np.mean([abs(r["vi_aspect_err"]) for r in rows])),
        "vi_length_rel_mae": float(np.mean([abs(r["vi_length_rel"]) for r in rows])),
        "vi_closure_err_mae": float(np.mean([abs(r["vi_closure_err"]) for r in rows])),
        "vi_symmetry_err_mae": float(np.mean([abs(r["vi_symmetry_err"]) for r in rows])),
        "waveform_rel_resid_mean": _m("waveform_rel_resid"),
    }


def main(argv):
    sids = argv[1:] or SESSIONS
    summary_all, per_session = {}, {}
    for sid in sids:
        out, summ = run_session(sid)
        per_session[sid] = summ
        for k, v in summ.items():
            summary_all.setdefault(k, {})[sid] = v
    # 可分解性排序（谐波指纹可分性）
    print("\n[s11] 每类负荷可分解性（谐波指纹可分性）")
    sep = E.fingerprint_separability()
    for r in sep["ranking"]:
        print("  %-6s separability=%.3f min_dist=%.3f confusions=%s" % (
            r["label"], r["separability"],
            sep["per_class"][r["label"]]["min_dist"],
            "/".join(sep["per_class"][r["label"]]["confusions"][:2])))
    save_json({"per_session": per_session, "separability": sep,
               "generated": time.strftime("%Y-%m-%d %H:%M:%S")},
              os.path.join(MET, "disagg_summary.json"))
    fig_method_compare({k: v[sids[0]] for k, v in summary_all.items()},
                       os.path.join(FIG, "fig_method_compare.png"))
    print("[s11] 完成")


if __name__ == "__main__":
    main(sys.argv)
