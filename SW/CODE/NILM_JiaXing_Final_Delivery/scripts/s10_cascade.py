# -*- coding: utf-8 -*-
"""s10：级联识别（暂态早退 -> 稳态精判/融合）四臂对比 + 多档位状态序列（T3）。

Part A 四条基线（同一 CV 协议、同一主口径样本）
    1 只用稳态特征
    2 只用暂态特征
    3 特征直接拼接
    4 级联（暂态 early-exit + 融合打分）
  并给出 α 融合权重网格、覆盖率/精度/决策时延三张表。

Part B 多档位 / 多阶段状态序列
  对长片段（电饭煲 711 s、洗碗机 1526 s、洗衣机 2159 s、电动取暖器 186 s、微波炉 319 s、
  空调 411 s、跑步机 330 s、水泵 1875 s）自动切出状态序列 ->
  状态指纹特征（状态数、各状态 ΔP、驻留时间、转换次数、占空比、循环周期） ->
  用「时间三分段 + 1-NN」检验指纹在同类内部的可重复性。

产物
----
outputs/metrics/transient_cascade.json
outputs/metrics/transient_state_sequence.json
outputs/cache/t3/state_fingerprints.npz
outputs/figures/t3/*.png
"""
from __future__ import annotations

import os
import sys
import json
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C
from nilm_jx.features import transient as TF
from nilm_jx.models import transient_prefilter as PF
from nilm_jx.models import cascade as CAS
from nilm_jx.evaluate import metrics as M
from nilm_jx.utils import plot as PL

OUT_CACHE = os.path.join(C.CACHE_ROOT, "t3")
OUT_METRIC = C.METRIC_ROOT
FIG = os.path.join(C.FIG_ROOT, "t3")
for d in (OUT_METRIC, FIG, OUT_CACHE):
    os.makedirs(d, exist_ok=True)

K_FOLD, REPEATS = 5, 5
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
LR_KW = dict(l2=3e-2, epochs=400, class_weight=False)


def part_a():
    z = np.load(os.path.join(OUT_CACHE, "oof_proba.npz"), allow_pickle=True)
    oof_t = z["oof_t"].astype(np.float64)
    oof_s = z["oof_s"].astype(np.float64)
    oof_c = z["oof_c"].astype(np.float64)
    y = z["y"].astype(int)
    classes = [str(x) for x in z["classes"]]
    n_cls = len(classes)
    repeats = oof_t.shape[0]

    arms = {"steady_only": CAS.arm_metrics(oof_s, y),
            "transient_only": CAS.arm_metrics(oof_t, y),
            "concat": CAS.arm_metrics(oof_c, y)}

    # α 融合网格
    alpha_rows = []
    for a in ALPHAS:
        accs = [float((CAS.fusion_proba(oof_t[r], oof_s[r], a).argmax(axis=1) == y).mean())
                for r in range(repeats)]
        f1s = [M.macro_f1(y, CAS.fusion_proba(oof_t[r], oof_s[r], a).argmax(axis=1))
               for r in range(repeats)]
        alpha_rows.append({"alpha": a, "acc_mean": float(np.mean(accs)),
                           "acc_std": float(np.std(accs)),
                           "macro_f1_mean": float(np.mean(f1s))})
    best_alpha = max(alpha_rows, key=lambda r: r["acc_mean"])["alpha"]
    fixed_alpha = 0.5

    # (τ, δ) 网格
    taus = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    deltas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    grid = CAS.cascade_oof(oof_t, oof_s, y, taus, deltas, [fixed_alpha])
    cand = [r for r in grid if r["coverage"] >= 0.40]
    op = max(cand, key=lambda r: r["acc_mean"]) if cand else max(grid, key=lambda r: r["acc_mean"])
    # 固定默认门限（不做任何调参）
    pred_def, early_def = CAS.cascade_predict(oof_t.mean(0), oof_s.mean(0), 0.80, 0.50, fixed_alpha)
    arm_cascade_fixed = {"acc": float((pred_def == y).mean()),
                         "macro_f1": M.macro_f1(y, pred_def),
                         "coverage": float(early_def.mean())}
    # 网格最优工作点
    accs, covs, f1s = [], [], []
    for r in range(repeats):
        pred, early = CAS.cascade_predict(oof_t[r], oof_s[r], op["tau"], op["delta"], fixed_alpha)
        accs.append(float((pred == y).mean()))
        f1s.append(M.macro_f1(y, pred))
        covs.append(float(early.mean()))
    arms["cascade"] = {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
                       "macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s)),
                       "coverage_mean": float(np.mean(covs)),
                       "tau": op["tau"], "delta": op["delta"], "alpha": fixed_alpha}
    # 级联但门限固定不调（更保守的可复现口径）
    accs2 = []
    for r in range(repeats):
        pred, _ = CAS.cascade_predict(oof_t[r], oof_s[r], 0.80, 0.50, fixed_alpha)
        accs2.append(float((pred == y).mean()))
    arms["cascade_default_thr"] = {"acc_mean": float(np.mean(accs2)),
                                   "acc_std": float(np.std(accs2)),
                                   "tau": 0.80, "delta": 0.50, "alpha": fixed_alpha,
                                   "coverage_mean": arm_cascade_fixed["coverage"]}

    # 成对差值（相对稳态基线）
    def paired_delta(a, b):
        da, db = [], []
        for r in range(repeats):
            da.append(float((a[r].argmax(axis=1) == y).mean()))
            db.append(float((b[r].argmax(axis=1) == y).mean()))
        dd = np.array(da) - np.array(db)
        return {"mean": float(dd.mean()), "std": float(dd.std()), "n_rep": int(dd.size)}

    deltas_vs_steady = {
        "transient_only_vs_steady": paired_delta(oof_t, oof_s),
        "concat_vs_steady": paired_delta(oof_c, oof_s),
        "cascade_vs_steady": {"acc_mean": arms["cascade"]["acc_mean"] - arms["steady_only"]["acc_mean"]},
    }

    # 时延/算力
    pre = json.load(open(os.path.join(OUT_METRIC, "transient_prefilter.json"), encoding="utf-8"))
    vbest = pre["light_variants"][-1]
    v0 = pre["light_variants"][0]
    tcost = {"t_trans_feat": pre["timing_ms"]["t_trans_infer_logreg"], "t_steady_feat": pre["timing_ms"]["t_steady_feat"],
             "t_trans_infer": pre["timing_ms"]["t_trans_infer_logreg"],
             "t_steady_infer": pre["timing_ms"]["t_steady_infer_mlp"]}
    tcost = {"t_trans_feat": v0["t_feat_ms"], "t_steady_feat": pre["timing_ms"]["t_steady_feat"],
             "t_trans_infer": pre["timing_ms"]["t_trans_infer_logreg"],
             "t_steady_infer": pre["timing_ms"]["t_steady_infer_mlp"]}
    cost_full = CAS.cost_model(arms["cascade"]["coverage_mean"], tcost)
    tlight = dict(tcost, t_trans_feat=vbest["t_feat_ms"])
    cost_light = CAS.cost_model(arms["cascade"]["coverage_mean"], tlight)
    latency = {
        "steady_path_decision_ms": 3000.0 + pre["timing_ms"]["t_steady_feat"],
        "early_exit_decision_full_feat_ms": v0["post_s"] * 1000.0 + v0["t_feat_ms"],
        "early_exit_decision_light_ms": vbest["post_s"] * 1000.0 + vbest["t_feat_ms"],
        "note": "决策时延 = 采集窗长度 + 特征提取；稳态通道必须等 3 s 后窗才能算稳态特征",
    }
    return {
        "scope": str(z["main_scope"]), "n_events": int(y.size), "n_classes": int(n_cls),
        "classes": classes,
        "arms": arms, "paired_delta": deltas_vs_steady,
        "alpha_curve": alpha_rows, "best_alpha": best_alpha,
        "cascade_grid_top": sorted(grid, key=lambda r: -r["acc_mean"])[:10],
        "operating_point": op,
        "cost_model_full_feat": cost_full, "cost_model_light_feat": cost_light,
        "latency": latency,
    }


# ================================================================ Part B 状态序列
STATE_LOADS = ["电饭煲", "洗碗机", "洗衣机含水泵", "电取暖器", "微波炉", "空调", "跑步机", "水泵"]


def state_fingerprint(p, f0=50.0, thr_abs=10.0, min_dwell_s=2.0):
    """从逐周期功率序列提取「状态序列指纹」。

    返回 dict（状态序列 + 指纹特征）。状态定义为相邻事件之间功率的平台值。
    """
    p = np.asarray(p, np.float64)
    ev, _ = TF.detect_steps(p, thr_abs=thr_abs)
    bounds = [0] + [int(k) for k, _ in ev] + [p.size]
    levels, durs = [], []
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        if b - a < 2:
            continue
        levels.append(float(np.median(p[a:b])))
        durs.append((b - a) / f0)
    levels = np.array(levels)
    durs = np.array(durs)
    # 合并过短状态（噪声毛刺）
    keep = durs >= min_dwell_s
    if keep.sum() == 0:
        keep = np.ones_like(keep, bool)
    levels_k, durs_k = levels[keep], durs[keep]
    # 合并相邻同电平（差异 < thr_abs）
    lv, du = [], []
    for l_, d_ in zip(levels_k, durs_k):
        if lv and abs(l_ - lv[-1]) < thr_abs:
            du[-1] += d_
        else:
            lv.append(l_)
            du.append(d_)
    lv = np.array(lv)
    du = np.array(du)
    if lv.size == 0:
        lv, du = np.array([float(np.median(p))]), np.array([p.size / f0])
    total = float(du.sum())
    pmax = float(np.max(lv))
    pmin = float(np.min(lv))
    rngv = max(pmax - pmin, 1e-6)
    # 电平去重后聚类（±5% 视为同一档）
    uniq = []
    for l_ in lv:
        if not uniq or min(abs(l_ - u) for u in uniq) > 0.05 * rngv + thr_abs:
            uniq.append(l_)
    # 二值化占空比（以 range 中点）
    mid = (pmax + pmin) / 2.0
    hi = (p > mid)
    duty = float(hi.mean())
    # 循环周期：hi 的自相关第一峰
    period_s = 0.0
    x = hi.astype(np.float64) - hi.mean()
    if x.std() > 1e-6 and hi.size > 200:
        nfft = 1 << int(np.ceil(np.log2(2 * x.size)))
        Fh = np.fft.rfft(x, nfft)
        ac = np.fft.irfft(Fh * np.conj(Fh), nfft)[:x.size]
        ac = ac / (ac[0] + 1e-12)
        lo = int(2 * f0)
        hi_i = min(ac.size - 1, int(120 * f0))
        # 取「第一个显著局部峰」而非区间全局最大（自相关在 lag 小处单调下降，全局最大恒为 lo）
        if hi_i > lo + 4:
            seg = ac[lo:hi_i]
            for k in range(1, seg.size - 1):
                if seg[k] > seg[k - 1] and seg[k] >= seg[k + 1] and seg[k] > 0.05:
                    period_s = float((lo + k) / f0)
                    break
    dwell_cv = float(np.std(du) / (np.mean(du) + 1e-9))
    # 各状态功率占总能量比例
    energy = lv * du
    share = float(np.max(energy) / (energy.sum() + 1e-9))
    return {
        "levels": [round(float(x), 1) for x in lv[:40]],
        "durs": [round(float(x), 1) for x in du[:40]],
        "n_states": int(len(uniq)),
        "n_trans": int(max(lv.size - 1, 0)),
        "p_min": round(pmin, 1), "p_max": round(pmax, 1), "p_range": round(rngv, 1),
        "p_median": round(float(np.median(p)), 1),
        "level_ratio": round(float(pmax / (abs(pmin) + 1.0)), 3),
        "duty": round(duty, 3),
        "period_s": round(period_s, 1),
        "dwell_cv": round(dwell_cv, 3),
        "mean_dwell_s": round(float(np.mean(du)), 1),
        "n_trans_per_min": round(float((lv.size - 1) / (total / 60.0)), 3) if total > 0 else 0.0,
        "dominant_share": round(share, 3),
        "total_s": round(total, 1),
    }


FP_KEYS = ["n_states", "n_trans", "p_min", "p_max", "p_range", "p_median", "level_ratio",
           "duty", "period_s", "dwell_cv", "mean_dwell_s", "n_trans_per_min",
           "dominant_share", "total_s"]


def part_b():
    cp = np.load(os.path.join(OUT_CACHE, "cycle_power.npz"), allow_pickle=True)
    keys = list(cp.keys())
    out = {"per_load": {}, "thirds_1nn": {}, "keys": FP_KEYS}
    fp_rows, fp_names = [], []
    fig_series = None
    for load in STATE_LOADS:
        kk = f"single:{load}"
        if kk not in keys:
            continue
        p = cp[kk].astype(np.float64)
        fp = state_fingerprint(p)
        # 时间三分段的指纹（可重复性检验）
        n = p.size
        third = [state_fingerprint(p[i * n // 3:(i + 1) * n // 3]) for i in range(3)]
        out["per_load"][load] = {"full": fp,
                                 "thirds": [{k: t[k] for k in
                                             ("n_states", "n_trans", "p_max", "duty", "period_s")}
                                            for t in third]}
        for t in third:
            fp_rows.append([float(t[k]) for k in FP_KEYS])
            fp_names.append(load)
        if load == "电饭煲":
            fig_series = (np.arange(p.size) / TF.F0, p)
    fp_rows = np.array(fp_rows)
    fp_names = np.array(fp_names)
    np.savez_compressed(os.path.join(OUT_CACHE, "state_fingerprints.npz"),
                        X=fp_rows, names=fp_names, keys=np.array(FP_KEYS))
    # 1-NN（时间三分段，排除自身）
    mu = fp_rows.mean(axis=0)
    sd = fp_rows.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = (fp_rows - mu) / sd
    n_ok, n_tot = 0, 0
    preds = []
    for i in range(Z.shape[0]):
        dist = np.linalg.norm(Z - Z[i], axis=1)
        dist[i] = np.inf
        j = int(np.argmin(dist))
        preds.append(fp_names[j])
        n_ok += int(fp_names[j] == fp_names[i])
        n_tot += 1
    out["thirds_1nn"] = {
        "n_samples": int(n_tot), "n_loads": int(len(set(fp_names.tolist()))),
        "acc": round(n_ok / max(n_tot, 1), 4),
        "note": "同一长片段切时间三分段，1-NN 最近邻是否同一负荷；度量指纹的时间稳定性",
    }
    return out, fig_series


def main():
    T0 = time.perf_counter()
    ra = part_a()
    print("四臂准确率：", {k: (round(v["acc_mean"], 4) if "acc_mean" in v else v)
                           for k, v in ra["arms"].items()})
    print("  工作点:", ra["operating_point"])
    rb, fig_series = part_b()
    print("状态序列：", {k: {"n_states": v["full"]["n_states"], "p_max": v["full"]["p_max"],
                             "duty": v["full"]["duty"], "period_s": v["full"]["period_s"]}
                         for k, v in rb["per_load"].items()})
    print("  三分段 1-NN:", rb["thirds_1nn"])

    # ---------------- 图
    names = ["稳态 only", "暂态 only", "拼接", "级联"]
    vals = [ra["arms"]["steady_only"]["acc_mean"], ra["arms"]["transient_only"]["acc_mean"],
            ra["arms"]["concat"]["acc_mean"], ra["arms"]["cascade"]["acc_mean"]]
    im = PL.bar_plot(vals, labels=names, title="四条基线识别率对比（主口径：单设备开机事件）",
                     ylabel="accuracy", size=(820, 460))
    PL.save(im, os.path.join(FIG, "t3_arms_compare.png"))
    im = PL.line_plot([([r["alpha"] for r in ra["alpha_curve"]],
                        [r["acc_mean"] for r in ra["alpha_curve"]],
                        {"label": "acc", "color": PL.PALETTE[3]})],
                      title="暂态/稳态融合权重 α 网格（p=α·p_trans+(1-α)·p_steady）",
                      xlabel="α", ylabel="accuracy", size=(880, 460))
    PL.save(im, os.path.join(FIG, "t3_alpha_curve.png"))
    if fig_series is not None:
        t, p = fig_series
        step = max(1, t.size // 4000)
        im = PL.line_plot([(t[::step], p[::step], {"label": "P (W)", "color": PL.PALETTE[0]})],
                          title="电饭煲 711 s 逐周期功率与状态序列（加热→保温循环）",
                          xlabel="t (s)", ylabel="P (W)", size=(1000, 440))
        PL.save(im, os.path.join(FIG, "t3_state_sequence_ricecooker.png"))
    # 各负荷状态电平柱状
    loads = list(rb["per_load"].keys())
    im = PL.bar_plot([rb["per_load"][l]["full"]["n_states"] for l in loads], labels=loads,
                     title="各负荷状态数（事件切分得到的功率平台数）", ylabel="n_states",
                     size=(900, 440))
    PL.save(im, os.path.join(FIG, "t3_state_counts.png"))

    ra["wall_s"] = round(time.perf_counter() - T0, 1)
    with open(os.path.join(OUT_METRIC, "transient_cascade.json"), "w", encoding="utf-8") as fh:
        json.dump(ra, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT_METRIC, "transient_state_sequence.json"), "w", encoding="utf-8") as fh:
        json.dump(rb, fh, ensure_ascii=False, indent=1, default=float)
    print(f"完成 {ra['wall_s']}s")


if __name__ == "__main__":
    main()