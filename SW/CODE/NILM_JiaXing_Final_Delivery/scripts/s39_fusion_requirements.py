# -*- coding: utf-8 -*-
"""s39_fusion_requirements.py —— 需求对齐的多路径融合实验（§16 数据来源）。

对照甲方《技术指标与验收要求表》，在现有实测数据与缓存上完成 6 组补充实验：
  1) 边缘 ≥30 次谐波 + 电压 THD（用缓存周期波形重算 h2..h30，校验与主库一致）；
  2) 电热大类（PF≥0.95 物理规则 + 二分类 + 段级多数投票）；
  3) 识别多路径融合：稳态四模型软投票 + 事件级（稳态/暂态/拼接概率）融合；
  4) 事件检测三路融合（mean_shift / CUSUM / 暂态能量）+ 支路完备真值（|ΔP|≥20W）；
  5) 20W / 50W 注入分辨率 + 在线 D=1s/2s + 确认 的响应时延；
  6) 电量分解多方法鲁棒中位融合 + 逐支路/60s/900s 电量误差。

输出
----
  outputs/metrics/fusion_requirements.json
  outputs/figures/t7/fig_fusion_arch.png
  outputs/figures/t7/fig_fusion_detect.png
  outputs/figures/t7/fig_fusion_disagg.png
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from nilm_jx import config as C
from nilm_jx.features import spectro as SP
from nilm_jx.features.selection import fisher_score
from nilm_jx.models.knn import KNNClassifier
from nilm_jx.models.naive_bayes import GaussianNBClassifier
from nilm_jx.models.mlp import MLPClassifier
from nilm_jx.models.tree import RandomForestClassifier
from nilm_jx.fusion import (harmonic_features_ext, voltage_thd_pct, fuse_disagg_median,
                            merge_detection_votes, group_events_by_time, soft_vote_proba)
from nilm_jx.evaluate import disagg as EV_DIS
from nilm_jx.evaluate.metrics import cv_group_split
from nilm_jx.utils import plot as PL

FIG = os.path.join(C.FIG_ROOT, "t7")
OUT = os.path.join(C.METRIC_ROOT, "fusion_requirements.json")
SESSIONS = ["PM_1127_A", "PM_1127_B"]
HEAT_CLASSES = ["烧水壶", "烤箱", "空气炸锅", "电取暖器", "电饭煲", "电压力锅", "吹风机", "烘干机"]


# ---------------------------------------------------------------- 通用

def group_folds(y, group, n_splits=5, seed=0):
    """按切分片段分组的 5 折（与 §3.5/§13 的 P2 分组口径一致，单组类整类留出）。"""
    return cv_group_split(list(group), n_splits=n_splits, shuffle=True, seed=seed)


def macro_f1(y, p, classes):
    f = []
    for c in classes:
        if ((y == c).sum() == 0) and ((p == c).sum() == 0):
            continue
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        f.append(2 * pr * rc / max(pr + rc, 1e-9))
    return float(np.mean(f)) if f else 0.0


def fisher_stats(X, y):
    sc = np.asarray(fisher_score(X, y), float)
    sc = sc[np.isfinite(sc)]
    if sc.size == 0:
        return {"median": 0.0, "max": 0.0, "top5_mean": 0.0}
    return {"median": round(float(np.median(sc)), 3), "max": round(float(sc.max()), 3),
            "top5_mean": round(float(np.mean(np.sort(sc)[-5:])), 3)}


def knn_fold_acc(X, y, folds, topk=30):
    accs, pred = [], np.empty(y.size, dtype=object)
    for tr, te in folds:
        sc = np.asarray(fisher_score(X[tr], y[tr]), float)
        cols = np.argsort(-sc)[:min(topk, X.shape[1])]
        clf = KNNClassifier(k=5)
        clf.fit(X[tr][:, cols], y[tr])
        p = np.asarray(clf.predict(X[te][:, cols])).astype(str)
        pred[te] = p
        accs.append(float((p == y[te]).mean()))
    return float(np.mean(accs)), pred


# ---------------------------------------------------------------- 1. 30 次谐波 + THD

def exp_harmonics(z):
    X = z["X"].astype(float)
    y = z["y"].astype(str)
    names = [str(n) for n in z["feat_names"]]
    Xw = z["Xw"]
    grp = z["group"].astype(str)
    src = z["source"].astype(str)
    n = X.shape[0]

    hi_ratio = np.zeros((n, 15))       # h16..h30 幅值比
    vthd = np.zeros(n)
    max_err = 0.0
    for i in range(n):
        amps, _ = SP._dft_single_cycle(Xw[i, 0].astype(float), 30)
        a1 = max(float(amps[0]), 1e-12)
        hi_ratio[i] = amps[15:30] / a1
        vthd[i] = voltage_thd_pct(Xw[i, 1].astype(float), 30)
    # 校验 h2..h15 与主库特征完全一致
    for i in range(0, n, max(1, n // 400)):
        f = harmonic_features_ext(Xw[i, 0].astype(float), 15)
        for k in range(2, 16):
            j = names.index(f"h{k}_ratio")
            max_err = max(max_err, abs(f[f"h{k}_ratio"] - X[i, j]))
    old_ratios = np.column_stack([X[:, names.index(f"h{k}_ratio")] for k in range(2, 16)])

    f_old = fisher_stats(old_ratios, y)
    f_hi = fisher_stats(hi_ratio, y)
    # 单维最高 Fisher（h16..h30）
    sc_hi = np.asarray(fisher_score(hi_ratio, y), float)
    top_idx = np.argsort(-sc_hi)[:5]
    top_hi = [{"name": f"h{k}_ratio", "fisher": round(float(sc_hi[k - 16]), 3)}
              for k in (top_idx + 16).tolist()]

    folds = group_folds(y, grp, 5, 0)
    acc_base, _ = knn_fold_acc(X, y, folds, 30)
    acc_plus, _ = knn_fold_acc(np.hstack([X, hi_ratio]), y, folds, 30)
    acc_hi_only, _ = knn_fold_acc(hi_ratio, y, folds, 30)
    acc_old_only, _ = knn_fold_acc(old_ratios, y, folds, 30)

    return {
        "fs_hz": int(C.FS), "samples_per_cycle": int(C.SPC),
        "nyquist_hz": float(C.FS / 2.0), "max_harmonic_alias_free": int((C.FS / 2.0) / 50.0),
        "n_harm_verified": 30, "verify_max_abs_err_h2_h15": float(max_err),
        "v_thd_pct": {
            "median": round(float(np.percentile(vthd, 50)), 3),
            "p90": round(float(np.percentile(vthd, 90)), 3),
            "p99": round(float(np.percentile(vthd, 99)), 3),
            "max": round(float(vthd.max()), 3),
            "single_median": round(float(np.median(vthd[src == "single"])), 3),
            "split_median": round(float(np.median(vthd[src == "split"])), 3),
        },
        "fisher": {"h2_15_ratio": f_old, "h16_30_ratio": f_hi, "top5_h16_30": top_hi},
        "classification": {
            "base_104dim_top30_knn": round(acc_base, 4),
            "plus_h16_30_top30_knn": round(acc_plus, 4),
            "h16_30_only_knn": round(acc_hi_only, 4),
            "h2_15_ratio_only_knn": round(acc_old_only, 4),
        },
    }


# ---------------------------------------------------------------- 2. 电热大类

def exp_electric_heat(z):
    X = z["X"].astype(float)
    y = z["y"].astype(str)
    names = [str(n) for n in z["feat_names"]]
    grp = z["group"].astype(str)
    chunk = z["chunk"].astype(str)
    yb = np.asarray(["电热类" if c in HEAT_CLASSES else "其他" for c in y])
    folds = group_folds(yb, grp, 5, 0)
    i_pf = names.index("abs_pf")
    rule = np.where(X[:, i_pf] >= 0.95, "电热类", "其他")
    rule_acc = float((rule == yb).mean())

    acc_knn, pred_knn = knn_fold_acc(X, yb, folds, 30)
    acc_knn_full, _ = knn_fold_acc(X, yb, folds, X.shape[1])
    # 段级/块级多数投票
    from collections import Counter

    def vote(key):
        out = pred_knn.copy()
        for g in sorted(set(key.tolist())):
            m = key == g
            out[m] = Counter(pred_knn[m].tolist()).most_common(1)[0][0]
        return float((out == yb).mean())

    acc_chunk = vote(chunk)
    acc_group = vote(grp)
    # 二分类混淆矩阵（正类=电热类）
    pos = yb == "电热类"
    tp = int(((pred_knn == "电热类") & pos).sum())
    fn = int(((pred_knn == "其他") & pos).sum())
    fp = int(((pred_knn == "电热类") & ~pos).sum())
    tn = int(((pred_knn == "其他") & ~pos).sum())
    return {
        "heat_classes": HEAT_CLASSES,
        "n_windows": int(y.size), "n_heat_windows": int(pos.sum()),
        "rule_pf_ge_095_acc": round(rule_acc, 4),
        "knn_fisher30_window_acc": round(acc_knn, 4),
        "knn_full_window_acc": round(acc_knn_full, 4),
        "chunk_vote_acc": round(acc_chunk, 4),
        "group_vote_acc": round(acc_group, 4),
        "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
                      "precision": round(tp / max(tp + fp, 1), 4),
                      "recall": round(tp / max(tp + fn, 1), 4)},
        "note": "电热类=数据集中 8 个阻性发热/发热相关类；热泵、电热水器、空调电辅热无单独采集类",
    }


# ---------------------------------------------------------------- 3. 识别融合

def exp_recognition_fusion(z):
    X = z["X"].astype(float)
    y = z["y"].astype(str)
    names = [str(n) for n in z["feat_names"]]
    grp = z["group"].astype(str)
    chunk = z["chunk"].astype(str)
    classes = sorted(set(y.tolist()))
    folds = group_folds(y, grp, 5, 0)

    models = {
        "knn": lambda: KNNClassifier(k=5),
        "gnb": lambda: GaussianNBClassifier(),
        "mlp": lambda: MLPClassifier(hidden=(64, 32), epochs=120, verbose=False),
        "rf": lambda: RandomForestClassifier(n_estimators=120, max_depth=10, random_state=0),
    }
    P = {m: np.zeros((y.size, len(classes))) for m in models}
    preds = {m: np.empty(y.size, dtype=object) for m in models}
    for tr, te in folds:
        sc = np.asarray(fisher_score(X[tr], y[tr]), float)
        cols = np.argsort(-sc)[:30]
        for mn, ctor in models.items():
            use_all = mn == "rf"
            c = np.arange(X.shape[1]) if use_all else cols
            clf = ctor()
            clf.fit(X[tr][:, c], y[tr])
            preds[mn][te] = np.asarray(clf.predict(X[te][:, c])).astype(str)
            prob = np.asarray(clf.predict_proba(X[te][:, c]), float)
            for j, cc in enumerate(clf.classes_):
                P[mn][te, classes.index(str(cc))] += prob[:, j]
    res = {"per_model": {}, "fusion": {}}
    for m in models:
        res["per_model"][m] = {
            "acc": round(float((preds[m] == y).mean()), 4),
            "macro_f1": round(macro_f1(y, preds[m], classes), 4),
        }
    # 等权/按折内 acc 加权软投票
    w = {m: res["per_model"][m]["acc"] for m in models}
    for tag, weights in (("soft_equal", None), ("soft_weighted", w)):
        Pv = soft_vote_proba([P[m] for m in models], weights=None if weights is None else [w[m] for m in models])[0]
        pv = np.array([classes[i] for i in Pv.argmax(1)], dtype=object)
        res["fusion"][tag] = {"acc": round(float((pv == y).mean()), 4),
                              "macro_f1": round(macro_f1(y, pv, classes), 4)}
        if tag == "soft_equal":
            from collections import Counter
            out = pv.copy()
            for g in sorted(set(chunk.tolist())):
                mm = chunk == g
                out[mm] = Counter(pv[mm].tolist()).most_common(1)[0][0]
            res["fusion"]["soft_equal_chunk_vote"] = {
                "acc": round(float((out == y).mean()), 4),
                "macro_f1": round(macro_f1(y, out, classes), 4)}
    # 事件级（83 个单设备开机事件 / 14 类）概率融合
    oof = np.load(os.path.join(C.CACHE_ROOT, "t3", "oof_proba.npz"), allow_pickle=True)
    yy = oof["y"]
    ev = {}
    for k in ("oof_t", "oof_s", "oof_c", "oof_t_mlp", "oof_s_mlp"):
        Pr = oof[k]
        ev[k] = round(float(np.mean([(Pr[r].argmax(1) == yy).mean() for r in range(Pr.shape[0])])), 4)
    for tag, keys in (("t+s", ("oof_t", "oof_s")), ("s+c", ("oof_s", "oof_c")),
                      ("t+c", ("oof_t", "oof_c")), ("t+s+c", ("oof_t", "oof_s", "oof_c"))):
        Pr = sum(oof[k] for k in keys) / len(keys)
        ev["fusion_" + tag] = round(float(np.mean([(Pr[r].argmax(1) == yy).mean() for r in range(Pr.shape[0])])), 4)
    res["event_level_83"] = {"n_events": int(yy.size), "n_classes": int(len(set(yy.tolist()))), "acc": ev}
    return res


# ---------------------------------------------------------------- 4. 事件检测融合

def exp_detection_fusion():
    import s36b_synthetic_validation as S
    from nilm_jx.io import loader as L
    from nilm_jx.preprocess import events as PE

    ev_meta = json.load(open(os.path.join(C.METRIC_ROOT, "event_detection.json"), encoding="utf-8"))
    bp = (ev_meta.get("_meta") or {}).get("best_params", {})
    params = {
        "mean_shift": bp.get("mean_shift", {"win_s": [5], "lag_s": 2, "k_sigma": 4.0, "abs_floor": 8, "min_gap_s": 8}),
        "cusum": bp.get("cusum", {"slack_w": 5, "h": 20, "min_dp_w": 12, "min_gap_s": 8}),
        "transient": bp.get("transient", {"hp_win_s": 1.2, "env_win_s": 0.8, "k_sigma": 8,
                                           "min_energy": 2.0, "min_abs_w": 5.0, "min_gap_s": 8}),
    }
    det_cls = {"mean_shift": PE.MeanShiftDetector, "cusum": PE.CusumDetector,
               "transient": PE.TransientEnergyDetector}

    def match_tol(det, truth, tol):
        used = set()
        tp = 0
        for tt, _td in truth:
            best, bd = None, 1e9
            for j, (dt, _dd) in enumerate(det):
                if j in used:
                    continue
                d = abs(dt - tt)
                if d <= tol and d < bd:
                    bd, best = d, j
            if best is not None:
                used.add(best)
                tp += 1
        return tp, len(det) - tp, len(truth) - tp

    def evals(det, truth_g):
        tp, fp, fn = match_tol(det, truth_g, 6.0)
        tp3, _fp3, fn3 = match_tol(det, truth_g, 3.0)
        P = tp / max(tp + fp, 1e-9)
        R = tp / max(tp + fn, 1e-9)
        F = 2 * P * R / max(P + R, 1e-9)
        return {"n_truth": len(truth_g), "n_det": len(det), "tp": tp, "fp": fp, "fn": fn,
                "P": round(P, 4), "R": round(R, 4), "F1": round(F, 4),
                "FDR": round(fp / max(tp + fp, 1e-9), 4),
                "R_within_3s": round(tp3 / max(tp3 + fn3, 1e-9), 4)}

    per_sess = {}
    for sid in SESSIONS:
        ser = L.get_power_series(sid, verbose=False)
        t = np.asarray(ser["t"], float)
        Pb = np.asarray(ser["p"], float)
        series = {"t": t, "p_bus": np.asarray(ser["p_bus"], float),
                  "t_fine": np.asarray(ser["t_fine"], float),
                  "p_bus_fine": np.asarray(ser["p_bus_fine"], float)}
        raw_truth = []
        for k in range(Pb.shape[1]):
            ii, dd = S.label_branch_steps(Pb[:, k], thr=20.0)
            for i, d in zip(ii, dd):
                if abs(d) >= 20.0:
                    raw_truth.append((float(t[i]), float(d)))
        raw_truth.sort(key=lambda r: r[0])
        truth_g = group_events_by_time(raw_truth, 2.0)
        evs = {}
        for nm, cls in det_cls.items():
            ev = cls(**params[nm]).detect(series)
            evs[nm] = [(float(e.t), float(e.dp)) for e in ev]
            keep, _fl, _info = PE.filter_confirmed(series, ev)
            evs[nm + "_conf"] = [(float(e.t), float(e.dp)) for e in keep]
        # 融合规则
        ms, cu, tr = evs["mean_shift"], evs["cusum"], evs["transient"]
        rules = {
            "mean_shift": ms, "cusum": cu, "transient": tr,
            "mean_shift_confirmed": evs["mean_shift_conf"],
            "cusum_confirmed": evs["cusum_conf"],
            "transient_confirmed": evs["transient_conf"],
            "vote2_any": merge_detection_votes([ms, cu, tr], 4.0, 2),
            "vote2_ms_transient": merge_detection_votes([ms, tr], 4.0, 2, prefer_index=0),
            "vote2_cusum_transient": merge_detection_votes([cu, tr], 4.0, 2, prefer_index=1),
            "vote3": merge_detection_votes([ms, cu, tr], 4.0, 3),
            "union_ms_cusum": merge_detection_votes([ms, cu], 4.0, 1),
        }
        kf, _fl, _info = PE.filter_confirmed(series, [PE.Event(t=a, dp=b) for a, b in rules["union_ms_cusum"]])
        rules["union_ms_cusum_confirmed"] = [(float(e.t), float(e.dp)) for e in kf]
        per_sess[sid] = {"n_truth_raw": len(raw_truth), "n_truth_grouped": len(truth_g),
                         "rules": {rn: evals(det, truth_g) for rn, det in rules.items()}}
        print("   [det] %s truth_grouped=%d" % (sid, len(truth_g)))

    merged = {}
    for rn in per_sess[SESSIONS[0]]["rules"]:
        tp = sum(per_sess[s]["rules"][rn]["tp"] for s in SESSIONS)
        fp = sum(per_sess[s]["rules"][rn]["fp"] for s in SESSIONS)
        fn = sum(per_sess[s]["rules"][rn]["fn"] for s in SESSIONS)
        ntr = sum(per_sess[s]["rules"][rn]["n_truth"] for s in SESSIONS)
        P = tp / max(tp + fp, 1e-9)
        R = tp / max(tp + fn, 1e-9)
        merged[rn] = {"n_truth": ntr, "tp": tp, "fp": fp, "fn": fn,
                      "P": round(P, 4), "R": round(R, 4), "F1": round(2 * P * R / max(P + R, 1e-9), 4),
                      "FDR": round(fp / max(tp + fp, 1e-9), 4)}
    return {"params": params, "truth_note": "支路级实测阶跃(≥20W)按±2s归并为总线事件后，6s 一对一匹配；R_within_3s 为3s容差召回",
            "per_session": per_sess, "merged": merged}


# ---------------------------------------------------------------- 5. 分辨率 + 响应

def exp_resolution_latency():
    import s36b_synthetic_validation as S
    from nilm_jx.io import loader as L
    # 5a 注入 20W 单负载 / 2×20W、2×25W 组合 / 50W
    ser_cache = {}
    for sid in SESSIONS:
        ser = L.get_power_series(sid, verbose=False)
        ser_cache[sid] = (np.asarray(ser["t"], float), np.asarray(ser["p"], float),
                          np.asarray(ser["p_bus"], float))
    cases = [(1, 20.0), (2, 20.0), (2, 25.0), (1, 50.0), (2, 50.0)]
    inj = {}
    for si, (sid, (t, Pb, bus)) in enumerate(ser_cache.items()):
        for k, lv in cases:
            rng = np.random.default_rng(1234 + k * 100 + int(lv) + si * 17)
            rows = [S.e1_trial(t, Pb, bus, rng, k, lv) for _ in range(8)]
            a = S.agg(rows, "level", [lv])["%g" % lv]["det"]
            ms = a["mean_shift|tol6"]
            cu = a["cusum|tol6"]
            key = "K%d_%gW" % (k, lv)
            cell = inj.setdefault(key, {"K": k, "level_w": lv, "total_nominal_w": k * lv,
                                        "n_trials": 0, "ms_tp": 0, "ms_fp": 0, "ms_fn": 0,
                                        "cu_tp": 0, "cu_fp": 0, "cu_fn": 0})
            cell["n_trials"] += 8
            cell["ms_tp"] += ms["tp"]; cell["ms_fp"] += ms["fp"]; cell["ms_fn"] += ms["fn"]
            cell["cu_tp"] += cu["tp"]; cell["cu_fp"] += cu["fp"]; cell["cu_fn"] += cu["fn"]
    for key, c in inj.items():
        for pre in ("ms", "cu"):
            tp, fp, fn = c[pre + "_tp"], c[pre + "_fp"], c[pre + "_fn"]
            P = tp / max(tp + fp, 1e-9)
            R = tp / max(tp + fn, 1e-9)
            c[pre + "_P"] = round(P, 3)
            c[pre + "_R"] = round(R, 3)
            c[pre + "_F1"] = round(2 * P * R / max(P + R, 1e-9), 3)

    # 5b 在线 D=1s/2s + 确认（6 场会话，手写真值口径 A，tol 90s）
    import s24_online_sim as S24
    from nilm_jx.io.loader import get_power_series
    from nilm_jx.evaluate.events import eval_detection
    cfgs = [
        ("cusum D=1s+确认", {"mode": "cusum", "post_s": 1.0, "k_w": 4.0, "h_ws": 25.0, "confirm": True}),
        ("cusum D=2s+确认", {"mode": "cusum", "post_s": 2.0, "k_w": 4.0, "h_ws": 25.0, "confirm": True}),
        ("thresh D=2s+确认", {"mode": "thresh", "post_s": 2.0, "thr_w": 40.0, "confirm": True}),
    ]
    online = []
    for name, cfg in cfgs:
        agg = [0, 0, 0]
        decs = []
        for sid in S24.SESSIONS:
            ser = get_power_series(sid, verbose=False)
            r = S24.run_stream(ser, cfg)
            recs, rt, rdp, _cls, _dev = S24.truth_refs(sid)
            if rt.size == 0:
                continue
            res = eval_detection(r["det_t"], r["det_dp"], rt, rdp, tol_s=90.0)
            decs += [float(r["dec_t"][i] - rt[j]) for (i, j, _) in res["pairs"]]
            agg[0] += res["tp"]; agg[1] += res["fp"]; agg[2] += res["fn"]
        tp, fp, fn = agg
        P = tp / max(tp + fp, 1)
        R = tp / max(tp + fn, 1)
        med = float(np.median(decs)) if decs else None
        online.append({"name": name, "tp": tp, "fp": fp, "fn": fn,
                       "P": round(P, 3), "R": round(R, 3), "F1": round(2 * P * R / max(P + R, 1e-9), 3),
                       "decision_lat_med_s": round(med, 2) if med is not None else None,
                       "decision_lat_p90_s": round(float(np.percentile(decs, 90)), 2) if decs else None,
                       "response_budget_with_1s_upload_s": round(med + 1.0, 2) if med is not None else None,
                       "meets_3s": bool(med is not None and med + 1.0 <= 3.0)})
    return {"injection": inj, "online_confirm": online,
            "injection_note": "半合成：真实总线抽走 K 条支路并注入已知阶跃，8 次/场×2 场=16 次/档"}


# ---------------------------------------------------------------- 6. 电量分解融合

def exp_disagg_fusion():
    meths = ["A2_share", "B_sparse", "C_nmf_prior", "D_synth"]
    out = {}
    for sid in SESSIONS:
        z0 = np.load(os.path.join(C.OUTPUT_ROOT, "disagg", "%s_B_sparse.npz" % sid), allow_pickle=True)
        Pt = z0["P_true"].astype(float)
        Pb = z0["P_bus"].astype(float)
        t = z0["t"].astype(float)
        Pdict = {}
        for m in meths:
            zz = np.load(os.path.join(C.OUTPUT_ROOT, "disagg", "%s_%s.npz" % (sid, m)), allow_pickle=True)
            Pdict[m] = zz["P_hat"].astype(float)
        Pf = fuse_disagg_median(Pdict, Pb)
        names = ["ch%d" % (k + 1) for k in range(6)]
        sumf = DIS = EV_DIS.summarize_all("fusion_median4", Pt, Pf, t=t, dt_s=1.0, branch_names=names)
        # 整场 / 60s / 900s 总电量相对误差（关口表口径：所有支路求和）
        def total_rel(win_s):
            n = Pt.shape[0] // win_s * win_s
            et = Pt[:n].reshape(-1, win_s, 6).sum(axis=(1, 2))
            ep = Pf[:n].reshape(-1, win_s, 6).sum(axis=(1, 2))
            return round(float(np.mean(np.abs(ep - et) / np.maximum(et, 1e-9)) * 100.0), 3)

        # 逐支路整段电量误差
        et_b = Pt.sum(axis=0)
        ep_b = Pf.sum(axis=0)
        rel_b = (ep_b - et_b) / np.maximum(et_b, 1e-9) * 100.0
        # 各单方法逐支路误差（用于对比表）
        per_method = {}
        for m in meths:
            em = (Pdict[m].sum(axis=0) - et_b) / np.maximum(et_b, 1e-9) * 100.0
            per_method[m] = [round(float(x), 1) for x in em]
        idx = [i for i in range(6) if i != 4]     # ch5 实测 5W，排除
        top2 = sorted(idx, key=lambda i: -et_b[i])[:2]
        out[sid] = {
            "fusion": {
                "mae": round(float(sumf["per_second"]["overall"]["mae"]), 2),
                "r2": round(float(sumf["per_second"]["overall"]["r2"]), 4),
                "win_60s_mae_kwh": round(float(sumf["energy"]["win_60s"]["mae_kwh"]), 6),
                "win_900s_mae_kwh": round(float(sumf["energy"]["win_900s"]["mae_kwh"]), 6),
                "share_tv": round(float(sumf["share"]["tv_distance"]), 4),
                "active_f1": round(float(sumf["active_set"]["overall"]["f1"]), 4),
                "total_energy_rel_whole_pct": round(float(abs(Pf.sum() - Pt.sum()) / max(Pt.sum(), 1e-9) * 100), 4),
                "total_energy_rel_60s_pct": total_rel(60),
                "total_energy_rel_900s_pct": total_rel(900),
                "branch_energy_rel_pct": [round(float(x), 1) for x in rel_b],
                "branch_mean_abs_excl_ch5_pct": round(float(np.mean(np.abs(rel_b[idx]))), 1),
                "top2_branches": [names[i] for i in top2],
                "top2_mean_abs_pct": round(float(np.mean(np.abs(rel_b[top2]))), 1),
                "top1_abs_pct": round(float(abs(rel_b[top2[0]])), 1),
                "n_seconds": int(Pt.shape[0]),
            },
            "per_method_branch_energy_rel_pct": per_method,
            "truth_branch_energy_kwh": [round(float(x), 2) for x in (et_b / 3600.0)],
        }
    return {"methods_fused": meths, "per_session": out,
            "note": "融合=逐秒四方法鲁棒中位后按实测总线归一（Σ=总线）；电量误差为整段/窗口累计"}


# ---------------------------------------------------------------- 7. 架构图

def draw_arch(path):
    W, H = 1320, 760
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_t = PL.get_font(24, True)
    f_h = PL.get_font(18, True)
    f = PL.get_font(15)
    d.text((40, 22), "需求对齐的多路径融合 NILM 方案（边缘-云端协同）", font=f_t, fill=(20, 20, 20))

    def box(x, y, w, h, title, lines, fill):
        d.rounded_rectangle([x, y, x + w, y + h], radius=10, outline=(90, 90, 90), width=2, fill=fill)
        d.text((x + 12, y + 8), title, font=f_h, fill=(10, 10, 10))
        for i, ln in enumerate(lines):
            d.text((x + 12, y + 34 + i * 20), ln, font=f, fill=(30, 30, 30))

    box(40, 80, 1240, 175, "① 边缘端（采样率 6400 Hz ≥ 3 kHz，128 点/工频周期，Nyquist 64 次谐波）", [
        "实时采集入户总进线 V/I → 整周期重采样 → 30 次谐波幅值/相对相位（h1..h30）+ P/Q/S/U/I/PF（1 s 窗）",
        "事件触发：均值差 + CUSUM + 暂态能量三路并行 → 1 s 功率/有效值 + 事件窗波形（0.4 s）上送",
        "本地缓存/断点续传；上送周期 ≥ 1 Hz（P/Q/S/U/I/PF + 秒级时间戳）",
    ], (232, 242, 255))
    box(40, 285, 400, 250, "② 云端事件检测（三路融合）", [
        "路径 A：5 s 双边均值差（灵敏）",
        "路径 B：CUSUM（稳定/高精度）",
        "路径 C：暂态能量/5 Hz 包络（快沿）",
        "→ 4 s 内投票：≥2/3 或 ms∩transient",
        "→ 平台确认 + 多尺度 NMS",
        "→ 输出 t, ΔP, 方向, 暂态窗",
    ], (238, 248, 236))
    box(460, 285, 400, 250, "③ 云端识别（多路径决策）", [
        "物理门控：PF≥0.95 → 电热大类",
        "稳态路径：104 维（功率/谐波/时频/V-I）",
        "→ Fisher-30 + kNN/GBM/MLP/RF",
        "暂态路径：48 维 + V-I 2D + 1D-CNN",
        "→ 异构概率融合 + 段级多数投票",
        "开放集拒识（ae_recon/kNN）→ 未知入库",
    ], (255, 247, 230))
    box(880, 285, 400, 250, "④ 云端分解（多方法鲁棒融合）", [
        "A2 功率分摊 / B_sparse 谐波稀疏",
        "C_nmf 先验 / D_synth 波形合成",
        "→ 逐秒鲁棒中位 + 按实测总线归一",
        "→ 事件驱动归因 + 典型负载约束",
        "→ 日/周/月统计与关口表总电量校准",
        "→ 分支表开发期校准（可选）",
    ], (245, 236, 250))
    box(40, 560, 1240, 150, "⑤ 反馈与持续优化（偏差豁免与运维闭环）", [
        "增量入库：每类补 2~5 个标注窗（10~15 s 片段）→ 留会话闭集 0.88~0.99；新类由开放集拒识触发人工确认",
        "统计口径：自然日/周/月累计电量，关口表总电量 vs 分解总电量；分支表 vs 分支典型负载（开发验证阶段）",
        "偏差豁免：私改线路/加装变频滤波；电压偏差>±15% 或 THD>10%；通信/云故障；非标定制负载",
    ], (240, 240, 240))
    # 箭头
    for x0, y0, x1, y1 in [(660, 255, 660, 285), (240, 535, 240, 560), (660, 535, 660, 560), (1080, 535, 1080, 560)]:
        d.line([x0, y0, x1, y1], fill=(80, 80, 80), width=3)
        d.polygon([(x1, y1), (x1 - 7, y1 - 12), (x1 + 7, y1 - 12)], fill=(80, 80, 80))
    d.line([440, 410, 460, 410], fill=(80, 80, 80), width=3)
    d.line([860, 410, 880, 410], fill=(80, 80, 80), width=3)
    img.save(path)


# ---------------------------------------------------------------- 主流程

def main():
    t0 = time.time()
    os.makedirs(FIG, exist_ok=True)
    z = np.load(os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz"), allow_pickle=True)
    res = {"generated_by": "scripts/s39_fusion_requirements.py",
           "elapsed_s": 0.0, "figures": []}

    print("[1/6] 30 次谐波与电压 THD")
    res["harmonics30"] = exp_harmonics(z)
    print("   ", {k: v for k, v in res["harmonics30"]["classification"].items()})
    print("    V THD p50/p99:", res["harmonics30"]["v_thd_pct"]["median"], res["harmonics30"]["v_thd_pct"]["p99"])

    print("[2/6] 电热大类二分类")
    res["electric_heat"] = exp_electric_heat(z)
    print("   ", {k: res["electric_heat"][k] for k in ("rule_pf_ge_095_acc", "knn_fisher30_window_acc", "group_vote_acc")})

    print("[3/6] 识别多路径融合（4 模型 P2 分组 5 折）")
    res["recognition_fusion"] = exp_recognition_fusion(z)
    print("   ", res["recognition_fusion"]["per_model"], res["recognition_fusion"]["fusion"])

    print("[4/6] 事件检测三路融合（支路完备真值）")
    res["detection_fusion"] = exp_detection_fusion()
    for rn in ("mean_shift", "cusum", "transient", "vote2_any", "vote2_ms_transient", "vote3"):
        v = res["detection_fusion"]["merged"][rn]
        print("   %-18s P=%.3f R=%.3f F1=%.3f FDR=%.3f" % (rn, v["P"], v["R"], v["F1"], v["FDR"]))

    print("[5/6] 20W/50W 分辨率与在线响应")
    res["resolution_latency"] = exp_resolution_latency()
    for k, v in res["resolution_latency"]["injection"].items():
        print("   inj %-8s K=%d level=%.0f -> ms F1=%.3f cu F1=%.3f" % (k, v["K"], v["level_w"], v["ms_F1"], v["cu_F1"]))
    for o in res["resolution_latency"]["online_confirm"]:
        print("   online %-16s F1=%.3f dec=%.1fs (+1s upload)=%.1fs meets3s=%s" % (
            o["name"], o["F1"], o["decision_lat_med_s"] or -1, o["response_budget_with_1s_upload_s"] or -1, o["meets_3s"]))

    print("[6/6] 电量分解鲁棒融合")
    res["disagg_fusion"] = exp_disagg_fusion()
    for sid in SESSIONS:
        f = res["disagg_fusion"]["per_session"][sid]["fusion"]
        print("   %s fusion MAE=%.1f R2=%.3f top2=%.1f%% (60s总电量=%.2f%%, 900s=%.2f%%)" % (
            sid, f["mae"], f["r2"], f["top2_mean_abs_pct"], f["total_energy_rel_60s_pct"], f["total_energy_rel_900s_pct"]))

    # 图
    draw_arch(os.path.join(FIG, "fig_fusion_arch.png"))
    res["figures"].append("fig_fusion_arch.png")

    m = res["detection_fusion"]["merged"]
    rules = ["mean_shift", "cusum", "transient", "mean_shift_confirmed", "transient_confirmed",
             "vote2_any", "vote2_ms_transient", "vote3"]
    labels = ["ms", "cusum", "trans", "ms+conf", "trans+conf", "vote2(3)", "ms+trans", "vote3"]
    ims = []
    for key, title in (("F1", "F1"), ("P", "Precision"), ("R", "Recall"), ("FDR", "False discovery rate")):
        ims.append(PL.bar_plot([m[r][key] for r in rules], labels=labels, title=title,
                               ylabel=key, size=(600, 400), fs=11))
    PL.save(PL.grid(ims, cols=2, pad=8), os.path.join(FIG, "fig_fusion_detect.png"))
    res["figures"].append("fig_fusion_detect.png")

    heat = []
    for sid in SESSIONS:
        per = res["disagg_fusion"]["per_session"][sid]
        f = per["fusion"]
        rows = [per["per_method_branch_energy_rel_pct"]["B_sparse"],
                per["per_method_branch_energy_rel_pct"]["D_synth"],
                f["branch_energy_rel_pct"]]
        mat = [[min(abs(v), 100.0) for v in row] for row in rows]
        heat.append(PL.heatmap(mat, title="%s |branch energy err|%% (clip 100)" % sid,
                               xlabel="branch", ylabel="method",
                               xticklabels=["ch1", "ch2", "ch3", "ch4", "ch5", "ch6"],
                               yticklabels=["B_sparse", "D_synth", "fusion"], size=(620, 360),
                               cmap="viridis", vmin=0.0, vmax=100.0, fs=11))
    PL.save(PL.grid(heat, cols=2, pad=8), os.path.join(FIG, "fig_fusion_disagg.png"))
    res["figures"].append("fig_fusion_disagg.png")

    res["elapsed_s"] = round(time.time() - t0, 1)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("[fusion] ->", OUT, "elapsed", res["elapsed_s"], "s")


if __name__ == "__main__":
    sys.exit(main())
