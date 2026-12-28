# -*- coding: utf-8 -*-
"""s52_audit_validation.py —— 交付包系统审计：功能适配性、干扰鲁棒性、时长稳定性、跨批次泛化与响应时延。

覆盖：
  1) dataset_categories：结构化测试集按阻性/感性/容性(非线性)负载属性分组评估（all21 与 multiload+守门）；
  2) raw_clips_interference：58 个 1 s 真实原始片段的干扰注入测试，包括
       - 电流通道宽带高斯噪声 0.5%/1%/2%/5% Irms（传感器/EMI 干扰）；
       - 电压波动 ±10% @2 Hz + ±5% @0.5 Hz（物理响应：阻性/感性组按恒阻抗 I∝V，
         容性/非线性电子组按恒功率 I∝1/V）；
       - 电网电压谐波 3%/5%（h3/h5/h7 模板，总谐波畸变约 4.2%/7.1%）：阻性/感性组按基波
         等效串联 R-L 阻抗产生同阶次谐波电流响应，非线性组电流由自身开关决定保持不变；
       - 电压畸变仅作用于 V、I 不变的压力测试（v_harm3_vonly）；
       - 谐波+电压波动组合工况；
     同时记录 Python 端 27 维特征 + 三模型推理时延；
  3) duration_window_audit：不同窗长（0.25/0.5/1.0 s）识别精度，以及 data/raw_samples 中
     连续原始样本（吹风机 157 s、空气炸锅 145 s、LED 13 s）稳态活跃窗滑窗稳定性；
  4) new_batch_20261113：独立真实批次 2026-11-13 下午轮（多通道 6400 Hz 原始 V/I，按采集
     大纲时段取稳态窗）跨批次泛化验证（目录不存在/--skip-new-batch 时跳过）；
  5) references：汇总现有训练测试、分组泛化、开放集入库、支路分解与事件驱动电量结果的关键指标。

本脚本只读取包内缓存/模型/raw clips 与可选本机独立批次数据。
输出：logs/audit/functional_audit.json
用法：python -X utf8 scripts/s52_audit_validation.py [--skip-new-batch]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(PKG_ROOT, "scripts")
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from nilm_jx import config as C  # noqa: E402
from nilm_jx.models import deploy as DEP  # noqa: E402
import s49_offline_predict as S49  # noqa: E402

MODEL_ROOT = os.path.join(PKG_ROOT, "outputs", "models")
OUT_JSON = os.path.join(PKG_ROOT, "logs", "audit", "functional_audit.json")
NEW_BATCH_ROOT = os.environ.get("NILM_NEW_BATCH_ROOT", r"F:\Project\NILM\Data\20261113_SingleLoadNew")

GROUPS = {
    "resistive_electric_heating": ["吹风机", "烘干机", "烤箱", "烧水壶", "电压力锅", "电取暖器", "电磁炉", "电饭煲", "空气炸锅"],
    "inductive_motor": ["冰箱", "吸尘器", "抽油烟机", "水泵", "洗碗机", "洗衣机", "电风扇", "空调"],
    "capacitive_nonlinear": ["LED照明", "微波炉", "电视", "跑步机"],
}
CLS2GROUP = {c: g for g, cs in GROUPS.items() for c in cs}
# 物理干扰响应模型分组：阻性/感性负载按线性阻抗响应，含电子开关的容性/非线性组按非线性电源处理
LINEAR_RESPONSE_GROUPS = {"resistive_electric_heating", "inductive_motor"}


def load_models():
    all21 = DEP.load_deploy_model(os.path.join(MODEL_ROOT, "steady_all21_knn_deploy.json"))
    multi = DEP.load_deploy_model(os.path.join(MODEL_ROOT, "steady_multiload_knn_deploy.json"))
    guard = DEP.load_deploy_model(os.path.join(MODEL_ROOT, "steady_multiload_phase20_knn_deploy.json"))
    return all21, multi, guard


def predict_all21(model, X):
    X = np.asarray(X, dtype=np.float64)
    r = DEP.predict_deploy(model, X[:, :21] if X.shape[1] >= 21 else X)
    return np.asarray(r["top1_label"]), np.asarray(r["accepted"], dtype=bool), np.asarray(r["score"])


def predict_multi_guard(multi, guard, X):
    X = np.asarray(X, dtype=np.float64)
    rb = DEP.predict_deploy(multi, X[:, :21])
    rg = DEP.predict_deploy(guard, X)
    acc = np.asarray(rb["accepted"], dtype=bool) & np.asarray(rg["accepted"], dtype=bool)
    return np.asarray(rb["top1_label"]), acc, np.asarray(rb["score"]), np.asarray(rg["score"])


def summarize(labels, pred, acc=None):
    labels = np.asarray(labels)
    pred = np.asarray(pred)
    n = int(labels.size)
    top1 = float(np.mean(pred == labels)) if n else None
    out = {"n": n, "top1_accuracy": round(top1, 4) if top1 is not None else None}
    if acc is not None:
        acc = np.asarray(acc, dtype=bool)
        out["accept_rate"] = round(float(acc.mean()), 4) if n else None
        out["accepted_n"] = int(acc.sum())
        out["accepted_accuracy"] = round(float(np.mean(pred[acc] == labels[acc])), 4) if acc.sum() else None
    return out


def category_eval(all21, multi, guard):
    res = {}
    for ds in ["steady_all21_phase27", "steady_multiload_phase27"]:
        d = os.path.join(PKG_ROOT, "datasets", ds)
        z = np.load(os.path.join(d, "dataset.npz"), allow_pickle=True)
        split = z["split"].astype(str)
        m = split == "test"
        X, y = z["X"][m], z["y"][m].astype(str)
        p_all, acc_all, _ = predict_all21(all21, X)
        p_m, acc_m, _, _ = predict_multi_guard(multi, guard, X)
        entry = {"overall_all21": summarize(y, p_all, acc_all),
                 "overall_multiload_guard": summarize(y, p_m, acc_m),
                 "groups_all21": {}, "groups_multiload_guard": {}}
        for g, classes in GROUPS.items():
            gm = np.isin(y, classes)
            if not gm.any():
                continue
            entry["groups_all21"][g] = summarize(y[gm], p_all[gm], acc_all[gm])
            entry["groups_multiload_guard"][g] = summarize(y[gm], p_m[gm], acc_m[gm])
        res[ds] = entry
    gen_path = os.path.join(PKG_ROOT, "outputs", "metrics", "generalization.json")
    if os.path.exists(gen_path):
        gj = json.load(open(gen_path, encoding="utf-8"))
        res["generalization_ref"] = {
            "nested_cv_multiload": gj.get("nested_cv_multi"),
            "nested_cv_all21": gj.get("nested_cv_all21"),
            "leave_session": gj.get("leave_session_multi"),
        }
    return res


def _harm_template(t, ratio, vrms):
    """h3/h5/h7 模板，总谐波电压 RMS = ratio * Vrms，返回 (vh, amps, orders)。"""
    orders = (3, 5, 7)
    base = (1.0, 0.5, 0.3)
    raw = sum(a * np.sin(2 * np.pi * h * 50.0 * t) for a, h in zip(base, orders))
    scale = np.sqrt(2.0) * ratio * vrms / (np.sqrt(np.mean(raw * raw)) + 1e-12)
    amps = [a * scale for a in base]
    vh = sum(a * np.sin(2 * np.pi * h * 50.0 * t) for a, h in zip(amps, orders))
    return vh, amps, orders


def _perturb(v, i, kind, rng, group):
    """按场景注入干扰。group 决定负载对电压变化的物理响应（线性阻抗/恒功率）。"""
    v = np.asarray(v, dtype=np.float64).copy()
    i = np.asarray(i, dtype=np.float64).copy()
    n = min(v.size, i.size)
    v, i = v[:n], i[:n]
    t = np.arange(n, dtype=np.float64) / C.FS
    vrms = float(np.sqrt(np.mean(v * v)))
    irms = float(np.sqrt(np.mean(i * i)))
    linear = group in LINEAR_RESPONSE_GROUPS
    if kind.startswith("i_noise_"):
        eps = {"i_noise_0p5": 0.005, "i_noise_1": 0.01, "i_noise_2": 0.02, "i_noise_5": 0.05}[kind]
        i = i + rng.normal(0.0, eps * irms, size=n)
    elif kind.startswith("v_harm3_phys") or kind.startswith("v_harm5_phys"):
        ratio = 0.03 if "harm3" in kind else 0.05
        vh, amps, orders = _harm_template(t, ratio, vrms)
        v = v + vh
        if linear:
            P = float(np.mean(v * i))
            S = vrms * irms
            Q = float(np.sqrt(max(S * S - P * P, 0.0)))
            if abs(P) > 1e-3:
                denom = P * P + Q * Q + 1e-9
                R = vrms * vrms * P / denom
                Xl = vrms * vrms * Q / denom
                ih = np.zeros(n)
                for a, h in zip(amps, orders):
                    Zh = float(np.hypot(R, h * Xl))
                    ph = float(np.arctan2(h * Xl, R))
                    ih += (a / Zh) * np.sin(2 * np.pi * h * 50.0 * t - ph)
                i = i + ih
    elif kind == "v_harm3_vonly":
        vh, _, _ = _harm_template(t, 0.03, vrms)
        v = v + vh
    elif kind == "v_fluct_pm10":
        m = 1.0 + 0.10 * np.sin(2 * np.pi * 2.0 * t) + 0.05 * np.sin(2 * np.pi * 0.5 * t)
        v = v * m
        i = i * m if linear else i / m
    elif kind == "v_harm3_fluct_pm10":
        v, i = _perturb(v, i, "v_harm3_phys", rng, group)
        v, i = _perturb(v, i, "v_fluct_pm10", rng, group)
    return v, i


def _read_clips():
    man = pd.read_csv(os.path.join(PKG_ROOT, "data", "raw_format", "manifest.csv"))
    clips = []
    for _, row in man.iterrows():
        p = os.path.join(PKG_ROOT, "data", "raw_format", row["clip_file"])
        v, i, ch, ts = S49.read_vi(p, channel=None)
        clips.append((row, v[:C.FS], i[:C.FS]))
    return clips


INTERFERENCE_KINDS = [
    "clean",
    "i_noise_0p5", "i_noise_1", "i_noise_2", "i_noise_5",
    "v_fluct_pm10", "v_harm3_phys", "v_harm5_phys", "v_harm3_vonly", "v_harm3_fluct_pm10",
]


def raw_clip_audit(all21, multi, guard):
    clips = _read_clips()
    rows = {k: [] for k in INTERFERENCE_KINDS}
    multi_cls = set(multi["classes"])
    for kind in INTERFERENCE_KINDS:
        rng = np.random.default_rng(20261228)
        for row, v, i in clips:
            grp = CLS2GROUP.get(row["true_class"], "capacitive_nonlinear")
            vv, ii = (v, i) if kind == "clean" else _perturb(v, i, kind, rng, grp)
            feat = S49.extract_compact(vv, ii)
            p_all, acc_all, _ = predict_all21(all21, feat)
            p_m, acc_m, _, _ = predict_multi_guard(multi, guard, feat)
            rows[kind].append({
                "clip": row["clip_file"], "label": row["true_class"], "dataset": row["dataset"],
                "group": grp, "in_multi": row["true_class"] in multi_cls,
                "all21_pred": p_all[0], "all21_acc": bool(acc_all[0]),
                "multi_pred": p_m[0], "multi_accept": bool(acc_m[0]),
            })
    summary = {}
    for kind in INTERFERENCE_KINDS:
        r = rows[kind]
        labels = [x["label"] for x in r]
        in_scope = [x for x in r if x["in_multi"]]
        out_scope = [x for x in r if not x["in_multi"]]
        item = {
            "all21": summarize(labels, [x["all21_pred"] for x in r], [x["all21_acc"] for x in r]),
            "all21_all21test": summarize([x["label"] for x in r if x["dataset"] == "all21"],
                                         [x["all21_pred"] for x in r if x["dataset"] == "all21"],
                                         [x["all21_acc"] for x in r if x["dataset"] == "all21"]),
            "all21_multiloadtest": summarize([x["label"] for x in r if x["dataset"] == "multiload"],
                                             [x["all21_pred"] for x in r if x["dataset"] == "multiload"],
                                             [x["all21_acc"] for x in r if x["dataset"] == "multiload"]),
            "multi_guard_all58": summarize(labels, [x["multi_pred"] for x in r], [x["multi_accept"] for x in r]),
            "multi_guard_in_scope": summarize([x["label"] for x in in_scope],
                                              [x["multi_pred"] for x in in_scope],
                                              [x["multi_accept"] for x in in_scope]),
            "multi_guard_out_scope": {
                "n": len(out_scope),
                "reject_rate": round(float(np.mean([not x["multi_accept"] for x in out_scope])), 4) if out_scope else None,
                "accepted_n": int(sum(x["multi_accept"] for x in out_scope)),
            },
            "multi_guard_accepted_accuracy": round(float(np.mean(
                [x["multi_pred"] == x["label"] for x in r if x["multi_accept"]])), 4)
                if any(x["multi_accept"] for x in r) else None,
            "group_all21": {},
        }
        for g in GROUPS:
            gg = [x for x in r if x["group"] == g]
            if gg:
                item["group_all21"][g] = summarize([x["label"] for x in gg], [x["all21_pred"] for x in gg],
                                                   [x["all21_acc"] for x in gg])
        summary[kind] = item
    # 时延测试（Python 特征+推理）
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        for row, v, i in clips:
            feat = S49.extract_compact(v, i)
            predict_all21(all21, feat)
            predict_multi_guard(multi, guard, feat)
        times.append((time.perf_counter() - t0) * 1000.0 / len(clips))
    summary["python_latency_ms_per_clip"] = {
        "runs_ms": [round(x, 3) for x in times],
        "median_ms": round(float(np.median(times)), 3),
        "note": "27维特征提取 + all21 kNN + multiload kNN + phase20守门 单次总时延",
    }
    return summary


def duration_window_audit(all21, multi, guard):
    clips = _read_clips()
    window_rows = {}
    for ns, tag in ((1600, "0.25s"), (3200, "0.5s"), (6400, "1.0s")):
        labels, pa, aa, pm, am = [], [], [], [], []
        for row, v, i in clips:
            m = min(ns, v.size)
            feat = S49.extract_compact(v[:m], i[:m])
            p_all, acc_all, _ = predict_all21(all21, feat)
            p_m, acc_m, _, _ = predict_multi_guard(multi, guard, feat)
            labels.append(row["true_class"]); pa.append(p_all[0]); aa.append(bool(acc_all[0]))
            pm.append(p_m[0]); am.append(bool(acc_m[0]))
        window_rows[tag] = {
            "all21": summarize(labels, pa, aa),
            "multi_guard_all58": summarize(labels, pm, am),
        }
    long_rows = {}
    samples = [("single_吹风机_157s.npz", "吹风机"), ("single_空气炸锅_145s.npz", "空气炸锅"),
               ("single_LED3_13s.npz", "LED照明")]
    for fn, cls in samples:
        p = os.path.join(PKG_ROOT, "data", "raw_samples", fn)
        if not os.path.exists(p):
            long_rows[fn] = {"available": False}
            continue
        with np.load(p, allow_pickle=False) as z:
            vks = sorted([k for k in z.keys() if k.startswith("MCB") and k.endswith("_V")])
            if not vks:
                long_rows[fn] = {"available": False}
                continue
            vk = vks[0]
            ch = vk[3:-2]
            v = np.asarray(z[vk], dtype=np.float64)
            i = np.asarray(z[f"MCB{ch}_I"], dtype=np.float64)
        preds = []
        n_total = 0
        for s in range(0, max(0, v.size - C.FS + 1), 5 * C.FS):
            n_total += 1
            vw, iw = v[s:s + C.FS], i[s:s + C.FS]
            pw = float(np.mean(vw * iw))
            if pw <= 20.0:
                continue  # 仅统计活跃稳态窗（剔除关机/待机与切闸边界）
            feat = S49.extract_compact(vw, iw)
            p_all, _, _ = predict_all21(all21, feat)
            preds.append(p_all[0])
        dist = {}
        for x in preds:
            dist[x] = dist.get(x, 0) + 1
        long_rows[fn] = {"label": cls, "n_windows_total": int(n_total), "n_active_p20": len(preds),
                         "top1_active": round(dist.get(cls, 0) / max(len(preds), 1), 4),
                         "pred_distribution": dist}
    return {"clip_window_length": window_rows, "long_raw_samples_active": long_rows}


def new_batch_audit(all21, multi, guard):
    """独立真实批次 2026-11-13 下午轮：6 通道、6400Hz、物理量 V/I；按采集大纲标注取稳态窗。"""
    root = NEW_BATCH_ROOT
    if not os.path.isdir(root):
        return {"available": False, "reason": root + " 不存在"}
    segs = [
        ("电视", 1, "13:32:00", "13:32:50"),
        ("吸尘器", 1, "13:34:30", "13:35:40"),
        ("电取暖器", 1, "13:37:20", "13:38:40"),
        ("电风扇", 1, "13:39:20", "13:40:40"),
        ("跑步机", 1, "13:42:40", "13:43:50"),
        ("抽油烟机", 2, "13:44:20", "13:45:40"),
        ("空气炸锅", 2, "13:47:20", "13:48:40"),
        ("电磁炉", 2, "13:49:20", "13:50:40"),
        ("LED照明", 3, "13:51:15", "13:51:50"),
        ("洗衣机", 4, "13:55:00", "14:24:00"),
        ("吹风机", 4, "14:27:20", "14:28:40"),
        ("烘干机", 4, "14:29:20", "14:30:40"),
        ("空调", 5, "14:31:20", "14:33:40"),
        ("微波炉", 6, "14:35:20", "14:36:40"),
        ("电压力锅", 6, "14:38:20", "14:39:40"),
        ("烤箱", 6, "14:40:30", "14:41:40"),
        ("烧水壶", 6, "14:42:30", "14:44:40"),
        ("洗碗机", 6, "14:47:30", "15:12:30"),
        ("电饭煲", 6, "15:15:30", "15:24:30"),
    ]
    tz = timezone(timedelta(hours=8))
    base = datetime(2026, 11, 13, tzinfo=tz)

    def epoch(s):
        h, m, sec = [int(x) for x in s.split(":")]
        return base.replace(hour=h, minute=m, second=sec).timestamp()

    targets = []
    for label, ch, a, b in segs:
        ta, tb = epoch(a), epoch(b)
        dur = tb - ta
        nwin = 4 if dur >= 600 else 3
        lo = ta + max(15.0, 0.12 * dur)
        hi = tb - max(15.0, 0.12 * dur)
        if hi <= lo:
            lo, hi = ta + 0.25 * dur, tb - 0.25 * dur
        for tw in np.linspace(lo, hi, nwin):
            targets.append({"label": label, "channel": ch, "t": float(tw)})
    files = []
    for f in sorted(glob.glob(os.path.join(root, "*.npz"))):
        with np.load(f) as z:
            ts = z["timestamp"]
            files.append((f, float(ts[0]), float(ts[-1])))
    rows = []
    by_file = {f: [] for f, _, _ in files}
    for tg in targets:
        for f, t0, t1 in files:
            if t0 <= tg["t"] <= t1:
                by_file[f].append(tg)
                break
    for f, tgs in by_file.items():
        if not tgs:
            continue
        with np.load(f) as z:
            tarr = z["timestamp"]
            cache = {}
            for tg in tgs:
                ch = tg["channel"]
                key = f"MCB{ch}"
                if key not in cache:
                    cache[key] = (np.asarray(z[f"{key}_V"], dtype=np.float64),
                                  np.asarray(z[f"{key}_I"], dtype=np.float64))
                v, i = cache[key]
                idx = int(np.searchsorted(tarr, tg["t"]))
                if idx < 0 or idx + C.FS > v.size:
                    continue
                vw, iw = v[idx:idx + C.FS], i[idx:idx + C.FS]
                feat = S49.extract_compact(vw, iw)
                p_all, acc_all, _ = predict_all21(all21, feat)
                p_m, acc_m, _, _ = predict_multi_guard(multi, guard, feat)
                rows.append({
                    "label": tg["label"], "channel": ch, "t": round(tg["t"], 1),
                    "time": datetime.fromtimestamp(tg["t"], tz).strftime("%H:%M:%S"),
                    "v_rms": round(float(np.sqrt(np.mean(vw * vw))), 2),
                    "i_rms": round(float(np.sqrt(np.mean(iw * iw))), 3),
                    "p_w": round(float(np.mean(vw * iw)), 1),
                    "all21_pred": p_all[0], "all21_accept": bool(acc_all[0]),
                    "multi_pred": p_m[0], "multi_accept": bool(acc_m[0]),
                    "in_multi_scope": tg["label"] in set(multi["classes"]),
                })
    labels = [r["label"] for r in rows]
    in_scope = [r for r in rows if r["in_multi_scope"]]
    out_scope = [r for r in rows if not r["in_multi_scope"]]
    active = [r for r in rows if r["p_w"] > 20.0]
    res = {
        "available": True,
        "source": root,
        "n_windows": len(rows),
        "all21": summarize(labels, [r["all21_pred"] for r in rows], [r["all21_accept"] for r in rows]),
        "all21_active_p20": summarize([r["label"] for r in active], [r["all21_pred"] for r in active],
                                      [r["all21_accept"] for r in active]),
        "multi_guard_in_scope": summarize([r["label"] for r in in_scope],
                                          [r["multi_pred"] for r in in_scope],
                                          [r["multi_accept"] for r in in_scope]),
        "multi_guard_out_scope": {
            "n": len(out_scope),
            "reject_rate": round(float(np.mean([not r["multi_accept"] for r in out_scope])), 4) if out_scope else None,
            "accepted_n": int(sum(r["multi_accept"] for r in out_scope)),
        },
        "per_class_all21": {},
        "rows": rows,
    }
    for cls in sorted(set(labels)):
        rr = [r for r in rows if r["label"] == cls]
        res["per_class_all21"][cls] = summarize([r["label"] for r in rr], [r["all21_pred"] for r in rr],
                                                [r["all21_accept"] for r in rr])
    return res


def collect_references():
    ref = {}
    try:
        tt = json.load(open(os.path.join(PKG_ROOT, "outputs", "metrics", "train_test.json"), encoding="utf-8"))
        ds = {}
        for name, v in (tt.get("datasets") or {}).items():
            kn = (v.get("models") or {}).get("knn_deploy") or {}
            gcv = v.get("group_cv_5fold_knn") or {}
            ds[name] = {
                "val_acc": (kn.get("val") or {}).get("accuracy"),
                "test_acc": (kn.get("test") or {}).get("accuracy"),
                "group_cv_mean": gcv.get("accuracy_mean"),
                "group_cv_std": gcv.get("accuracy_std"),
                "open_threshold": (kn.get("open_set") or {}).get("threshold"),
                "selected_features": v.get("selected_features"),
            }
        ref["train_test"] = {"feature_set": tt.get("feature_set"), "datasets": ds}
    except Exception as exc:  # noqa: BLE001
        ref["train_test_error"] = str(exc)
    try:
        gj = json.load(open(os.path.join(PKG_ROOT, "outputs", "metrics", "generalization.json"), encoding="utf-8"))
        nm = gj.get("nested_cv_multi") or {}
        na = gj.get("nested_cv_all21") or {}
        ref["generalization"] = {
            "nested_cv_multiload_fixed": nm.get("fixed"),
            "nested_cv_multiload_nested": {k: (nm.get("nested") or {}).get(k) for k in
                                           ("outer_acc_mean", "outer_acc_std", "outer_acc_min")},
            "nested_cv_all21_fixed": na.get("fixed"),
            "nested_cv_all21_nested": {k: (na.get("nested") or {}).get(k) for k in
                                       ("outer_acc_mean", "outer_acc_std", "outer_acc_min")},
            "noise_robustness_multi": gj.get("noise_robustness_multi"),
            "leave_session_multi": gj.get("leave_session_multi"),
        }
    except Exception as exc:  # noqa: BLE001
        ref["generalization_error"] = str(exc)
    try:
        oe = json.load(open(os.path.join(PKG_ROOT, "outputs", "metrics", "open_set_enroll.json"), encoding="utf-8"))
        folds = {}
        for k, v in (oe.get("folds") or {}).items():
            before = v.get("open_set_before") or {}
            curves = {str(c.get("n_per_class")): {"acc": c.get("acc"), "acc_std": c.get("acc_std")}
                      for c in (v.get("curves") or [])}
            folds[k] = {"open_set_before": {kk: before.get(kk) for kk in
                                            ("closed_set_acc_before", "full_sample_acc_before", "auroc_knn",
                                             "known_accept_rate_at_thr", "unknown_reject_rate_at_thr")},
                        "curves": curves}
        ref["open_set_enroll"] = {"folds": folds, "weighted": oe.get("weighted"), "verify_target": oe.get("verify_target")}
    except Exception as exc:  # noqa: BLE001
        ref["open_set_enroll_error"] = str(exc)
    try:
        ee = json.load(open(os.path.join(PKG_ROOT, "outputs", "disagg_event_energy", "summary.json"),
                            encoding="utf-8"))
        sm = ee.get("summary") or {}
        ref["event_energy"] = {
            "inputs": ee.get("inputs"),
            "n_events_by_status": sm.get("n_events_by_status"),
            "total_kwh_attributed": sm.get("total_kwh_attributed"),
            "unknown_share_pct": sm.get("unknown_share_pct"),
            "bus_total_kwh": sm.get("bus_total_kwh"),
            "attributed_share_of_bus_pct": sm.get("attributed_share_of_bus_pct"),
            "synthetic_365d_all_pass": (ee.get("synthetic_validation") or {}).get("all_pass"),
        }
    except Exception as exc:  # noqa: BLE001
        ref["event_energy_error"] = str(exc)
    try:
        ds = json.load(open(os.path.join(PKG_ROOT, "outputs", "metrics", "disagg_summary.json"), encoding="utf-8"))
        sess = {}
        for sid, v in (ds.get("per_session") or {}).items():
            sess[sid] = {m: {k: round(float(ov[k]), 4) if isinstance(ov.get(k), (int, float)) else ov.get(k)
                             for k in ("mae", "r2", "energy_rel_pct")}
                         for m, mv in v.items() for ov in [mv.get("overall") or {}]}
        ref["branch_disaggregation"] = {"per_session": sess}
    except Exception as exc:  # noqa: BLE001
        ref["branch_disaggregation_error"] = str(exc)
    return ref


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-new-batch", action="store_true")
    args = ap.parse_args(argv)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    all21, multi, guard = load_models()
    out = {"generated_by": "scripts/s52_audit_validation.py",
           "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "groups": GROUPS,
           "interference_kinds": INTERFERENCE_KINDS}
    print("[1/4] 结构化数据集按负载属性分组评估...")
    out["dataset_categories"] = category_eval(all21, multi, guard)
    print("[2/4] 58 个原始片段干扰鲁棒性与时延测试...")
    out["raw_clips_interference"] = raw_clip_audit(all21, multi, guard)
    print("[3/4] 窗长敏感性与长时连续样本稳定性测试...")
    out["duration_window_audit"] = duration_window_audit(all21, multi, guard)
    if args.skip_new_batch:
        out["new_batch_20261113"] = {"available": False, "skipped": True}
    else:
        print("[4/4] 独立批次 2026-11-13 真实数据跨批次验证（读取大文件，稍候）...")
        out["new_batch_20261113"] = new_batch_audit(all21, multi, guard)
    out["references"] = collect_references()
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print("[done] ->", OUT_JSON)
    a = out["dataset_categories"]["steady_all21_phase27"]
    print("all21 test:", a["overall_all21"], "groups:",
          {k: v["top1_accuracy"] for k, v in a["groups_all21"].items()})
    b = out["dataset_categories"]["steady_multiload_phase27"]
    print("multiload test:", b["overall_multiload_guard"], "all21:", b["overall_all21"])
    for k in INTERFERENCE_KINDS:
        rc = out["raw_clips_interference"][k]
        print("clip %-18s all21_acc=%s multi_in_acc=%s accept=%s out_rej=%s" % (
            k, rc["all21"]["top1_accuracy"], rc["multi_guard_in_scope"]["top1_accuracy"],
            rc["multi_guard_in_scope"]["accept_rate"], rc["multi_guard_out_scope"]["reject_rate"]))
    wl = out["duration_window_audit"]["clip_window_length"]
    print("window-length all21:", {k: v["all21"]["top1_accuracy"] for k, v in wl.items()})
    nb = out["new_batch_20261113"]
    if nb.get("available"):
        print("new batch:", nb["n_windows"], "all21", nb["all21"], "active", nb["all21_active_p20"],
              "multi_in", nb["multi_guard_in_scope"], "out_scope", nb["multi_guard_out_scope"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
