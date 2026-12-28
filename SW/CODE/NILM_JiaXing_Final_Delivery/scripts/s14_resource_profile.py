# -*- coding: utf-8 -*-
"""s14: 资源占用评估（★甲方最关心的交付物）。

对四个模块分别测量「CPU 时间 / 峰值内存 / 单次调用时延 / 模型参数量与存储大小」：
    M1 特征提取   nilm_jx.features.steady.window_features（T2 交付实现，1 s 窗）
    M2 事件检测   nilm_jx.preprocess.events.MeanShiftDetector / CusumDetector（T1 交付实现）
    M3 识别模型   softmax 回归 / 最近质心 / kNN / torch-MLP（含 T2 的 MLP 实现）
    M4 电量分解   nilm_jx.disaggregate.power_based.run（T4 交付实现）+ 参考 NMF

测量方法（可复现）
------------------
* 时延：time.perf_counter_ns 逐次计时，warmup 后取中位数 / p90 / 均值；
        time.process_time_ns 记录纯 CPU 时间。
* 内存：tracemalloc 峰值（Python/numpy 分配）+ Win32 GetProcessMemoryInfo 工作集。
* 规模：参数量、float32 字节、npz 落盘字节。
* 端侧：把"实测（本机 Xeon + Python/numpy）"与"端侧推算"分开报告；
        推算用 nilm_jx.evaluate.resource.ARM_PROFILES 的经验系数（A7/A53/A55），
        系数含义与不确定性写在 CALIBRATION_NOTES。

运行（单线程 BLAS，保证可复现）
    $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1
    & $py -X utf8 scripts/s14_resource_profile.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE = os.path.dirname(_HERE)
if _CODE not in sys.path:
    sys.path.insert(0, _CODE)

from nilm_jx import config as C
from nilm_jx.io import loader as L
from nilm_jx.models import open_set as OS
from nilm_jx.models import semi_supervised as SS
from nilm_jx.evaluate import resource as R
from nilm_jx.utils import plot as PL

OUT = os.path.join(C.METRIC_ROOT, "unsup_resource.json")
FIG = os.path.join(C.FIG_ROOT, "t5")
T2_FEATS = os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz")
os.makedirs(FIG, exist_ok=True)

# 端侧部署配置（用于把"每秒数据"折算成"电池/芯片负载"）
DEPLOY = {
    "windows_per_hour": 7200,      # 1 s 窗 / 0.5 s 步长 -> 每小时 7200 个窗
    "am_hours": 1.0,               # 事件检测/分解的测量时长（小时）
}


# ============================================================ 数据准备

def load_bank():
    z = np.load(T2_FEATS, allow_pickle=True)
    return {k: z[k] for k in z.keys()}, T2_FEATS


def get_series(sid="PM_1126_batch1"):
    ser = L.get_power_series(sid, verbose=False)
    return ser


def get_wave_window(seg_index=0, win_s=1.0):
    """取单负载片段中的一段真实波形窗（1 s = 6400 点）作为特征提取输入。"""
    segs = L.list_single_load_segments()
    seg = segs[seg_index % len(segs)]
    ch = seg["channel"] or 1
    d = L.load_npz(seg["path"], keys=[f"MCB{ch}_V", f"MCB{ch}_I"])
    v = np.asarray(d[f"MCB{ch}_V"], float)
    i = np.asarray(d[f"MCB{ch}_I"], float)
    n = int(win_s * C.FS)
    # 取中段（稳态概率高）
    start = max(0, (v.size - n) // 2)
    return v[start:start + n].copy(), i[start:start + n].copy(), seg


# ============================================================ M1 特征提取

def measure_feature_extraction(verbose=True):
    """测量 T2 的 window_features（104 维/1 s 窗）。"""
    out = {"module": "M1_特征提取", "impl": "nilm_jx.features.steady.window_features (T2 交付)"}
    try:
        from nilm_jx.features import steady as ST
    except Exception as e:  # noqa: BLE001
        out["error"] = f"import 失败: {e}"
        return out
    v, i, seg = get_wave_window(0)
    out["input"] = {"segment": os.path.basename(seg["path"]), "n_samples": int(v.size),
                    "win_s": v.size / C.FS, "fs": C.FS}
    # 校验输出维度
    feat, ci, cv = ST.window_features(v, i)
    out["n_features"] = int(len(feat))
    out["feat_names"] = list(feat.keys())
    r = R.measure(lambda: ST.window_features(v, i), repeat=20, warmup=3,
                  label="window_features", mem=True)
    out["measured_single_window"] = r
    out["ms_per_second_of_data"] = r["wall_ms_median"] / out["input"]["win_s"]
    out["est_ms_per_hour"] = out["ms_per_second_of_data"] * 3600.0
    out["est_windows_per_hour"] = DEPLOY["windows_per_hour"]
    out["est_ms_per_hour_by_windows"] = r["wall_ms_median"] * DEPLOY["windows_per_hour"]
    # 批量 60 窗，看摊销
    def batch(n=60):
        for _ in range(n):
            ST.window_features(v, i)
    rb = R.measure(batch, repeat=3, warmup=1, label="window_features_x60")
    out["measured_batch60"] = rb
    out["batch_ms_per_window"] = rb["wall_ms_median"] / 60.0
    if verbose:
        print(f"[M1] {r['wall_ms_median']:.2f} ms/窗  ({out['ms_per_second_of_data']:.2f} ms/s 数据)"
              f"  峰值内存 {r.get('mem_tracemalloc_peak_mb', 0):.2f} MB"
              f"  批量摊销 {out['batch_ms_per_window']:.2f} ms/窗")
    return out


# ============================================================ M1b 暂态特征提取

def measure_transient_features(verbose=True):
    """测量 T3 的暂态特征提取（T3 交付实现）。暂态窗需覆盖事件前 2 周期 + 事件后 3 s。"""
    out = {"module": "M1b_暂态特征提取", "impl": "nilm_jx.features.transient (T3 交付)"}
    try:
        from nilm_jx.features import transient as TR
    except Exception as e:  # noqa: BLE001
        out["error"] = f"import 失败: {e}"
        return out
    v, i, seg = get_wave_window(0, win_s=4.0)
    out["input"] = {"segment": os.path.basename(seg["path"]), "n_samples": int(v.size),
                    "win_s": round(v.size / C.FS, 3)}
    variants = [("full_6400Hz", {"decim": 1, "dims": "full"}),
                ("full_1600Hz", {"decim": 4, "dims": "full"}),
                ("light_1600Hz", {"decim": 4, "dims": "light"})]
    out["variants"] = {}
    for tag, kw in variants:
        try:
            vals, names = TR.extract_variant(v, i, **kw)
            r = R.measure(lambda kw=kw: TR.extract_variant(v, i, **kw), repeat=15, warmup=3,
                          label="transient_" + tag, mem=True)
            out["variants"][tag] = {
                "n_features": int(len(names)),
                "measured_single_window": r,
                "ms_per_event": r["wall_ms_median"],
                "ms_per_second_of_data": r["wall_ms_median"] / out["input"]["win_s"],
                "est_s_cpu_per_hour_at_4_events_per_min": r["wall_ms_median"] * 240.0 / 1000.0,
            }
            if verbose:
                print("[M1b] 暂态特征[%s] %.2f ms/事件（%d 维，窗长 %.2f s）"
                      % (tag, r["wall_ms_median"], len(names), out["input"]["win_s"]))
        except Exception as e:  # noqa: BLE001
            out["variants"][tag] = {"error": str(e)}
            if verbose:
                print("[M1b] %s 测量失败: %s" % (tag, e))
    ref = out["variants"].get("full_1600Hz", {})
    if "measured_single_window" in ref:
        out["measured_single_window"] = ref["measured_single_window"]
        out["n_features"] = ref["n_features"]
        out["ms_per_second_of_data"] = ref["ms_per_second_of_data"]
    out["note"] = ("暂态特征按事件触发执行（每分钟约 4 次事件），单次 10~20 ms 量级，"
                   "但发生率远低于稳态窗（稳态窗 120 次/分钟）")
    return out


# ============================================================ M2 事件检测

def measure_event_detection(verbose=True):
    """测量 T1 的事件检测器（1 Hz 总线功率流）。"""
    out = {"module": "M2_事件检测", "impl": "nilm_jx.preprocess.events (T1 交付)"}
    try:
        from nilm_jx.preprocess import events as EV
    except Exception as e:  # noqa: BLE001
        out["error"] = f"import 失败: {e}"
        return out
    ser = get_series("PM_1126_batch1")
    n_hour = 2400
    n = min(int(n_hour), max(int(ser["t"].size) - 200, 300))
    sub = {}
    for k in ("t", "p_bus", "p"):
        if k in ser:
            sub[k] = ser[k][:n]
    if "t_fine" in ser:
        m = ser["t_fine"] <= ser["t"][min(n, ser["t"].size) - 1]
        sub["t_fine"] = ser["t_fine"][m]
        sub["p_bus_fine"] = ser["p_bus_fine"][m]
        sub["p_fine"] = ser["p_fine"][m]
    out["input"] = {"session": "PM_1126_batch1", "duration_s": float(n), "p_bus_mean_w":
                    float(np.mean(sub["p_bus"]))}
    detectors = {}
    for name, factory in (("mean_shift", lambda: EV.MeanShiftDetector()),
                          ("cusum", lambda: EV.CusumDetector())):
        try:
            det = factory()
            ev = det.detect(sub)
            r = R.measure(lambda: factory().detect(sub), repeat=3, warmup=1,
                          label=f"detect_{name}", mem=True)
            detectors[name] = {
                "n_events_found": len(ev),
                "measured": r,
                "ms_per_second_of_data": r["wall_ms_median"] / max(n, 1),
                "est_ms_per_hour": r["wall_ms_median"] / max(n, 1) * 3600.0,
                "n_params": 0,
                "note": "无训练参数（纯在线统计判据），内存为滑动窗口缓冲",
            }
            if verbose:
                print(f"[M2] {name}: {len(ev)} 事件 / {n}s，"
                      f"{r['wall_ms_median']:.1f} ms -> "
                      f"{r['wall_ms_median']/max(n,1):.4f} ms/s，"
                      f"峰值内存 {r.get('mem_tracemalloc_peak_mb',0):.2f} MB")
        except Exception as e:  # noqa: BLE001
            detectors[name] = {"error": str(e)}
            if verbose:
                print(f"[M2] {name} 测量失败: {e}")
    out["detectors"] = detectors
    return out


# ============================================================ M3 识别模型

def measure_recognition(verbose=True):
    """测量稳态识别模型：训练成本、推理时延、参数量、存储。"""
    out = {"module": "M3_识别模型", "models": {}}
    bank, src = load_bank()
    X = np.asarray(bank["X"], float)
    y = np.asarray(bank["y"])
    X = np.where(np.isfinite(X), X, 0.0)
    tr, te = SS.stratified_split(y, test_ratio=0.35, seed=0)
    mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Xtr, ytr = (X[tr] - mu) / sd, y[tr]
    Xte, yte = (X[te] - mu) / sd, y[te]
    x1 = Xte[:1]
    out["data"] = {"feature_bank": src, "n_samples": int(X.shape[0]),
                   "n_features": int(X.shape[1]), "n_classes": int(len(set(y.tolist()))),
                   "n_train": int(Xtr.shape[0]), "n_test": int(Xte.shape[0])}

    def _params_and_size(clf, save_path, n_params=None):
        """参数量与存储：优先模型自带 n_params/model_size；否则用 save()->npz 统计。"""
        n = n_params
        if n is None:
            n = getattr(clf, "n_params", None)
            if callable(n):
                try:
                    n = n()
                except Exception:  # noqa: BLE001
                    n = None
        if n:
            try:
                return int(n), R.model_size(clf, save_path=save_path)
            except Exception as e:  # noqa: BLE001
                return int(n), {"n_params": int(n), "size_error": str(e)}
        try:
            clf.save(save_path)
            z = np.load(save_path, allow_pickle=False)
            tot = int(sum(np.asarray(z[k]).size for k in z.files))
            kb = os.path.getsize(save_path) / 1024.0
            return tot, {"n_params": tot, "disk_kb": round(kb, 1),
                         "bytes_fp64": tot * 8, "bytes_fp32": tot * 4,
                         "save_path": C.rel(save_path)}
        except Exception as e:  # noqa: BLE001
            return 0, {"size_error": str(e)}

    def _add(name, clf, fit_fn=None, n_params=None, save_name=None, Xw_te=None):
        d = {"name": name}
        t0 = time.perf_counter()
        if fit_fn is not None:
            fit_fn()
        d["fit_time_s"] = time.perf_counter() - t0

        def _pred(Xq, Xwq=None):
            return clf.predict(Xq) if Xwq is None else clf.predict(Xq, Xw=Xwq)

        t0 = time.perf_counter()
        pred = _pred(Xte, Xw_te)
        d["predict_batch_time_s"] = time.perf_counter() - t0
        d["acc_on_test"] = SS.accuracy(yte, pred)
        d["macro_f1"] = SS.macro_f1(yte, pred)
        xw1 = None if Xw_te is None else Xw_te[:1]
        r1 = R.measure(lambda: _pred(x1, xw1), repeat=50, warmup=5,
                       label=name + "_per_sample", mem=True)
        d["measured_single_sample"] = r1
        d["ms_per_sample"] = r1["wall_ms_median"]
        xb = Xte[:100]
        xwb = None if Xw_te is None else Xw_te[:100]
        rb = R.measure(lambda: _pred(xb, xwb), repeat=10, warmup=2, label=name + "_batch100")
        d["measured_batch100"] = rb
        d["us_per_sample_batch100"] = rb["wall_ms_median"] / 100.0 * 1000.0
        sp = os.path.join(C.CACHE_ROOT, "t5", "model_%s.npz" % (save_name or name))
        np_, sz = _params_and_size(clf, sp, n_params=n_params)
        d["n_params"] = np_
        d["size"] = sz
        return d

    # ---- softmax 回归（本文档主推的轻量模型）
    def fit_smx():
        smx.fit(Xtr, ytr)
    smx = SS.SoftmaxRegression(iters=300, l2=1e-3, lr=0.06, seed=0)
    out["models"]["softmax"] = _add("softmax", smx, fit_smx, save_name="softmax")
    out["models"]["softmax"]["macs"] = R.count_macs(smx, "softmax")
    # ---- 最近质心
    nc = SS.NearestCentroid()
    out["models"]["nearest_centroid"] = _add("nearest_centroid", nc,
                                             lambda: nc.fit(Xtr, ytr), save_name="nearest_centroid")
    out["models"]["nearest_centroid"]["macs"] = R.count_macs(nc, "centroid")
    # ---- kNN（k=5）
    kn = SS.KNNClassifier(k=5)
    out["models"]["knn5"] = _add("knn5", kn, lambda: kn.fit(Xtr, ytr), save_name="knn5")
    out["models"]["knn5"]["macs"] = R.count_macs(kn, "knn", {"k": 5})
    # ---- torch MLP（128-64）
    mlp = OS.TorchMLPClassifier(hidden=(128, 64), epochs=250, seed=0)
    out["models"]["mlp_128_64"] = _add("mlp_128_64", mlp, lambda: mlp.fit(Xtr, ytr),
                                       save_name="mlp_128_64")
    out["models"]["mlp_128_64"]["macs"] = R.count_macs(
        mlp, "mlp", {"dims": [X.shape[1], 128, 64, len(set(y.tolist()))]})
    # ---- T2 交付的五种稳态分类器（kNN / 高斯NB / MLP / 1D-CNN / 随机森林）
    Xw_all = np.asarray(bank["Xw"], np.float32) if "Xw" in bank else None
    try:
        from nilm_jx.models import mlp as T2MLP
        from nilm_jx.models import knn as T2KNN
        from nilm_jx.models import naive_bayes as T2NB
        from nilm_jx.models import tree as T2TREE
        specs = [("t2_knn5", lambda: T2KNN.KNNClassifier(k=5), 5),
                 ("t2_gnb", lambda: T2NB.GaussianNBClassifier(), None),
                 ("t2_mlp", lambda: T2MLP.MLPClassifier(epochs=250), None),
                 ("t2_rf", lambda: T2TREE.RandomForestClassifier(n_estimators=40,
                                                                 max_depth=10), None)]
        for nm, fac, kk in specs:
            try:
                m = fac()
                out["models"][nm] = _add(nm, m, lambda m=m: m.fit(Xtr, ytr), save_name=nm)
                if kk:
                    try:
                        out["models"][nm]["macs"] = R.count_macs(m, "knn", {"k": kk})
                    except Exception as e:  # noqa: BLE001
                        out["models"][nm]["macs_error"] = str(e)
                if verbose:
                    v = out["models"][nm]
                    print("[M3] %-14s acc=%.3f params=%7d 单样本 %.3f ms size=%.1f KB"
                          % (nm, v["acc_on_test"], v["n_params"], v["ms_per_sample"],
                             v["size"].get("disk_kb", 0.0)))
            except Exception as e:  # noqa: BLE001
                out["models"][nm] = {"error": str(e)}
                if verbose:
                    print("[M3] %s 测量失败: %s" % (nm, e))
        # 1D-CNN：输入 = 周期平均 I/V 波形 (2x128)，predict 需要 Xw
        if Xw_all is not None:
            try:
                from nilm_jx.models import cnn1d as T2CNN
                Xw_tr, Xw_te = Xw_all[tr], Xw_all[te]
                cnn = T2CNN.CNN1DClassifier(epochs=40)
                out["models"]["t2_cnn1d"] = _add("t2_cnn1d", cnn,
                                                 lambda: cnn.fit(Xtr, ytr, Xw=Xw_tr),
                                                 save_name="t2_cnn1d", Xw_te=Xw_te)
                out["models"]["t2_cnn1d"]["input"] = "周期平均 I/V 波形 (2x128)+104 维稳态特征"
                if verbose:
                    v = out["models"]["t2_cnn1d"]
                    print("[M3] %-14s acc=%.3f params=%7d 单样本 %.3f ms size=%.1f KB"
                          % ("t2_cnn1d", v["acc_on_test"], v["n_params"], v["ms_per_sample"],
                             v["size"].get("disk_kb", 0.0)))
            except Exception as e:  # noqa: BLE001
                out["models"]["t2_cnn1d"] = {"error": str(e)}
                if verbose:
                    print("[M3] t2_cnn1d 测量失败: %s" % (e))
    except Exception as e:  # noqa: BLE001
        out["t2_models_error"] = str(e)
    if verbose:
        for k, v in out["models"].items():
            print(f"[M3] {k:<16} acc={v.get('acc_on_test', float('nan')):.3f} "
                  f"params={v.get('n_params', 0):>7d} "
                  f"单样本 {v.get('ms_per_sample', float('nan')):.3f} ms "
                  f"size={v.get('size', {}).get('disk_kb', 0):.1f} KB")
    return out


# ============================================================ M4 电量分解

def _nmf_ref(V, r=4, iters=100, seed=0):
    """参考 NMF（乘法更新），仅用于测成本，不作为交付算法。"""
    rng = np.random.default_rng(seed)
    W = rng.random((V.shape[0], r)) + 1e-6
    H = rng.random((r, V.shape[1])) + 1e-6
    for _ in range(iters):
        H *= (W.T @ V) / (W.T @ W @ H + 1e-9)
        W *= (V @ H.T) / (W @ H @ H.T + 1e-9)
    return W, H


def measure_disaggregation(verbose=True):
    """测量 T4 的事件驱动功率分摊 + 参考 NMF 的成本。"""
    out = {"module": "M4_电量分解"}
    ser = get_series("PM_1126_batch1")
    n = min(2400, max(int(ser["t"].size) - 10, 300))
    p_bus = np.asarray(ser["p_bus"][:n], float)
    out["input"] = {"session": "PM_1126_batch1", "duration_s": int(n),
                    "p_bus_mean_w": float(p_bus.mean())}
    # ---- T4 交付实现
    try:
        from nilm_jx.disaggregate import power_based as PB
        t0 = time.perf_counter()
        pb = PB.run(p_bus, verbose=False)
        dt = time.perf_counter() - t0
        r = R.measure(lambda: PB.run(p_bus, verbose=False), repeat=2, warmup=1,
                      label="power_based_run", mem=True)
        out["t4_power_based"] = {
            "impl": "nilm_jx.disaggregate.power_based.run (T4 交付)",
            "n_events": len(pb.get("events", [])),
            "measured": r,
            "ms_per_second_of_data": r["wall_ms_median"] / max(n, 1),
            "est_ms_per_hour": r["wall_ms_median"] / max(n, 1) * 3600.0,
            "n_params": 0,
            "ms_per_100_events": (r["wall_ms_median"] / max(len(pb.get("events", [])), 1) * 100.0),
            "us_per_event": (r["wall_ms_median"] / max(len(pb.get("events", [])), 1) * 1000.0),
            "note": "先验库（单负载功率/档位）离线构建，不计入在线耗时",
            "reported_runtime_s": pb.get("runtime_s"),
            "reported_peak_mem_mb": pb.get("peak_mem_mb"),
        }
        if verbose:
            print(f"[M4] power_based: {len(pb.get('events', []))} 事件 / {n}s，"
                  f"{r['wall_ms_median']:.1f} ms "
                  f"({r['wall_ms_median']/max(n,1):.4f} ms/s)")
    except Exception as e:  # noqa: BLE001
        out["t4_power_based"] = {"error": str(e)}
        if verbose:
            print(f"[M4] power_based 测量失败: {e}")
    # ---- 先验库构建（离线一次性）
    try:
        from nilm_jx.disaggregate import build_prior_library
        t0 = time.perf_counter()
        build_prior_library(verbose=False)
        out["t4_prior_build_offline_s"] = time.perf_counter() - t0
        if verbose:
            print(f"[M4] 先验库构建（离线一次性）{out['t4_prior_build_offline_s']:.1f} s")
    except Exception as e:  # noqa: BLE001
        out["t4_prior_build_error"] = str(e)
    # ---- 参考 NMF（60 s 窗 × 9 次谐波）
    V = np.abs(np.random.default_rng(0).random((60, 9))) * 5.0
    r_nmf = R.measure(lambda: _nmf_ref(V, 4, 100), repeat=5, warmup=1,
                      label="nmf_ref_60x9_k4_it100", mem=True)
    out["ref_nmf"] = {"impl": "参考 NMF（本脚本 _nmf_ref，仅测成本）",
                      "input": "60 s × 9 次谐波幅值矩阵, r=4, 100 次乘法更新",
                      "measured": r_nmf,
                      "ms_per_second_of_data": r_nmf["wall_ms_median"] / 60.0}
    # ---- 电量累加（kWh）
    kwh = R.measure(lambda: float(p_bus.sum() / 3.6e6), repeat=20, warmup=2, label="kwh")
    out["kwh_accumulate"] = kwh
    if verbose:
        print(f"[M4] 参考NMF 60s窗: {r_nmf['wall_ms_median']:.2f} ms "
              f"({out['ref_nmf']['ms_per_second_of_data']:.4f} ms/s)")
    return out


# ============================================================ 端到端

def measure_end_to_end(verbose=True):
    """单窗端到端（特征提取 + softmax 识别）与每小时负载推算。"""
    out = {"module": "M5_端到端", "pipeline": "1 s 窗特征提取 + softmax 识别"}
    try:
        from nilm_jx.features import steady as ST
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)
        return out
    bank, _ = load_bank()
    X = np.where(np.isfinite(np.asarray(bank["X"], float)), np.asarray(bank["X"], float), 0.0)
    y = np.asarray(bank["y"])
    tr, _ = SS.stratified_split(y, test_ratio=0.35, seed=0)
    mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    smx = SS.SoftmaxRegression(iters=300, l2=1e-3, lr=0.06, seed=0).fit((X[tr] - mu) / sd, y[tr])
    v, i, seg = get_wave_window(0)

    def pipeline():
        feat, ci, cv = ST.window_features(v, i)
        z = (np.array([feat[n] for n in ST.FEATURE_NAMES])[None, :] - mu) / sd
        return smx.predict(z)

    r = R.measure(pipeline, repeat=10, warmup=2, label="e2e_window", mem=True)
    out["measured_single_window"] = r
    out["ms_per_second_of_data"] = r["wall_ms_median"] / (v.size / C.FS)
    out["est_ms_per_hour"] = out["ms_per_second_of_data"] * 3600.0
    out["est_seconds_per_hour"] = out["est_ms_per_hour"] / 1000.0
    if verbose:
        print(f"[M5] 端到端 {r['wall_ms_median']:.2f} ms/窗 -> "
              f"{out['est_ms_per_hour']:.0f} ms/小时数据 "
              f"({out['est_seconds_per_hour']:.1f} s CPU/小时)")
    return out


# ============================================================ 端侧推算

def build_endpoint(P, verbose=True):
    """把四模块实测折算到 Cortex-A7/A53/A55。"""
    rows = []
    def add(module, ms_per_s, kernel, mem_mb, note):
        rows.append({"module": module, "measured_ms_per_second_of_data": ms_per_s,
                     "kernel_type": kernel, "measured_peak_mem_mb": mem_mb, "note": note})
    m1 = P.get("feature_extraction", {})
    if "measured_single_window" in m1:
        add("M1 特征提取", m1["ms_per_second_of_data"], "numpy",
            m1["measured_single_window"].get("mem_tracemalloc_peak_mb", 0.0),
            "104 维/1 s 窗（FFT/小波/谐波/V-I 几何）")
    m2 = P.get("event_detection", {}).get("detectors", {})
    if "mean_shift" in m2 and "measured" in m2["mean_shift"]:
        add("M2 事件检测", m2["mean_shift"]["ms_per_second_of_data"], "mixed",
            m2["mean_shift"]["measured"].get("mem_tracemalloc_peak_mb", 0.0),
            "滑窗均值差+CUSUM 自适应阈值（1 Hz 流）")
    m4 = P.get("disaggregation", {}).get("t4_power_based", {})
    if "measured" in m4:
        add("M4 电量分解", m4["ms_per_second_of_data"], "numpy",
            m4["measured"].get("mem_tracemalloc_peak_mb", 0.0),
            "事件驱动 ΔP 分摊（1 Hz 流，不含离线先验库）")
    m5 = P.get("end_to_end", {})
    if "measured_single_window" in m5:
        add("M1+M3 端到端", m5["ms_per_second_of_data"], "mixed",
            m5["measured_single_window"].get("mem_tracemalloc_peak_mb", 0.0),
            "特征提取 + softmax 识别（每 0.5 s 一次）")
    m3 = P.get("recognition", {}).get("models", {}).get("softmax", {})
    if m3:
        rows.append({"module": "M3 识别模型（softmax，单样本）",
                     "measured_ms_per_second_of_data": None,
                     "measured_ms_per_sample": m3.get("ms_per_sample"),
                     "n_params": m3.get("n_params"),
                     "disk_kb": m3.get("size", {}).get("disk_kb"),
                     "kernel_type": "numpy", "note": "104 维 -> 21 类"})
    table = {}
    for prof in ("cortex-a7", "cortex-a53", "cortex-a55"):
        prof_rows = []
        for row in rows:
            ms = row["measured_ms_per_second_of_data"]
            entry = {"module": row["module"], "kernel": row["kernel_type"]}
            if ms is not None:
                est = R.endpoint_estimate({"wall_ms_median": ms}, profile=prof,
                                          kernel=row["kernel_type"])
                entry.update({"est_ms_per_second_of_data": est["est_ms"],
                              "est_ms_per_second_conservative": est["est_ms_conservative"],
                              "est_ms_per_second_optimistic": est["est_ms_optimistic"],
                              "est_ms_per_hour": est["est_ms"] * 3600.0,
                              "est_cpu_utilization_pct_of_one_core":
                                  est["est_ms"] / 1000.0 * 100.0,
                              "ratio": est["ratio"]})
            else:
                row2 = {"wall_ms_median": row.get("measured_ms_per_sample") or 0.0}
                est = R.endpoint_estimate(row2, profile=prof, kernel=row["kernel_type"])
                entry.update({"est_ms_per_sample": est["est_ms"],
                              "est_ms_per_sample_conservative": est["est_ms_conservative"],
                              "est_us_per_sample_optimistic": est["est_ms_optimistic"] * 1000.0,
                              "ratio": est["ratio"]})
            entry["measured_peak_mem_mb"] = row.get("measured_peak_mem_mb")
            entry["note"] = row["note"]
            prof_rows.append(entry)
        table[prof] = {"profile": R.ARM_PROFILES[prof], "rows": prof_rows}
        if verbose:
            print(f"\n[端侧 {prof}] {R.ARM_PROFILES[prof]['desc']}")
            for e in prof_rows:
                if "est_ms_per_second_of_data" in e:
                    print(f"   {e['module']:<20} 实测 {e.get('measured_peak_mem_mb') or 0:>6.2f} MB  ->  "
                          f"{e['est_ms_per_second_of_data']:.3f} ms/s 数据"
                          f"  (≈{e['est_ms_per_hour']/1000:.1f} s CPU/小时) "
                          f"[×{e['ratio']:.0f}]")
                else:
                    print(f"   {e['module']:<20} -> {e.get('est_ms_per_sample', 0):.3f} ms/样本")
    return {"rows": rows, "profiles": table,
            "notes": R.CALIBRATION_NOTES,
            "assumptions": {
                "window": "1 s 特征窗 / 0.5 s 步长 -> 7200 窗/小时",
                "event_detection": "1 Hz 总线功率流，采样到决策的在线开销",
                "disaggregation": "1 Hz 流式事件分摊，先验库离线",
                "cpu_profiles": [R.ARM_PROFILES[p]["desc"] for p in
                                 ("cortex-a7", "cortex-a53", "cortex-a55")],
            }}


# ============================================================ 实时性预算

def realtime_budget(P, verbose=True):
    """把各模块折算到"每分钟数据"的总 CPU 占用，并判断是否满足 1 分钟实时。"""
    per_min = {}
    m1 = P.get("feature_extraction", {})
    if "measure_failed" not in m1 and "measured_single_window" in m1:
        # 每分钟 120 个 1 s 窗（0.5 s 步长）
        per_min["特征提取(稳态)"] = m1["measured_single_window"]["wall_ms_median"] * 120.0
    m1b = P.get("transient_features", {})
    if "measured_single_window" in m1b:
        # 暂态按事件触发：每分钟假设 4 次事件（多负载实测约 3~6 次/分钟）
        per_min["特征提取(暂态, 4 次/分钟)"] = m1b["measured_single_window"]["wall_ms_median"] * 4.0
    m2 = P.get("event_detection", {}).get("detectors", {}).get("mean_shift", {})
    if "measured" in m2:
        per_min["事件检测"] = m2["measured"]["wall_ms_median"] / max(
            P["event_detection"]["input"]["duration_s"], 1) * 60.0
    m3 = P.get("recognition", {}).get("models", {}).get("softmax", {})
    if m3:
        per_min["识别(softmax, 120 样本)"] = m3.get("ms_per_sample", 0.0) * 120.0
    m3m = P.get("recognition", {}).get("models", {}).get("t2_mlp", {})
    if m3m and "ms_per_sample" in m3m:
        per_min["识别(MLP, 120 样本)"] = m3m["ms_per_sample"] * 120.0
    m4 = P.get("disaggregation", {}).get("t4_power_based", {})
    if "measured" in m4:
        per_min["电量分解"] = m4["measured"]["wall_ms_median"] / max(
            P["disaggregation"]["input"]["duration_s"], 1) * 60.0
    m4n = P.get("disaggregation", {}).get("ref_nmf", {})
    if m4n and "measured" in m4n:
        per_min["电量分解(NMF 10s 窗×6)"] = m4n["measured"]["wall_ms_median"] * 6.0
    total = float(sum(per_min.values()))
    out = {"per_minute_ms": per_min, "total_ms_per_minute": total,
           "budget_ms": 60000.0,
           "cpu_utilization_pct_of_one_core": total / 60000.0 * 100.0,
           "headroom_x": 60000.0 / max(total, 1e-9),
           "realtime_ok": bool(total < 60000.0),
           "verdict": ("满足 1 分钟实时：每分钟数据的总处理耗时 "
                       f"{total:.1f} ms，仅需单核 {total/60000*100:.2f}% 算力，"
                       f"余量 {60000/max(total,1e-9):.0f}×"),
           "assumptions": ["稳态 1 s 窗 / 0.5 s 步长 -> 120 窗/分钟",
                           "暂态特征按事件触发，假设 4 次事件/分钟",
                           "识别对每个稳态窗执行 1 次（120 次/分钟）",
                           "分解按 1 Hz 流式处理",
                           "以上为本机（Xeon + Python/numpy）实测；端侧需乘 ARM 系数"]}
    if verbose:
        print("\n[实时性预算] 每分钟数据:")
        for k, v in per_min.items():
            print(f"   {k:<26} {v:8.2f} ms/min")
        print(f"   合计 {total:.2f} ms/min -> 单核算力占用 "
              f"{total/60000*100:.3f}%  ({out['verdict']})")
    return out


# ============================================================ 图

def make_figures(P, endpoint):
    figs = []
    # 1) 四模块 CPU 时间（ms/s 数据）
    rows = [r for r in endpoint["rows"] if r.get("measured_ms_per_second_of_data") is not None]
    vals = [max(r["measured_ms_per_second_of_data"], 1e-6) for r in rows]
    labs = [r["module"] for r in rows]
    figs.append(PL.save(PL.bar_plot(vals, labels=labs,
                                    title="四模块 CPU 时间（本机实测，ms/s 数据，对数感知见报告）",
                                    xlabel="ms/s", horizontal=True, size=(900, 380)),
                        os.path.join(FIG, "resource_cpu_per_second.png")))
    # 2) 峰值内存
    mems = [r.get("measured_peak_mem_mb") or 0.0 for r in rows]
    figs.append(PL.save(PL.bar_plot(user_safe(mems), labels=labs,
                                    title="四模块峰值内存（tracemalloc，MB）",
                                    xlabel="MB", horizontal=True, size=(900, 380)),
                        os.path.join(FIG, "resource_peak_memory.png")))
    # 3) 端侧推算（A7 vs A53 vs A55）
    series_labels = ("cortex-a7", "cortex-a53", "cortex-a55")
    ms_list = []
    modules = []
    for prof in series_labels:
        prs = [e for e in endpoint["profiles"][prof]["rows"]
               if "est_ms_per_second_of_data" in e]
        if not ms_list:
            modules = [e["module"] for e in prs]
        ms_list.append([max(e["est_ms_per_second_of_data"], 1e-9) for e in prs])
    imgs = []
    for prof, vals in zip(series_labels, ms_list):
        imgs.append(PL.bar_plot(vals, labels=modules,
                                title=f"端侧推算 {prof}（ms/s 数据）",
                                xlabel="ms/s", horizontal=True, size=(760, 360)))
    figs.append(PL.save(PL.grid(imgs, cols=1), os.path.join(FIG, "resource_endpoint.png")))
    # 4) 识别模型单样本时延
    models = P.get("recognition", {}).get("models", {})
    if models:
        names = list(models.keys())
        vals = [max(models[n].get("ms_per_sample", 1e-6), 1e-6) for n in names]
        figs.append(PL.save(PL.bar_plot(vals, labels=names,
                                        title="识别模型单样本推理时延（本机实测, ms）",
                                        xlabel="ms/sample", horizontal=True, size=(900, 380)),
                            os.path.join(FIG, "resource_model_latency.png")))
    # 5) 模型规模
    if models:
        names = list(models.keys())
        vals = [max(models[n].get("size", {}).get("disk_kb", 0.0), 1e-3) for n in names]
        figs.append(PL.save(PL.bar_plot(user_safe(vals), labels=names,
                                        title="识别模型存储大小（npz 落盘, KB）",
                                        xlabel="KB", horizontal=True, size=(900, 380)),
                            os.path.join(FIG, "resource_model_size.png")))
    return figs


def user_safe(vals):
    """柱状图不允许 0 高度，给一个极小值占位。"""
    return [max(float(v), 1e-9) for v in vals]


# ============================================================ 主流程

def main():
    t_all = time.perf_counter()
    print("=" * 78)
    print("s14: 资源占用评估（特征提取 / 事件检测 / 识别模型 / 电量分解）")
    print("=" * 78)
    hw = R.hw_info()
    print(f"[hw] CPU: {hw['cpu_model']}  {hw['cpu_count_logical']} 逻辑核")
    print(f"[hw] OS: {hw['os']}  Python {hw['python']}  numpy {hw['numpy']}  torch {hw.get('torch')}")
    print(f"[hw] 线程环境: {hw['threads_env']}")
    calib = R.calibrate_pc()
    print(f"[calib] numpy matmul GFLOPS: " +
          ", ".join(f"{k}={v:.1f}" for k, v in calib.items()))

    P = {}
    print("\n--- M1 特征提取（稳态）---")
    P["feature_extraction"] = measure_feature_extraction()
    print("\n--- M1b 特征提取（暂态）---")
    P["transient_features"] = measure_transient_features()
    print("\n--- M2 事件检测 ---")
    P["event_detection"] = measure_event_detection()
    print("\n--- M3 识别模型 ---")
    P["recognition"] = measure_recognition()
    print("\n--- M4 电量分解 ---")
    P["disaggregation"] = measure_disaggregation()
    print("\n--- M5 端到端 ---")
    P["end_to_end"] = measure_end_to_end()

    endpoint = build_endpoint(P)
    budget = realtime_budget(P)
    figs = make_figures(P, endpoint)

    out = {"meta": {"script": "s14_resource_profile.py",
                    "elapsed_s": time.perf_counter() - t_all,
                    "deploy_config": DEPLOY},
           "hw": hw, "pc_calibration": calib, "modules": P,
           "endpoint": endpoint, "realtime_budget": budget}
    R.save_json(out, OUT)
    R.save_json(out, os.path.join(C.METRIC_ROOT, "resource_profile.json"))
    print(f"\n[out] {C.rel(OUT)}")
    print(f"[out] {C.rel(os.path.join(C.METRIC_ROOT, 'resource_profile.json'))}")
    print(f"[out] 图 x{len(figs)} -> {C.rel(FIG)}")
    print(f"总用时 {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
