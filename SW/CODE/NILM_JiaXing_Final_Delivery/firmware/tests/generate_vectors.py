# -*- coding: utf-8 -*-
"""generate_vectors.py —— 生成软件在环（SIL）测试样本与 Python 参考真值。

生成目录：firmware/tests/data/
  steady_raw_clips/   58 个原始采集格式片段的 float64 二进制 V/I 缓冲（模拟采集 DMA 输入）
                      + manifest.csv（与 data/raw_format/manifest.csv 对应）
                      + reference_features.csv（Python phase_features 27 维参考：compact21+phase6）
  steady_features/    phase_test_all21.csv / phase_test_multiload.csv（结构化测试集 27 维特征，供 C 批量推理）
  events/             PM_1127_A/B 的 1Hz/5Hz 序列 CSV、4 口径真值、5 条路径 Python 参考事件 CSV
  edge/               边界/异常输入（零、直流、正弦、无功、谐波、短窗、噪声）
  vector_manifest.json 样本统计与 sha256

用法：python firmware/tests/generate_vectors.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FW_ROOT = os.path.dirname(HERE)
PKG_ROOT = os.path.dirname(FW_ROOT)
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)
if os.path.join(PKG_ROOT, "scripts") not in sys.path:
    sys.path.insert(0, os.path.join(PKG_ROOT, "scripts"))

from nilm_jx import config as C  # noqa: E402
from nilm_jx.features import steady as ST  # noqa: E402
from nilm_jx.features import compact as CP  # noqa: E402
from nilm_jx.io import loader as L  # noqa: E402
from nilm_jx.fusion import merge_detection_votes_robust, postprocess_events  # noqa: E402
from nilm_jx.preprocess import events as PE  # noqa: E402

DATA_DIR = os.path.join(HERE, "data")
RAW_ROOT = os.path.join(PKG_ROOT, "data", "raw_format")
MODEL_ROOT = os.path.join(PKG_ROOT, "outputs", "models")
DS_ROOT = os.path.join(PKG_ROOT, "datasets")
OPT_PARAMS = {
    "mean_shift": dict(win_s=[3, 5, 8], lag_s=2, k_sigma=4.0, abs_floor=8.0, min_gap_s=4.0),
    "transient": dict(hp_win_s=0.8, env_win_s=0.2, k_sigma=3.0, min_energy=1.0,
                      min_abs_w=2.0, min_gap_s=3.0),
    "cusum": dict(slack_w=2.0, h=2.0, min_dp_w=8.0, min_gap_s=2.0,
                  local_backtrack=True, lookback_s=15, wloc=2, ref_win_post=3, hold_s=4),
}
SESSIONS = ["PM_1127_A", "PM_1127_B"]
NILM_FEATURES = len(CP.PHASE_FEATURE_NAMES)
V_SCALE = 1024.0 / 32767.0
I_SCALE = 64.0 / 32767.0
P_SCALE = 0.5


def q_half_away(x, scale):
    """与 C llround(x/scale) 一致的四舍五入（半值远离 0），输出 int16 范围裁剪后的反量化 float64。"""
    x = np.asarray(x, dtype=np.float64)
    q = np.where(x >= 0, np.floor(x / scale + 0.5), np.ceil(x / scale - 0.5))
    q = np.clip(q, -32768, 32767)
    return q, q * scale


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gen_steady_raw_clips():
    out = os.path.join(DATA_DIR, "steady_raw_clips")
    os.makedirs(out, exist_ok=True)
    src_manifest = os.path.join(RAW_ROOT, "manifest.csv")
    rows, ref_rows = [], []
    with open(src_manifest, encoding="utf-8-sig", newline="") as fh:
        src_rows = list(csv.DictReader(fh))
    for i, r in enumerate(src_rows):
        clip = os.path.join(RAW_ROOT, r["clip_file"].replace("\\", "/"))
        with np.load(clip, allow_pickle=False) as z:
            vks = sorted([k for k in z.keys() if k.startswith("MCB") and k.endswith("_V")])
            vk = vks[0]
            ik = vk[:-1] + "I"
            v = np.asarray(z[vk], dtype=np.float64)
            cur = np.asarray(z[ik], dtype=np.float64)
        stem = "clip_%03d_ch%s" % (i + 1, r["branch"])
        vp = os.path.join(out, stem + "_v.bin")
        ip = os.path.join(out, stem + "_i.bin")
        v.astype("<f8").tofile(vp)
        cur.astype("<f8").tofile(ip)
        # 与 C 端相同量化（int16 + 定点满量程），Python 参考在反量化值上计算 27 维紧凑+相位特征
        _, vq = q_half_away(v, V_SCALE)
        _, iq = q_half_away(cur, I_SCALE)
        feat = CP.phase_features(vq, iq, fs=C.FS)
        vals = [feat[k] for k in range(NILM_FEATURES)]
        row = {
            "clip_stem": stem, "source_clip": r["clip_file"], "dataset": r["dataset"],
            "split": r["split"], "sample_id": r["sample_id"], "true_class": r["true_class"],
            "source": r["source"], "session": r["session"], "branch": r["branch"],
            "n_samples": int(v.size), "v_scale": "%.17g" % V_SCALE, "i_scale": "%.17g" % I_SCALE,
            "v_bin": stem + "_v.bin", "i_bin": stem + "_i.bin",
            "v_bin_sha256": sha256_file(vp), "i_bin_sha256": sha256_file(ip),
        }
        rows.append(row)
        ref = {"clip_stem": stem, "true_class": r["true_class"]}
        for nm, val in zip(CP.PHASE_FEATURE_NAMES, vals):
            ref[nm] = "%.17g" % float(val)
        ref_rows.append(ref)
    with open(os.path.join(out, "manifest.csv"), "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(out, "reference_features.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ref_rows[0].keys()))
        w.writeheader(); w.writerows(ref_rows)
    print(f"[vectors] steady_raw_clips: {len(rows)} clips ({len(rows)*2} bin buffers)")
    return rows


def gen_steady_feature_tests():
    out = os.path.join(DATA_DIR, "steady_features")
    os.makedirs(out, exist_ok=True)
    meta = {}
    for name in ("steady_all21", "steady_multiload"):
        z = np.load(os.path.join(DS_ROOT, name, "dataset.npz"), allow_pickle=True)
        X = np.asarray(z["X"], float)
        y = np.asarray(z["y"]).astype(str)
        ids = np.asarray(z["ids"]).astype(str)
        split = np.asarray(z["split"]).astype(str)
        fn = [str(s) for s in z["feat_names"].tolist()]
        te = np.where(split == "test")[0]
        fn_csv = f"test_{name.replace('steady_', '')}.csv"
        path = os.path.join(out, fn_csv)
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["sample_id", "true_class"] + fn)
            for i in te:
                w.writerow([ids[i], y[i]] + ["%.17g" % float(v) for v in X[i]])
        meta[name] = {"csv": fn_csv, "n_test": int(te.size),
                      "n_classes_test": int(len(set(y[te].tolist()))),
                      "sha256": sha256_file(path)}
        print(f"[vectors] steady_features/{fn_csv}: n={te.size} classes={meta[name]['n_classes_test']}")
    # 27 维含谐波相位测试集 CSV（边端静态 C 推理输入：compact16+phase20 守门/备选）
    for tag, name in (("all21", "steady_all21_phase27"), ("multiload", "steady_multiload_phase27")):
        z = np.load(os.path.join(DS_ROOT, name, "dataset.npz"), allow_pickle=True)
        X = np.asarray(z["X"], float); y = np.asarray(z["y"]).astype(str)
        ids = np.asarray(z["ids"]).astype(str); split = np.asarray(z["split"]).astype(str)
        fn = [str(s) for s in z["feat_names"].tolist()]
        te = np.where(split == "test")[0]
        fn_csv = f"phase_test_{tag}.csv"
        path = os.path.join(out, fn_csv)
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["sample_id", "true_class"] + fn)
            for i in te:
                w.writerow([ids[i], y[i]] + ["%.17g" % float(v) for v in X[i]])
        meta[name] = {"csv": fn_csv, "n_test": int(te.size),
                      "n_classes_test": int(len(set(y[te].tolist()))),
                      "sha256": sha256_file(path), "n_features": int(X.shape[1])}
        print(f"[vectors] steady_features/{fn_csv}: n={te.size} dim={X.shape[1]} classes={meta[name]['n_classes_test']}")
    return meta


def gen_events():
    out = os.path.join(DATA_DIR, "events")
    os.makedirs(out, exist_ok=True)
    meta = {}
    for sid in SESSIONS:
        ser_raw = L.get_power_series(sid, verbose=False)
        t = np.asarray(ser_raw["t"], float)
        p = np.asarray(ser_raw["p_bus"], float)
        tf = np.asarray(ser_raw["t_fine"], float)
        pf = np.asarray(ser_raw["p_bus_fine"], float)
        Pb = np.asarray(ser_raw["p"], float)
        s1 = os.path.join(out, f"{sid}_1hz.csv")
        s5 = os.path.join(out, f"{sid}_5hz.csv")
        with open(s1, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh); w.writerow(["t", "p_bus"])
            for a, b in zip(t, p): w.writerow(["%.17g" % float(a), "%.17g" % float(b)])
        with open(s5, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh); w.writerow(["t_fine", "p_bus_fine"])
            for a, b in zip(tf, pf): w.writerow(["%.17g" % float(a), "%.17g" % float(b)])
        series_raw = {"t": t, "p_bus": p, "t_fine": tf, "p_bus_fine": pf, "p": Pb}
        # 边端静态 C 同口径参考：功率 0.5W int16 量化 + 均匀时间栅格（t0+k*1s / t0+k*0.2s）
        _, p_q = q_half_away(p, P_SCALE)
        _, pf_q = q_half_away(pf, P_SCALE)
        series = {"t": t[0] + np.arange(t.size) * 1.0, "p_bus": p_q,
                  "t_fine": tf[0] + np.arange(tf.size) * 0.2, "p_bus_fine": pf_q, "p": Pb}
        # 参考检测器（在上述边端量化/时基口径上）
        ev = {}
        for nm, cls in (("mean_shift", PE.MeanShiftDetector), ("cusum", PE.CusumDetector),
                        ("transient", PE.TransientEnergyDetector)):
            ev[nm] = cls(**OPT_PARAMS[nm]).detect(series)
        # 参考融合/后处理
        raw2 = merge_detection_votes_robust(
            [[(float(e.t), float(e.dp)) for e in ev["mean_shift"]],
             [(float(e.t), float(e.dp)) for e in ev["transient"]]],
            tol_s=4.0, min_votes=2, prefer_index=0, sign_consistent=True, ratio_min=0.05)
        raw3 = merge_detection_votes_robust(
            [[(float(e.t), float(e.dp)) for e in ev["mean_shift"]],
             [(float(e.t), float(e.dp)) for e in ev["cusum"]],
             [(float(e.t), float(e.dp)) for e in ev["transient"]]],
            tol_s=6.0, min_votes=3, prefer_index=0, sign_consistent=True, ratio_min=0.05)
        vote2 = postprocess_events(raw2, series, min_abs_dp=20.0, nms_gap_s=5.0,
                                   step_min_w=20.0, step_alpha=0.0, sign_check=True)
        vote3 = postprocess_events(raw3, series, min_abs_dp=20.0, nms_gap_s=5.0,
                                   step_min_w=20.0, step_alpha=0.0, sign_check=True)
        tables = {
            "ms": [(float(e.t), float(e.dp), float(e.stat), float(e.confidence), "mean_shift")
                   for e in ev["mean_shift"]],
            "cusum": [(float(e.t), float(e.dp), float(e.stat), float(e.confidence), "cusum")
                      for e in ev["cusum"]],
            "transient": [(float(e.t), float(e.dp), float(e.stat), float(e.confidence), "transient")
                          for e in ev["transient"]],
            "vote2": [(float(a), float(b), 0.0, 0.0, "vote2") for a, b in vote2],
            "vote3": [(float(a), float(b), 0.0, 0.0, "vote3") for a, b in vote3],
        }
        for mode, rows in tables.items():
            with open(os.path.join(out, f"expected_{sid}_{mode}.csv"), "w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["idx", "detector", "t", "dp", "stat", "confidence"])
                for i, r in enumerate(rows):
                    w.writerow([i, r[4], "%.17g" % r[0], "%.17g" % r[1], "%.17g" % r[2], "%.17g" % r[3]])
        # 真值（standard gap10 / expanded gap5），供 SIL 计算检出率/误检率
        import s42_event_opt as S42
        for gap, tag in ((10, "standard"), (5, "expanded")):
            truth = S42.make_truth(t, Pb, gap)  # 真值仍基于原始传感器时刻/支路功率（未量化）
            with open(os.path.join(out, f"truth_{sid}_{tag}.csv"), "w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh); w.writerow(["t", "dp"])
                for a, b in truth: w.writerow(["%.17g" % float(a), "%.17g" % float(b)])
        meta[sid] = {"n_1hz": int(t.size), "n_5hz": int(tf.size),
                     "counts": {k: len(v) for k, v in tables.items()},
                     "reference_protocol": "p int16 0.5W/LSB quantized; uniform time t0+k*1.0 / t0+k*0.2"}
        print(f"[vectors] events/{sid}: {meta[sid]['counts']}  truth={len(S42.make_truth(t, Pb, 10))}/{len(S42.make_truth(t, Pb, 5))}")
    return meta


def gen_edges():
    out = os.path.join(DATA_DIR, "edge")
    os.makedirs(out, exist_ok=True)
    n = C.FS
    t = np.arange(n, dtype=np.float64) / C.FS
    w = 2 * np.pi * 50.0 * t
    cases = []
    def add(name, v, i, note):
        pv = os.path.join(out, name + "_v.bin"); pi = os.path.join(out, name + "_i.bin")
        np.asarray(v, dtype="<f8").tofile(pv); np.asarray(i, dtype="<f8").tofile(pi)
        cases.append({"name": name, "n": int(len(v)), "note": note,
                      "v_bin": name + "_v.bin", "i_bin": name + "_i.bin"})
    add("edge_zero", np.zeros(n), np.zeros(n), "全零输入，验证无 NaN/Inf")
    add("edge_dc", np.zeros(n), np.full(n, 5.0), "恒定直流，电压为 0")
    add("edge_sine_inphase", 325 * np.sin(w), 2.0 * np.sin(w), "同相纯阻性，pf≈1")
    add("edge_sine_quad", 325 * np.sin(w), 2.0 * np.sin(w + np.pi / 2), "正交电流，pf≈0")
    add("edge_harm3", 325 * np.sin(w), 2.0 * (np.sin(w) + 0.30 * np.sin(3 * w + 0.3)),
        "30% 三次谐波，h3_ratio≈0.30")
    add("edge_short", 325 * np.sin(w[:100]), 2.0 * np.sin(w[:100]), "短窗 100 点，不足 1s")
    rng = np.random.default_rng(2026)
    add("edge_noise", 230 * rng.standard_normal(n), 2.0 * rng.standard_normal(n), "随机噪声，仅验证有限值")
    with open(os.path.join(out, "cases.csv"), "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cases[0].keys()))
        w.writeheader(); w.writerows(cases)
    print(f"[vectors] edge: {len(cases)} cases")
    return cases


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    print("=" * 80)
    print("generate_vectors: SIL 测试样本与 Python 参考结果")
    print("=" * 80)
    clips = gen_steady_raw_clips()
    feats = gen_steady_feature_tests()
    events = gen_events()
    edges = gen_edges()
    manifest = {
        "generated_by": "firmware/tests/generate_vectors.py",
        "datasets": {
            "steady_raw_clips": len(clips),
            "steady_feature_test_all21": feats["steady_all21"],
            "steady_feature_test_multiload": feats["steady_multiload"],
            "steady_feature_phase27_all21": feats["steady_all21_phase27"],
            "steady_feature_phase27_multiload": feats["steady_multiload_phase27"],
            "event_sessions": events,
            "edge_cases": len(edges),
        },
        "feature_count": len(ST.FEATURE_NAMES),
        "compact_feature_count": len(CP.COMPACT_FEATURE_NAMES),
        "compact_feature_names": list(CP.COMPACT_FEATURE_NAMES),
        "phase_feature_count": len(CP.PHASE_FEATURE_NAMES),
        "phase_feature_names": list(CP.PHASE_FEATURE_NAMES),
        "v_scale": V_SCALE, "i_scale": I_SCALE, "p_scale": P_SCALE,
        "event_opt_params": OPT_PARAMS,
    }
    with open(os.path.join(DATA_DIR, "vector_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    print("[vectors] done ->", os.path.join(DATA_DIR, "vector_manifest.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
