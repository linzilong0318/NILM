# -*- coding: utf-8 -*-
"""s05：构造事件窗 + 提取暂态特征库 / 稳态特征库（T3）。

样本来源（两路，互补）
--------------------
A. 单负载切分片段 25 个（config.SINGLE_LOAD_DIR）：自动检测开/关与状态切换事件。
B. 多负载原始会话中**已对齐事件真值表**（outputs/events/truth_events_aligned.csv）：
   matched==1 的 113 条事件，取该事件所属支路 cid 的原始通道波形，
   在 t_event ± 4 s 内重新定位阶跃点。→ 跨会话、跨批次，可作为无偏泛化检验集。

产物
----
outputs/cache/t3/transient_windows.npz     事件窗原始波形 float32 (n_ev, 22400)
outputs/cache/t3/transient_samples.npz     样本清单（来源/类/时刻/ΔP/方向/是否补零…）
outputs/cache/t3/cycle_power.npz           各片段逐周期功率序列（状态序列分析用）
outputs/features/transient/transient_feats.npz  X_trans(48) / X_steady(24) / VI 几何
outputs/metrics/transient_features_meta.json   计数与真实耗时统计

运行：python -X utf8 scripts/s05_transient_features.py
"""
from __future__ import annotations

import os
import sys
import json
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C
from nilm_jx.io import loader as L
from nilm_jx.features import transient as TF
from nilm_jx.features import vi_traj as VT

OUT_CACHE = os.path.join(C.CACHE_ROOT, "t3")
OUT_FEAT = os.path.join(C.OUTPUT_ROOT, "features", "transient")
OUT_METRIC = os.path.join(C.METRIC_ROOT)
for d in (OUT_CACHE, OUT_FEAT, OUT_METRIC):
    os.makedirs(d, exist_ok=True)

ALIGNED_CSV = os.path.join(C.OUTPUT_ROOT, "events", "truth_events_aligned.csv")

# 统一到 config 的类别体系
CLS_NORM = {
    "洗衣机+水泵": "洗衣机", "洗衣机/水泵": "洗衣机", "洗衣机": "洗衣机",
    "台式机+显示器": "台式机", "台式机": "台式机",
    "PD20": "PD20", "路由器": "路由器",
}
MAX_CLS_PER_SEG = 12          # 单片段进入分类子集的事件上限（抑制洗衣机这类高频循环段）
MIN_DP = 10.0                 # 进入分类子集的 |ΔP| 门限（W）


def _even_pick(items, k):
    """按时间顺序均匀挑 k 个（保留首尾），避免只取大阶跃造成偏置。"""
    n = len(items)
    if n <= k:
        return list(range(n))
    idx = np.unique(np.round(np.linspace(0, n - 1, k)).astype(int))
    return idx.tolist()


# ================================================================ A. 单负载片段
def collect_single(rows, V, I, cycle_store):
    segs = L.list_single_load_segments()
    print(f"[A] 单负载片段 {len(segs)} 个")
    for si, s in enumerate(segs):
        t0 = time.perf_counter()
        d = TF.scan_segment(s["path"], s["channel"])
        t_scan = time.perf_counter() - t0
        ev, info = TF.detect_steps(d["p"])
        cycle_store[f"single:{s['label']}"] = d["p"].astype(np.float32)
        if not ev:
            print(f"  [{si+1:2d}] {s['label']:12s} 无事件 (scan {t_scan:.1f}s)")
            continue
        with np.load(s["path"], allow_pickle=True) as z:
            v = z[f"MCB{d['channel']}_V"]
            i = z[f"MCB{d['channel']}_I"]
            loc = []
            for k, dp in ev:
                w = TF.extract_window(v, i, k)
                if w is None:
                    continue
                loc.append((k, dp, w))
        picks = set(_even_pick(range(len(loc)), MAX_CLS_PER_SEG))
        n_found = len(loc)
        for j, (k, dp, w) in enumerate(loc):
            V.append(w[0])
            I.append(w[1])
            rows.append(dict(source="single", sess=s["label"], stem=s["label"],
                             cid=int(d["channel"]), label=CLS_NORM.get(s["cls"], s["cls"]),
                             group=C.CLASS_GROUP.get(s["cls"], "其他"),
                             label_raw=s["label"], t_event=float(d["t"][k]),
                             dp=float(dp), is_on=int(dp > 0), padded=int(w[2]),
                             cyc=int(k), n_seg_events=n_found,
                             use_cls=int(j in picks and abs(dp) >= MIN_DP),
                             scan_s=round(t_scan, 2)))
        print(f"  [{si+1:2d}] {s['label']:12s} 事件 {n_found:3d} 入分类子集 "
              f"{sum(1 for j in picks if abs(loc[j][1]) >= MIN_DP)}  scan={t_scan:.1f}s")


# ================================================================ B. 多负载已对齐真值事件
def _read_branch_slice(sid, cid, t_c, half=4.0):
    sess = L.discover_session(sid)
    ts_all, v_all, i_all = [], [], []
    for idx in sess.locate(t_c - half, t_c + half):
        f = sess.files[idx]
        with np.load(f["path"], allow_pickle=True) as z:
            vk, ik = f"MCB{cid}_V", f"MCB{cid}_I"
            if vk not in z.keys() or ik not in z.keys():
                continue
            ts = z["timestamp"]
            m = (ts >= t_c - half) & (ts <= t_c + half)
            if not m.any():
                continue
            ts_all.append(ts[m])
            v_all.append(z[vk][m])
            i_all.append(z[ik][m])
    if not ts_all:
        return None
    t = np.concatenate(ts_all)
    v = np.concatenate(v_all)
    i = np.concatenate(i_all)
    o = np.argsort(t, kind="stable")
    t, v, i = t[o], v[o], i[o]
    keep = np.concatenate(([True], np.diff(t) > 1e-6))
    return t[keep], v[keep], i[keep]


def collect_multi(rows, V, I, cycle_store):
    if not os.path.exists(ALIGNED_CSV):
        print(f"[B] 未找到 {ALIGNED_CSV}，跳过")
        return
    import csv
    with open(ALIGNED_CSV, encoding="utf-8-sig") as fh:
        recs = list(csv.DictReader(fh))
    recs = [r for r in recs if str(r.get("matched", "0")).strip() == "1"]
    print(f"[B] 已对齐事件 {len(recs)} 条")
    ok = 0
    for rec in recs:
        sid = rec["session"]
        try:
            cid = int(float(rec["cid"]))
            t_ev = float(rec["t_event"])
        except (TypeError, ValueError):
            continue
        sl = _read_branch_slice(sid, cid, t_ev, half=4.0)
        if sl is None or sl[0].size < TF.SPC * 60:
            continue
        t, v, i = sl
        p, ir, vr = TF.cycle_stats(v, i)
        cycle_store.setdefault(f"multi:{sid}:ch{cid}", p.astype(np.float32))
        # 在 t_event 附近（±1 s）找最大 1 周期功率跳变
        tcyc = t[:: TF.SPC][: p.size]
        j = int(np.argmin(np.abs(tcyc - t_ev)))
        lo = max(3, j - 50)
        hi = min(p.size - 1, j + 50)
        if hi <= lo + 2:
            continue
        seg = np.abs(np.diff(TF.moving_median(p, 5)[lo:hi + 1]))
        k0 = lo + int(np.argmax(seg))
        k, dp = TF._refine_idx(TF.moving_median(p, 5), k0, half=12)
        if k < TF.PRE_CYC or k + 60 > p.size:
            continue
        w = TF.extract_window(v, i, k)
        if w is None:
            continue
        cls = CLS_NORM.get(rec["cls"].strip(), rec["cls"].strip())
        V.append(w[0])
        I.append(w[1])
        rows.append(dict(source="multi", sess=sid, stem=f"{sid}:ch{cid}", cid=int(cid),
                         label=cls, group=C.CLASS_GROUP.get(cls, "其他"),
                         label_raw=rec.get("device", ""), t_event=float(t_ev),
                         dp=float(dp), is_on=int(dp > 0), padded=int(w[2]),
                         cyc=int(k), n_seg_events=0,
                         use_cls=int(abs(dp) >= MIN_DP), scan_s=0.0))
        ok += 1
    print(f"[B] 成功取窗 {ok} 条")


# ================================================================ 主流程
def main():
    t_start = time.perf_counter()
    rows, V, I = [], [], []
    cycle_store = {}
    collect_single(rows, V, I, cycle_store)
    collect_multi(rows, V, I, cycle_store)
    n = len(rows)
    print(f"事件窗合计 {n} 条（单负载 {sum(1 for r in rows if r['source']=='single')} / "
          f"多负载 {sum(1 for r in rows if r['source']=='multi')}）")

    Vw = np.stack(V).astype(np.float32)
    Iw = np.stack(I).astype(np.float32)
    t_rel = (np.arange(TF.WIN_SAMP) - TF.EV_OFF) / TF.FS
    np.savez(os.path.join(OUT_CACHE, "transient_windows.npz"),
             v=Vw, i=Iw, t_rel=t_rel.astype(np.float32))
    print(f"  -> transient_windows.npz {Vw.shape} {Vw.nbytes/1e6:.1f} MB")

    fields = ["source", "sess", "stem", "cid", "label", "group", "label_raw",
              "t_event", "dp", "is_on", "padded", "cyc", "n_seg_events", "use_cls", "scan_s"]
    meta = {k: np.array([r[k] for r in rows]) for k in fields}
    np.savez(os.path.join(OUT_CACHE, "transient_samples.npz"), **meta)

    np.savez_compressed(os.path.join(OUT_CACHE, "cycle_power.npz"), **cycle_store)
    print(f"  -> cycle_power.npz {len(cycle_store)} 个片段")

    # ---------------- 特征矩阵
    Xt, Xs, Xv_t, Xv_s, Xvmdl = [], [], [], [], []
    t_feat = []
    for j in range(n):
        v = Vw[j].astype(np.float64)
        i = Iw[j].astype(np.float64)
        t0 = time.perf_counter()
        ft = TF.transient_scalars(v, i)
        g_t = VT.vi_geometry_ext(i, v, TF.EV_OFF, TF.EV_OFF + 3 * TF.SPC)
        g_s = VT.vi_geometry_ext(i, v, TF.WIN_SAMP - 5 * TF.SPC, TF.WIN_SAMP)
        fs = TF.steady_vector_from_window(v, i)
        img_s, aux = VT.vi_image_steady(i, v, n_cycles=5, grid=64)
        t_feat.append((time.perf_counter() - t0) * 1000.0)
        vec_t = np.array([ft[k] for k in TF.TRANS_NAMES] + [g_t[k] for k in VT.VI_NAMES])
        Xt.append(vec_t)
        Xs.append(fs)
        Xv_t.append([g_t[k] for k in VT.VI_NAMES])
        Xv_s.append([g_s[k] for k in VT.VI_NAMES])
        Xvmdl.append([aux["log_P"], aux["log_Irms"], aux["pf"]])
        if (j + 1) % 50 == 0:
            print(f"    特征 {j+1}/{n}")
    Xt = np.vstack(Xt)
    Xs = np.vstack(Xs)
    names_t = list(TF.TRANS_NAMES) + ["t" + k for k in VT.VI_NAMES]
    names_s = list(TF.STEADY_NAMES)
    names_vi = ["t" + k for k in VT.VI_NAMES]
    names_vi_s = ["s" + k for k in VT.VI_NAMES]
    np.savez_compressed(os.path.join(OUT_FEAT, "transient_feats.npz"),
                        X_trans=Xt.astype(np.float32), X_steady=Xs.astype(np.float32),
                        names_trans=np.array(names_t), names_steady=np.array(names_s),
                        label=meta["label"], source=meta["source"],
                        stem=meta["stem"], use_cls=meta["use_cls"])
    np.savez_compressed(os.path.join(OUT_FEAT, "vi_geometry.npz"),
                        X_vi_trans=np.array(Xv_t, np.float32),
                        X_vi_steady=np.array(Xv_s, np.float32),
                        X_vi_aux=np.array(Xvmdl, np.float32),
                        names_vi_trans=np.array(names_vi),
                        names_vi_steady=np.array(names_vi_s),
                        names_aux=np.array(["log_P", "log_Irms", "pf"]))
    print(f"  -> transient_feats.npz  X_trans{Xt.shape} X_steady{Xs.shape}")

    # ---------------- 统计与耗时
    labs = meta["label"]
    cls_cnt = {str(k): int(v) for k, v in zip(*np.unique(labs, return_counts=True))}
    cls_cnt_cls = {str(k): int(v) for k, v in
                   zip(*np.unique(labs[meta["use_cls"] == 1], return_counts=True))}
    tf_arr = np.asarray(t_feat)
    meta_json = {
        "n_events": int(n),
        "n_single": int((meta["source"] == "single").sum()),
        "n_multi": int((meta["source"] == "multi").sum()),
        "n_use_cls": int((meta["use_cls"] == 1).sum()),
        "n_classes": int(len(cls_cnt)),
        "class_counts_all": cls_cnt,
        "class_counts_cls": cls_cnt_cls,
        "n_padded": int((meta["padded"] == 1).sum()),
        "dim_trans": int(Xt.shape[1]),
        "dim_steady": int(Xs.shape[1]),
        "dim_trans_scalar": len(TF.TRANS_NAMES),
        "dim_vi_geom": len(VT.VI_NAMES),
        "feature_names_trans": names_t,
        "feature_names_steady": names_s,
        "timing_ms": {
            "feat_extract_per_sample_mean": round(float(tf_arr.mean()), 2),
            "feat_extract_per_sample_p50": round(float(np.percentile(tf_arr, 50)), 2),
            "feat_extract_per_sample_p95": round(float(np.percentile(tf_arr, 95)), 2),
        },
        "total_wall_s": round(time.perf_counter() - t_start, 1),
        "note": "时间量为 ms；幅值量多为相对稳态的无量纲比；仅 log_abs_dp 为绝对量（消融用）",
    }
    with open(os.path.join(OUT_METRIC, "transient_features_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta_json, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: meta_json[k] for k in
                      ("n_events", "n_use_cls", "n_classes", "timing_ms", "total_wall_s")},
                     ensure_ascii=False, indent=1))
    print("完成")


if __name__ == "__main__":
    main()
