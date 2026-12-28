# -*- coding: utf-8 -*-
"""s06：V-I 轨迹二维化（64×64 归一化灰度图）+ 几何特征 + 轻量 2D-CNN（T3）。

三件事
------
1) 把 V-I 轨迹栅格化成 64×64 归一化灰度图：
     x = i / I_rms,  y = v / V_rms,  坐标范围 ±3.2 单位（覆盖绝大多数负荷）
   - 稳态图：取事件后 2.5~3.0 s 的 5 个整周期（V-I 轨迹闭合，是「形状」信息）
   - 暂态图：取事件后 0~1.5 个周期的**未收敛轨迹**（开环 + 回环，是「过程」信息）
   直方图计数取 log1p 后按最大值归一化，对幅值不敏感、对形状敏感。
2) V-I 几何特征 13 维（面积=功率因数、长短轴、闭口面积、回访率、交叉数、曲率、
   Hoyer 稀疏度、DoC 散度、周长、对称性），与暂态标量 35 维相加成 48 维。
3) 轻量 2D-CNN（3 conv + FC）在 V-I 图上训练，报准确率 / 参数量 / MACs / 单样本时延。

产物
----
outputs/features/transient/vi_steady.npy   (n, 64, 64) float32
outputs/features/transient/vi_trans.npy    (n, 64, 64) float32
outputs/features/transient/vi_geometry.npz
outputs/metrics/transient_vi_cnn.json
outputs/figures/t3/t3_vi_grid.png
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
from nilm_jx.features import vi_traj as VT
from nilm_jx.models import transient_prefilter as PF
from nilm_jx.models import cascade as CAS
from nilm_jx.models import cnn2d as CN
from nilm_jx.evaluate import metrics as M
from nilm_jx.utils import plot as PL

OUT_CACHE = os.path.join(C.CACHE_ROOT, "t3")
OUT_FEAT = os.path.join(C.OUTPUT_ROOT, "features", "transient")
OUT_METRIC = C.METRIC_ROOT
FIG = os.path.join(C.FIG_ROOT, "t3")
for _d in (OUT_METRIC, FIG, OUT_FEAT):
    os.makedirs(_d, exist_ok=True)

GRID = 64
K_FOLD, REPEATS = 5, 3
LR_KW = dict(l2=3e-2, epochs=400, class_weight=False)


def build_images():
    p_gs = os.path.join(OUT_FEAT, "vi_steady.npy")
    p_gt = os.path.join(OUT_FEAT, "vi_trans.npy")
    p_ax = os.path.join(OUT_FEAT, "vi_aux.npz")
    if os.path.exists(p_gs) and os.path.exists(p_gt) and os.path.exists(p_ax):
        return np.load(p_gs), np.load(p_gt)
    wz = np.load(os.path.join(OUT_CACHE, "transient_windows.npz"))
    V, I = wz["v"], wz["i"]
    n = V.shape[0]
    gs = np.zeros((n, GRID, GRID), np.float32)
    gt = np.zeros((n, GRID, GRID), np.float32)
    aux = np.zeros((n, 3), np.float32)
    t0 = time.perf_counter()
    for j in range(n):
        v = V[j].astype(np.float64)
        i = I[j].astype(np.float64)
        gs[j] = VT.vi_image_steady(i, v, n_cycles=5, grid=GRID)[0]
        img, ad = VT.vi_image(i, v, grid=GRID)
        gt[j] = img
        aux[j] = [ad["log_P"], ad["log_Irms"], ad["pf"]]
    np.save(p_gs, gs)
    np.save(p_gt, gt)
    np.savez_compressed(p_ax, aux=aux)
    print(f"  V-I 图生成 {n} 张，用时 {time.perf_counter()-t0:.1f}s")
    return gs, gt


def cv_cnn(gs, y, n_cls, aux=None, repeats=REPEATS, epochs=80):
    accs, f1s, oof_all = [], [], []
    y = np.asarray(y, int)
    n_aux = aux.shape[1] if aux is not None else 0
    for r in range(repeats):
        folds = PF.stratified_folds(y, K_FOLD, seed=100 + r)
        oof = np.zeros((y.size, n_cls))
        for fi, (tr, te) in enumerate(folds):
            itr, iva = PF.stratified_folds(y[tr], 5, seed=r * 7 + fi)[0]
            m = CN.CNN2D(n_cls, GRID, n_aux, seed=r * 13 + fi, epochs=epochs,
                         bs=int(min(16, max(4, tr.size // 3))))
            A = aux if aux is not None else np.zeros((y.size, 0))
            m.fit(gs[tr][itr], A[tr][itr], y[tr][itr],
                  val=(gs[tr][iva], A[tr][iva], y[tr][iva]))
            oof[te] = m.predict_proba(gs[te], A[te])
        oof_all.append(oof)
        accs.append(float((oof.argmax(axis=1) == y).mean()))
        f1s.append(M.macro_f1(y, oof.argmax(axis=1)))
    return np.array(oof_all), {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
                               "macro_f1_mean": float(np.mean(f1s))}


def montage(gs, gt, labels, classes, path, tile=96, ncol=6):
    from PIL import Image, ImageDraw
    sel = []
    for c in classes[:ncol]:
        w = np.where(labels == c)[0]
        if w.size:
            sel.append(int(w[0]))
    W = max(len(sel) * tile, 60)
    H = 2 * tile + 40
    canvas = Image.new("L", (W, H), 255)
    for k, j in enumerate(sel):
        for r, arr in enumerate((gs[j], gt[j])):
            a = np.clip(arr * 255, 0, 255).astype(np.uint8)
            im = Image.fromarray(a).resize((tile - 6, tile - 6))
            canvas.paste(im, (k * tile + 3, r * tile + 3))
    im = canvas.convert("RGB")
    dr = ImageDraw.Draw(im)
    for k, j in enumerate(sel):
        dr.text((k * tile + 4, 2 * tile + 6), str(labels[j]), fill=(0, 0, 0))
    dr.text((3, 2 * tile + 24), "top: steady V-I (closed)   bottom: transient V-I (open loop)",
            fill=(0, 0, 0))
    im.save(path)
    return path


def main():
    T0 = time.perf_counter()
    d = CAS.load_dataset()
    gs, gt = build_images()
    print(f"V-I 图：steady {gs.shape} trans {gt.shape}")
    wz = np.load(os.path.join(OUT_CACHE, "transient_windows.npz"))
    V, I = wz["v"], wz["i"]
    names_vi = list(VT.VI_NAMES)
    Xg_t = np.zeros((V.shape[0], len(names_vi)), np.float32)
    Xg_s = np.zeros((V.shape[0], len(names_vi)), np.float32)
    t_g0 = time.perf_counter()
    for j in range(V.shape[0]):
        v = V[j].astype(np.float64)
        i = I[j].astype(np.float64)
        g = VT.vi_geometry_ext(i, v, TF.EV_OFF, TF.EV_OFF + 3 * TF.SPC)
        Xg_t[j] = [g[k] for k in names_vi]
        g2 = VT.vi_geometry_ext(i, v, TF.WIN_SAMP - 5 * TF.SPC, TF.WIN_SAMP)
        Xg_s[j] = [g2[k] for k in names_vi]
    t_geo_all = (time.perf_counter() - t_g0) / max(V.shape[0], 1)
    np.savez_compressed(os.path.join(OUT_FEAT, "vi_geometry.npz"),
                        X_vi_trans=Xg_t, X_vi_steady=Xg_s,
                        names=np.array(["t" + k for k in names_vi]))
    print(f"  几何特征 {Xg_t.shape} {Xg_s.shape}，{t_geo_all*1000:.2f} ms/样本")

    aux_all = build_images() and np.load(os.path.join(OUT_FEAT, "vi_aux.npz"))["aux"]

    results = {}
    for scope, mc in (("on", 4), ("all", 5)):
        task = CAS.build_task(d, scope, mc, "transient")
        idx, y, n_cls, classes = task["idx"], task["y"], task["n"], task["classes"]
        row = {"scope": scope, "n_events": int(y.size), "n_classes": int(n_cls),
               "classes": classes}
        Xgeo = Xg_t[idx].astype(np.float64)
        oof_g = CAS.run_cv(Xgeo, y, n_cls, kind="logreg", k=K_FOLD, repeats=REPEATS, **LR_KW)
        row["geometry_only"] = CAS.arm_metrics(oof_g, y)
        X48 = task["X_trans"]
        oof_48 = CAS.run_cv(X48, y, n_cls, kind="logreg", k=K_FOLD, repeats=REPEATS, **LR_KW)
        row["geom_plus_scalar_lr"] = CAS.arm_metrics(oof_48, y)
        oof_cnn, m_cnn = cv_cnn(gt[idx], y, n_cls, aux=aux_all[idx])
        row["cnn_trans_image"] = m_cnn
        p_cnn = oof_cnn.mean(axis=0)
        p_lr = oof_48.mean(axis=0)
        pf_ = 0.5 * p_cnn + 0.5 * p_lr
        row["cnn_plus_lr_fusion"] = {"acc": float((pf_.argmax(axis=1) == y).mean()),
                                     "macro_f1": M.macro_f1(y, pf_.argmax(axis=1))}
        results[scope] = row
        print(f"  [{scope}] n={y.size} C={n_cls} geom={row['geometry_only']['acc_mean']:.3f} "
              f"48d={row['geom_plus_scalar_lr']['acc_mean']:.3f} "
              f"cnn={m_cnn['acc_mean']:.3f} fusion={row['cnn_plus_lr_fusion']['acc']:.3f}")

    n_cls = results["on"]["n_classes"]
    m = CN.CNN2D(n_cls, GRID, 3, epochs=1)
    conv, head = m._build()
    n_par = int(sum(p.numel() for p in conv.parameters())
                + sum(p.numel() for p in head.parameters()))
    macs = CN.count_macs(GRID, 3, n_cls)
    cnn_t = CN.CNN2D(n_cls, GRID, 3, epochs=5, seed=0)
    cnn_t.fit(gt[:32], aux_all[:32], np.zeros(32, int))
    lat = PF.latency_ms(lambda: cnn_t.predict_proba(gt[:1], aux_all[:1]), n_rep=100, warmup=10)
    v0 = V[0].astype(np.float64)
    i0 = I[0].astype(np.float64)
    t_img = PF.latency_ms(lambda: VT.vi_image(i0, v0, grid=GRID), n_rep=30, warmup=5)
    t_geo = PF.latency_ms(lambda: VT.vi_geometry_ext(i0, v0, TF.EV_OFF, TF.EV_OFF + 3 * TF.SPC),
                          n_rep=30, warmup=5)
    size = {"cnn_params": n_par, "cnn_macs": int(macs), "cnn_flops": int(2 * macs),
            "fp32_kb": round(n_par * 4 / 1024, 1),
            "latency_ms_cnn_infer": round(float(lat), 4),
            "latency_ms_vi_image": round(float(t_img), 3),
            "latency_ms_vi_geometry": round(float(t_geo), 3),
            "note": "3 conv + 2 FC；纯 CPU 单线程 batch=1 实测"}
    print("  模型规模:", json.dumps(size, ensure_ascii=False))

    montage(gs, gt, d["label"], results["on"]["classes"], os.path.join(FIG, "t3_vi_grid.png"))
    t2 = results["on"]
    im = PL.bar_plot([t2["geometry_only"]["acc_mean"], t2["geom_plus_scalar_lr"]["acc_mean"],
                      t2["cnn_trans_image"]["acc_mean"]],
                     labels=["V-I geom 13d", "geom+scalar 48d", "2D-CNN (V-I)"],
                     title="V-I representation comparison (main scope: single-device ON)",
                     ylabel="accuracy", size=(860, 460))
    PL.save(im, os.path.join(FIG, "t3_vi_representations.png"))

    out = {"grid": GRID, "n_images": int(gs.shape[0]), "vi_names": names_vi,
           "results": results, "model_size": size,
           "image_normalization": "x=i/I_rms, y=v/V_rms, range +-3.2, log1p count then max-norm",
           "wall_s": round(time.perf_counter() - T0, 1)}
    with open(os.path.join(OUT_METRIC, "transient_vi_cnn.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"完成 {out['wall_s']}s")


if __name__ == "__main__":
    main()
