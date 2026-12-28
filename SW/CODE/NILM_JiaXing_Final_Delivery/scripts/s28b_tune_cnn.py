# -*- coding: utf-8 -*-
"""s28b_tune_cnn.py —— 重跑两个 CNN 的训练曲线并合并进 train_curves.json。

为什么要重跑：
- 1D-CNN 在 60 轮时验证精度仍在缓慢上升（best_epoch 55~59），未收敛，扩到 80 轮；
- 2D-CNN 用 class_weight + lr 3e-3 时两个 seed 一个停在 0.561、一个第 1 轮就早停，
  属于优化不稳定；改为 lr 2e-3、不加类别权重、早停 patience 12。
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)

from nilm_jx import config as C
from nilm_jx.features.vi_traj import vi_image
from nilm_jx.utils import plot as P

spec = importlib.util.spec_from_file_location("s28mod", os.path.join(HERE, "s28_train_curves.py"))
s28 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s28)

FIG = os.path.join(C.FIG_ROOT, "t7")
OUT = os.path.join(C.METRIC_ROOT, "train_curves.json")


def main():
    d = json.load(open(OUT, encoding="utf-8"))
    tw = np.load(os.path.join(C.CACHE_ROOT, "t3", "transient_windows.npz"))
    ts = np.load(os.path.join(C.CACHE_ROOT, "t3", "transient_samples.npz"), allow_pickle=True)
    v = tw["v"].astype(np.float32)
    i = tw["i"].astype(np.float32)
    t_rel = tw["t_rel"].astype(np.float32)
    label = ts["label"].astype(str)
    i0 = int(np.argmin(np.abs(t_rel)))
    cls_e = sorted(set(label.tolist()))
    y_e = np.asarray([cls_e.index(s) for s in label], int)
    etr, eva = s28.strat_random_split(label, val_frac=0.2, seed=0)
    spc = C.SPC
    seg_v = v[:, i0:i0 + 2 * spc] / 311.0
    seg_i = i[:, i0:i0 + 2 * spc]
    seg_i = seg_i / (np.max(np.abs(seg_i), axis=1, keepdims=True) + 1e-6)
    Xw = np.stack([seg_v, seg_i], axis=1).astype(np.float32)

    def upd(tag, avg, runs, info, extra):
        info.update(extra)
        info["history"] = {k: avg[k] for k in ("epoch", "train_loss", "train_acc", "val_loss", "val_acc")}
        info["history_band"] = {k: [avg[k + "_min"], avg[k + "_max"]] for k in ("val_loss", "val_acc")}
        info["seeds"] = [{"seed": r["seed"], "best_acc": r["best_acc"], "best_epoch": r["best_epoch"]} for r in runs]
        d["configs"][tag] = info
        print("   [%s] mean best val acc=%.3f +- %.3f epochs=%s" % (
            tag, info["best_val_acc_mean"], info["best_val_acc_std"], info["epochs_run"]))
        P.save(s28.panel_curves(avg, "%s 损失曲线" % tag, "%s 精度曲线" % tag), os.path.join(FIG, "fig_curve_%s.png" % tag.replace("_wave", "").replace("_vi", "")))

    avg, runs, info = s28.run_seeds("cnn1d", Xw[etr], y_e[etr], Xw[eva], y_e[eva], len(cls_e), 80,
                                    seeds=(0, 1), bs=32)
    upd("cnn1d_wave", avg, runs, info, {"model": "cnn1d(16,32,64)",
         "input": "2x%d 事件后 2 周期波形" % (2 * spc), "n_train": int(etr.size),
         "n_val": int(eva.size), "n_classes": len(cls_e)})

    grid = 64
    st = i0 + 2 * spc
    imgs = []
    for k in range(v.shape[0]):
        try:
            im = np.asarray(vi_image(i[k, st:st + spc], v[k, st:st + spc], grid=grid), np.float32)
            if im.ndim == 3:
                im = im.mean(axis=2)
            imgs.append(im)
        except Exception:
            imgs.append(np.zeros((grid, grid), np.float32))
    Xi = np.asarray(imgs, np.float32)
    Xi = Xi / (np.abs(Xi).max() + 1e-9)
    Xi = Xi[:, None, :, :]
    avg, runs, info = s28.run_seeds("cnn2d", Xi[etr], y_e[etr], Xi[eva], y_e[eva], len(cls_e), 60,
                                    seeds=(0, 1), bs=32, lr=2e-3, patience=12)
    upd("cnn2d_vi", avg, runs, info, {"model": "cnn2d(8,16,32)+fc64",
         "input": "1x%d x %d V-I 图" % (grid, grid), "n_train": int(etr.size),
         "n_val": int(eva.size), "n_classes": len(cls_e)})

    d["notes"] = list(dict.fromkeys(d.get("notes", []) + [
        "CNN 曲线经 s28b 重跑：1D-CNN 训练到 80 轮，2D-CNN 改 lr=2e-3 且不加类别权重。"]))
    json.dump(d, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("[curves] merged ->", OUT)


if __name__ == "__main__":
    sys.exit(main())
