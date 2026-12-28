# -*- coding: utf-8 -*-
"""s28_train_curves.py —— §11 训练曲线：MLP(Fisher-30)、MLP(全 104 维)、
1D-CNN(事件窗双通道波形)、2D-CNN(V-I 轨迹图)。每个模型多随机初始化重复训练，
图上画"均值曲线 ± 各 seed 极差"，表里给 best val acc 的均值/标准差。

划分说明：
- 稳态：留一组片段每类做验证（整类只有一个片段时按时间 8:2 切），保证验证集类别
  在训练集中都出现过。按 5 折整组轮转时 fold0 会含训练集里完全没有的类别（水泵/
  烧水壶），验证精度被结构性锁死在 0.577，故不能用于训练曲线。
- 事件：label 与 11 个采集组一一对应（22 类），按组留出=留出整类，无法训练；
  曲线用按类别分层随机 8:2，仅展示训练动态，泛化结论见 §3/§4 的分组与跨批次口径。
输出：outputs/metrics/train_curves.json、outputs/figures/t7/fig_curve_*.png
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C
from nilm_jx.features.vi_traj import vi_image
from nilm_jx.models.base import torch_manual_adam
from nilm_jx.utils import plot as P

FIG = os.path.join(C.FIG_ROOT, "t7")
OUT = os.path.join(C.METRIC_ROOT, "train_curves.json")


def strat_group_split(y, group, val_frac=0.2, seed=0):
    rng = np.random.default_rng(seed)
    tr, va, singles = [], [], 0
    for c in sorted(set(y.tolist())):
        idx = np.where(y == c)[0]
        gs = sorted(set(group[idx].tolist()))
        if len(gs) >= 2:
            sizes = {g: int((group[idx] == g).sum()) for g in gs}
            hold = max(gs, key=lambda g: sizes[g])
            va.extend(idx[group[idx] == hold].tolist())
            tr.extend(idx[group[idx] != hold].tolist())
        else:
            singles += 1
            rng.shuffle(idx)
            k = max(1, int(round(idx.size * val_frac)))
            va.extend(idx[:k].tolist())
            tr.extend(idx[k:].tolist())
    return np.asarray(sorted(tr)), np.asarray(sorted(va)), singles


def strat_random_split(y, val_frac=0.2, seed=0):
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for c in sorted(set(y.tolist())):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        k = max(1, int(round(idx.size * val_frac)))
        va.extend(idx[:k].tolist())
        tr.extend(idx[k:].tolist())
    return np.asarray(sorted(tr)), np.asarray(sorted(va))


def make_mlp(n_in, n_out, hidden=(128, 64), drop=0.1):
    return nn.Sequential(
        nn.Linear(n_in, hidden[0]), nn.ReLU(), nn.Dropout(drop),
        nn.Linear(hidden[0], hidden[1]), nn.ReLU(), nn.Dropout(drop),
        nn.Linear(hidden[1], n_out))


def make_cnn1d(n_ch, length, n_out, widths=(16, 32, 64)):
    return nn.Sequential(
        nn.Conv1d(n_ch, widths[0], 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(widths[0], widths[1], 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(widths[1], widths[2], 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(widths[2], n_out))


def make_cnn2d(grid, n_out, p_drop=0.3):
    conv = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
    flat = 32 * (grid // 8) * (grid // 8)
    head = nn.Sequential(nn.Linear(flat, 64), nn.ReLU(), nn.Dropout(p_drop), nn.Linear(64, n_out))
    return conv, head


def train_loop(kind, Xtr, ytr, Xv, yv, n_cls, epochs, lr=2e-3, bs=64, wd=1e-4, patience=15,
               class_weight=False, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if kind == "mlp":
        net = make_mlp(Xtr.shape[1], n_cls)
        forward = lambda m, x: m(x)
    elif kind == "cnn1d":
        net = make_cnn1d(Xtr.shape[1], Xtr.shape[2], n_cls)
        forward = lambda m, x: m(x)
    else:
        conv, head = make_cnn2d(Xtr.shape[-1], n_cls)
        net = nn.ModuleDict({"conv": conv, "head": head})
        forward = lambda m, x: m["head"](m["conv"](x).flatten(1))
    params = list(net.parameters())
    state = {}
    if class_weight:
        cnt = np.bincount(ytr, minlength=n_cls).astype(np.float64)
        w = len(ytr) / (n_cls * np.maximum(cnt, 1.0))
        lossf = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    else:
        lossf = nn.CrossEntropyLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    Xv_t = torch.tensor(Xv, dtype=torch.float32)
    yv_t = torch.tensor(yv, dtype=torch.long)
    hist = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best = {"val_loss": np.inf, "epoch": -1, "state": None, "val_acc": 0.0}
    n = int(yt.shape[0])
    n_batch = max(1, int(np.ceil(n / bs)))
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        tot, correct = 0.0, 0
        lr_ep = lr * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(epochs, 1))))
        for b in range(n_batch):
            sel = perm[b * bs:(b + 1) * bs]
            if sel.numel() == 0:
                continue
            net.zero_grad()
            out = forward(net, Xt[sel])
            loss = lossf(out, yt[sel])
            loss.backward()
            torch_manual_adam(params, [p.grad for p in params], state, lr=lr_ep, weight_decay=wd)
            tot += float(loss.detach()) * sel.numel()
            correct += int((out.argmax(1) == yt[sel]).sum())
        net.eval()
        with torch.no_grad():
            ov = forward(net, Xv_t)
            vloss = float(lossf(ov, yv_t))
            vacc = float((ov.argmax(1) == yv_t).float().mean())
        hist["epoch"].append(ep + 1)
        hist["train_loss"].append(round(tot / max(n, 1), 4))
        hist["train_acc"].append(round(correct / max(n, 1), 4))
        hist["val_loss"].append(round(vloss, 4))
        hist["val_acc"].append(round(vacc, 4))
        hist["lr"].append(round(lr_ep, 6))
        if vloss < best["val_loss"] - 1e-6:
            best = {"val_loss": vloss, "epoch": ep + 1, "val_acc": vacc,
                    "state": {k: v.clone() for k, v in net.state_dict().items()}}
        elif ep + 1 - best["epoch"] >= patience:
            break
    if best["state"] is not None:
        net.load_state_dict(best["state"])
    return hist, best, round(time.time() - t0, 1), int(sum(p.numel() for p in params))


def run_seeds(kind, Xtr, ytr, Xv, yv, n_cls, epochs, seeds=(0, 1, 2), **kw):
    runs = []
    for sd in seeds:
        hist, best, sec, nparam = train_loop(kind, Xtr, ytr, Xv, yv, n_cls, epochs, seed=sd, **kw)
        runs.append({"seed": sd, "hist": hist, "best_acc": best["val_acc"],
                     "best_epoch": best["epoch"], "elapsed_s": sec})
        print("     seed %d: best val acc=%.3f @ep%d (%.1fs)" % (sd, best["val_acc"], best["epoch"], sec))
    L = min(len(r["hist"]["epoch"]) for r in runs)
    avg = {"epoch": list(range(1, L + 1))}
    for key in ("train_loss", "train_acc", "val_loss", "val_acc"):
        M = np.asarray([r["hist"][key][:L] for r in runs], float)
        avg[key] = np.round(M.mean(0), 4).tolist()
        avg[key + "_min"] = np.round(M.min(0), 4).tolist()
        avg[key + "_max"] = np.round(M.max(0), 4).tolist()
    bests = [r["best_acc"] for r in runs]
    return avg, runs, {"best_val_acc_mean": round(float(np.mean(bests)), 4),
                       "best_val_acc_std": round(float(np.std(bests)), 4),
                       "best_val_acc_max": round(float(np.max(bests)), 4),
                       "best_epochs": [r["best_epoch"] for r in runs],
                       "params": nparam,
                       "epochs_run": [len(r["hist"]["epoch"]) for r in runs],
                       "elapsed_s": round(float(np.sum([r["elapsed_s"] for r in runs])), 1)}


def panel_curves(hist, title_loss, title_acc):
    e = hist["epoch"]
    loss_series = [(e, hist["train_loss"], {"label": "训练(均值)", "color": (31, 119, 180)}),
                   (e, hist["val_loss"], {"label": "验证(均值)", "color": (214, 39, 40)})]
    acc_series = [(e, hist["train_acc"], {"label": "训练(均值)", "color": (31, 119, 180)}),
                  (e, hist["val_acc"], {"label": "验证(均值)", "color": (214, 39, 40)})]
    if "val_acc_min" in hist:
        loss_series += [(e, hist["val_loss_min"], {"color": (214, 39, 40), "dash": True, "width": 1}),
                        (e, hist["val_loss_max"], {"color": (214, 39, 40), "dash": True, "width": 1})]
        acc_series += [(e, hist["val_acc_min"], {"color": (214, 39, 40), "dash": True, "width": 1}),
                       (e, hist["val_acc_max"], {"color": (214, 39, 40), "dash": True, "width": 1})]
    im1 = P.line_plot(loss_series, title=title_loss, xlabel="epoch", ylabel="cross-entropy loss",
                      size=(720, 400), fs=12)
    im2 = P.line_plot(acc_series, title=title_acc, xlabel="epoch", ylabel="accuracy",
                      size=(720, 400), ylim=(0.0, 1.02), fs=12)
    return P.grid([im1, im2], cols=2, pad=8)


def main():
    os.makedirs(FIG, exist_ok=True)
    res = {"configs": {}, "figures": [], "notes": []}

    def sv(img, name):
        P.save(img, os.path.join(FIG, name))
        res["figures"].append(name)
        print("   ->", name)

    z = np.load(os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz"), allow_pickle=True)
    X = z["X"].astype(np.float64)
    y = z["y"].astype(str)
    group = z["group"].astype(str)
    names = [str(n) for n in z["feat_names"]] if "feat_names" in z.files else []
    classes = sorted(set(y.tolist()))
    y_enc = np.asarray([classes.index(v) for v in y], int)
    tr, va, singles = strat_group_split(y, group, val_frac=0.2, seed=0)
    sel = json.load(open(os.path.join(C.METRIC_ROOT, "steady_selection.json"), encoding="utf-8"))
    fnames = [t["name"] for t in (sel.get("fisher") or {}).get("top", [])[:30]]
    fidx = [names.index(n) for n in fnames if n in names] or list(range(min(30, X.shape[1])))
    res["steady_split"] = {"n_train": int(tr.size), "n_val": int(va.size),
                           "classes_in_val": int(len(set(y[va].tolist()))),
                           "classes_only_one_group": singles,
                           "rule": "每类留一组片段做验证，整类只有一组时按时间 8:2 切"}
    print("[steady] train", tr.size, "val", va.size, "single-group classes", singles)
    for tag, cols in (("mlp_fisher30", fidx), ("mlp_full104", list(range(X.shape[1])))):
        Xs = X[:, cols]
        mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-9
        Xn = (Xs - mu) / sd
        avg, runs, info = run_seeds("mlp", Xn[tr], y_enc[tr], Xn[va], y_enc[va],
                                    len(classes), 80, seeds=(0, 1, 2))
        info.update({"model": "mlp(128,64)-dropout0.1", "n_features": int(len(cols)),
                     "n_train": int(tr.size), "n_val": int(va.size),
                     "history": {k: avg[k] for k in ("epoch", "train_loss", "train_acc", "val_loss", "val_acc")},
                     "history_band": {k: [avg[k + "_min"], avg[k + "_max"]] for k in ("val_loss", "val_acc")},
                     "seeds": [{"seed": r["seed"], "best_acc": r["best_acc"], "best_epoch": r["best_epoch"]} for r in runs]})
        res["configs"][tag] = info
        print("   [curve]", tag, "mean best val acc=%.3f +- %.3f" % (info["best_val_acc_mean"], info["best_val_acc_std"]))
        sv(panel_curves(avg, "MLP 损失曲线（%s）" % tag, "MLP 精度曲线（%s）" % tag),
           "fig_curve_" + tag + ".png")

    tw = np.load(os.path.join(C.CACHE_ROOT, "t3", "transient_windows.npz"))
    ts = np.load(os.path.join(C.CACHE_ROOT, "t3", "transient_samples.npz"), allow_pickle=True)
    v = tw["v"].astype(np.float32)
    i = tw["i"].astype(np.float32)
    t_rel = tw["t_rel"].astype(np.float32)
    label = ts["label"].astype(str)
    i0 = int(np.argmin(np.abs(t_rel)))
    cls_e = sorted(set(label.tolist()))
    y_e = np.asarray([cls_e.index(s) for s in label], int)
    etr, eva = strat_random_split(label, val_frac=0.2, seed=0)
    res["event_split"] = {"n": int(v.shape[0]), "n_classes": len(cls_e), "n_train": int(etr.size),
                          "n_val": int(eva.size),
                          "rule": "按类别分层随机 8:2（label 与采集组一一对应，按组留出无法训练）"}
    spc = C.SPC
    seg_v = v[:, i0:i0 + 2 * spc] / 311.0
    seg_i = i[:, i0:i0 + 2 * spc]
    seg_i = seg_i / (np.max(np.abs(seg_i), axis=1, keepdims=True) + 1e-6)
    Xw = np.stack([seg_v, seg_i], axis=1).astype(np.float32)
    avg, runs, info = run_seeds("cnn1d", Xw[etr], y_e[etr], Xw[eva], y_e[eva], len(cls_e), 60,
                                seeds=(0, 1), bs=32)
    info.update({"model": "cnn1d(16,32,64)", "input": "2x%d 事件后 2 周期波形" % (2 * spc),
                 "n_train": int(etr.size), "n_val": int(eva.size), "n_classes": len(cls_e),
                 "history": {k: avg[k] for k in ("epoch", "train_loss", "train_acc", "val_loss", "val_acc")},
                 "history_band": {k: [avg[k + "_min"], avg[k + "_max"]] for k in ("val_loss", "val_acc")},
                 "seeds": [{"seed": r["seed"], "best_acc": r["best_acc"], "best_epoch": r["best_epoch"]} for r in runs]})
    res["configs"]["cnn1d_wave"] = info
    print("   [curve] cnn1d mean best val acc=%.3f +- %.3f" % (info["best_val_acc_mean"], info["best_val_acc_std"]))
    sv(panel_curves(avg, "1D-CNN 损失曲线（事件窗波形）", "1D-CNN 精度曲线（事件窗波形）"),
       "fig_curve_cnn1d.png")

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
    avg, runs, info = run_seeds("cnn2d", Xi[etr], y_e[etr], Xi[eva], y_e[eva], len(cls_e), 60,
                                seeds=(0, 1), bs=32, lr=3e-3, class_weight=True)
    info.update({"model": "cnn2d(8,16,32)+fc64", "input": "1x%d x %d V-I 图" % (grid, grid),
                 "n_train": int(etr.size), "n_val": int(eva.size), "n_classes": len(cls_e),
                 "history": {k: avg[k] for k in ("epoch", "train_loss", "train_acc", "val_loss", "val_acc")},
                 "history_band": {k: [avg[k + "_min"], avg[k + "_max"]] for k in ("val_loss", "val_acc")},
                 "seeds": [{"seed": r["seed"], "best_acc": r["best_acc"], "best_epoch": r["best_epoch"]} for r in runs]})
    res["configs"]["cnn2d_vi"] = info
    print("   [curve] cnn2d mean best val acc=%.3f +- %.3f" % (info["best_val_acc_mean"], info["best_val_acc_std"]))
    sv(panel_curves(avg, "2D-CNN 损失曲线（V-I 轨迹图）", "2D-CNN 精度曲线（V-I 轨迹图）"),
       "fig_curve_cnn2d.png")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("[curves] ->", OUT)


if __name__ == "__main__":
    sys.exit(main())
