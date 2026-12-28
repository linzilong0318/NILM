# -*- coding: utf-8 -*-
"""V-I 轨迹 2D 轻量 CNN（torch，手写 Adam 绕开 torch.optim）。

网络结构（3 层卷积 + 全连接，端侧可跑）
    Conv(1->8, 3x3) ReLU MaxPool2
    Conv(8->16, 3x3) ReLU MaxPool2
    Conv(16->32, 3x3) ReLU MaxPool2
    Flatten -> concat[3 个量级标量] -> FC(64) ReLU Dropout -> FC(n_cls)

3 个标量（log|P|、log I_rms、PF）补回「被形状归一化丢掉的量级信息」——
V-I 图按单位 RMS 归一化后，2000 W 纯阻性与 40 W 纯阻性图形几乎一样，必须靠标量区分。

对外接口
--------
    build_cnn(n_cls, grid=64, n_aux=3)
    count_params / count_macs
    train_cnn(Ximg, aux, y, n_cls, ...) -> model, history
    predict_proba(model, Ximg, aux)
"""
from __future__ import annotations

import numpy as np

from .transient_prefilter import ManualAdam, _torch


def _nn():
    import torch.nn as nn
    return nn


class CNN2D:
    def __init__(self, n_cls, grid: int = 64, n_aux: int = 3, seed: int = 0,
                 epochs: int = 80, lr: float = 3e-3, bs: int = 16, wd: float = 1e-4,
                 p_drop: float = 0.3, patience: int = 25):
        self.n_cls = int(n_cls)
        self.grid = int(grid)
        self.n_aux = int(n_aux)
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.bs = int(bs)
        self.wd = float(wd)
        self.p_drop = float(p_drop)
        self.patience = int(patience)
        self.net = None
        self.mu = None
        self.sd = None
        self.history = []

    def _build(self):
        nn = _nn()
        return nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        ), nn.Sequential(
            nn.Linear(32 * (self.grid // 8) * (self.grid // 8) + self.n_aux, 64),
            nn.ReLU(), nn.Dropout(self.p_drop), nn.Linear(64, self.n_cls),
        )

    def fit(self, Ximg, aux, y, val=None):
        torch = _torch()
        import torch.nn as nn
        torch.manual_seed(self.seed)
        conv, head = self._build()
        params = list(conv.parameters()) + list(head.parameters())
        opt = ManualAdam(params, lr=self.lr, wd=self.wd)
        y = np.asarray(y, int)
        cnt = np.bincount(y, minlength=self.n_cls).astype(np.float32)
        cw = len(y) / (self.n_cls * np.maximum(cnt, 1.0))
        lossf = nn.CrossEntropyLoss(weight=torch.tensor(cw))
        Xi = torch.tensor(np.asarray(Ximg, np.float32))
        Xa = torch.tensor(np.asarray(aux, np.float32))
        yt = torch.tensor(y, dtype=torch.long)
        n = y.size
        rng = np.random.default_rng(self.seed)
        best, bad, best_state = -1.0, 0, None
        for ep in range(self.epochs):
            conv.train(); head.train()
            order = rng.permutation(n)
            tot = 0.0
            for s in range(0, n, self.bs):
                idx = order[s: s + self.bs]
                img = Xi[idx].unsqueeze(1)
                z = head(torch.cat([conv(img).flatten(1), Xa[idx]], dim=1))
                loss = lossf(z, yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss) * idx.size
            self.history.append(tot / n)
            if val is not None:
                p = self._forward(conv, head, val[0], val[1])
                sc = float((p.argmax(axis=1) == np.asarray(val[2], int)).mean())
                if sc > best + 1e-9:
                    best, bad = sc, 0
                    best_state = ({k: v.clone() for k, v in conv.state_dict().items()},
                                  {k: v.clone() for k, v in head.state_dict().items()})
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best_state is not None:
            conv.load_state_dict(best_state[0])
            head.load_state_dict(best_state[1])
        self.net = (conv, head)
        return self

    def _forward(self, conv, head, Ximg, aux):
        torch = _torch()
        conv.eval(); head.eval()
        with torch.no_grad():
            img = torch.tensor(np.asarray(Ximg, np.float32)).unsqueeze(1)
            a = torch.tensor(np.asarray(aux, np.float32))
            z = head(torch.cat([conv(img).flatten(1), a], dim=1))
            return torch.softmax(z, dim=1).numpy()

    def predict_proba(self, Ximg, aux):
        return self._forward(self.net[0], self.net[1], Ximg, aux)


def count_params(model: CNN2D):
    import torch
    conv, head = model.net
    return int(sum(p.numel() for p in conv.parameters())
               + sum(p.numel() for p in head.parameters()))


def count_macs(grid: int = 64, n_aux: int = 3, n_cls: int = 20):
    """逐层 MACs 估算（conv: k*k*Cin*Cout*H*W；fc: in*out）。"""
    macs = 0
    g, cin = grid, 1
    for cout in (8, 16, 32):
        macs += 3 * 3 * cin * cout * g * g
        cin = cout
        g //= 2
    flat = 32 * g * g + n_aux
    macs += flat * 64 + 64 * n_cls
    return int(macs)
