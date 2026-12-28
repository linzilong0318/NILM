# -*- coding: utf-8 -*-
"""1D-CNN（torch）：输入周期平均电流/电压波形 (n, 2, 128)，幅值已归一。

不依赖手工特征，直接学稳态波形形状；与特征模型互为对照（用于"手工特征 vs 端到端"）。
"""
from __future__ import annotations

import numpy as np

from .base import BaseClassifier, encode_labels, torch_manual_adam

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except Exception:  # noqa: BLE001
    _HAS_TORCH = False


class _CNN1D(nn.Module):
    def __init__(self, n_in=2, length=128, n_out=10, widths=(16, 32, 64), dropout=0.2):
        super().__init__()
        c1, c2, c3 = widths
        self.features = nn.Sequential(
            nn.Conv1d(n_in, c1, 5, padding=2), nn.BatchNorm1d(c1), nn.ReLU(),
            nn.Conv1d(c1, c1, 5, padding=2), nn.BatchNorm1d(c1), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(c1, c2, 5, padding=2), nn.BatchNorm1d(c2), nn.ReLU(),
            nn.Conv1d(c2, c2, 5, padding=2), nn.BatchNorm1d(c2), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(c2, c3, 3, padding=1), nn.BatchNorm1d(c3), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * 2, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, n_out),
        )

    def forward(self, x):
        h = self.features(x)
        # 通道维上做平均池化 + 最大池化，抑制相位/幅值残差
        h = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.head(h)


class CNN1DClassifier(BaseClassifier):
    name = "cnn1d"

    def __init__(self, widths=(16, 32, 64), dropout: float = 0.2, lr: float = 2e-3,
                 epochs: int = 200, batch_size: int = 64, patience: int = 25,
                 weight_decay: float = 1e-4, val_frac: float = 0.15, seed: int = 0,
                 scale: bool = False, verbose: bool = False):
        super().__init__(scale=scale)
        self.widths = tuple(int(w) for w in widths)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.patience = int(patience)
        self.weight_decay = float(weight_decay)
        self.val_frac = float(val_frac)
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.model_ = None
        self.history_ = {}
        self.length_ = None
        self.n_chan_ = None

    # CNN 直接用波形，不做表格标准化
    def fit(self, X, y, Xw=None):
        if Xw is None:
            raise ValueError("CNN1DClassifier.fit 需要 Xw=(n,2,128) 波形张量")
        self.classes_, y_enc = encode_labels(y)
        self.n_classes_ = int(self.classes_.size)
        self.n_features_ = int(np.asarray(X).shape[1]) if X is not None else 0
        Xw = np.asarray(Xw, dtype=np.float32)
        self.n_chan_, self.length_ = Xw.shape[1], Xw.shape[2]
        self._fit_wave(Xw, y_enc)
        return self

    def _fit(self, X, y_enc):  # 基类抽象方法（不使用）
        raise RuntimeError("CNN1D 请用 fit(X, y, Xw=...)")

    def _fit_wave(self, Xw, y_enc):
        if not _HAS_TORCH:
            raise RuntimeError("torch 不可用")
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        n, C, L = Xw.shape
        K = self.n_classes_
        rng = np.random.default_rng(self.seed)
        val_idx = []
        for c in range(K):
            idx = np.where(y_enc == c)[0]
            rng.shuffle(idx)
            v = int(round(idx.size * self.val_frac))
            if idx.size > 2 and v == 0:
                v = 1
            val_idx.extend(idx[:v].tolist())
        val_idx = np.asarray(sorted(set(val_idx)), dtype=int)
        mask = np.ones(n, dtype=bool)
        mask[val_idx] = False
        tr_idx = np.where(mask)[0]
        if tr_idx.size < 5 or val_idx.size < 2:
            tr_idx = np.arange(n)
            val_idx = np.arange(n)

        Xt = torch.tensor(Xw[tr_idx], dtype=torch.float32)
        yt = torch.tensor(y_enc[tr_idx], dtype=torch.long)
        Xv = torch.tensor(Xw[val_idx], dtype=torch.float32)
        yv = torch.tensor(y_enc[val_idx], dtype=torch.long)

        self.model_ = _CNN1D(C, L, K, self.widths, self.dropout)
        params = list(self.model_.parameters())
        opt_state = {}
        lossf = nn.CrossEntropyLoss()
        best_state, best_loss, bad = None, np.inf, 0
        hist = {"train_loss": [], "val_loss": [], "val_acc": []}
        n_batch = max(1, int(np.ceil(tr_idx.size / self.batch_size)))
        for ep in range(self.epochs):
            self.model_.train()
            perm = torch.randperm(tr_idx.size)
            tot = 0.0
            # 手动余弦退火学习率
            lr_ep = self.lr * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(self.epochs, 1))))
            for b in range(n_batch):
                sel = perm[b * self.batch_size:(b + 1) * self.batch_size]
                if sel.numel() == 0:
                    continue
                self.model_.zero_grad()
                out = self.model_(Xt[sel])
                loss = lossf(out, yt[sel])
                loss.backward()
                torch_manual_adam(params, [p.grad for p in params], opt_state,
                                  lr=lr_ep, weight_decay=self.weight_decay)
                tot += float(loss.detach()) * sel.numel()
            hist["train_loss"].append(tot / max(tr_idx.size, 1))
            self.model_.eval()
            with torch.no_grad():
                ov = self.model_(Xv)
                vloss = float(lossf(ov, yv))
                vacc = float((ov.argmax(dim=1) == yv).float().mean())
            hist["val_loss"].append(vloss)
            hist["val_acc"].append(vacc)
            if vloss < best_loss - 1e-6:
                best_loss = vloss
                best_state = {k: v.detach().clone() for k, v in self.model_.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
            if self.verbose and (ep + 1) % 25 == 0:
                print(f"      ep{ep + 1:3d} train={hist['train_loss'][-1]:.4f} "
                      f"val={vloss:.4f} acc={vacc:.3f}")
        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.history_ = {k: list(v) for k, v in hist.items()}
        self.model_.eval()

    def predict_proba(self, X, Xw=None):
        if Xw is None:
            raise ValueError("CNN1DClassifier.predict_proba 需要 Xw=(n,2,128)")
        Xw = np.asarray(Xw, dtype=np.float32)
        with torch.no_grad():
            out = self.model_(torch.tensor(Xw, dtype=torch.float32))
            P = torch.softmax(out, dim=1).numpy()
        return P / np.maximum(P.sum(axis=1, keepdims=True), 1e-12)

    def predict(self, X, Xw=None):
        P = self.predict_proba(X, Xw=Xw)
        return self.classes_[np.argmax(P, axis=1)]

    def _predict_proba(self, X):  # 基类抽象方法（不使用）
        raise RuntimeError("CNN1D 请用 predict_proba(X, Xw=...)")

    def _state(self):
        d = {"arch": np.asarray(self.widths),
             "meta": np.asarray([self.dropout, self.lr, self.epochs, self.batch_size,
                                 self.patience, self.weight_decay, self.val_frac,
                                 self.seed, self.length_, self.n_chan_])}
        for k, v in self.model_.state_dict().items():
            d["torch::" + k] = v.detach().cpu().numpy()
        return d

    def _load_state(self, d):
        self.widths = tuple(int(x) for x in d["arch"])
        meta = d["meta"]
        (self.dropout, self.lr, self.epochs, self.batch_size, self.patience,
         self.weight_decay, self.val_frac, self.seed, self.length_, self.n_chan_) = (
            float(meta[0]), float(meta[1]), int(meta[2]), int(meta[3]), int(meta[4]),
            float(meta[5]), float(meta[6]), int(meta[7]), int(meta[8]), int(meta[9]))
        self.model_ = _CNN1D(self.n_chan_, self.length_, self.n_classes_, self.widths, self.dropout)
        sd = {k[len("torch::"):]: torch.tensor(v) for k, v in d.items() if k.startswith("torch::")}
        self.model_.load_state_dict(sd)
        self.model_.eval()

    def n_parameters(self):
        return int(sum(p.numel() for p in self.model_.parameters())) if self.model_ is not None else 0
