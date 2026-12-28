# -*- coding: utf-8 -*-
"""MLP（torch 实现，批量训练 + 验证集早停 + 可选类别均衡权重）。

输入为稳态特征向量；默认在 fit 内部做 z-score 标准化（只用训练折，避免泄漏）。
"""
from __future__ import annotations

import numpy as np

from .base import BaseClassifier, torch_manual_adam

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except Exception:  # noqa: BLE001
    _HAS_TORCH = False


def _make_mlp(n_in, hidden, n_out, dropout):
    layers = []
    prev = n_in
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU()]
        if dropout > 0:
            layers += [nn.Dropout(dropout)]
        prev = h
    layers += [nn.Linear(prev, n_out)]
    return nn.Sequential(*layers)


class MLPClassifier(BaseClassifier):
    name = "mlp"

    def __init__(self, hidden=(128, 64), lr: float = 2e-3, epochs: int = 300,
                 batch_size: int = 64, patience: int = 25, weight_decay: float = 1e-4,
                 dropout: float = 0.1, val_frac: float = 0.15, seed: int = 0,
                 scale: bool = True, class_weight: bool = False, verbose: bool = False):
        super().__init__(scale=scale)
        self.hidden = tuple(int(h) for h in hidden)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.patience = int(patience)
        self.weight_decay = float(weight_decay)
        self.dropout = float(dropout)
        self.val_frac = float(val_frac)
        self.seed = int(seed)
        self.class_weight = bool(class_weight)
        self.verbose = bool(verbose)
        self.model_ = None
        self.history_ = {}

    def _fit(self, X, y_enc):
        if not _HAS_TORCH:
            raise RuntimeError("torch 不可用")
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        n, F = X.shape
        K = self.n_classes_
        # 分层内部验证集（仅用于早停，不参与训练）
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

        Xt = torch.tensor(X[tr_idx], dtype=torch.float32)
        yt = torch.tensor(y_enc[tr_idx], dtype=torch.long)
        Xv = torch.tensor(X[val_idx], dtype=torch.float32)
        yv = torch.tensor(y_enc[val_idx], dtype=torch.long)

        self.model_ = _make_mlp(F, self.hidden, K, self.dropout)
        params = list(self.model_.parameters())
        opt_state = {}
        if self.class_weight:
            cnt = np.bincount(y_enc, minlength=K).astype(np.float64)
            w = 1.0 / np.maximum(cnt, 1)
            w = w / w.sum() * K
            lossf = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
        else:
            lossf = nn.CrossEntropyLoss()

        best_state, best_loss, bad = None, np.inf, 0
        hist = {"train_loss": [], "val_loss": [], "val_acc": []}
        n_batch = max(1, int(np.ceil(tr_idx.size / self.batch_size)))
        for ep in range(self.epochs):
            self.model_.train()
            perm = torch.randperm(tr_idx.size)
            tot = 0.0
            for b in range(n_batch):
                sel = perm[b * self.batch_size:(b + 1) * self.batch_size]
                if sel.numel() == 0:
                    continue
                self.model_.zero_grad()
                out = self.model_(Xt[sel])
                loss = lossf(out, yt[sel])
                loss.backward()
                torch_manual_adam(params, [p.grad for p in params], opt_state,
                                  lr=self.lr, weight_decay=self.weight_decay)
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
        return self

    def _predict_proba(self, X):
        with torch.no_grad():
            out = self.model_(torch.tensor(X, dtype=torch.float32))
            P = torch.softmax(out, dim=1).numpy()
        return P

    def _state(self):
        d = {"arch": np.asarray(self.hidden),
             "meta": np.asarray([self.lr, self.epochs, self.batch_size, self.dropout,
                                 self.seed, len(self.history_.get("train_loss", [])),
                                 self.patience, self.weight_decay, self.val_frac])}
        for k, v in self.model_.state_dict().items():
            d["torch::" + k] = v.detach().cpu().numpy()
        return d

    def _load_state(self, d):
        self.hidden = tuple(int(x) for x in d["arch"])
        meta = d["meta"]
        self.lr, self.epochs, self.batch_size = float(meta[0]), int(meta[1]), int(meta[2])
        self.dropout, self.seed = float(meta[3]), int(meta[4])
        self.patience, self.weight_decay, self.val_frac = int(meta[6]), float(meta[7]), float(meta[8])
        self.model_ = _make_mlp(self.n_features_, list(self.hidden), self.n_classes_, self.dropout)
        sd = {k[len("torch::"):]: torch.tensor(v) for k, v in d.items() if k.startswith("torch::")}
        self.model_.load_state_dict(sd)
        self.model_.eval()
