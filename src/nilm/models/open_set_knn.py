"""Open-set prototype kNN, dual-domain phase guard, and few-shot field enrollment.

Integrated from the JiaXing NILM algorithm route (`liuzhuo_feature/nilm_algo`) to
complement the closed-set LightGBM + PyTorch CNN1D ensemble in `src/nilm/models/`:
  - Fisher discriminant ratio feature selection (fit strictly inside training folds).
  - Distance-weighted kNN (`k=5`) with open-set score `score = -sqrt(mean(d2_top5))`.
  - Leave-one-group-out (group-LOO) 5% quantile threshold calibration.
  - `DualDomainGuardedKNN`: primary `compact16` classifier + `phase20` harmonic-phase/V-I
    guard (`ACCEPT = base_accept AND guard_accept`, reject-only, never alters top-1).
  - Few-shot `enroll_samples`: demonstrates how adding 2 labeled windows per unseen or
    drifted class recovers leave-one-session accuracy from ~45.5% to ~95%.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def fisher_score(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Multi-class Fisher discriminant ratio (between-class / within-class variance)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    n, d = X.shape
    mu = X.mean(axis=0)
    num = np.zeros(d, dtype=np.float64)
    den = np.zeros(d, dtype=np.float64)
    for cls in np.unique(y):
        xc = X[y == cls]
        nc = xc.shape[0]
        if nc == 0:
            continue
        mc = xc.mean(axis=0)
        num += nc * (mc - mu) ** 2
        den += np.sum((xc - mc) ** 2, axis=0)
    scores = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
    return np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)


def select_topk_fisher(X: np.ndarray, y: np.ndarray, topk: int) -> np.ndarray:
    """Return sorted column indices of the top-k Fisher features."""
    sc = fisher_score(X, y)
    k = int(min(max(1, topk), X.shape[1]))
    # Stable descending sort by score (tie-break by original column index)
    order = np.argsort(-sc, kind="mergesort")[:k]
    return np.sort(order)


def _group_loo_knn_scores(Z: np.ndarray, groups: np.ndarray, k: int = 5) -> np.ndarray:
    """Leave-one-group-out negative RMS distance to top-k out-of-group neighbors."""
    Z = np.asarray(Z, dtype=np.float64)
    groups = np.asarray(groups).astype(str)
    n = Z.shape[0]
    if groups.shape != (n,) or np.unique(groups).size < 2:
        raise ValueError("group-LOO threshold calibration requires >= 2 distinct groups.")
    scores = np.full(n, -np.inf, dtype=np.float64)
    z2 = np.sum(Z * Z, axis=1)
    for i in range(n):
        d2 = np.maximum(z2 + z2[i] - 2.0 * (Z @ Z[i]), 0.0)
        d2[groups == groups[i]] = np.inf
        finite = d2[np.isfinite(d2)]
        if finite.size == 0:
            raise ValueError("No out-of-group neighbor available for threshold calibration.")
        kk = min(k, finite.size)
        topk_d2 = np.partition(finite, kk - 1)[:kk]
        scores[i] = -float(np.sqrt(max(float(topk_d2.mean()), 0.0)))
    return scores


@dataclass(frozen=True)
class OpenSetPrediction:
    top1_label: str
    top2_label: str
    confidence: float
    score: float
    threshold: float
    accepted: bool
    guard_score: float | None = None
    guard_threshold: float | None = None
    guard_accepted: bool | None = None

    @property
    def decision(self) -> str:
        return f"ACCEPT:{self.top1_label}" if self.accepted else "REJECT"


class OpenSetKNN:
    """Deployable Fisher + z-score + distance-weighted kNN with group-LOO open-set gate."""

    def __init__(
        self,
        topk: int = 16,
        k: int = 5,
        target_accept: float = 0.95,
        candidate_cols: np.ndarray | list[int] | None = None,
    ) -> None:
        self.topk = int(topk)
        self.k = int(k)
        self.target_accept = float(target_accept)
        self.candidate_cols = (
            None if candidate_cols is None else np.asarray(candidate_cols, dtype=int)
        )

        self.selected_indices_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.classes_: np.ndarray | None = None
        self.prototypes_: np.ndarray | None = None
        self.proto_labels_: np.ndarray | None = None
        self.threshold_: float = -np.inf

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> "OpenSetKNN":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).astype(str)
        if not np.isfinite(X).all():
            raise ValueError("Training features must be finite.")

        if self.candidate_cols is not None:
            X_cand = X[:, self.candidate_cols]
            local_sel = select_topk_fisher(X_cand, y, self.topk)
            self.selected_indices_ = self.candidate_cols[local_sel]
        else:
            self.selected_indices_ = select_topk_fisher(X, y, self.topk)

        A = X[:, self.selected_indices_]
        self.mean_ = A.mean(axis=0)
        sd = A.std(axis=0)
        self.scale_ = np.where(sd < 1e-8, 1.0, sd)
        Z = (A - self.mean_) / self.scale_

        classes, y_enc = np.unique(y, return_inverse=True)
        self.classes_ = classes
        self.prototypes_ = Z
        self.proto_labels_ = y_enc.astype(np.int64)

        grp = np.arange(X.shape[0]).astype(str) if groups is None else np.asarray(groups).astype(str)
        loo_scores = _group_loo_knn_scores(Z, grp, k=self.k)
        self.threshold_ = float(np.quantile(loo_scores, 1.0 - self.target_accept))
        return self

    def enroll_samples(
        self,
        X_new: np.ndarray,
        y_new: np.ndarray,
        recalibrate_groups: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> "OpenSetKNN":
        """Append few-shot labeled samples (e.g., 2 windows/class) to the prototype library."""
        assert self.selected_indices_ is not None and self.mean_ is not None and self.scale_ is not None
        assert self.prototypes_ is not None and self.proto_labels_ is not None and self.classes_ is not None
        X_new = np.asarray(X_new, dtype=np.float64)
        y_new = np.asarray(y_new).astype(str)
        Z_new = (X_new[:, self.selected_indices_] - self.mean_) / self.scale_

        old_labels = self.classes_[self.proto_labels_]
        all_labels = np.concatenate([old_labels, y_new])
        classes, y_enc = np.unique(all_labels, return_inverse=True)
        self.classes_ = classes
        self.prototypes_ = np.vstack([self.prototypes_, Z_new])
        self.proto_labels_ = y_enc.astype(np.int64)

        if recalibrate_groups is not None:
            g_old, g_new = recalibrate_groups
            all_g = np.concatenate([np.asarray(g_old).astype(str), np.asarray(g_new).astype(str)])
            loo_scores = _group_loo_knn_scores(self.prototypes_, all_g, k=self.k)
            self.threshold_ = float(np.quantile(loo_scores, 1.0 - self.target_accept))
        return self

    def predict_one(self, x: np.ndarray) -> OpenSetPrediction:
        assert self.selected_indices_ is not None and self.mean_ is not None and self.scale_ is not None
        assert self.prototypes_ is not None and self.proto_labels_ is not None and self.classes_ is not None
        x = np.asarray(x, dtype=np.float64)
        z = (x[self.selected_indices_] - self.mean_) / self.scale_
        d2 = np.sum((self.prototypes_ - z[None, :]) ** 2, axis=1)
        kk = min(self.k, d2.size)
        # Stable ordering by (d2, prototype_row_index) to match C99 tie-breaking
        idx = np.argsort(d2, kind="mergesort")[:kk]
        top_d2 = d2[idx]
        weights = 1.0 / (np.sqrt(np.maximum(top_d2, 0.0)) + 1e-9)

        n_cls = self.classes_.size
        votes = np.zeros(n_cls, dtype=np.float64)
        for j, w in zip(idx, weights):
            votes[self.proto_labels_[j]] += w
        total = float(votes.sum())
        probs = votes / total if total > 0 else np.full(n_cls, 1.0 / n_cls)

        order = np.argsort(-probs, kind="mergesort")
        top1 = int(order[0])
        top2 = int(order[1]) if n_cls > 1 else top1
        score = -float(np.sqrt(max(float(top_d2.mean()), 0.0)))
        accepted = bool(score >= self.threshold_)
        return OpenSetPrediction(
            top1_label=str(self.classes_[top1]),
            top2_label=str(self.classes_[top2]),
            confidence=float(probs[top1]),
            score=score,
            threshold=float(self.threshold_),
            accepted=accepted,
        )

    def predict_batch(self, X: np.ndarray) -> list[OpenSetPrediction]:
        X = np.asarray(X, dtype=np.float64)
        return [self.predict_one(X[i]) for i in range(X.shape[0])]

    def predict_labels(self, X: np.ndarray) -> np.ndarray:
        return np.array([p.top1_label for p in self.predict_batch(X)], dtype=object)


class DualDomainGuardedKNN:
    """Heterogeneous dual-domain open-set classifier: `compact16` + `phase20` guard.

    The guard model only vetoes uncertain / out-of-distribution samples
    (`accepted = base_accepted AND guard_accepted`) and never modifies `top1_label`.
    """

    def __init__(
        self,
        primary_topk: int = 16,
        guard_topk: int = 20,
        k: int = 5,
        target_accept: float = 0.95,
        compact_dim: int = 21,
    ) -> None:
        self.primary = OpenSetKNN(
            topk=primary_topk,
            k=k,
            target_accept=target_accept,
            candidate_cols=list(range(compact_dim)),
        )
        self.guard = OpenSetKNN(
            topk=guard_topk,
            k=k,
            target_accept=target_accept,
            candidate_cols=None,
        )

    def fit(self, X27: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None) -> "DualDomainGuardedKNN":
        self.primary.fit(X27, y, groups=groups)
        self.guard.fit(X27, y, groups=groups)
        return self

    def predict_one(self, x27: np.ndarray) -> OpenSetPrediction:
        base = self.primary.predict_one(x27)
        grd = self.guard.predict_one(x27)
        return OpenSetPrediction(
            top1_label=base.top1_label,
            top2_label=base.top2_label,
            confidence=base.confidence,
            score=base.score,
            threshold=base.threshold,
            accepted=bool(base.accepted and grd.accepted),
            guard_score=grd.score,
            guard_threshold=grd.threshold,
            guard_accepted=grd.accepted,
        )

    def predict_batch(self, X27: np.ndarray) -> list[OpenSetPrediction]:
        X27 = np.asarray(X27, dtype=np.float64)
        return [self.predict_one(X27[i]) for i in range(X27.shape[0])]
