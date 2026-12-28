"""Three-stage feature selection: Variance -> Correlation (MI) -> LightGBM Gain."""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif


@dataclass
class FeatureSelectionResult:
    selected_features: list[str]
    step1_dropped: list[str]
    step2_dropped: list[str]
    ranking_df: pd.DataFrame


def variance_filter(
    X: np.ndarray,
    names: list[str],
    threshold: float = 1e-6,
) -> tuple[np.ndarray, list[str], list[str]]:
    selector = VarianceThreshold(threshold=threshold)
    selector.fit(X)
    mask = selector.get_support()
    kept = [n for n, m in zip(names, mask) if m]
    dropped = [n for n, m in zip(names, mask) if not m]
    return X[:, mask], kept, dropped


def correlation_filter(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    threshold: float = 0.95,
    seed: int = 42,
) -> tuple[np.ndarray, list[str], list[str]]:
    mi = mutual_info_classif(X, y, random_state=seed)
    corr = np.nan_to_num(np.abs(np.corrcoef(X, rowvar=False)), nan=0.0)

    dropped: set[int] = set()
    n = len(names)
    for i in range(n):
        if i in dropped:
            continue
        for j in range(i + 1, n):
            if j in dropped:
                continue
            if corr[i, j] > threshold:
                if mi[i] >= mi[j]:
                    dropped.add(j)
                else:
                    dropped.add(i)
                    break

    kept_idx = [i for i in range(n) if i not in dropped]
    kept = [names[i] for i in kept_idx]
    dropped_names = [names[i] for i in range(n) if i in dropped]
    return X[:, kept_idx], kept, dropped_names


def lgbm_gain_select(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    num_classes: int,
    cum_gain_ratio: float = 0.95,
    seed: int = 42,
) -> tuple[list[str], pd.DataFrame]:
    params = {
        "objective": "multiclass",
        "num_class": num_classes,
        "num_leaves": 15,
        "learning_rate": 0.05,
        "min_child_samples": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": seed,
        "verbose": -1,
        "force_col_wise": True,
    }
    ds = lgb.Dataset(X, label=y, feature_name=names)
    booster = lgb.train(params, ds, num_boost_round=150)
    gains = booster.feature_importance(importance_type="gain")
    total = float(gains.sum()) or 1.0

    order = np.argsort(-gains)
    rows = []
    cum = 0.0
    selected: list[str] = []
    for rank, idx in enumerate(order, 1):
        ratio = float(gains[idx] / total)
        keep = cum < cum_gain_ratio
        cum += ratio
        if keep:
            selected.append(names[idx])
        rows.append(
            {
                "rank": rank,
                "feature": names[idx],
                "gain": float(gains[idx]),
                "gain_ratio": ratio,
                "cumulative_ratio": cum,
                "selected": keep,
            }
        )
    return selected, pd.DataFrame(rows)


def run_feature_selection(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    num_classes: int = 20,
    var_threshold: float = 1e-6,
    corr_threshold: float = 0.95,
    cum_gain_ratio: float = 0.95,
    seed: int = 42,
) -> FeatureSelectionResult:
    X1, names1, drop1 = variance_filter(X, feature_names, threshold=var_threshold)
    X2, names2, drop2 = correlation_filter(X1, y, names1, threshold=corr_threshold, seed=seed)
    selected, rank_df = lgbm_gain_select(
        X2, y, names2, num_classes=num_classes, cum_gain_ratio=cum_gain_ratio, seed=seed
    )
    return FeatureSelectionResult(
        selected_features=selected,
        step1_dropped=drop1,
        step2_dropped=drop2,
        ranking_df=rank_df,
    )
