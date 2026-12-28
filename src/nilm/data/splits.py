"""Dataset split utilities: stratified random split vs leakage-free temporal block split."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DatasetSplit:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    strategy: str


def split_stratified_random(
    y: np.ndarray,
    loads: np.ndarray,
    test_ratio: float = 0.15,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> DatasetSplit:
    """Stratified random split (reproduces the original repo's split baseline).

    Warning: Because adjacent 5-cycle windows in `dataset_5cycle.npz` overlap by 80%
    and each window has a paired noisy copy, random splitting causes window-overlap
    leakage between train and test. Always compare against `split_temporal_block`.
    """
    idx = np.arange(len(y), dtype=np.int64)
    tr_val, te = train_test_split(
        idx, test_size=test_ratio, random_state=seed, stratify=loads
    )
    rel_val = val_ratio / (1.0 - test_ratio)
    tr, va = train_test_split(
        tr_val, test_size=rel_val, random_state=seed, stratify=loads[tr_val]
    )
    return DatasetSplit(train=tr, val=va, test=te, strategy="random")


def split_temporal_block(
    loads: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    gap_windows: int = 5,
) -> DatasetSplit:
    """Leakage-free chronological block split per load with boundary guard gaps.

    In `dataset_5cycle.npz`, each load has 240 chronological windows stored as
    consecutive `(clean, noisy)` pairs (480 samples). Keeping pairs intact and
    leaving `gap_windows` skipped windows between splits eliminates temporal overlap.
    """
    tr_parts: list[np.ndarray] = []
    va_parts: list[np.ndarray] = []
    te_parts: list[np.ndarray] = []

    seen: list[str] = []
    for name in loads:
        s = str(name)
        if s not in seen:
            seen.append(s)

    for load_name in seen:
        pos = np.flatnonzero(loads == load_name)
        n_pairs = len(pos) // 2
        n_tr = int(n_pairs * train_ratio)
        n_va = int(n_pairs * val_ratio)

        tr_end = max(1, n_tr - gap_windows)
        va_start = n_tr
        va_end = max(va_start + 1, n_tr + n_va - gap_windows)
        te_start = n_tr + n_va

        tr_parts.append(pos[0 : 2 * tr_end])
        va_parts.append(pos[2 * va_start : 2 * va_end])
        te_parts.append(pos[2 * te_start : 2 * n_pairs])

    return DatasetSplit(
        train=np.concatenate(tr_parts).astype(np.int64),
        val=np.concatenate(va_parts).astype(np.int64),
        test=np.concatenate(te_parts).astype(np.int64),
        strategy="temporal",
    )


def save_split(split: DatasetSplit, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, train=split.train, val=split.val, test=split.test, strategy=split.strategy)
    return path


def load_split(path: Path) -> DatasetSplit:
    with np.load(path, allow_pickle=True) as z:
        strategy = str(z["strategy"].item()) if "strategy" in z.files else "unknown"
        return DatasetSplit(
            train=z["train"].astype(np.int64),
            val=z["val"].astype(np.int64),
            test=z["test"].astype(np.int64),
            strategy=strategy,
        )
