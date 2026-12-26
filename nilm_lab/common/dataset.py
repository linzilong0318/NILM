"""数据集加载与划分工具。

重点对比两种划分方式：
1. `split_random`: 复现原作者 `train_lgbm_mcu.py` 的按负载分层随机划分（70/15/15）。
   注意：因为相邻 5 周期窗口步长为 1 周期（重叠 80%），且每帧配有 1 条加噪副本，
   随机划分会造成严重的「滑窗数据泄漏」，使测试集指标虚高。
2. `split_temporal_block`: 严格的按时间块划分。
   对每个负载把 `(原始帧, 加噪帧)` 成对绑定，按时间顺序划分为前 70% 训练、
   中间 15% 验证、后 15% 测试，并在块边界留出 `gap_windows=5` 个窗口的隔离带，
   确保训练集与测试集在原始波形时间轴上完全无重叠。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from .config import DATA_OUT_DIR, DATASET_5CYCLE_PATH


def load_5cycle_dataset(path: Path = DATASET_5CYCLE_PATH) -> Dict[str, np.ndarray]:
    """加载 `dataset_5cycle.npz`，返回字典视图。"""
    if not path.exists():
        raise FileNotFoundError(f"找不到 5 周期数据集: {path}")
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def split_random(
    y: np.ndarray,
    loads: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """复现原作者的随机分层划分（70% / 15% / 15%）。"""
    idx = np.arange(len(y), dtype=np.int64)
    tr_val, te = train_test_split(
        idx, test_size=0.15, random_state=seed, stratify=loads
    )
    tr, va = train_test_split(
        tr_val, test_size=0.176, random_state=seed, stratify=loads[tr_val]
    )
    return tr, va, te


def split_temporal_block(
    loads: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    gap_windows: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """无泄漏的按时间块划分（保留原始/加噪配对，块间留隔离带）。

    在 `dataset_5cycle.npz` 中，每个负载包含 240 个时间连续窗口，
    每个窗口连续存储 2 条样本（[原始帧, 加噪帧]），共 480 条。
    """
    tr_list, va_list, te_list = [], [], []
    # 保持出现顺序遍历每个负载
    seen = []
    for name in loads:
        s = str(name)
        if s not in seen:
            seen.append(s)

    for load_name in seen:
        pos = np.flatnonzero(loads == load_name)
        n_pairs = len(pos) // 2
        # 按成对窗口下标 [0 .. n_pairs-1] 切分
        n_tr = int(n_pairs * train_ratio)
        n_va = int(n_pairs * val_ratio)

        tr_end = max(1, n_tr - gap_windows)
        va_start = n_tr
        va_end = max(va_start + 1, n_tr + n_va - gap_windows)
        te_start = n_tr + n_va

        def expand(start_pair: int, end_pair: int) -> np.ndarray:
            return pos[2 * start_pair : 2 * end_pair]

        tr_list.append(expand(0, tr_end))
        va_list.append(expand(va_start, va_end))
        te_list.append(expand(te_start, n_pairs))

    return (
        np.concatenate(tr_list).astype(np.int64),
        np.concatenate(va_list).astype(np.int64),
        np.concatenate(te_list).astype(np.int64),
    )


def save_split(
    tr: np.ndarray,
    va: np.ndarray,
    te: np.ndarray,
    name: str = "split_random.npz",
) -> Path:
    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_OUT_DIR / name
    np.savez(out, train=tr, val=va, test=te)
    return out


def load_split(name: str = "split_random.npz") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = DATA_OUT_DIR / name
    with np.load(path) as z:
        return z["train"], z["val"], z["test"]
