"""Step 02 — 复现完整 52 维特征提取与三步特征筛选（52 -> 15 维）。

原工程的 `feature_selection/select_features.py` 依赖未上传的原始长波形；
本脚本直接从 `dataset_5cycle.npz` 的原始 int16 波形 (`frame_v`, `frame_i`) 出发，
完整复现作者的三步特征筛选算法：
  1. 提取 52 维候选特征（功率/导纳 9 + 谐波幅值/含有率/相位 28 + V-I 轨迹统计 15）
  2. Step 1 方差过滤（VarianceThreshold < 1e-6）
  3. Step 2 相关性过滤（Pearson |r| > 0.95 时保留与标签互信息 MI 更大者）
  4. Step 3 LightGBM Gain 重要性排序（按累积增益 >= 95% 截断）
  5. 与原作者在 2s 窗口下筛出的 15 维 MCU 特征做对比分析

运行：
    python3 nilm_lab/steps/step02_feature_pipeline.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nilm_lab.common.config import (
    MCU_FEATURE_NAMES,
    NUM_CLASSES,
    REPORT_OUT_DIR,
    ensure_output_dirs,
)
from nilm_lab.common.dataset import load_5cycle_dataset, split_temporal_block
from nilm_lab.common.signal_features import (
    FULL_52_FEATURE_NAMES,
    extract_full_52_features,
    frame_check,
)


def variance_filter(
    X: np.ndarray, names: List[str], threshold: float = 1e-6
) -> Tuple[np.ndarray, List[str], List[str]]:
    sel = VarianceThreshold(threshold=threshold)
    sel.fit(X)
    mask = sel.get_support()
    kept = [n for n, m in zip(names, mask) if m]
    dropped = [n for n, m in zip(names, mask) if not m]
    return X[:, mask], kept, dropped


def correlation_filter(
    X: np.ndarray, y: np.ndarray, names: List[str], threshold: float = 0.95
) -> Tuple[np.ndarray, List[str], List[str], Dict[str, float]]:
    mi = mutual_info_classif(X, y, random_state=42)
    mi_map = {n: float(v) for n, v in zip(names, mi)}
    corr = np.abs(np.corrcoef(X, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0)

    dropped = set()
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
    return X[:, kept_idx], kept, dropped_names, mi_map


def lgbm_gain_select(
    X: np.ndarray, y: np.ndarray, names: List[str], cum_ratio: float = 0.95
) -> Tuple[List[str], pd.DataFrame]:
    params = dict(
        objective="multiclass",
        num_class=NUM_CLASSES,
        num_leaves=15,
        learning_rate=0.05,
        n_estimators=150,
        min_child_samples=10,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
        force_col_wise=True,
    )
    ds = lgb.Dataset(X, label=y, feature_name=names)
    booster = lgb.train(params, ds, num_boost_round=150)
    gains = booster.feature_importance(importance_type="gain")
    total = float(gains.sum()) or 1.0

    order = np.argsort(-gains)
    rows = []
    cum = 0.0
    selected = []
    for rank, idx in enumerate(order, 1):
        ratio = float(gains[idx] / total)
        need = cum < cum_ratio
        cum += ratio
        if need:
            selected.append(names[idx])
        rows.append(
            dict(
                rank=rank,
                feature=names[idx],
                gain=float(gains[idx]),
                gain_ratio=ratio,
                cumulative_ratio=cum,
                selected=need,
            )
        )
    return selected, pd.DataFrame(rows)


def main() -> None:
    ensure_output_dirs()
    d = load_5cycle_dataset()
    fv, fi, y, loads = d["frame_v"], d["frame_i"], d["y"], d["load"]

    # 仅在训练集上做特征筛选（防数据泄漏），且抽样 3000 帧加速互信息计算
    tr, _, _ = split_temporal_block(loads)
    rng = np.random.default_rng(42)
    # 过滤掉纯零无效帧，保持信号有意义
    valid_tr = [int(k) for k in tr if frame_check(fv[k], fi[k])[0] == 0]
    sample_n = min(3000, len(valid_tr))
    sel_idx = np.sort(rng.choice(valid_tr, size=sample_n, replace=False))

    print("=" * 72)
    print("Step 02: 52 维全特征提取与三步特征筛选复现")
    print("=" * 72)
    print(f"从训练集有效帧中抽样 {sample_n} 帧，实时计算 52 维特征...")

    X52 = np.vstack([extract_full_52_features(fv[k], fi[k]) for k in sel_idx])
    y_sub = y[sel_idx]

    # Step 1: 方差过滤
    X1, names1, dropped1 = variance_filter(X52, FULL_52_FEATURE_NAMES, threshold=1e-6)
    print(f"\n[筛选 1] 方差过滤 (<1e-6): {len(FULL_52_FEATURE_NAMES)} -> {len(names1)}")
    print(f"         剔除 ({len(dropped1)}): {dropped1}")

    # Step 2: 相关性过滤
    X2, names2, dropped2, _ = correlation_filter(X1, y_sub, names1, threshold=0.95)
    print(f"\n[筛选 2] 相关性过滤 (|r|>0.95, 互信息择优): {len(names1)} -> {len(names2)}")
    print(f"         剔除 ({len(dropped2)}): {dropped2}")

    # Step 3: LGBM Gain 排序
    selected, rank_df = lgbm_gain_select(X2, y_sub, names2, cum_ratio=0.95)
    print(f"\n[筛选 3] LGBM Gain 累积 >= 95%: {len(names2)} -> {len(selected)} 维")
    print("\nTop-15 特征排名（5 周期数据集复现）：")
    for _, row in rank_df.head(15).iterrows():
        in_orig = "✓ 原MCU15维" if row["feature"] in MCU_FEATURE_NAMES else "  (仅本次)"
        print(
            f"  {int(row['rank']):2d}. {row['feature']:<22s} "
            f"gain={row['gain_ratio']*100:5.2f}%  cum={row['cumulative_ratio']*100:6.2f}%  {in_orig}"
        )

    overlap = sorted(set(selected) & set(MCU_FEATURE_NAMES))
    print("\n[对比原工程 MCU 15 维特征]")
    print(f"  原工程 15 维 : {MCU_FEATURE_NAMES}")
    print(f"  本次 95% 集合 ({len(selected)} 维): {selected}")
    print(f"  交集 ({len(overlap)} 维) : {overlap}")
    print(
        "  解读：原工程 fft_features.py 直接取原始 FFT 相位 angle(X[h])（未减去 h*phase1），\n"
        "        受采样起始相位影响呈 [-pi, pi] 均匀随机噪声，因此在原工程中被全部筛除；\n"
        "        而本脚本计算物理不变的相对相位 (phase_h - h*phase_1) 后，phase5/phase3 跃居前十！\n"
        "        但为保持与 MCU 现有 15 维特征及低 atan2f 开销一致，后续部署仍沿用原 15 维特征。"
    )

    csv_path = REPORT_OUT_DIR / "step02_feature_selection.csv"
    rank_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    meta_path = REPORT_OUT_DIR / "step02_summary.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            dict(
                n_samples_used=sample_n,
                step1_after=len(names1),
                step1_dropped=dropped1,
                step2_after=len(names2),
                step2_dropped=dropped2,
                step3_selected=selected,
                orig_mcu_15=MCU_FEATURE_NAMES,
                overlap_with_orig=overlap,
            ),
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n已保存: {csv_path} & {meta_path}")


if __name__ == "__main__":
    main()
