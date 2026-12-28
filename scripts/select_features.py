"""02. 52-dim Feature Extraction & 3-Stage Feature Selection Experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nilm.config import DEFAULT_SINGLE_LOAD_CFG, load_single_load_config
from nilm.data.dataset import load_5cycle_dataset
from nilm.data.splits import split_temporal_block
from nilm.features.extractor import (
    FULL_52_FEATURE_NAMES,
    MCU_15_FEATURE_NAMES,
    extract_full_52_features,
)
from nilm.features.selection import run_feature_selection
from nilm.features.signal_proc import FrameStatus, check_frame_validity
from nilm.utils import set_seed, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 52 -> 15 three-stage feature selection.")
    parser.add_argument("--config", type=Path, default=DEFAULT_SINGLE_LOAD_CFG)
    parser.add_argument("--max-samples", type=int, default=3000)
    args = parser.parse_args()

    logger = setup_logging()
    cfg = load_single_load_config(args.config)
    set_seed(cfg.seed)

    d = load_5cycle_dataset(cfg.data_path)
    fv, fi, y, loads = d["frame_v"], d["frame_i"], d["y"], d["load"]

    # Fit feature selection strictly on temporal training split to prevent leakage
    split = split_temporal_block(
        loads,
        train_ratio=cfg.split.train_ratio,
        val_ratio=cfg.split.val_ratio,
        gap_windows=cfg.split.temporal_gap_windows,
    )
    valid_tr = [int(k) for k in split.train if check_frame_validity(fv[k], fi[k])[0] == FrameStatus.OK]
    rng = np.random.default_rng(cfg.seed)
    idx = np.sort(rng.choice(valid_tr, size=min(args.max_samples, len(valid_tr)), replace=False))
    y_sub = y[idx]

    logger.info("Extracting 52 candidate features on %d valid training frames...", len(idx))
    X52_rel = np.vstack([extract_full_52_features(fv[k], fi[k], relative_phase=True) for k in idx])
    res_rel = run_feature_selection(X52_rel, y_sub, FULL_52_FEATURE_NAMES, num_classes=cfg.num_classes, seed=cfg.seed)

    logger.info("With relative phase (phase_h - h*phase_1): 52 -> %d (var) -> %d (corr) -> %d (95%% gain)",
                52 - len(res_rel.step1_dropped),
                52 - len(res_rel.step1_dropped) - len(res_rel.step2_dropped),
                len(res_rel.selected_features))

    print("\nTop-15 Features (using physically invariant relative harmonic phase):")
    for _, row in res_rel.ranking_df.head(15).iterrows():
        tag = "[in MCU-15]" if row["feature"] in MCU_15_FEATURE_NAMES else ""
        print(f"  {int(row['rank']):2d}. {row['feature']:<22s} gain={row['gain_ratio']*100:5.2f}%  "
              f"cum={row['cumulative_ratio']*100:6.2f}%  {tag}")

    # Quick contrast with unreferenced raw FFT phase (reproducing why original repo dropped all phases)
    X52_raw = np.vstack([extract_full_52_features(fv[k], fi[k], relative_phase=False) for k in idx])
    res_raw = run_feature_selection(X52_raw, y_sub, FULL_52_FEATURE_NAMES, num_classes=cfg.num_classes, seed=cfg.seed)
    phase_ranks_rel = res_rel.ranking_df[res_rel.ranking_df["feature"].str.startswith("phase")]["rank"].min()
    phase_ranks_raw = res_raw.ranking_df[res_raw.ranking_df["feature"].str.startswith("phase")]["rank"].min()
    logger.info("Phase audit: best rank with relative phase = #%d vs raw FFT phase = #%d",
                int(phase_ranks_rel), int(phase_ranks_raw))

    rep_dir = cfg.artifacts_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    res_rel.ranking_df.to_csv(rep_dir / "feature_selection_ranking.csv", index=False)
    (rep_dir / "feature_selection_summary.json").write_text(
        json.dumps(
            {
                "n_samples": int(len(idx)),
                "selected_relative_phase": res_rel.selected_features,
                "selected_raw_phase": res_raw.selected_features,
                "best_phase_rank_relative": int(phase_ranks_rel),
                "best_phase_rank_raw": int(phase_ranks_raw),
                "mcu_15_features": MCU_15_FEATURE_NAMES,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Saved feature selection outputs -> %s", rep_dir)


if __name__ == "__main__":
    main()
