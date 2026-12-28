"""03. Train LightGBM Classifier (Strict Temporal Block Split vs Random Split Audit)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from nilm.config import DEFAULT_SINGLE_LOAD_CFG, load_single_load_config
from nilm.data.dataset import load_5cycle_dataset
from nilm.data.splits import save_split, split_stratified_random, split_temporal_block
from nilm.features.signal_proc import FrameStatus, check_frame_validity
from nilm.models.lgbm import LGBMClassifier
from nilm.utils import set_seed, setup_logging


def _eval_split(
    cfg,
    X: np.ndarray,
    y: np.ndarray,
    fv: np.ndarray,
    fi: np.ndarray,
    split,
) -> tuple[LGBMClassifier, dict[str, float]]:
    model = LGBMClassifier(
        num_classes=cfg.num_classes,
        params={
            "num_leaves": cfg.lgbm.num_leaves,
            "learning_rate": cfg.lgbm.learning_rate,
            "min_child_samples": cfg.lgbm.min_child_samples,
            "feature_fraction": cfg.lgbm.feature_fraction,
            "bagging_fraction": cfg.lgbm.bagging_fraction,
            "bagging_freq": cfg.lgbm.bagging_freq,
            "reg_lambda": cfg.lgbm.reg_lambda,
        },
        n_estimators=cfg.lgbm.n_estimators,
        early_stopping_rounds=cfg.lgbm.early_stopping_rounds,
        seed=cfg.seed,
    )
    model.fit(
        X[split.train], y[split.train],
        X[split.val], y[split.val],
        feature_names=cfg.mcu_features,
    )
    p_va = model.predict_proba(X[split.val])
    p_te = model.predict_proba(X[split.test])
    valid_mask = np.array([check_frame_validity(fv[k], fi[k])[0] == FrameStatus.OK for k in split.test])

    metrics = {
        "n_train": int(len(split.train)),
        "n_val": int(len(split.val)),
        "n_test": int(len(split.test)),
        "n_trees": model.num_trees,
        "val_acc": float(accuracy_score(y[split.val], p_va.argmax(1))),
        "test_acc": float(accuracy_score(y[split.test], p_te.argmax(1))),
        "test_valid_acc": float(accuracy_score(y[split.test][valid_mask], p_te[valid_mask].argmax(1))),
        "test_macro_f1": float(f1_score(y[split.test], p_te.argmax(1), average="macro", zero_division=0)),
    }
    return model, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train single-load LightGBM models.")
    parser.add_argument("--config", type=Path, default=DEFAULT_SINGLE_LOAD_CFG)
    args = parser.parse_args()

    logger = setup_logging()
    cfg = load_single_load_config(args.config)
    set_seed(cfg.seed)

    d = load_5cycle_dataset(cfg.data_path)
    X, y, loads, fv, fi = d["X_feat"], d["y"], d["load"], d["frame_v"], d["frame_i"]

    split_dir = cfg.artifacts_dir / "splits"
    split_time = split_temporal_block(
        loads,
        train_ratio=cfg.split.train_ratio,
        val_ratio=cfg.split.val_ratio,
        gap_windows=cfg.split.temporal_gap_windows,
    )
    split_rand = split_stratified_random(
        y, loads,
        test_ratio=cfg.split.test_ratio,
        val_ratio=cfg.split.val_ratio,
        seed=cfg.seed,
    )
    save_split(split_time, split_dir / "split_temporal.npz")
    save_split(split_rand, split_dir / "split_random.npz")

    model_time, m_time = _eval_split(cfg, X, y, fv, fi, split_time)
    model_rand, m_rand = _eval_split(cfg, X, y, fv, fi, split_rand)

    logger.info("[Temporal Block Split — leakage-free] Val=%.2f%% | Test=%.2f%% (valid=%.2f%%) | F1=%.2f%%",
                m_time["val_acc"] * 100, m_time["test_acc"] * 100,
                m_time["test_valid_acc"] * 100, m_time["test_macro_f1"] * 100)
    logger.info("[Random Split — original baseline]     Val=%.2f%% | Test=%.2f%% (valid=%.2f%%) | F1=%.2f%%",
                m_rand["val_acc"] * 100, m_rand["test_acc"] * 100,
                m_rand["test_valid_acc"] * 100, m_rand["test_macro_f1"] * 100)

    model_dir = cfg.artifacts_dir / "models"
    model_time.save(model_dir / "lgbm_temporal.txt")
    model_rand.save(model_dir / "lgbm_single.txt")

    rep_path = cfg.artifacts_dir / "reports" / "lgbm_metrics.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(
        json.dumps({"temporal": m_time, "random": m_rand}, indent=2),
        encoding="utf-8",
    )
    logger.info("Saved LightGBM models -> %s & metrics -> %s", model_dir, rep_path)


if __name__ == "__main__":
    main()
