"""05. Cloud Evaluation: LightGBM vs PyTorch CNN1D vs Weighted Fusion Ensemble."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from nilm.config import DEFAULT_SINGLE_LOAD_CFG, load_single_load_config
from nilm.data.dataset import WaveformDataset, load_5cycle_dataset
from nilm.data.splits import load_split
from nilm.features.signal_proc import FrameStatus, check_frame_validity
from nilm.models.cnn1d import NILMCNN1D
from nilm.models.ensemble import WeightedEnsemble
from nilm.models.lgbm import LGBMClassifier
from nilm.serving.engine import SingleLoadEngine
from nilm.training.trainer import load_checkpoint
from nilm.utils import select_device, setup_logging


@torch.no_grad()
def _predict_cnn(model: NILMCNN1D, X_wave: np.ndarray, device: torch.device) -> np.ndarray:
    model.to(device).eval()
    loader = DataLoader(WaveformDataset(X_wave, np.zeros(len(X_wave), dtype=np.int64)), batch_size=256)
    chunks = [torch.softmax(model(xb.to(device)), dim=1).cpu().numpy() for xb, _ in loader]
    return np.vstack(chunks)


def _evaluate_pair(
    cfg,
    d: dict[str, np.ndarray],
    split_name: str,
    lgbm_path: Path,
    cnn_path: Path,
    device: torch.device,
) -> dict[str, float]:
    split = load_split(cfg.artifacts_dir / "splits" / f"split_{split_name}.npz")
    lgbm = LGBMClassifier.load(lgbm_path)
    cnn = NILMCNN1D(num_classes=cfg.num_classes, dropout=cfg.cnn1d.dropout)
    load_checkpoint(cnn_path, cnn)
    ensemble = WeightedEnsemble({"lgbm": cfg.ensemble.w_lgbm, "cnn1d": cfg.ensemble.w_cnn1d})

    te = split.test
    y_te = d["y"][te]
    p_lgbm = lgbm.predict_proba(d["X_feat"][te])
    p_cnn = _predict_cnn(cnn, d["X_wave"][te], device)
    p_fused = ensemble.fuse({"lgbm": p_lgbm, "cnn1d": p_cnn})

    valid = np.array([check_frame_validity(d["frame_v"][k], d["frame_i"][k])[0] == FrameStatus.OK for k in te])

    return {
        "n_test": int(len(te)),
        "n_valid": int(valid.sum()),
        "lgbm_acc": float(accuracy_score(y_te, p_lgbm.argmax(1))),
        "cnn1d_acc": float(accuracy_score(y_te, p_cnn.argmax(1))),
        "ensemble_acc": float(accuracy_score(y_te, p_fused.argmax(1))),
        "ensemble_valid_acc": float(accuracy_score(y_te[valid], p_fused[valid].argmax(1))),
        "ensemble_macro_f1": float(f1_score(y_te, p_fused.argmax(1), average="macro", zero_division=0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LightGBM, PyTorch CNN1D, and Fusion Ensemble.")
    parser.add_argument("--config", type=Path, default=DEFAULT_SINGLE_LOAD_CFG)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    logger = setup_logging()
    cfg = load_single_load_config(args.config)
    device = select_device(args.device or cfg.cnn1d.device)
    d = load_5cycle_dataset(cfg.data_path)
    mdir = cfg.artifacts_dir / "models"

    m_time = _evaluate_pair(cfg, d, "temporal", mdir / "lgbm_temporal.txt", mdir / "cnn1d_temporal.pt", device)
    m_rand = _evaluate_pair(cfg, d, "random", mdir / "lgbm_single.txt", mdir / "cnn1d_single.pt", device)

    print("\n================ Single-Load Cloud Benchmark ================")
    print(f"{'Split':<12} {'LGBM':>9} {'PyTorch CNN1D':>15} {'Ensemble':>10} {'Valid-Only':>12} {'Macro-F1':>10}")
    print("-" * 72)
    for tag, m in (("temporal", m_time), ("random", m_rand)):
        print(
            f"{tag:<12} {m['lgbm_acc']*100:8.2f}% {m['cnn1d_acc']*100:14.2f}% "
            f"{m['ensemble_acc']*100:9.2f}% {m['ensemble_valid_acc']*100:11.2f}% "
            f"{m['ensemble_macro_f1']*100:9.2f}%"
        )

    # Smoke-test cloud SingleLoadEngine on 1 real valid frame
    lgbm = LGBMClassifier.load(mdir / "lgbm_single.txt")
    cnn = NILMCNN1D(num_classes=cfg.num_classes, dropout=cfg.cnn1d.dropout)
    load_checkpoint(mdir / "cnn1d_single.pt", cnn)
    eng = SingleLoadEngine(lgbm, cnn, cfg.labels, device=device)
    sample_idx = int(np.flatnonzero(d["y"] == 10)[0])  # Kettle
    pred = eng.predict_frame(d["frame_v"][sample_idx], d["frame_i"][sample_idx])
    logger.info("Cloud SingleLoadEngine smoke test (Kettle): device=%s | conf=%.2f%% | power=%.1f W",
                pred["device"], pred["confidence"] * 100, pred["power_w"])

    rep_path = cfg.artifacts_dir / "reports" / "ensemble_eval.json"
    rep_path.write_text(json.dumps({"temporal": m_time, "random": m_rand}, indent=2), encoding="utf-8")
    logger.info("Saved ensemble evaluation -> %s", rep_path)


if __name__ == "__main__":
    main()
