"""04. Train PyTorch `NILMCNN1D` (Temporal Block Split + Random Split Baseline)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader

from nilm.config import DEFAULT_SINGLE_LOAD_CFG, load_single_load_config
from nilm.data.dataset import WaveformDataset, load_5cycle_dataset
from nilm.data.splits import load_split, save_split, split_stratified_random, split_temporal_block
from nilm.features.signal_proc import FrameStatus, check_frame_validity
from nilm.models.cnn1d import NILMCNN1D
from nilm.training.trainer import TorchTrainer
from nilm.utils import select_device, set_seed, setup_logging


def _train_one_split(
    cfg,
    X_wave: np.ndarray,
    y: np.ndarray,
    fv: np.ndarray,
    fi: np.ndarray,
    split,
    device,
    ckpt_path: Path,
    epochs: int,
) -> dict[str, float]:
    set_seed(cfg.seed)
    pin = device.type == "cuda"

    tr_loader = DataLoader(
        WaveformDataset(X_wave[split.train], y[split.train]),
        batch_size=cfg.cnn1d.batch_size,
        shuffle=True,
        pin_memory=pin,
        drop_last=True,
    )
    va_loader = DataLoader(
        WaveformDataset(X_wave[split.val], y[split.val]),
        batch_size=256,
        shuffle=False,
        pin_memory=pin,
    )
    te_loader = DataLoader(
        WaveformDataset(X_wave[split.test], y[split.test]),
        batch_size=256,
        shuffle=False,
        pin_memory=pin,
    )

    cw = (
        compute_class_weight("balanced", classes=np.arange(cfg.num_classes), y=y[split.train])
        if cfg.cnn1d.use_class_weight
        else None
    )
    model = NILMCNN1D(num_classes=cfg.num_classes, dropout=cfg.cnn1d.dropout)
    trainer = TorchTrainer(
        model=model,
        device=device,
        lr=cfg.cnn1d.lr,
        weight_decay=cfg.cnn1d.weight_decay,
        class_weights=cw,
    )
    res = trainer.fit(tr_loader, va_loader, epochs=epochs, checkpoint_path=ckpt_path, log_every=10)

    p_te = trainer.predict_proba(te_loader)
    valid_mask = np.array([check_frame_validity(fv[k], fi[k])[0] == FrameStatus.OK for k in split.test])

    return {
        "params": model.count_parameters(include_bn_buffers=True),
        "trainable_params": model.count_parameters(include_bn_buffers=False),
        "best_epoch": res.best_epoch,
        "elapsed_sec": res.elapsed_sec,
        "val_acc": res.best_val_acc,
        "test_acc": float(accuracy_score(y[split.test], p_te.argmax(1))),
        "test_valid_acc": float(accuracy_score(y[split.test][valid_mask], p_te[valid_mask].argmax(1))),
        "test_macro_f1": float(f1_score(y[split.test], p_te.argmax(1), average="macro", zero_division=0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch NILMCNN1D classifier.")
    parser.add_argument("--config", type=Path, default=DEFAULT_SINGLE_LOAD_CFG)
    parser.add_argument("--device", type=str, default=None, help="Override device: auto|cpu|mps|cuda")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    args = parser.parse_args()

    logger = setup_logging()
    cfg = load_single_load_config(args.config)
    device = select_device(args.device or cfg.cnn1d.device)
    epochs = args.epochs or cfg.cnn1d.epochs
    logger.info("PyTorch device: %s | epochs=%d", device, epochs)

    d = load_5cycle_dataset(cfg.data_path)
    X_wave, y, loads, fv, fi = d["X_wave"], d["y"], d["load"], d["frame_v"], d["frame_i"]

    split_dir = cfg.artifacts_dir / "splits"
    time_path = split_dir / "split_temporal.npz"
    rand_path = split_dir / "split_random.npz"
    split_time = (
        load_split(time_path)
        if time_path.exists()
        else save_split(
            split_temporal_block(loads, cfg.split.train_ratio, cfg.split.val_ratio, cfg.split.temporal_gap_windows),
            time_path,
        ) and load_split(time_path)
    )
    split_rand = (
        load_split(rand_path)
        if rand_path.exists()
        else save_split(
            split_stratified_random(y, loads, cfg.split.test_ratio, cfg.split.val_ratio, cfg.seed),
            rand_path,
        ) and load_split(rand_path)
    )

    model_dir = cfg.artifacts_dir / "models"
    logger.info("--- Training PyTorch NILMCNN1D on Temporal Block Split (leakage-free) ---")
    m_time = _train_one_split(
        cfg, X_wave, y, fv, fi, split_time, device, model_dir / "cnn1d_temporal.pt", epochs
    )
    logger.info("[Temporal] Val=%.2f%% | Test=%.2f%% (valid=%.2f%%) | F1=%.2f%% (%.1fs)",
                m_time["val_acc"] * 100, m_time["test_acc"] * 100,
                m_time["test_valid_acc"] * 100, m_time["test_macro_f1"] * 100, m_time["elapsed_sec"])

    logger.info("--- Training PyTorch NILMCNN1D on Stratified Random Split (MCU baseline) ---")
    m_rand = _train_one_split(
        cfg, X_wave, y, fv, fi, split_rand, device, model_dir / "cnn1d_single.pt", epochs
    )
    logger.info("[Random]   Val=%.2f%% | Test=%.2f%% (valid=%.2f%%) | F1=%.2f%% (%.1fs)",
                m_rand["val_acc"] * 100, m_rand["test_acc"] * 100,
                m_rand["test_valid_acc"] * 100, m_rand["test_macro_f1"] * 100, m_rand["elapsed_sec"])

    rep_path = cfg.artifacts_dir / "reports" / "cnn1d_metrics.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps({"temporal": m_time, "random": m_rand}, indent=2), encoding="utf-8")
    logger.info("Saved PyTorch checkpoints -> %s & metrics -> %s", model_dir, rep_path)


if __name__ == "__main__":
    main()
