"""Idiomatic PyTorch trainer: device-agnostic, AdamW + CosineLR, checkpointing, AMP-ready."""
from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logger = logging.getLogger("nilm")


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    val_loss: float
    val_acc: float
    lr: float


@dataclass
class TrainResult:
    best_epoch: int
    best_val_acc: float
    elapsed_sec: float
    history: list[EpochMetrics]


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    """Securely load checkpoint saved by `TorchTrainer` using `weights_only=True`."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt


class TorchTrainer:
    """Standard supervised trainer for PyTorch classification models."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        lr: float = 3e-3,
        weight_decay: float = 2e-4,
        class_weights: np.ndarray | None = None,
        max_grad_norm: float = 5.0,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.max_grad_norm = max_grad_norm

        weight_tensor = (
            torch.as_tensor(class_weights, dtype=torch.float32, device=device)
            if class_weights is not None
            else None
        )
        self.criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.use_amp = device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

    def train_one_epoch(self, dataloader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        n_samples = 0

        for x, y in dataloader:
            x = x.to(self.device, non_blocking=self.device.type == "cuda")
            y = y.to(self.device, non_blocking=self.device.type == "cuda")

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(x)
                loss = self.criterion(logits, y)

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
                self.optimizer.step()

            batch_n = y.size(0)
            total_loss += float(loss.item()) * batch_n
            n_samples += batch_n

        return total_loss / max(n_samples, 1)

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for x, y in dataloader:
            x = x.to(self.device, non_blocking=self.device.type == "cuda")
            y = y.to(self.device, non_blocking=self.device.type == "cuda")
            logits = self.model(x)
            loss = self.criterion(logits, y)
            batch_n = y.size(0)
            total_loss += float(loss.item()) * batch_n
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += batch_n

        return total_loss / max(total, 1), correct / max(total, 1)

    @torch.no_grad()
    def predict_proba(self, dataloader: DataLoader) -> np.ndarray:
        self.model.eval()
        chunks: list[np.ndarray] = []
        for batch in dataloader:
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            x = x.to(self.device, non_blocking=self.device.type == "cuda")
            probs = torch.softmax(self.model(x), dim=1)
            chunks.append(probs.cpu().numpy())
        return np.vstack(chunks).astype(np.float32)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 35,
        checkpoint_path: Path | None = None,
        log_every: int = 5,
    ) -> TrainResult:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(epochs, 1), eta_min=1e-5
        )

        best_val_acc = -1.0
        best_epoch = 0
        best_state = copy.deepcopy(self.model.state_dict())
        history: list[EpochMetrics] = []
        t0 = time.perf_counter()

        for epoch in range(1, epochs + 1):
            lr_now = float(self.optimizer.param_groups[0]["lr"])
            tr_loss = self.train_one_epoch(train_loader)
            va_loss, va_acc = self.evaluate(val_loader)
            scheduler.step()

            history.append(
                EpochMetrics(
                    epoch=epoch,
                    train_loss=tr_loss,
                    val_loss=va_loss,
                    val_acc=va_acc,
                    lr=lr_now,
                )
            )
            if va_acc > best_val_acc:
                best_val_acc = va_acc
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                if checkpoint_path is not None:
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "epoch": epoch,
                            "val_acc": best_val_acc,
                            "model_state_dict": best_state,
                            "optimizer_state_dict": self.optimizer.state_dict(),
                        },
                        checkpoint_path,
                    )

            if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
                logger.info(
                    "Epoch %2d/%d | lr=%.5f | train_loss=%.4f | val_loss=%.4f | "
                    "val_acc=%.2f%% (best=%.2f%% @%d)",
                    epoch, epochs, lr_now, tr_loss, va_loss,
                    va_acc * 100.0, best_val_acc * 100.0, best_epoch,
                )

        self.model.load_state_dict(best_state)
        return TrainResult(
            best_epoch=best_epoch,
            best_val_acc=best_val_acc,
            elapsed_sec=round(time.perf_counter() - t0, 2),
            history=history,
        )
