"""Waveform & V-I trajectory data loaders and PyTorch `Dataset` implementations."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def load_5cycle_dataset(path: Path) -> dict[str, np.ndarray]:
    """Load `dataset_5cycle.npz` into memory as a plain numpy dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


class WaveformDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset yielding channel-first 1D current waveforms `(1, L)` and class IDs."""

    def __init__(
        self,
        waveforms: np.ndarray,
        labels: np.ndarray,
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.waveforms = np.asarray(waveforms, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        wave = self.waveforms[idx]
        if self.transform is not None:
            wave = self.transform(wave)
        # PyTorch Conv1d expects (C, L) = (1, 128)
        x = torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32)).unsqueeze(0)
        y = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return x, y


class VIImageDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset yielding single-channel 2D V-I trajectory images `(1, H, W)`."""

    def __init__(self, images: np.ndarray, labels: np.ndarray) -> None:
        self.images = np.asarray(images, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx]
        x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)).unsqueeze(0)
        y = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return x, y
