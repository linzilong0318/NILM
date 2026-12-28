"""Common utilities: deterministic seeding, device selection, and logging."""
from __future__ import annotations

import logging
import random

import numpy as np
import torch


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure concise stdout logging for training and evaluation scripts."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("nilm")


def set_seed(seed: int = 42) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device(preference: str = "auto") -> torch.device:
    """Pick compute device (`cuda`, `mps`, or `cpu`) without hardcoding hardware."""
    pref = preference.lower()
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
