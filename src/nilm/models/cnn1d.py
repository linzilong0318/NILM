"""PyTorch 1D-CNN for single-cycle current waveform classification.

Architecture (14,340 total parameters, strictly Conv -> BN -> ReLU for lossless BN folding):
    Input: (B, 1, 128)
    Block 1: Conv1d(1 -> 16, k=8, same) -> BatchNorm1d(16) -> ReLU -> MaxPool1d(2)   -> (B, 16, 64)
    Block 2: Conv1d(16 -> 32, k=4, same) -> BatchNorm1d(32) -> ReLU -> MaxPool1d(2)  -> (B, 32, 32)
    Block 3: Conv1d(32 -> 64, k=3, same) -> BatchNorm1d(64) -> ReLU -> GAP           -> (B, 64)
    Head:    Linear(64 -> 64) -> ReLU -> Dropout(p) -> Linear(64 -> num_classes)     -> (B, 20)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU1d(nn.Module):
    """Conv1d with explicit Keras/NNoM-aligned 'same' padding + BatchNorm1d + ReLU."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        self.pad_left = (kernel_size - 1) // 2
        self.pad_right = kernel_size - 1 - self.pad_left
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=0)
        self.bn = nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.1)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, L)
        x = F.pad(x, (self.pad_left, self.pad_right))
        x = self.conv(x)
        x = self.bn(x)
        return self.act(x)


class NILMCNN1D(nn.Module):
    """Lightweight 1D-CNN for 128-point power-cycle current waveform classification."""

    def __init__(self, num_classes: int = 20, dropout: float = 0.3) -> None:
        super().__init__()
        self.num_classes = num_classes

        self.block1 = ConvBNReLU1d(1, 16, kernel_size=8)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.block2 = ConvBNReLU1d(16, 32, kernel_size=4)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.block3 = ConvBNReLU1d(32, 64, kernel_size=3)

        self.fc1 = nn.Linear(64, 64)
        self.act_fc = nn.ReLU(inplace=False)
        self.dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(64, num_classes)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv1d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm1d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 128)
        x = self.pool1(self.block1(x))  # -> (B, 16, 64)
        x = self.pool2(self.block2(x))  # -> (B, 32, 32)
        x = self.block3(x)              # -> (B, 64, 32)
        x = x.mean(dim=-1)              # GlobalAveragePooling1D -> (B, 64)
        x = self.dropout(self.act_fc(self.fc1(x)))  # -> (B, 64)
        return self.fc2(x)              # -> (B, num_classes)

    def count_parameters(self, include_bn_buffers: bool = False) -> int:
        n_params = sum(p.numel() for p in self.parameters())
        if include_bn_buffers:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm1d):
                    n_params += m.running_mean.numel() + m.running_var.numel()
        return n_params
