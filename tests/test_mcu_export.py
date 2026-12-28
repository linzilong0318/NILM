"""Unit tests for the PyTorch -> MCU deployment bridge (BN folding, Q7 PTQ, CMSIS reorder)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from nilm.deployment.quantize_nnom import (
    export_pytorch_cnn1d_to_nnom,
    fold_pytorch_cnn1d,
    forward_folded_float,
    reorder_dense_weights_cmsis_opt,
    simulate_nnom_int8,
)
from nilm.models.cnn1d import NILMCNN1D


def test_pytorch_bn_folding_exact_equivalence() -> None:
    torch.manual_seed(123)
    model = NILMCNN1D(num_classes=20, dropout=0.0)
    # Run a few dummy train steps so BN running stats become non-trivial
    model.train()
    for _ in range(3):
        model(torch.randn(16, 1, 128) * 2.0 + 0.5)
    model.eval()

    x_np = np.random.default_rng(0).uniform(-1.0, 1.0, size=(8, 128)).astype(np.float32)
    with torch.no_grad():
        pt_logits = model(torch.from_numpy(x_np).unsqueeze(1)).numpy()

    folded = fold_pytorch_cnn1d(model)
    np_logits = forward_folded_float(x_np, folded)["dense_1"]
    assert np.max(np.abs(pt_logits - np_logits)) < 1e-5


def test_cmsis_dense_weight_reorder_matches_local_fc_opt() -> None:
    """Verify 4x4 CMSIS-NN weight interleaving produces identical dot products."""
    rng = np.random.default_rng(1)
    W_q = rng.integers(-60, 60, size=(20, 64), dtype=np.int8)
    x_q = rng.integers(-60, 60, size=(64,), dtype=np.int8)

    W_opt = reorder_dense_weights_cmsis_opt(W_q)
    assert W_opt.shape == (20 * 64,)

    # Simulate local_fully_connected_q7_opt inner loop on W_opt
    out_opt = np.zeros(20, dtype=np.int32)
    idx = 0
    for r in range(0, 20, 4):
        s0 = s1 = s2 = s3 = 0
        for c in range(0, 64, 4):
            a1, a3, a2, a4 = int(x_q[c]), int(x_q[c + 1]), int(x_q[c + 2]), int(x_q[c + 3])
            b1, b3, b2, b4 = int(W_opt[idx]), int(W_opt[idx + 1]), int(W_opt[idx + 2]), int(W_opt[idx + 3])
            idx += 4
            s0 += a1 * b1 + a2 * b2
            s1 += a1 * b3 + a2 * b4
            b1, b3, b2, b4 = int(W_opt[idx]), int(W_opt[idx + 1]), int(W_opt[idx + 2]), int(W_opt[idx + 3])
            idx += 4
            s2 += a1 * b1 + a2 * b2
            s3 += a1 * b3 + a2 * b4
            b1, b3, b2, b4 = int(W_opt[idx]), int(W_opt[idx + 1]), int(W_opt[idx + 2]), int(W_opt[idx + 3])
            idx += 4
            s0 += a3 * b1 + a4 * b2
            s1 += a3 * b3 + a4 * b4
            b1, b3, b2, b4 = int(W_opt[idx]), int(W_opt[idx + 1]), int(W_opt[idx + 2]), int(W_opt[idx + 3])
            idx += 4
            s2 += a3 * b1 + a4 * b2
            s3 += a3 * b3 + a4 * b4
        out_opt[r : r + 4] = [s0, s1, s2, s3]

    expected = W_q.astype(np.int32) @ x_q.astype(np.int32)
    assert np.array_equal(out_opt, expected)


def test_export_pytorch_cnn1d_to_nnom_header(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = NILMCNN1D(num_classes=20, dropout=0.0).eval()
    x_calib = np.random.default_rng(0).uniform(-1.0, 1.0, size=(32, 128)).astype(np.float32)
    hdr = tmp_path / "weights_cnn1d.h"

    info = export_pytorch_cnn1d_to_nnom(model, x_calib, hdr)
    assert hdr.exists()
    assert info["weight_bytes"] == 13892
    text = hdr.read_text(encoding="utf-8")
    assert "nnom_model_create" in text
    assert "TENSOR_CONV1D_KERNEL_0" in text

    p_sim = simulate_nnom_int8(x_calib[:4], info["qspec"])
    assert p_sim.shape == (4, 20)
    assert np.all((p_sim >= 0.0) & (p_sim <= 1.0))
