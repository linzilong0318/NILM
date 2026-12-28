"""Unit tests for PyTorch CNN1D / CNN2D, LightGBM, Ensemble, and TorchTrainer."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from nilm.data.dataset import WaveformDataset
from nilm.models.cnn1d import NILMCNN1D
from nilm.models.cnn2d import NILMCNN2D
from nilm.models.ensemble import WeightedEnsemble
from nilm.models.lgbm import LGBMClassifier
from nilm.training.trainer import TorchTrainer, load_checkpoint


def test_pytorch_cnn1d_forward_params_and_grad() -> None:
    model = NILMCNN1D(num_classes=20, dropout=0.3)
    assert model.count_parameters(include_bn_buffers=True) == 14340

    x = torch.randn(4, 1, 128)
    logits = model(x)
    assert logits.shape == (4, 20)

    loss = logits.sum()
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()


def test_pytorch_cnn2d_forward() -> None:
    model = NILMCNN2D(num_classes=20)
    x = torch.randn(2, 1, 128, 128)
    logits = model(x)
    assert logits.shape == (2, 20)


def test_trainer_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(32, 128)).astype(np.float32)
    y = rng.integers(0, 5, size=(32,), dtype=np.int64)

    loader = DataLoader(WaveformDataset(X, y), batch_size=8, shuffle=True)
    model = NILMCNN1D(num_classes=5, dropout=0.0)
    trainer = TorchTrainer(model, device=torch.device("cpu"), lr=1e-3)
    ckpt = tmp_path / "cnn1d.pt"
    res = trainer.fit(loader, loader, epochs=2, checkpoint_path=ckpt, log_every=99)
    assert ckpt.exists()
    assert res.best_epoch >= 1

    model_reloaded = NILMCNN1D(num_classes=5, dropout=0.0)
    load_checkpoint(ckpt, model_reloaded)
    model.eval()
    model_reloaded.eval()
    xt = torch.from_numpy(X[:4]).unsqueeze(1)
    assert torch.allclose(model(xt), model_reloaded(xt), atol=1e-6)


def test_lgbm_and_weighted_ensemble(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(90, 15))
    y = np.repeat(np.arange(3), 30)
    X[:30, 0] += 5.0
    X[30:60, 1] += 5.0
    X[60:, 2] += 5.0

    clf = LGBMClassifier(num_classes=3, n_estimators=10, early_stopping_rounds=0)
    clf.fit(X, y)
    p1 = clf.predict_proba(X[:5])
    assert p1.shape == (5, 3)

    save_p = clf.save(tmp_path / "中文路径_lgbm.txt")
    clf2 = LGBMClassifier.load(save_p)
    assert np.allclose(p1, clf2.predict_proba(X[:5]), atol=1e-12)

    ens = WeightedEnsemble({"lgbm": 0.4, "cnn1d": 0.3})
    p_cnn = np.full((5, 3), 1.0 / 3.0)
    fused = ens.fuse({"lgbm": p1, "cnn1d": p_cnn})
    assert np.allclose(fused.sum(axis=1), 1.0, atol=1e-6)
