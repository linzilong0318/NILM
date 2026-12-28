"""Unit tests for cloud inference engines and FastAPI REST endpoints."""
from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from nilm.models.cnn1d import NILMCNN1D
from nilm.models.lgbm import LGBMClassifier
from nilm.serving.api import create_app
from nilm.serving.engine import MultiLoadCloudEngine, SingleLoadEngine


def _dummy_lgbm(n_features: int, n_classes: int = 3) -> LGBMClassifier:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(60, n_features))
    y = np.repeat(np.arange(n_classes), 20)
    clf = LGBMClassifier(num_classes=n_classes, n_estimators=5, early_stopping_rounds=0)
    clf.fit(X, y)
    return clf


def test_fastapi_single_and_multiload_endpoints() -> None:
    labels = ["LED灯", "烧水壶", "微波炉"]
    single_eng = SingleLoadEngine(_dummy_lgbm(15, 3), NILMCNN1D(num_classes=3), labels)
    multi_eng = MultiLoadCloudEngine(_dummy_lgbm(20, 3), labels)
    app = create_app(single_engine=single_eng, multi_engine=multi_eng, labels=labels)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["single_load_ready"] is True
    assert r_health.json()["multi_load_ready"] is True

    r_labels = client.get("/labels")
    assert r_labels.status_code == 200
    assert r_labels.json()["num_classes"] == 3

    # Single-load valid sine frame
    t = np.arange(640) / 6400.0
    v = (220.0 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 50.0 * t)).tolist()
    i = (5.0 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 50.0 * t)).tolist()
    r_single = client.post("/predict/single", json={"voltage": v, "current": i})
    assert r_single.status_code == 200
    body = r_single.json()
    assert body["status"] == "ok"
    assert body["device"] in labels

    # Multi-load 30-dim differential vector
    vec30 = [2000.0, 10.0, 0.0, 100.0] + [0.1] * 16 + [0.0] * 10
    r_multi = client.post("/predict/multiload", json={"features": vec30})
    assert r_multi.status_code == 200
    assert r_multi.json()["device"] in labels
    assert r_multi.json()["pre_power"] == 100.0
    assert r_multi.json()["post_power"] == 2000.0
