"""FastAPI cloud serving application for NILM single-load & multi-load inference.

Run locally after training:
    .venv/bin/uvicorn nilm.serving.api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from nilm.config import load_single_load_config
from nilm.models.cnn1d import NILMCNN1D
from nilm.models.ensemble import WeightedEnsemble
from nilm.models.lgbm import LGBMClassifier
from nilm.serving.engine import MultiLoadCloudEngine, SingleLoadEngine
from nilm.training.trainer import load_checkpoint


class SingleFrameRequest(BaseModel):
    voltage: list[float] = Field(..., min_length=640, max_length=640)
    current: list[float] = Field(..., min_length=640, max_length=640)


class MultiLoadRequest(BaseModel):
    features: list[float] = Field(..., min_length=20, max_length=30)


class MultiLoadBatchRequest(BaseModel):
    features_list: list[list[float]] = Field(..., min_length=1)


def create_app(
    single_engine: SingleLoadEngine | None = None,
    multi_engine: MultiLoadCloudEngine | None = None,
    labels: list[str] | None = None,
) -> FastAPI:
    cfg = load_single_load_config()
    label_list = labels or cfg.labels

    app = FastAPI(
        title="NILM Cloud Inference API",
        description="PyTorch CNN1D + LightGBM Non-Intrusive Load Monitoring Service",
        version="0.1.0",
    )

    state: dict[str, Any] = {
        "single": single_engine,
        "multi": multi_engine,
        "labels": label_list,
    }

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "single_load_ready": state["single"] is not None,
            "multi_load_ready": state["multi"] is not None,
        }

    @app.get("/labels")
    def get_labels() -> dict[str, Any]:
        return {"labels": state["labels"], "num_classes": len(state["labels"])}

    @app.post("/predict/single")
    def predict_single(req: SingleFrameRequest) -> dict[str, Any]:
        eng: SingleLoadEngine | None = state["single"]
        if eng is None:
            raise HTTPException(status_code=503, detail="Single-load models not loaded.")
        v = np.asarray(req.voltage, dtype=np.float64)
        i = np.asarray(req.current, dtype=np.float64)
        return eng.predict_frame(v, i)

    @app.post("/predict/multiload")
    def predict_multiload(req: MultiLoadRequest) -> dict[str, Any]:
        eng: MultiLoadCloudEngine | None = state["multi"]
        if eng is None:
            raise HTTPException(status_code=503, detail="Multi-load model not loaded.")
        return eng.predict(req.features)

    @app.post("/predict/multiload/batch")
    def predict_multiload_batch(req: MultiLoadBatchRequest) -> dict[str, Any]:
        eng: MultiLoadCloudEngine | None = state["multi"]
        if eng is None:
            raise HTTPException(status_code=503, detail="Multi-load model not loaded.")
        results = eng.predict_batch(req.features_list)
        return {"results": results, "count": len(results)}

    return app


def _build_default_app() -> FastAPI:
    cfg = load_single_load_config()
    single_eng: SingleLoadEngine | None = None
    multi_eng: MultiLoadCloudEngine | None = None

    lgbm_path = cfg.artifacts_dir / "models" / "lgbm_single.txt"
    cnn_path = cfg.artifacts_dir / "models" / "cnn1d_single.pt"
    if lgbm_path.exists() and cnn_path.exists():
        lgbm = LGBMClassifier.load(lgbm_path)
        cnn = NILMCNN1D(num_classes=cfg.num_classes, dropout=cfg.cnn1d.dropout)
        load_checkpoint(cnn_path, cnn)
        ens = WeightedEnsemble({"lgbm": cfg.ensemble.w_lgbm, "cnn1d": cfg.ensemble.w_cnn1d})
        single_eng = SingleLoadEngine(lgbm, cnn, cfg.labels, ensemble=ens)

    multi_lgbm_path = cfg.artifacts_dir / "multi_load" / "lgbm_multiload.txt"
    if multi_lgbm_path.exists():
        multi_eng = MultiLoadCloudEngine(LGBMClassifier.load(multi_lgbm_path), cfg.labels)

    return create_app(single_engine=single_eng, multi_engine=multi_eng, labels=cfg.labels)


app = _build_default_app()
