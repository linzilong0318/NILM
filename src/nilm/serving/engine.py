"""Framework-agnostic cloud inference engines for single-load and multi-load NILM."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from nilm.features.extractor import extract_mcu_features
from nilm.features.signal_proc import FrameStatus, check_frame_validity, extract_cycle_waveform
from nilm.models.cnn1d import NILMCNN1D
from nilm.models.ensemble import WeightedEnsemble
from nilm.models.lgbm import LGBMClassifier
from nilm.multi_load.diff_features import DIFF_20_FEATURE_NAMES


class SingleLoadEngine:
    """End-to-end single-frame inference using LightGBM + PyTorch CNN1D fusion."""

    def __init__(
        self,
        lgbm_model: LGBMClassifier,
        cnn1d_model: NILMCNN1D,
        labels: list[str],
        ensemble: WeightedEnsemble | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.lgbm = lgbm_model
        self.device = device or torch.device("cpu")
        self.cnn1d = cnn1d_model.to(self.device).eval()
        self.labels = list(labels)
        self.ensemble = ensemble or WeightedEnsemble({"lgbm": 0.4 / 0.7, "cnn1d": 0.3 / 0.7})

    @torch.no_grad()
    def predict_frame(self, v: np.ndarray, i: np.ndarray) -> dict[str, Any]:
        status, info = check_frame_validity(v, i)
        feat_vec, pw = extract_mcu_features(v, i)

        if status == FrameStatus.NO_LOAD:
            return {
                "status": "no_load",
                "label_id": -1,
                "device": "无负载",
                "confidence": 0.0,
                "power_w": round(pw.p_active, 2),
                "probabilities": {},
            }
        if status == FrameStatus.INVALID:
            return {
                "status": "invalid",
                "label_id": -2,
                "device": "无效帧",
                "confidence": 0.0,
                "power_w": round(pw.p_active, 2),
                "reason": info.get("reason", "invalid"),
                "probabilities": {},
            }

        p_lgbm = self.lgbm.predict_proba(feat_vec.reshape(1, -1))
        wave = extract_cycle_waveform(i, quantize_q7=False)
        x_t = torch.from_numpy(wave).unsqueeze(0).unsqueeze(0).to(self.device)
        p_cnn = torch.softmax(self.cnn1d(x_t), dim=1).cpu().numpy()

        fused = self.ensemble.fuse({"lgbm": p_lgbm, "cnn1d": p_cnn})[0]
        label_id = int(np.argmax(fused))
        return {
            "status": "ok",
            "label_id": label_id,
            "device": self.labels[label_id],
            "confidence": round(float(fused[label_id]), 6),
            "power_w": round(pw.p_active, 2),
            "probabilities": {
                self.labels[k]: round(float(fused[k]), 6) for k in range(len(self.labels))
            },
        }


class MultiLoadCloudEngine:
    """Cloud inference engine accepting the 30-dim differential feature API contract."""

    INPUT_DIM = 30
    EFFECTIVE_DIM = 20

    def __init__(self, lgbm_model: LGBMClassifier, labels: list[str]) -> None:
        self.lgbm = lgbm_model
        self.labels = list(labels)

    def predict(self, feature_vector: list[float] | np.ndarray) -> dict[str, Any]:
        vec = np.asarray(feature_vector, dtype=np.float64).ravel()
        if len(vec) < self.EFFECTIVE_DIM:
            vec = np.pad(vec, (0, self.INPUT_DIM - len(vec)))
        eff = np.nan_to_num(vec[: self.EFFECTIVE_DIM], nan=0.0)

        proba = self.lgbm.predict_proba(eff.reshape(1, -1))[0]
        label_id = int(np.argmax(proba))
        fmap = dict(zip(DIFF_20_FEATURE_NAMES, eff.tolist()))

        return {
            "device": self.labels[label_id],
            "label_id": label_id,
            "confidence": round(float(proba[label_id]), 6),
            "device_power": round(abs(fmap["delta_p"]), 2),
            "pre_power": round(fmap["pre_p"], 2),
            "post_power": round(fmap["post_p"], 2),
            "probabilities": {
                self.labels[k]: round(float(proba[k]), 6) for k in range(len(self.labels))
            },
        }

    def predict_batch(self, feature_vectors: list[list[float]] | np.ndarray) -> list[dict[str, Any]]:
        arr = np.asarray(feature_vectors, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return [self.predict(arr[k]) for k in range(len(arr))]
