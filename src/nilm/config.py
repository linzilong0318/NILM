"""Typed configuration dataclasses loaded from YAML files under `configs/`."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SINGLE_LOAD_CFG = REPO_ROOT / "configs" / "single_load.yaml"
DEFAULT_MULTI_LOAD_CFG = REPO_ROOT / "configs" / "multi_load.yaml"


@dataclass(frozen=True)
class FrameThresholds:
    v_rms_min: float = 1.0
    i_rms_min: float = 0.1
    p_active_min: float = 5.0
    waveform_min: float = 1.2
    cycle_dev_max: float = 0.25


@dataclass(frozen=True)
class SignalConfig:
    fs: int = 6400
    f0: float = 50.0
    period: int = 128
    cycles: int = 5
    vi_bins: int = 128
    thresholds: FrameThresholds = field(default_factory=FrameThresholds)

    @property
    def frame_len(self) -> int:
        return self.period * self.cycles


@dataclass(frozen=True)
class SplitConfig:
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    temporal_gap_windows: int = 5


@dataclass(frozen=True)
class LGBMConfig:
    num_leaves: int = 15
    learning_rate: float = 0.1
    n_estimators: int = 50
    min_child_samples: int = 10
    feature_fraction: float = 0.9
    bagging_fraction: float = 0.8
    bagging_freq: int = 1
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 20


@dataclass(frozen=True)
class CNN1DConfig:
    input_len: int = 128
    epochs: int = 35
    batch_size: int = 128
    lr: float = 3e-3
    weight_decay: float = 2e-4
    dropout: float = 0.3
    use_class_weight: bool = True
    device: str = "auto"


@dataclass(frozen=True)
class EnsembleConfig:
    w_lgbm: float = 0.4 / 0.7
    w_cnn1d: float = 0.3 / 0.7


@dataclass(frozen=True)
class SingleLoadConfig:
    seed: int
    data_path: Path
    artifacts_dir: Path
    signal: SignalConfig
    split: SplitConfig
    lgbm: LGBMConfig
    cnn1d: CNN1DConfig
    ensemble: EnsembleConfig
    labels: list[str]
    mcu_features: list[str]

    @property
    def num_classes(self) -> int:
        return len(self.labels)

    @property
    def label2id(self) -> dict[str, int]:
        return {name: idx for idx, name in enumerate(self.labels)}

    @property
    def id2label(self) -> dict[int, str]:
        return {idx: name for idx, name in enumerate(self.labels)}


def _resolve_path(raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (REPO_ROOT / p)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_single_load_config(path: str | Path = DEFAULT_SINGLE_LOAD_CFG) -> SingleLoadConfig:
    raw = load_yaml(path)
    sig_raw = raw["signal"]
    thr_raw = sig_raw.get("thresholds", {})
    signal_cfg = SignalConfig(
        fs=int(sig_raw["fs"]),
        f0=float(sig_raw["f0"]),
        period=int(sig_raw["period"]),
        cycles=int(sig_raw["cycles"]),
        vi_bins=int(sig_raw["vi_bins"]),
        thresholds=FrameThresholds(**thr_raw),
    )
    return SingleLoadConfig(
        seed=int(raw["seed"]),
        data_path=_resolve_path(raw["data_path"]),
        artifacts_dir=_resolve_path(raw["artifacts_dir"]),
        signal=signal_cfg,
        split=SplitConfig(**raw["split"]),
        lgbm=LGBMConfig(**raw["lgbm"]),
        cnn1d=CNN1DConfig(**raw["cnn1d"]),
        ensemble=EnsembleConfig(**raw["ensemble"]),
        labels=list(raw["labels"]),
        mcu_features=list(raw["mcu_features"]),
    )


def load_multi_load_config(path: str | Path = DEFAULT_MULTI_LOAD_CFG) -> dict[str, Any]:
    raw = load_yaml(path)
    raw["diff_data_dir"] = _resolve_path(raw["diff_data_dir"])
    raw["reference_pipeline_dir"] = _resolve_path(raw["reference_pipeline_dir"])
    raw["artifacts_dir"] = _resolve_path(raw["artifacts_dir"])
    return raw
