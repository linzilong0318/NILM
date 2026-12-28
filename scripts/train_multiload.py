"""06. Multi-Load Differential Benchmark (LGBM + PyTorch CNN2D on V-I Images + Cloud API)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from nilm.config import DEFAULT_MULTI_LOAD_CFG, DEFAULT_SINGLE_LOAD_CFG, load_multi_load_config, load_single_load_config
from nilm.data.dataset import VIImageDataset
from nilm.models.cnn2d import NILMCNN2D
from nilm.models.lgbm import LGBMClassifier
from nilm.multi_load.diff_features import DIFF_20_FEATURE_NAMES
from nilm.serving.engine import MultiLoadCloudEngine
from nilm.training.trainer import TorchTrainer
from nilm.utils import select_device, set_seed, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-load differential LGBM + PyTorch CNN2D benchmark.")
    parser.add_argument("--config", type=Path, default=DEFAULT_MULTI_LOAD_CFG)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    logger = setup_logging()
    mcfg = load_multi_load_config(args.config)
    scfg = load_single_load_config(DEFAULT_SINGLE_LOAD_CFG)
    set_seed(int(mcfg["seed"]))
    device = select_device(args.device or mcfg["cnn2d"]["device"])

    diff_dir: Path = mcfg["diff_data_dir"]
    df = pd.read_csv(diff_dir / "diff_features.csv", encoding="utf-8-sig")
    vi_imgs = np.load(diff_dir / "diff_vi_images.npz")["images"].astype(np.float32)

    logger.info("Multi-load differential dataset: %d events (multi=%d, single=%d, classes=%d)",
                len(df), int((df["source"] == "multi").sum()),
                int((df["source"] == "single").sum()), df["label"].nunique())

    # 1. Strict 3-fold stratified CV on classes with >= 3 samples (19 classes, 151 events)
    counts = df["label"].value_counts()
    valid_labels = sorted(counts[counts >= int(mcfg["cv"]["min_class_samples"])].index.tolist())
    mask_cv = df["label"].isin(valid_labels).values
    df_cv = df[mask_cv].reset_index(drop=True)
    vi_cv = vi_imgs[mask_cv]
    l2i = {lab: idx for idx, lab in enumerate(valid_labels)}
    X_tab = df_cv[DIFF_20_FEATURE_NAMES].values.astype(np.float64)
    y_cv = df_cv["label"].map(l2i).values.astype(np.int64)

    skf = StratifiedKFold(n_splits=int(mcfg["cv"]["n_splits"]), shuffle=True, random_state=int(mcfg["seed"]))
    oof_lgbm = np.zeros_like(y_cv)
    oof_cnn2d = np.zeros_like(y_cv)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tab, y_cv), 1):
        # Tabular differential LightGBM
        clf = LGBMClassifier(
            num_classes=len(valid_labels),
            params={"num_leaves": 7, "learning_rate": 0.05, "min_child_samples": 2, "subsample": 0.8},
            n_estimators=120,
            early_stopping_rounds=0,
            seed=int(mcfg["seed"]),
        )
        clf.fit(X_tab[tr_idx], y_cv[tr_idx])
        oof_lgbm[va_idx] = clf.predict(X_tab[va_idx])

        # PyTorch 2D-CNN on 128x128 differential V-I trajectory images (cloud-only model)
        set_seed(int(mcfg["seed"]) + fold)
        cnn2d = NILMCNN2D(num_classes=len(valid_labels), dropout=0.4)
        trainer = TorchTrainer(
            cnn2d,
            device=device,
            lr=float(mcfg["cnn2d"]["lr"]),
            weight_decay=float(mcfg["cnn2d"]["weight_decay"]),
        )
        tr_loader = DataLoader(VIImageDataset(vi_cv[tr_idx], y_cv[tr_idx]), batch_size=int(mcfg["cnn2d"]["batch_size"]), shuffle=True)
        va_loader = DataLoader(VIImageDataset(vi_cv[va_idx], y_cv[va_idx]), batch_size=32, shuffle=False)
        trainer.fit(tr_loader, va_loader, epochs=int(mcfg["cnn2d"]["epochs"]), log_every=999)
        oof_cnn2d[va_idx] = trainer.predict_proba(va_loader).argmax(1)

    lgbm_cv_acc = float(accuracy_score(y_cv, oof_lgbm))
    lgbm_cv_f1 = float(f1_score(y_cv, oof_lgbm, average="macro", zero_division=0))
    cnn2d_cv_acc = float(accuracy_score(y_cv, oof_cnn2d))
    cnn2d_cv_f1 = float(f1_score(y_cv, oof_cnn2d, average="macro", zero_division=0))

    logger.info("[Strict 3-Fold CV, 151 events / 19 classes]")
    logger.info("  Diff-LGBM     : Acc=%.2f%% | Macro-F1=%.2f%%", lgbm_cv_acc * 100, lgbm_cv_f1 * 100)
    logger.info("  PyTorch CNN2D : Acc=%.2f%% | Macro-F1=%.2f%% (128x128 V-I images)", cnn2d_cv_acc * 100, cnn2d_cv_f1 * 100)

    # 2. Fit full 20-class multi-load LGBM for cloud serving & benchmark on 30-dim API samples
    X_all = df[DIFF_20_FEATURE_NAMES].values.astype(np.float64)
    y_all = df["label"].map(scfg.label2id).values.astype(np.int64)
    full_lgbm = LGBMClassifier(
        num_classes=scfg.num_classes,
        params={"num_leaves": 7, "learning_rate": 0.05, "min_child_samples": 1},
        n_estimators=120,
        early_stopping_rounds=0,
        seed=int(mcfg["seed"]),
    )
    full_lgbm.fit(X_all, y_all, feature_names=DIFF_20_FEATURE_NAMES)
    out_dir: Path = mcfg["artifacts_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    full_lgbm.save(out_dir / "lgbm_multiload.txt")

    engine = MultiLoadCloudEngine(full_lgbm, scfg.labels)
    df_cloud = pd.read_csv(diff_dir / "cloud_test_samples.csv", encoding="utf-8-sig")
    cols_30 = [f"f{i}" for i in range(20)] + [f"r{i}" for i in range(10)]
    X_30 = df_cloud[cols_30].values.astype(np.float64)

    t0 = time.perf_counter()
    preds = engine.predict_batch(X_30)
    ms_per_sample = (time.perf_counter() - t0) * 1000.0 / len(X_30)
    cloud_acc = float(np.mean([p["device"] == y_t for p, y_t in zip(preds, df_cloud["label"])]))
    logger.info("MultiLoadCloudEngine (30-dim API, %d samples): latency=%.3f ms/sample | seen-set acc=%.2f%%",
                len(X_30), ms_per_sample, cloud_acc * 100)

    # 3. Summarize recorded multi-load energy disaggregation reference scenarios
    pipe_dir: Path = mcfg["reference_pipeline_dir"]
    scenarios = []
    if pipe_dir.exists():
        print("\nRecorded Multi-Load Energy Disaggregation Reference Scenarios:")
        for scen in sorted(pipe_dir.iterdir()):
            ev_p, en_p = scen / "events.csv", scen / "energy_by_device.csv"
            if ev_p.exists() and en_p.exists():
                df_ev = pd.read_csv(ev_p, encoding="utf-8-sig")
                df_en = pd.read_csv(en_p, encoding="utf-8-sig")
                wh = float(df_en["total_energy_wh"].sum()) if len(df_en) else 0.0
                top = str(df_en.iloc[0]["device"]) if len(df_en) else "-"
                print(f"  {scen.name:<10s}: events={len(df_ev):4d} | devices={len(df_en):2d} | total={wh:9.1f} Wh (Top1: {top})")
                scenarios.append({"scenario": scen.name, "events": len(df_ev), "energy_wh": round(wh, 2), "top_device": top})

    rep_path = scfg.artifacts_dir / "reports" / "multiload_metrics.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(
        json.dumps(
            {
                "n_events": int(len(df)),
                "cv_lgbm_acc": lgbm_cv_acc,
                "cv_lgbm_macro_f1": lgbm_cv_f1,
                "cv_pytorch_cnn2d_acc": cnn2d_cv_acc,
                "cv_pytorch_cnn2d_macro_f1": cnn2d_cv_f1,
                "cloud_api_latency_ms": round(ms_per_sample, 4),
                "reference_scenarios": scenarios,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Saved multi-load report -> %s", rep_path)


if __name__ == "__main__":
    main()
