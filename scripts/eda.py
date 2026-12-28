"""01. Exploratory Data Analysis & Signal Integrity Audit on `dataset_5cycle.npz`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nilm.config import DEFAULT_SINGLE_LOAD_CFG, load_single_load_config
from nilm.data.dataset import load_5cycle_dataset
from nilm.features.extractor import extract_mcu_features
from nilm.features.signal_proc import (
    FrameStatus,
    check_frame_validity,
    compute_power_phasor,
    extract_cycle_waveform,
)
from nilm.utils import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NILM 5-cycle dataset EDA & quality audit.")
    parser.add_argument("--config", type=Path, default=DEFAULT_SINGLE_LOAD_CFG)
    args = parser.parse_args()

    logger = setup_logging()
    cfg = load_single_load_config(args.config)
    d = load_5cycle_dataset(cfg.data_path)

    fv, fi = d["frame_v"], d["frame_i"]
    X_feat, X_wave, y = d["X_feat"], d["X_wave"], d["y"]

    logger.info("Dataset: %s | frames=%d | classes=%d", cfg.data_path.name, len(y), cfg.num_classes)
    logger.info("Shapes: frame_v=%s (%s), frame_i=%s (%s), X_feat=%s, X_wave=%s",
                fv.shape, fv.dtype, fi.shape, fi.dtype, X_feat.shape, X_wave.shape)

    # 1. Verify feature extraction mirrors cached dataset features
    sample_idx = np.linspace(0, len(y) - 1, 200, dtype=int)
    max_feat_err = 0.0
    max_wave_err = 0.0
    for k in sample_idx:
        feat_calc, _ = extract_mcu_features(fv[k], fi[k])
        wave_calc = extract_cycle_waveform(fi[k])
        rel = float(np.max(np.abs(feat_calc - X_feat[k]) / (1.0 + np.abs(X_feat[k]))))
        max_feat_err = max(max_feat_err, rel)
        max_wave_err = max(max_wave_err, float(np.max(np.abs(wave_calc - X_wave[k]))))

    logger.info("Formula parity vs cached npz (200 frames): feat_rel_err=%.3e, wave_abs_err=%.3e",
                max_feat_err, max_wave_err)

    # 2. Per-class frame status & int16 quantization resolution audit
    print("\nID  Class       Frames    OK  NoLoad  Invalid   I_rms(A)    P(W)   UniqueI(frame0)")
    print("-" * 82)
    per_class = []
    totals = {FrameStatus.OK: 0, FrameStatus.NO_LOAD: 0, FrameStatus.INVALID: 0}

    for cid in range(cfg.num_classes):
        idx = np.flatnonzero(y == cid)
        counts = {FrameStatus.OK: 0, FrameStatus.NO_LOAD: 0, FrameStatus.INVALID: 0}
        i_rms_vals, p_vals = [], []
        for k in idx:
            st, info = check_frame_validity(fv[k], fi[k], cfg.signal.thresholds)
            counts[st] += 1
            totals[st] += 1
            i_rms_vals.append(float(info["i_rms"]))
            p_vals.append(compute_power_phasor(fv[k], fi[k]).p_active)

        uniq_i = int(len(np.unique(fi[idx[0]])))
        name = cfg.id2label[cid]
        print(
            f"{cid:2d}  {name:<8s}   {len(idx):5d}  {counts[FrameStatus.OK]:4d}  "
            f"{counts[FrameStatus.NO_LOAD]:6d}  {counts[FrameStatus.INVALID]:7d}  "
            f"{np.mean(i_rms_vals):9.2f}  {np.mean(p_vals):7.1f}  {uniq_i:10d}"
        )
        per_class.append(
            {
                "class_id": cid,
                "label": name,
                "n_frames": int(len(idx)),
                "ok": counts[FrameStatus.OK],
                "no_load": counts[FrameStatus.NO_LOAD],
                "invalid": counts[FrameStatus.INVALID],
                "mean_i_rms": round(float(np.mean(i_rms_vals)), 3),
                "mean_p_w": round(float(np.mean(p_vals)), 2),
                "unique_i_levels": uniq_i,
            }
        )

    fan_idx = np.flatnonzero(y == 15)
    fan_nz = float(np.mean(fi[fan_idx] != 0))
    print("-" * 82)
    print(f"Total: OK={totals[FrameStatus.OK]}, NO_LOAD={totals[FrameStatus.NO_LOAD]}, "
          f"INVALID={totals[FrameStatus.INVALID]}")
    print(f"[Audit] Fan (class 15) non-zero current ratio = {fan_nz:.2%} "
          "(caused by original int16 k=1 A/LSB quantization).")

    out_path = cfg.artifacts_dir / "reports" / "eda_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "n_frames": int(len(y)),
                "max_feat_rel_err": max_feat_err,
                "max_wave_abs_err": max_wave_err,
                "fan_nonzero_ratio": fan_nz,
                "per_class": per_class,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Saved EDA report -> %s", out_path)


if __name__ == "__main__":
    main()
