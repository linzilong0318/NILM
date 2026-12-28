"""07. [Edge/MCU Bridge] Export PyTorch CNN1D + LightGBM -> C Headers -> Verify in `edge_mcu/`."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score

from nilm.config import DEFAULT_SINGLE_LOAD_CFG, REPO_ROOT, load_single_load_config
from nilm.data.dataset import load_5cycle_dataset
from nilm.data.splits import load_split
from nilm.deployment.export_lgbm_c import export_lgbm_to_c
from nilm.deployment.golden import generate_golden_header, generate_golden_large_bin
from nilm.deployment.quantize_nnom import export_pytorch_cnn1d_to_nnom, simulate_nnom_int8
from nilm.models.cnn1d import NILMCNN1D
from nilm.models.ensemble import WeightedEnsemble
from nilm.models.lgbm import LGBMClassifier
from nilm.training.trainer import load_checkpoint
from nilm.utils import setup_logging


def _run_mcu_make(model_mode: str, target: str) -> str:
    cmd = ["make", "-C", str(REPO_ROOT / "edge_mcu"), f"MODEL={model_mode}", target]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return proc.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PyTorch CNN1D & LightGBM to MCU C and verify.")
    parser.add_argument("--config", type=Path, default=DEFAULT_SINGLE_LOAD_CFG)
    parser.add_argument("--skip-c-verify", action="store_true")
    args = parser.parse_args()

    logger = setup_logging()
    cfg = load_single_load_config(args.config)
    d = load_5cycle_dataset(cfg.data_path)
    split = load_split(cfg.artifacts_dir / "splits" / "split_random.npz")

    mdir = cfg.artifacts_dir / "models"
    out_dir = cfg.artifacts_dir / "mcu_export"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load trained cloud models (LightGBM + PyTorch NILMCNN1D)
    lgbm = LGBMClassifier.load(mdir / "lgbm_single.txt")
    cnn = NILMCNN1D(num_classes=cfg.num_classes, dropout=cfg.cnn1d.dropout)
    load_checkpoint(mdir / "cnn1d_single.pt", cnn)
    ensemble = WeightedEnsemble({"lgbm": cfg.ensemble.w_lgbm, "cnn1d": cfg.ensemble.w_cnn1d})

    # 2. Export LightGBM -> flat C arrays
    assert lgbm.booster is not None
    lgbm_info = export_lgbm_to_c(
        lgbm.booster,
        out_dir=out_dir,
        n_features=len(cfg.mcu_features),
        X_verify=d["X_feat"][split.test],
        y_verify=d["y"][split.test],
    )
    logger.info("Exported LightGBM -> C: %d trees | %.2f KB Flash | max_diff=%.3e",
                lgbm_info["n_trees"], lgbm_info["flash_kb"], lgbm_info["max_prob_diff_vs_lgbm"])

    # 3. Export PyTorch NILMCNN1D -> BN fold -> INT8 Q7 PTQ -> NNoM header
    calib_idx = []
    for c in range(cfg.num_classes):
        calib_idx.extend(split.val[d["y"][split.val] == c][:10].tolist())
    x_calib = d["X_wave"][np.array(calib_idx)].astype(np.float32)

    cnn_info = export_pytorch_cnn1d_to_nnom(cnn, x_calib, out_dir / "weights_cnn1d.h")
    p_int8_sim = simulate_nnom_int8(d["X_wave"][split.test], cnn_info["qspec"])
    int8_sim_acc = float(accuracy_score(d["y"][split.test], p_int8_sim.argmax(1)))
    logger.info("Exported PyTorch CNN1D -> NNoM INT8: %.2f KB Flash | BN fold err=%.3e | INT8 sim acc=%.2f%%",
                cnn_info["weight_kb"], cnn_info["bn_fold_max_err"], int8_sim_acc * 100)

    # 4. Generate golden test vectors (43 edge-case frames + 1000 large-scale frames)
    generate_golden_header(d, split.test, lgbm, cnn, ensemble, out_dir / "golden_vectors.h", cfg.num_classes)
    large_stats = generate_golden_large_bin(
        d, split.test, lgbm, cnn, ensemble, out_dir / "golden_large.bin", cfg.num_classes
    )
    logger.info("Generated golden vectors -> %s (valid=%d/1000, PyTorch CNN float=%.2f%%)",
                out_dir, int(large_stats["n_valid"]), large_stats["cnn_float_valid_acc"] * 100)

    c_log = ""
    if not args.skip_c_verify:
        logger.info("Compiling & running real C99 MCU firmware in `edge_mcu/` (MODEL=reproduced)...")
        out_small = _run_mcu_make("reproduced", "test-small")
        out_large = _run_mcu_make("reproduced", "test-large")
        out_orig = _run_mcu_make("original", "test-large")
        out_size = _run_mcu_make("reproduced", "size")

        for label, text, marker in (
            ("REPRODUCED 43-frame", out_small, "===== 结果 ====="),
            ("REPRODUCED 1000-frame", out_large, "===== 大规模金标评估"),
            ("ORIGINAL 1000-frame baseline", out_orig, "===== 大规模金标评估"),
        ):
            pos = text.find(marker)
            snippet = text[pos : pos + 720] if pos >= 0 else text[-720:]
            print(f"\n--- {label} ---\n{snippet.strip()}")

        print(f"\n--- Object Footprint (edge_mcu) ---\n{out_size.strip()}")
        c_log = out_small + "\n" + out_large + "\n" + out_orig + "\n" + out_size

    rep_dir = cfg.artifacts_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "mcu_export_report.json").write_text(
        json.dumps(
            {
                "lgbm_export": lgbm_info,
                "cnn1d_export": {k: v for k, v in cnn_info.items() if k != "qspec"},
                "cnn1d_int8_sim_test_acc": int8_sim_acc,
                "golden_large_float_stats": large_stats,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if c_log:
        (rep_dir / "mcu_c_verification.log").write_text(c_log, encoding="utf-8")
    logger.info("Saved MCU export & verification reports -> %s", rep_dir)


if __name__ == "__main__":
    main()
