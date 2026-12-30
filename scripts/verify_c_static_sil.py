"""Software-in-the-Loop (SIL) parity verifier for `edge_mcu_static/` (Route B C99 MCU).

1. Compiles `edge_mcu_static` (`nilm_cli`, `test_nilm`, `footprint`) with strict C99 flags.
2. Runs all 32 embedded C unit tests.
3. Quantizes all 58 real float64 1-second raw clips (`data/jiaxing/raw_clips/`) to int16,
   compares all 58 x 27 = 1,566 features between Python (`extract_phase27_features`) and
   C99 (`nilm_compact_extract_i16`), and verifies C guarded open-set decisions.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nilm.features.phase_compact import (
    EDGE_I_SCALE,
    EDGE_V_SCALE,
    PHASE27_FEATURE_NAMES,
    extract_phase27_features,
    quantize_vi_int16,
)


def main() -> None:
    fw_dir = ROOT / "edge_mcu_static"
    print("=" * 78)
    print("Route B Static C99 MCU SIL Verification (`edge_mcu_static/`)")
    print("=" * 78)

    # 1. Build & run 32 C unit tests
    subprocess.run(["make", "-C", str(fw_dir), "all", "footprint", "test"], check=True)
    cli = fw_dir / "build" / "nilm_cli"
    fp_json = json.loads(subprocess.check_output([str(cli), "footprint"], text=True))
    print(f"\n[1] Static Memory Context: {fp_json['ctx_bytes']:,} B "
          f"(I/O union={fp_json['io_bytes']:,} B, Workspace union={fp_json['workspace_bytes']:,} B, "
          f"RAM limit={fp_json['ram_limit_bytes']:,} B)")

    # 2. Verify 58 x 27 = 1,566 features + C guarded open-set predictions
    clips_dir = ROOT / "data" / "jiaxing" / "raw_clips"
    rows = list(csv.DictReader((clips_dir / "manifest.csv").open("r", encoding="utf-8-sig")))

    max_err = 0.0
    worst_feat = ""
    ood_total = ood_rej = in_total = in_accept_ok = all21_ok = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for row in rows:
            bn = Path(row["clip_file"]).name
            ch = int(row["branch"])
            truth = row["true_class"].strip()
            in_multi = int(row["in_multiload_classes"]) == 1

            d = np.load(clips_dir / bn)
            v = np.asarray(d[f"MCB{ch}_V"], dtype=np.float64)
            i = np.asarray(d[f"MCB{ch}_I"], dtype=np.float64)
            vq, iq = quantize_vi_int16(v, i, EDGE_V_SCALE, EDGE_I_SCALE)

            # Dequantized int16 input -> Python reference (exact same input seen by C)
            py_feat = extract_phase27_features(vq.astype(np.float64) * EDGE_V_SCALE,
                                               iq.astype(np.float64) * EDGE_I_SCALE)

            # nilm_cli reads float64 binary and quantizes internally using identical rounding
            v_bin = tmp / "v.bin"
            i_bin = tmp / "i.bin"
            v.tofile(v_bin)
            i.tofile(i_bin)

            c_a21 = json.loads(
                subprocess.check_output(
                    [str(cli), "analyze", "--vbin", str(v_bin), "--ibin", str(i_bin), "--model", "all21"],
                    text=True,
                )
            )
            c_feat_dict = c_a21["features"]
            c_feat = np.array([float(c_feat_dict[name]) for name in PHASE27_FEATURE_NAMES], dtype=np.float64)
            errs = np.abs(c_feat - py_feat)
            idx_max = int(np.argmax(errs))
            if float(errs[idx_max]) > max_err:
                max_err = float(errs[idx_max])
                worst_feat = PHASE27_FEATURE_NAMES[idx_max]

            if c_a21["top1"] == truth:
                all21_ok += 1

            c_mul = json.loads(
                subprocess.check_output(
                    [str(cli), "analyze", "--vbin", str(v_bin), "--ibin", str(i_bin), "--model", "multiload"],
                    text=True,
                )
            )
            if in_multi:
                in_total += 1
                if c_mul["accepted"] and c_mul["top1"] == truth:
                    in_accept_ok += 1
            else:
                ood_total += 1
                if not c_mul["accepted"]:
                    ood_rej += 1

    print(f"\n[2] Python vs C99 Feature Parity (58 clips x 27 dims = {len(rows) * 27} points):")
    print(f"    Max absolute error = {max_err:.3e} (worst feature: {worst_feat})  [threshold < 1e-6]")
    print(f"\n[3] C99 End-to-End Quantized Open-Set Decisions (58 Real Clips):")
    print(f"    all21 top-1 accuracy         : {all21_ok}/{len(rows)} ({all21_ok/len(rows):.1%})")
    print(f"    multiload in-scope accept+ok : {in_accept_ok}/{in_total} ({in_accept_ok/in_total:.1%})")
    print(f"    multiload OOD rejection      : {ood_rej}/{ood_total} ({ood_rej/ood_total:.1%})")
    print(f"    multiload overall open-set   : {in_accept_ok + ood_rej}/{len(rows)} ({(in_accept_ok + ood_rej)/len(rows):.1%})")

    assert max_err < 1e-6, f"Feature parity failed: max_err={max_err}"
    assert ood_rej == ood_total, f"Expected 100% OOD rejection, got {ood_rej}/{ood_total}"
    print("\nSIL PARITY CHECK PASSED!")


if __name__ == "__main__":
    main()
