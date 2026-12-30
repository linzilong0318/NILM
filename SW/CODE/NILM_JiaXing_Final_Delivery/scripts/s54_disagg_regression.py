"""重算两场六支路分解，保留 outputs/disagg 既有预测作对照。"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nilm_jx import config as C
from nilm_jx.disaggregate import build_phase_features, power_based, sparse, nmf, synthesizer
from nilm_jx.fusion import fuse_disagg_median


def replay(sid):
    feat = build_phase_features(sid, verbose=False)
    bus, truth = feat["p_bus"], feat["p_br"]
    archived = {}
    for tag in ("A2_share", "B_sparse", "C_nmf_prior", "D_synth"):
        path = Path(C.OUTPUT_ROOT, "disagg", f"{sid}_{tag}.npz")
        with np.load(path) as z:
            for key, expected in (("t", feat["t"]), ("P_bus", bus), ("P_true", truth)):
                np.testing.assert_allclose(z[key], expected, rtol=0, atol=0.001)
            archived[tag] = z["P_hat"]
    current = {
        "A2_share": power_based.run(bus, verbose=False)["P2"],
        "B_sparse": sparse.run(feat, lam_frac=0.10, verbose=False)["P_hat"],
        "C_nmf_prior": nmf.run(feat, random_init=False, verbose=False)["P_hat"],
        "D_synth": synthesizer.run(feat, verbose=False)["P_hat"],
    }

    def score(methods, save=False):
        fused, residual = fuse_disagg_median(methods, bus, return_unassigned=True)
        np.testing.assert_allclose(fused.sum(axis=1) + residual, np.maximum(bus, 0), atol=1e-6)
        if save:
            np.savez_compressed(Path(C.OUTPUT_ROOT, "disagg", f"{sid}_aligned.npz"),
                                t=feat["t"], P_bus=bus, P_true=truth, P_hat=fused,
                                unassigned_w=residual, **methods)
        out = {}
        for tag, pred in {**methods, "median": fused}.items():
            err = pred - truth
            out[tag] = {"mae_w": float(np.abs(err).mean()),
                        "r2": float(1 - (err**2).sum() / ((truth - truth.mean())**2).sum()),
                        "branch_mae_w": np.abs(err).mean(axis=0).tolist()}
        for seconds in (60, 900):
            # 连续 1 s 样本分块，保留末段不足一窗的实有样本。
            sums = np.add.reduceat(fused - truth, np.arange(0, len(bus), seconds), axis=0)
            out["median"][f"mae_{seconds}s_kwh"] = float(np.abs(sums).mean() / 3.6e6)
        out["median"]["unassigned_kwh"] = float(residual.sum() / 3.6e6)
        out["median"]["branch_energy_error_pct"] = (
            100 * np.abs((fused - truth).sum(axis=0)) / truth.sum(axis=0)).tolist()
        return out

    return {"windows": len(bus), "archived": score(archived), "recomputed": score(current, save=True)}


if __name__ == "__main__":
    result = {sid: replay(sid) for sid in ("PM_1127_A", "PM_1127_B")}
    dest = Path(C.METRIC_ROOT, "disagg_regression.json")
    dest.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(dest)
