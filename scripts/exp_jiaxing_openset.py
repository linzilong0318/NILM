"""Experiment: Open-set recognition, dual-domain phase guard, and 2-shot field enrollment.

Compares Route A (LightGBM) and Route B (compact16 + phase20 DualDomainGuardedKNN)
on the JiaXing multi-load and 21-class datasets, evaluates 58 real float64 raw clips
for out-of-distribution rejection, and demonstrates leave-one-session 2-shot enrollment.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nilm.features.phase_compact import PHASE27_FEATURE_NAMES, extract_phase27_features
from nilm.models.lgbm import LGBMClassifier
from nilm.models.open_set_knn import DualDomainGuardedKNN, OpenSetKNN


def load_jiaxing_dataset(name: str) -> dict[str, np.ndarray]:
    path = ROOT / "data" / "jiaxing" / name / "dataset.npz"
    raw = np.load(path, allow_pickle=True)
    feat_names = [str(f) for f in raw["feat_names"]]
    idx27 = [feat_names.index(f) for f in PHASE27_FEATURE_NAMES]
    return {
        "X104": np.asarray(raw["X"], dtype=np.float64),
        "X27": np.asarray(raw["X"][:, idx27], dtype=np.float64),
        "y": np.asarray(raw["y"]).astype(str),
        "group": np.asarray(raw["group"]).astype(str),
        "session": np.asarray(raw["session"]).astype(str),
        "split": np.asarray(raw["split"]).astype(str),
        "fold": np.asarray(raw["fold"], dtype=int),
    }


def eval_group_5fold(X27: np.ndarray, y: np.ndarray, folds: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    knn_accs, lgbm_accs = [], []
    classes_all = np.unique(y)
    cls_to_id = {c: i for i, c in enumerate(classes_all)}
    y_int = np.array([cls_to_id[c] for c in y], dtype=int)

    for f in sorted(np.unique(folds)):
        tr = folds != f
        te = folds == f
        # Route B: compact16 kNN (Fisher + z-score strictly inside train fold)
        knn = OpenSetKNN(topk=16, k=5, candidate_cols=list(range(21)))
        knn.fit(X27[tr], y[tr], groups=groups[tr])
        knn_pred = knn.predict_labels(X27[te])
        knn_accs.append(float(accuracy_score(y[te], knn_pred)))

        # Route A: LightGBM on the exact same 27 features
        tr_classes = np.unique(y_int[tr])
        remap = {old: new for new, old in enumerate(tr_classes)}
        inv_remap = {new: old for old, new in remap.items()}
        y_tr_local = np.array([remap[v] for v in y_int[tr]], dtype=int)
        lgbm = LGBMClassifier(
            num_classes=len(tr_classes),
            params={"num_leaves": 15, "learning_rate": 0.1, "min_child_samples": 5},
            n_estimators=50,
            seed=42,
        )
        lgbm.fit(X27[tr], y_tr_local)
        pred_local = lgbm.predict(X27[te])
        pred_orig = np.array([classes_all[inv_remap[int(p)]] for p in pred_local], dtype=object)
        lgbm_accs.append(float(accuracy_score(y[te], pred_orig)))

    return {
        "knn_compact16_gcv_mean": float(np.mean(knn_accs)),
        "knn_compact16_gcv_std": float(np.std(knn_accs)),
        "lgbm_phase27_gcv_mean": float(np.mean(lgbm_accs)),
        "lgbm_phase27_gcv_std": float(np.std(lgbm_accs)),
    }


def eval_58_raw_clips(model_multi: DualDomainGuardedKNN, model_all21: OpenSetKNN) -> dict[str, object]:
    clips_dir = ROOT / "data" / "jiaxing" / "raw_clips"
    manifest_path = clips_dir / "manifest.csv"
    rows = list(csv.DictReader(manifest_path.open("r", encoding="utf-8-sig")))

    in_scope_total = in_scope_base_ok = in_scope_guard_ok = 0
    ood_total = ood_base_rej = ood_guard_rej = 0
    base_acc_n = base_acc_ok = guard_acc_n = guard_acc_ok = 0
    all21_ok = 0

    for row in rows:
        bn = Path(row["clip_file"]).name
        ch = int(row["branch"])
        truth = row["true_class"].strip()
        in_multi = int(row["in_multiload_classes"]) == 1

        d = np.load(clips_dir / bn)
        feat27 = extract_phase27_features(d[f"MCB{ch}_V"], d[f"MCB{ch}_I"])

        p21 = model_all21.predict_one(feat27)
        if p21.top1_label == truth:
            all21_ok += 1

        pm = model_multi.predict_one(feat27)
        base_accept = pm.score >= pm.threshold
        guard_accept = pm.accepted

        if base_accept:
            base_acc_n += 1
            if in_multi and pm.top1_label == truth:
                base_acc_ok += 1
        if guard_accept:
            guard_acc_n += 1
            if in_multi and pm.top1_label == truth:
                guard_acc_ok += 1

        if in_multi:
            in_scope_total += 1
            if base_accept and pm.top1_label == truth:
                in_scope_base_ok += 1
            if guard_accept and pm.top1_label == truth:
                in_scope_guard_ok += 1
        else:
            ood_total += 1
            if not base_accept:
                ood_base_rej += 1
            if not guard_accept:
                ood_guard_rej += 1

    return {
        "n_clips": len(rows),
        "all21_top1_acc": all21_ok / len(rows),
        "compact16_only": {
            "in_scope_accept_correct": f"{in_scope_base_ok}/{in_scope_total}",
            "ood_rejection_rate": ood_base_rej / max(ood_total, 1),
            "ood_rejected": f"{ood_base_rej}/{ood_total}",
            "accepted_precision": base_acc_ok / max(base_acc_n, 1),
            "overall_openset_acc": (in_scope_base_ok + ood_base_rej) / len(rows),
        },
        "compact16_plus_phase20_guard": {
            "in_scope_accept_correct": f"{in_scope_guard_ok}/{in_scope_total}",
            "ood_rejection_rate": ood_guard_rej / max(ood_total, 1),
            "ood_rejected": f"{ood_guard_rej}/{ood_total}",
            "accepted_precision": guard_acc_ok / max(guard_acc_n, 1),
            "overall_openset_acc": (in_scope_guard_ok + ood_guard_rej) / len(rows),
        },
    }


def eval_leave_one_session_enrollment(ds_multi: dict[str, np.ndarray]) -> dict[str, object]:
    """Reproduce leave-one-session + few-shot field enrollment (0 -> 2 -> 5 windows/class)."""
    X104, y, sess, groups = ds_multi["X104"], ds_multi["y"], ds_multi["session"], ds_multi["group"]
    results: dict[str, dict[str, float]] = {}
    weights = []
    agg = {0: [], 2: [], 5: []}

    for held_out in ("AM", "PM_batch1"):
        tr = sess != held_out
        te = sess == held_out
        te_idx = np.where(te)[0]
        weights.append(len(te_idx))

        sess_res: dict[str, float] = {}
        for n_shot in (0, 2, 5):
            seed_accs = []
            for seed in (7, 17, 27):
                rng = np.random.default_rng(seed)
                enroll_idx = []
                keep_te_idx = []
                for cls in sorted(set(y[te_idx].tolist())):
                    cls_te = te_idx[y[te_idx] == cls]
                    if n_shot > 0 and cls_te.size > n_shot:
                        chosen = rng.choice(cls_te, size=n_shot, replace=False)
                        enroll_idx.extend(chosen.tolist())
                        rest = np.setdiff1d(cls_te, chosen)
                        keep_te_idx.extend(rest.tolist())
                    else:
                        keep_te_idx.extend(cls_te.tolist())

                model = OpenSetKNN(topk=30, k=5)
                model.fit(X104[tr], y[tr], groups=groups[tr])
                if enroll_idx:
                    e_arr = np.array(enroll_idx, dtype=int)
                    model.enroll_samples(X104[e_arr], y[e_arr])
                k_arr = np.array(keep_te_idx, dtype=int)
                preds = model.predict_labels(X104[k_arr])
                seed_accs.append(float(accuracy_score(y[k_arr], preds)))
            sess_res[f"shot_{n_shot}"] = float(np.mean(seed_accs))
            agg[n_shot].append(float(np.mean(seed_accs)))
        results[held_out] = sess_res

    w = np.asarray(weights, dtype=np.float64)
    results["weighted_avg"] = {
        f"shot_{n}": float(np.sum(np.asarray(agg[n]) * w) / w.sum()) for n in (0, 2, 5)
    }
    return results


def main() -> None:
    print("=" * 78)
    print("JiaXing NILM Experiment 1: Closed-Set vs Honest Group-CV, Open-Set Guard & Enrollment")
    print("=" * 78)

    ds_all21 = load_jiaxing_dataset("steady_all21")
    ds_multi = load_jiaxing_dataset("steady_multiload")

    # 1. Train fixed-split models + Group 5-fold CV comparison
    tr21 = ds_all21["split"] == "train"
    te21 = ds_all21["split"] == "test"
    model_all21 = OpenSetKNN(topk=16, k=5, candidate_cols=list(range(21))).fit(
        ds_all21["X27"][tr21], ds_all21["y"][tr21], groups=ds_all21["group"][tr21]
    )
    pred21 = model_all21.predict_labels(ds_all21["X27"][te21])
    acc21_fixed = float(accuracy_score(ds_all21["y"][te21], pred21))
    gcv21 = eval_group_5fold(ds_all21["X27"], ds_all21["y"], ds_all21["fold"], ds_all21["group"])

    trm = ds_multi["split"] == "train"
    tem = ds_multi["split"] == "test"
    model_multi = DualDomainGuardedKNN(primary_topk=16, guard_topk=20, k=5).fit(
        ds_multi["X27"][trm], ds_multi["y"][trm], groups=ds_multi["group"][trm]
    )
    predm = [p.top1_label for p in model_multi.predict_batch(ds_multi["X27"][tem])]
    accm_fixed = float(accuracy_score(ds_multi["y"][tem], predm))
    f1m_fixed = float(f1_score(ds_multi["y"][tem], predm, average="macro"))
    gcvm = eval_group_5fold(ds_multi["X27"], ds_multi["y"], ds_multi["fold"], ds_multi["group"])

    print("\n[1] Closed-Set Fixed Split vs Honest Group 5-Fold CV (27-dim Phase Features)")
    print(f"  steady_all21   | window-random test={acc21_fixed:.4f} (leaky upper bound!)")
    print(f"                 | group 5-fold CV: kNN-compact16={gcv21['knn_compact16_gcv_mean']:.4f}±{gcv21['knn_compact16_gcv_std']:.4f}, "
          f"LightGBM={gcv21['lgbm_phase27_gcv_mean']:.4f}±{gcv21['lgbm_phase27_gcv_std']:.4f}")
    print(f"  steady_multiload | group test={accm_fixed:.4f} (macro-F1={f1m_fixed:.4f})")
    print(f"                   | group 5-fold CV: kNN-compact16={gcvm['knn_compact16_gcv_mean']:.4f}±{gcvm['knn_compact16_gcv_std']:.4f}, "
          f"LightGBM={gcvm['lgbm_phase27_gcv_mean']:.4f}±{gcvm['lgbm_phase27_gcv_std']:.4f}")

    # 2. 58 real float64 raw clips open-set benchmark
    clips_res = eval_58_raw_clips(model_multi, model_all21)
    c_only = clips_res["compact16_only"]
    c_guard = clips_res["compact16_plus_phase20_guard"]
    print("\n[2] 58 Real Float64 1-Second Raw Clips (Open-Set Guard Evaluation)")
    print(f"  all21 compact16 top-1 accuracy : {clips_res['all21_top1_acc']:.4f} (58/58 clips)")
    print(f"  multiload compact16 ONLY       : OOD reject={c_only['ood_rejected']} ({c_only['ood_rejection_rate']:.1%}), "
          f"accepted prec={c_only['accepted_precision']:.1%}, overall={c_only['overall_openset_acc']:.1%}")
    print(f"  multiload compact16 + phase20  : OOD reject={c_guard['ood_rejected']} ({c_guard['ood_rejection_rate']:.1%}), "
          f"accepted prec={c_guard['accepted_precision']:.1%}, overall={c_guard['overall_openset_acc']:.1%}")

    # 3. Leave-one-session + 2-shot field enrollment
    enroll_res = eval_leave_one_session_enrollment(ds_multi)
    print("\n[3] Leave-One-Session + Few-Shot Field Enrollment (Fisher-30 kNN)")
    for k in ("AM", "PM_batch1", "weighted_avg"):
        r = enroll_res[k]
        print(f"  {k:<12s} | n=0: {r['shot_0']:.2%}  ->  n=2: {r['shot_2']:.2%}  ->  n=5: {r['shot_5']:.2%}")

    out_dir = ROOT / "artifacts" / "jiaxing"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "all21": {"fixed_test_acc": acc21_fixed, **gcv21},
        "multiload": {"group_test_acc": accm_fixed, "group_test_f1": f1m_fixed, **gcvm},
        "raw_58_clips_openset": clips_res,
        "leave_one_session_enrollment": enroll_res,
    }
    out_path = out_dir / "openset_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
