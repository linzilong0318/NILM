# -*- coding: utf-8 -*-
"""s48_train_test.py —— 结构化数据的完整训练/验证/测试脚本（防泄漏流程 + 可部署模型导出）。

流程
----
对 datasets/steady_all21 与 datasets/steady_multiload 两个直接可用的结构化数据集：
  1) 读取 train/val/test（CSV 与 dataset.npz 内容一致）；
  2) 训练阶段只在 train 上拟合：
       - Fisher 判别比选 Top-30 特征（不接触 val/test）
       - 模型：可部署 kNN(k=5, distance-weighted)、GaussianNB、RandomForest；
  3) 在 val/test 上评估（准确率 / macro-F1 / 逐类召回 / 混淆矩阵）；
  4) 额外使用数据集 fold 列做 5 折分组交叉验证（每折内重新 Fisher + 标准化 + 训练），
     给出无同片段泄漏的诚实泛化指标；
  5) 导出部署模型 JSON（Python 离线预测与 C 固件共用）：
       outputs/models/{dataset}_knn_deploy.json
       outputs/models/{dataset}_knn_native.npz
     同时可选导出 C 模型数据：
       firmware/include/nilm_model.h + firmware/src/nilm_model_data.c
  6) 输出全部指标 outputs/metrics/train_test.json 与测试集预测表
     outputs/models/test_predictions_{dataset}.csv。

用法：
  python scripts/s48_train_test.py
  python scripts/s48_train_test.py --datasets multiload --skip-rf
  python scripts/s48_train_test.py --export-c
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C  # noqa: E402
from nilm_jx.evaluate.metrics import accuracy, classification_report  # noqa: E402
from nilm_jx.features import selection as SEL  # noqa: E402
from nilm_jx.models import deploy as DEP  # noqa: E402
from nilm_jx.models import knn as KNN  # noqa: E402
from nilm_jx.models import naive_bayes as GNB  # noqa: E402
from nilm_jx.models import tree as TREE  # noqa: E402

PKG_ROOT = C.CODE_ROOT
DS_ROOT = os.path.join(PKG_ROOT, "datasets")
MODEL_ROOT = os.path.join(PKG_ROOT, "outputs", "models")
METRIC_PATH = os.path.join(C.METRIC_ROOT, "train_test.json")
FW_INC = os.path.join(PKG_ROOT, "firmware", "include", "nilm_model.h")
FW_SRC = os.path.join(PKG_ROOT, "firmware", "src", "nilm_model_data.c")


def load_dataset(name: str):
    path = os.path.join(DS_ROOT, name, "dataset.npz")
    with np.load(path, allow_pickle=True) as z:
        d = {k: z[k] for k in z.keys()}
    d["X"] = np.asarray(d["X"], dtype=np.float64)
    for k in ("y", "ids", "group", "source", "session", "split", "raw_file", "feat_names"):
        d[k] = np.asarray(d[k]).astype(str)
    d["fold"] = np.asarray(d["fold"], dtype=np.int64)
    return d


def select_cols(Xtr, ytr, topk: int = 30):
    sc = SEL.fisher_score(Xtr, ytr)
    return np.where(SEL.rank_topk(sc, int(topk)))[0]


def eval_preds(y_true, y_pred):
    y_true = np.asarray(y_true).astype(str)
    y_pred = np.asarray(y_pred).astype(str)
    rep = classification_report(y_true, y_pred)
    return {
        "n": int(y_true.size),
        "accuracy": round(float(rep["accuracy"]), 6),
        "macro_f1": round(float(rep["macro_f1"]), 6),
        "weighted_f1": round(float(rep["weighted_f1"]), 6),
        "per_class_recall": {r["label"]: round(float(r["recall"]), 4) for r in rep["per_class"]},
        "per_class_support": {r["label"]: int(r["support"]) for r in rep["per_class"]},
        "confusion_matrix": {"labels": rep["labels"], "matrix": rep["matrix"]},
    }


def fit_model_on_train(kind: str, Xtr, ytr, topk: int = 30):
    cols = select_cols(Xtr, ytr, topk)
    if kind == "knn":
        mdl = KNN.KNNClassifier(k=5)
    elif kind == "gnb":
        mdl = GNB.GaussianNBClassifier()
    elif kind == "rf":
        mdl = TREE.RandomForestClassifier(n_estimators=80, max_depth=12, random_state=0)
    else:
        raise ValueError(kind)
    mdl.fit(Xtr[:, cols], ytr)
    return mdl, cols


def group_cv_knn(d, k: int = 5, topk: int = 30):
    """按 fold 列做 5 折分组交叉验证（每折内 Fisher/标准化只用训练折）。"""
    X, y, fold = d["X"], d["y"], d["fold"]
    accs, macro, fold_rows = [], [], []
    for f in sorted(set(fold.tolist())):
        te = np.where(fold == f)[0]
        tr = np.where(fold != f)[0]
        if te.size == 0:
            continue
        mdl, cols = fit_model_on_train("knn", X[tr], y[tr], topk)
        pred = np.asarray(mdl.predict(X[te][:, cols])).astype(str)
        rep = classification_report(y[te], pred)
        accs.append(float(rep["accuracy"]))
        macro.append(float(rep["macro_f1"]))
        fold_rows.append({
            "fold": int(f), "n_train": int(tr.size), "n_test": int(te.size),
            "n_classes_test": int(len(set(y[te].tolist()))),
            "n_classes_train": int(len(set(y[tr].tolist()))),
            "accuracy": round(float(rep["accuracy"]), 4),
            "macro_f1": round(float(rep["macro_f1"]), 4),
        })
    return {
        "n_splits": len(accs),
        "accuracy_mean": round(float(np.mean(accs)), 4),
        "accuracy_std": round(float(np.std(accs)), 4),
        "accuracy_min": round(float(np.min(accs)), 4),
        "accuracy_max": round(float(np.max(accs)), 4),
        "macro_f1_mean": round(float(np.mean(macro)), 4),
        "macro_f1_std": round(float(np.std(macro)), 4),
        "per_fold": fold_rows,
        "protocol": f"按片段 group 分组 {len(accs)} 折（fold 列）；每折 Fisher-{topk} + 标准化 + kNN 仅在训练折拟合",
    }


def process_dataset(name: str, run_rf: bool = True, export_c: bool = False, topk: int = 30,
                    model_prefix: str = None, feature_set: str = "full104"):
    if model_prefix is None:
        model_prefix = name
    t0 = time.time()
    d = load_dataset(name)
    X, y, split, fold = d["X"], d["y"], d["split"], d["fold"]
    feat_names = [str(s) for s in d["feat_names"].tolist()]
    tr = split == "train"
    va = split == "val"
    te = split == "test"
    print("=" * 92)
    print(f"[{name}] n={X.shape[0]} d={X.shape[1]} classes={len(set(y.tolist()))} "
          f"train/val/test={int(tr.sum())}/{int(va.sum())}/{int(te.sum())}")
    print(f"  train classes={len(set(y[tr].tolist()))}, val={len(set(y[va].tolist()))}, test={len(set(y[te].tolist()))}")
    cols = select_cols(X[tr], y[tr], topk)
    print(f"  Fisher-{topk} on train only:")
    print("   ", [feat_names[i] for i in cols])

    res = {
        "dataset": name,
        "n_samples": int(X.shape[0]), "n_features": int(X.shape[1]),
        "splits": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
        "classes": sorted(set(y.tolist())),
        "test_classes": sorted(set(y[te].tolist())),
        "feature_set": feature_set,
        "input_dim": int(X.shape[1]),
        "model_prefix": model_prefix,
        "selected_topk": int(topk),
        "selected_indices": [int(i) for i in cols],
        "selected_features": [feat_names[i] for i in cols],
        "models": {},
        "artifacts": {},
    }

    # ---------------- 可部署 kNN（与 C 端同口径）
    m_dep = DEP.fit_deploy_knn(X[tr], y[tr], topk=topk, k=5, groups=d["group"][tr],
                               dataset_name=name, target_accept=DEP.TARGET_ACCEPT,
                               extra_meta={"split_protocol": "train_only_fit"},
                               feature_set=feature_set)
    DEP.attach_feature_names(m_dep, feat_names)
    out_json = os.path.join(MODEL_ROOT, f"{model_prefix}_knn_deploy.json")
    os.makedirs(MODEL_ROOT, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(m_dep, fh, ensure_ascii=False)
    m_dep = DEP.load_deploy_model(m_dep)
    pred_dep = DEP.predict_deploy(m_dep, X)
    # 同时保存原生 KNN npz（透明可复用）
    native = KNN.KNNClassifier(k=5)
    native.fit(X[tr][:, cols], y[tr])
    out_npz = os.path.join(MODEL_ROOT, f"{model_prefix}_knn_native.npz")
    native.save(out_npz)
    # 检查 deploy 预测与原生 KNN 在 test 上一致
    native_pred_all = np.asarray(native.predict(X[:, cols])).astype(str)
    agree = float(np.mean(native_pred_all == np.asarray(pred_dep["top1_label"])))
    print(f"  [knn_deploy] train/val/test acc = "
          f"{accuracy(y[tr], np.asarray(pred_dep['top1_label'])[tr]):.4f} / "
          f"{accuracy(y[va], np.asarray(pred_dep['top1_label'])[va]):.4f} / "
          f"{accuracy(y[te], np.asarray(pred_dep['top1_label'])[te]):.4f}  "
          f"open_thr={m_dep['open_set']['threshold']:.4f} native_agree={agree:.4f}")
    assert agree >= 0.999, f"deploy 与原生 kNN 预测不一致: {agree}"
    knn_test_pred = np.asarray(pred_dep["top1_label"])[te]
    res["models"]["knn_deploy"] = {
        "train": eval_preds(y[tr], np.asarray(pred_dep["top1_label"])[tr]),
        "val": eval_preds(y[va], np.asarray(pred_dep["top1_label"])[va]),
        "test": eval_preds(y[te], knn_test_pred),
        "open_set": m_dep["open_set"],
        "native_knn_agreement_all": round(agree, 6),
        "artifact_json": os.path.relpath(out_json, PKG_ROOT).replace("\\", "/"),
        "artifact_npz": os.path.relpath(out_npz, PKG_ROOT).replace("\\", "/"),
    }
    res["artifacts"]["knn_deploy_json"] = os.path.relpath(out_json, PKG_ROOT).replace("\\", "/")
    res["artifacts"]["knn_native_npz"] = os.path.relpath(out_npz, PKG_ROOT).replace("\\", "/")

    # ---------------- GNB / RF
    other_preds = {}
    for kind, flag in (("gnb", True), ("rf", run_rf)):
        if not flag:
            continue
        mdl, cols_m = fit_model_on_train(kind, X[tr], y[tr], topk)
        pred = np.asarray(mdl.predict(X[:, cols_m])).astype(str)
        other_preds[kind] = pred
        res["models"][kind] = {
            "train": eval_preds(y[tr], pred[tr]),
            "val": eval_preds(y[va], pred[va]),
            "test": eval_preds(y[te], pred[te]),
        }
        print(f"  [{kind:9s}] train/val/test acc = "
              f"{accuracy(y[tr], pred[tr]):.4f} / {accuracy(y[va], pred[va]):.4f} / "
              f"{accuracy(y[te], pred[te]):.4f}")

    # ---------------- 5 折分组交叉验证（诚实口径）
    gcv = group_cv_knn(d, k=5, topk=topk)
    res["group_cv_5fold_knn"] = gcv
    print(f"  [group-CV-5] kNN acc = {gcv['accuracy_mean']:.4f} ± {gcv['accuracy_std']:.4f} "
          f"(min {gcv['accuracy_min']:.4f}, max {gcv['accuracy_max']:.4f})")

    # ---------------- 测试集预测表
    pred_csv = os.path.join(MODEL_ROOT, f"test_predictions_{model_prefix}.csv")
    probs = pred_dep["probs"]
    order = np.argsort(probs, axis=1)[:, ::-1]
    with open(pred_csv, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        head = ["sample_id", "true_class", "split", "pred_knn", "knn_conf", "knn_top2",
                "knn_score", "knn_accepted", "knn_correct", "pred_gnb", "pred_rf"]
        w.writerow(head)
        for k in np.where(te)[0]:
            row = [d["ids"][k], y[k], "test", pred_dep["top1_label"][k],
                   f"{float(pred_dep['confidence'][k]):.6f}", pred_dep["top2_label"][k],
                   f"{float(pred_dep['score'][k]):.6f}", int(bool(pred_dep["accepted"][k])),
                   int(pred_dep["top1_label"][k] == y[k]),
                   other_preds.get("gnb", np.array([""] * len(y)))[k],
                   other_preds.get("rf", np.array([""] * len(y)))[k]]
            w.writerow(row)
    res["artifacts"]["test_predictions_csv"] = os.path.relpath(pred_csv, PKG_ROOT).replace("\\", "/")

    # ---------------- 可选：导出 C 模型数据
    if export_c:
        # 延后统一导出，避免每数据集覆盖；这里只暂存
        pass
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res, m_dep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="all21,multiload", help="逗号分隔: all21,multiload")
    ap.add_argument("--feature-set", choices=["compact", "full104"], default="compact",
                    help="compact=紧凑 21 维候选/Fisher Top16（默认，边端主口径）；full104=原 104 维/Top30")
    ap.add_argument("--topk", type=int, default=None, help="默认 compact=16，full104=30")
    ap.add_argument("--skip-rf", action="store_true")
    ap.add_argument("--skip-phase", action="store_true", help="紧凑模式下跳过 27 维含相位备选/守门模型训练")
    ap.add_argument("--export-c", action="store_true", help="导出边端静态 C 模型（firmware/include/nilm_model.h + src/nilm_model_data.c）")
    args = ap.parse_args(argv)
    if args.topk is None:
        args.topk = 16 if args.feature_set == "compact" else 30
    t_all = time.time()
    want = [s.strip() for s in args.datasets.split(",") if s.strip()]
    if args.feature_set == "compact":
        name_map = {"all21": "steady_all21_compact", "multiload": "steady_multiload_compact"}
        prefix_map = {"steady_all21_compact": "steady_all21", "steady_multiload_compact": "steady_multiload"}
    else:
        name_map = {"all21": "steady_all21", "multiload": "steady_multiload"}
        prefix_map = {"steady_all21": "steady_all21", "steady_multiload": "steady_multiload"}
    results = {}
    trained = {}
    for key in want:
        name = name_map.get(key, key)
        prefix = prefix_map.get(name, name)
        res, m_dep = process_dataset(name, run_rf=not args.skip_rf, export_c=False, topk=args.topk,
                                     model_prefix=prefix, feature_set=args.feature_set)
        results[name] = res
        trained[name] = m_dep

    # ---------------- 27 维含谐波相位备选模型（Fisher Top-20；multiload 同时作开放集守门）
    phase_models = {}
    if args.feature_set == "compact" and not args.skip_phase:
        phase_dir = {"all21": "steady_all21_phase27", "multiload": "steady_multiload_phase27"}
        phase_pref = {"all21": "steady_all21_phase20", "multiload": "steady_multiload_phase20"}
        for key in want:
            pname = phase_dir.get(key)
            if not pname:
                continue
            pres, pm = process_dataset(pname, run_rf=False, export_c=False, topk=20,
                                       model_prefix=phase_pref[key], feature_set="phase27")
            results[pname] = pres
            phase_models[pname] = pm
        # 若只训练了部分数据集，仍从已有 JSON 加载另一个 phase20 模型
        for pname, pref in (("steady_all21_phase27", "steady_all21_phase20"),
                            ("steady_multiload_phase27", "steady_multiload_phase20")):
            if pname not in phase_models:
                pp = os.path.join(MODEL_ROOT, f"{pref}_knn_deploy.json")
                if os.path.exists(pp):
                    phase_models[pname] = DEP.load_deploy_model(pp)

    # ---------------- 导出 C 模型：compact16 主分类器（multiload/all21）+ 20 维含相位守门（multiload）
    # 若本次只训练了部分数据集，仍保留已有模型 JSON 中的另一个模型定义
    c_models = []
    for name, var in ((("steady_multiload_compact" if args.feature_set == "compact" else "steady_multiload"), "nilm_model_multiload"),
                      (("steady_all21_compact" if args.feature_set == "compact" else "steady_all21"), "nilm_model_all21")):
        if name in trained:
            c_models.append((var, trained[name]))
        else:
            pref = "steady_multiload" if "multiload" in name else "steady_all21"
            p = os.path.join(MODEL_ROOT, f"{pref}_knn_deploy.json")
            if os.path.exists(p):
                c_models.append((var, DEP.load_deploy_model(p)))
    # 守门模型：20 维含谐波相位（phase27 中 Fisher Top-20）
    pguard = phase_models.get("steady_multiload_phase27")
    if pguard is None:
        pp = os.path.join(MODEL_ROOT, "steady_multiload_phase20_knn_deploy.json")
        if os.path.exists(pp):
            pguard = DEP.load_deploy_model(pp)
    if pguard is not None:
        c_models.append(("nilm_model_guard_multiload", pguard))
    if args.export_c and c_models:
        h, s = DEP.export_c_model_source_f32(c_models, FW_INC, FW_SRC)
        print(f"[C export] -> {h}\n           -> {s}  ({len(c_models)} models)")
        for name, res in results.items():
            res["artifacts"]["c_model_header"] = os.path.relpath(h, PKG_ROOT).replace("\\", "/")
            res["artifacts"]["c_model_source"] = os.path.relpath(s, PKG_ROOT).replace("\\", "/")
    else:
        print("[C export] 未指定 --export-c；仅生成 JSON/NPZ 模型")

    out = {
        "generated_by": "scripts/s48_train_test.py",
        "feature_set": args.feature_set,
        "topk": int(args.topk),
        "datasets": results,
        "c_models_exported": bool(args.export_c),
        "phase20_guard_model": "outputs/models/steady_multiload_phase20_knn_deploy.json",
        "scheme": "compact16 主分类器 + phase20 相位守门（multiload）；20维 phase20 备选模型用于对比" if args.feature_set == "compact" and pguard is not None else args.feature_set,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    metric_path = METRIC_PATH if args.feature_set == "compact" else os.path.join(C.METRIC_ROOT, "train_test_full104.json")
    with open(metric_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"[done] -> {metric_path}  elapsed={out['elapsed_s']} s")
    # 控制台汇总
    for name, res in results.items():
        print(f"  {name}: knn test={res['models']['knn_deploy']['test']['accuracy']:.4f}, "
              f"groupCV={res['group_cv_5fold_knn']['accuracy_mean']:.4f}, "
              f"open_thr={res['models']['knn_deploy']['open_set']['threshold']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
