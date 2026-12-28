# -*- coding: utf-8 -*-
"""s08：稳态单负载识别 —— 六模型 × 四档评估口径 + 模型对比/资源表/混淆分析。

四档评估口径（同一批模型）
--------------------------
口径① P1_random  : 片段级随机 5 折（样本随机划分，偏乐观，作为上限参考）
口径② P2_group   : 按片段分组 5 折（group = 切分片段，防同片段泄漏）★主口径
口径③ P3_session : 留一会话/批次交叉验证（train 若干批次，test 另一批次）
口径④ P4_event   : 真实工况——用 T3 的事件级样本（outputs/cache/t3/transient_windows.npz
                   的原始 V/I）重算本模块稳态特征，识别"开机事件装的是哪台设备"

产物
----
outputs/metrics/steady_model_compare.json   模型对比 + 资源表（params/kb/ms_per_sample）
outputs/metrics/steady_cv_details.json      各口径每类 P/R/F1 与混淆矩阵
outputs/metrics/steady_event_eval.json      事件级（口径④）评估详情
outputs/metrics/steady_class_support.json   每类样本量 vs F1
outputs/figures/t2/confusion_*.png          混淆矩阵
outputs/figures/t2/model_compare*.png       模型对比
outputs/figures/t2/class_f1.png             每类 F1
outputs/figures/t2/support_vs_f1.png        每类样本量 vs F1
outputs/cache/t2/models/*.npz               全量数据训练的最终模型（含 index.json）

可独立重跑：python scripts/s08_classify_steady.py [--skip-cnn]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from nilm_jx import config as C
from nilm_jx import models as MD
from nilm_jx.evaluate import metrics as M
from nilm_jx.features import selection as SEL
from nilm_jx.features import spectro as SP
from nilm_jx.features import steady as ST
from nilm_jx.utils import plot as PL

FIG_DIR = os.path.join(C.FIG_ROOT, "t2")
MODEL_DIR = os.path.join(C.CACHE_ROOT, "t2", "models")
FEAT_NPZ = os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz")
PROTOCOLS = ("P1_random", "P2_group", "P3_session")

# 模型变体：full=全部 104 维；fisher30=训练折内 Fisher top30；pca20=训练折内 PCA20
MODEL_VARIANTS = {
    "knn": ("full", "fisher30", "pca20"),
    "gnb": ("full", "fisher30"),
    "tree": ("full", "fisher30"),
    "rf": ("full", "fisher30"),
    "mlp": ("full", "fisher30", "pca20"),
    "cnn1d": ("waveform",),
}


# ============================================================ 划分

def stratified_random_folds(y, n_splits=5, seed=0):
    """口径①：片段级随机分层 5 折（不按 group，偏乐观）。"""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(str)
    parts = [[] for _ in range(n_splits)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for k, part in enumerate(np.array_split(idx, n_splits)):
            parts[k].extend(part.tolist())
    folds = []
    all_idx = np.arange(y.size)
    for k in range(n_splits):
        te = np.asarray(sorted(parts[k]), dtype=int)
        tr = np.setdiff1d(all_idx, te)
        folds.append((tr, te))
    return folds


def session_of(path, source):
    if str(source) == "single":
        return "single"
    return os.path.basename(os.path.dirname(str(path)))


def leave_one_session_folds(sessions):
    """口径③：留一会话/批次交叉验证。"""
    sessions = np.asarray(sessions).astype(str)
    uniq = sorted(set(sessions.tolist()))
    folds = []
    all_idx = np.arange(sessions.size)
    for s in uniq:
        te = np.where(sessions == s)[0]
        tr = np.setdiff1d(all_idx, te)
        if tr.size and te.size:
            folds.append((tr, te))
    return folds, uniq


# ============================================================ 变体变换 / 资源统计

def prep_variant(variant, Xtr, ytr, Xte):
    """只用训练折拟合选择/降维，返回 (Ztr, Zte, n_dim)。"""
    if variant in ("full", "waveform"):
        return Xtr, Xte, int(Xtr.shape[1])
    if variant == "fisher30":
        mask = SEL.rank_topk(SEL.fisher_score(Xtr, ytr), 30)
        return Xtr[:, mask], Xte[:, mask], int(mask.sum())
    if variant == "pca20":
        p = MD.PCA(n_components=20).fit(Xtr)
        return p.transform(Xtr), p.transform(Xte), 20
    raise ValueError(variant)


def model_params(model):
    """参数量估计（端侧资源评估口径）：torch 模型统计 nn.Module 参数，树/统计模型统计数组元素。"""
    try:
        return int(model.n_parameters())
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch
        tot = 0
        for attr in ("model_", "net", "_net"):
            net = getattr(model, attr, None)
            if isinstance(net, torch.nn.Module):
                tot += sum(int(x.numel()) for x in net.parameters())
        if tot:
            return tot
    except Exception:  # noqa: BLE001
        pass
    return None


def model_resource(model, path):
    """模型参数量 / 磁盘大小 / 结构信息。"""
    params = model_params(model)
    if params is None:
        params = 0
        sd = getattr(model, "__dict__", {})
        for k, v in sd.items():
            if isinstance(v, np.ndarray):
                params += int(v.size)
            elif isinstance(v, (float, int)) and not isinstance(v, bool):
                params += 1
        # 树模型：每个节点 5 个标量
        trees = getattr(model, "trees_", None)
        if trees:
            params = int(sum(len(t.feature_) * 5 for t in trees))
        elif hasattr(model, "feature_"):
            params = int(len(model.feature_) * 5)
    return {"params": int(params),
            "kb": round(os.path.getsize(path) / 1024.0, 1) if os.path.exists(path) else 0.0}


# ============================================================ 模型工厂

def make_model(name, seed):
    if name == "knn":
        return MD.KNNClassifier(k=5)
    if name == "gnb":
        return MD.GaussianNBClassifier()
    if name == "tree":
        return MD.DecisionTreeClassifier(max_depth=12, max_features="sqrt", random_state=seed)
    if name == "rf":
        return MD.RandomForestClassifier(n_estimators=60, max_depth=12, random_state=seed)
    if name == "mlp":
        return MD.MLPClassifier(hidden=(128, 64), epochs=300, patience=25, seed=seed)
    if name == "cnn1d":
        return MD.CNN1DClassifier(epochs=200, patience=25, seed=seed)
    raise ValueError(name)


def fit_predict(name, variant, Xtr, ytr, Xte, Xwtr, Xwte, seed):
    """单折训练+推理。返回 (pred, proba, n_dim, fit_s, infer_ms_per_sample)。"""
    if name == "cnn1d":
        mdl = make_model(name, seed)
        t0 = time.perf_counter()
        mdl.fit(Xtr, ytr, Xw=Xwtr)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        proba = mdl.predict_proba(Xtr, Xw=Xwte)
        infer_ms = (time.perf_counter() - t0) * 1000.0 / max(len(Xte), 1)
        return mdl.classes_[np.argmax(proba, axis=1)], proba, int(Xtr.shape[1]), fit_s, infer_ms
    Ztr, Zte, nd = prep_variant(variant, Xtr, ytr, Xte)
    mdl = make_model(name, seed)
    t0 = time.perf_counter()
    mdl.fit(Ztr, ytr)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    proba = mdl.predict_proba(Zte)
    infer_ms = (time.perf_counter() - t0) * 1000.0 / max(len(Xte), 1)
    return mdl.classes_[np.argmax(proba, axis=1)], proba, nd, fit_s, infer_ms


# ============================================================ 分口径评估

def evaluate_protocol(protocol, folds, X, y, Xw, seed=0, models=None, save_models=False):
    models = models or list(MODEL_VARIANTS.keys())
    rows = []
    details = {}
    for name in models:
        for variant in MODEL_VARIANTS[name]:
            if name == "cnn1d" and variant != "waveform":
                continue
            key = f"{name}:{variant}"
            oof_true, oof_pred, oof_seen = [], [], []
            fold_accs, fold_seen_accs, fold_f1 = [], [], []
            fit_s_list, infer_list, dims = [], [], []
            for tr, te in folds:
                pred, proba, nd, fit_s, infer_ms = fit_predict(
                    name, variant, X[tr], y[tr], X[te], Xw[tr], Xw[te], seed)
                oof_pred.extend(pred.tolist())
                oof_true.extend(y[te].tolist())
                seen_cls = set(np.asarray(y[tr]).astype(str).tolist())
                seen_mask = np.asarray([str(v) in seen_cls for v in y[te]])
                oof_seen.extend(seen_mask.tolist())
                fold_accs.append(float((pred == y[te]).mean()))
                rep = M.classification_report(y[te], pred)
                fold_seen_accs.append(float((pred[seen_mask] == y[te][seen_mask]).mean())
                                      if seen_mask.any() else np.nan)
                fold_f1.append(rep["macro_f1"])
                fit_s_list.append(fit_s)
                infer_list.append(infer_ms)
                dims.append(nd)
            rep_all = M.classification_report(oof_true, oof_pred)
            seen_arr = np.asarray(oof_seen, dtype=bool)
            oof_pred_a = np.asarray(oof_pred)
            oof_true_a = np.asarray(oof_true)
            seen_acc = (float((oof_pred_a[seen_arr] == oof_true_a[seen_arr]).mean())
                        if seen_arr.any() else None)
            seen_labels = sorted(set(oof_true_a[seen_arr].tolist())) if seen_arr.any() else None
            rep_seen = (M.classification_report(oof_true_a[seen_arr], oof_pred_a[seen_arr],
                                                labels=seen_labels)
                        if seen_labels else None)
            row = {
                "protocol": protocol, "model": name, "variant": variant,
                "n_features": int(np.mean(dims)),
                "acc": round(rep_all["accuracy"], 4),
                "acc_fold_std": round(float(np.std(fold_accs)), 4),
                "macro_f1": round(rep_all["macro_f1"], 4),
                "macro_f1_seen": (round(rep_seen["macro_f1"], 4) if rep_seen else None),
                "weighted_f1": round(rep_all["weighted_f1"], 4),
                "seen_acc": None if seen_acc is None else round(seen_acc, 4),
                "seen_frac": round(float(seen_arr.mean()), 4),
                "fit_s": round(float(np.mean(fit_s_list)), 3),
                "infer_ms_per_sample": round(float(np.median(infer_list)), 4),
                "n_folds": len(folds),
            }
            if save_models:
                path = os.path.join(MODEL_DIR, f"{name}_{variant}_{protocol}.npz")
                mdl = fit_final(name, variant, X, y, Xw, seed, path)
                res = model_resource(mdl, path)
                row.update({"params": res["params"], "kb": res["kb"], "model_path": C.rel(path)})
            rows.append(row)
            details[key] = {"protocol": protocol, "report": rep_all,
                            "fold_acc": [round(a, 4) for a in fold_accs],
                            "fold_seen_acc": [None if not np.isfinite(a) else round(a, 4)
                                              for a in fold_seen_accs],
                            "fold_macro_f1": [round(a, 4) for a in fold_f1],
                            "labels": rep_all["labels"],
                            "matrix": rep_all["matrix"],
                            "report_seen": ({"accuracy": rep_seen["accuracy"],
                                             "macro_f1": rep_seen["macro_f1"],
                                             "per_class": rep_seen["per_class"],
                                             "labels": rep_seen["labels"],
                                             "matrix": rep_seen["matrix"]}
                                            if rep_seen else None)}
            seen_s = "--" if row["seen_acc"] is None else format(row["seen_acc"], ".3f")
            print(f"  [{protocol}] {key:14s} dim={row['n_features']:>3d} "
                  f"acc={row['acc']:.3f} F1={row['macro_f1']:.3f} "
                  f"seen_acc={seen_s} fit={row['fit_s']:.2f}s "
                  f"infer={row['infer_ms_per_sample']:.2f}ms")
    return rows, details


def fit_final(name, variant, X, y, Xw, seed, path):
    """全量数据训练最终模型（供端侧部署/被 T5 复用）。

    注意：fisher30/pca20 变体的模型只接受"已变换"的特征，变换器（Fisher 掩码 / PCA）
    另存为同名 sidecar：<path 去掉 .npz>_transform.npz。
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sidecar = path[:-4] + "_transform.npz"
    if name == "cnn1d":
        mdl = make_model(name, seed)
        mdl.fit(X, y, Xw=Xw)
    elif variant == "fisher30":
        mask = SEL.rank_topk(SEL.fisher_score(X, y), 30)
        np.savez_compressed(sidecar, mask=mask,
                            feature_names=np.asarray([str(n) for n, m in
                                                      zip(ST.FEATURE_NAMES, mask) if m],
                                                     dtype=object))
        mdl = make_model(name, seed)
        mdl.fit(X[:, mask], y)
    elif variant == "pca20":
        pca = MD.PCA(n_components=20).fit(X)
        pca.save(sidecar)
        mdl = make_model(name, seed)
        mdl.fit(pca.transform(X), y)
    else:
        mdl = make_model(name, seed)
        mdl.fit(X, y)
    mdl.save(path)
    return mdl


# ============================================================ 口径④：事件级

def build_event_set():
    """从 T3 事件级原始窗重算本模块稳态特征。"""
    wp = os.path.join(C.CACHE_ROOT, "t3", "transient_windows.npz")
    sp = os.path.join(C.CACHE_ROOT, "t3", "transient_samples.npz")
    if not (os.path.exists(wp) and os.path.exists(sp)):
        return None
    with np.load(wp, allow_pickle=True) as z:
        V = z["v"]
        I = z["i"]
    with np.load(sp, allow_pickle=True) as z:
        meta = {k: z[k] for k in z.keys()}
    use = np.asarray(meta["use_cls"]) == 1
    recs, labels, groups, srcs, actions = [], [], [], [], []
    waves = []
    for k in np.where(use)[0]:
        iv = I[k]
        vv = V[k]
        if int(meta["is_on"][k]) == 1:
            vw = vv[-6400:].astype(np.float64)
            iw = iv[-6400:].astype(np.float64)     # 事件后 1 s 稳态
            base = float(np.mean(vv[:3200].astype(np.float64) * iv[:3200].astype(np.float64)))
        else:
            vw = vv[:3200].astype(np.float64)
            iw = iv[:3200].astype(np.float64)      # 事件前 0.5 s 稳态
            base = None
        P = float(np.mean(vw * iw))
        Irms = float(np.sqrt(np.mean(iw ** 2)))
        Vrms = float(np.sqrt(np.mean(vw ** 2)))
        feat, _, _ = ST.window_features(vw, iw, P=P, Irms=Irms, Vrms=Vrms,
                                        base_p=(P if base is None else base))
        recs.append(feat)
        ca = SP.cycle_average(vw - vw.mean(), iw - iw.mean())
        if ca.get("ok"):
            ci = ca["ic"] / (Irms + 1e-12)
            cv = ca["vc"] / (Vrms + 1e-12)
        else:
            ci = np.zeros(SP.SPC); cv = np.zeros(SP.SPC)
        waves.append(np.stack([ci, cv]))
        labels.append(str(meta["label"][k]))
        groups.append(str(meta["group"][k]))
        srcs.append(str(meta["source"][k]))
        actions.append("ON" if int(meta["is_on"][k]) == 1 else "OFF")
    Xe, _ = ST.feature_matrix(recs)
    Xw_e = np.asarray(waves, dtype=np.float32)
    return {"X": Xe, "y": np.asarray(labels), "group": np.asarray(groups),
            "source": np.asarray(srcs), "action": np.asarray(actions), "Xw": Xw_e}


def evaluate_events(rows_of_models, ev):
    """口径④：先用全量数据训练好的最终模型，再测事件级样本。"""
    if ev is None:
        return None
    out = {"n_events": int(ev["y"].size),
           "n_by_source": {s: int((ev["source"] == s).sum())
                           for s in sorted(set(ev["source"].tolist()))},
           "n_by_action": {s: int((ev["action"] == s).sum())
                           for s in sorted(set(ev["action"].tolist()))},
           "label_counts": {str(k): int(v) for k, v in
                            zip(*np.unique(ev["y"], return_counts=True))},
           "models": []}
    for name, variant in rows_of_models:
        path = os.path.join(MODEL_DIR, f"{name}_{variant}_P2_group.npz")
        if not os.path.exists(path):
            continue
        mdl = MD.load_model(path)
        cls = set(np.asarray(mdl.classes_).astype(str).tolist())
        keep = np.asarray([str(v) in cls for v in ev["y"]])
        if not keep.any():
            continue
        Xe = ev["X"][keep]
        ye = ev["y"][keep]
        src = ev["source"][keep]
        if name == "cnn1d":
            pred = mdl.predict(Xe, Xw=ev["Xw"][keep])
        else:
            pred = mdl.predict(Xe)
        rep = M.classification_report(ye, pred)
        row = {"model": name, "variant": variant, "n_used": int(keep.sum()),
               "acc": round(rep["accuracy"], 4),
               "macro_f1": round(rep["macro_f1"], 4),
               "weighted_f1": round(rep["weighted_f1"], 4),
               "matrix": rep["matrix"], "labels": rep["labels"],
               "per_class": rep["per_class"]}
        for s in ("single", "multi"):
            m = src == s
            if m.any():
                row[f"acc_{s}"] = round(float((pred[m] == ye[m]).mean()), 4)
                row[f"n_{s}"] = int(m.sum())
        out["models"].append(row)
        print(f"  [P4_event] {name}:{variant} n={row['n_used']} acc={row['acc']:.3f} "
              f"F1={row['macro_f1']:.3f} (single={row.get('acc_single')}, multi={row.get('acc_multi')})")
    # 多数类基线
    vals, cnt = np.unique(ev["y"], return_counts=True)
    out["majority_baseline_acc"] = round(float(cnt.max() / cnt.sum()), 4)
    out["majority_class"] = str(vals[int(np.argmax(cnt))])
    return out


# ============================================================ 图

def plot_confusion(matrix, labels, title, path, size=(760, 720)):
    m = np.asarray(matrix, dtype=float)
    row = m.sum(axis=1, keepdims=True)
    mn = np.divide(m, np.maximum(row, 1))
    PL.save(PL.heatmap(mn, title=title, xlabel="预测", ylabel="真实",
                       xticklabels=labels, yticklabels=labels, size=size, cmap="viridis"),
            path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-cnn", action="store_true")
    ap.add_argument("--cnn-protocols", type=str, default="P2_group",
                    help="在哪些口径里训练 1D-CNN（逗号分隔；默认只跑主口径以控制耗时）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    t_all = time.time()

    d = ST.load_dataset(FEAT_NPZ)
    X, y, groups, Xw = d["X"], d["y"], d["group"], d["Xw"]
    sessions = np.asarray([session_of(p, s) for p, s in zip(d["path"], d["source"])])
    print("=" * 78)
    print(f"s08 稳态识别  X={X.shape}  类别={len(set(y.tolist()))}  片段组={len(set(groups.tolist()))}")
    print(f"会话/批次: { {s: int((sessions == s).sum()) for s in sorted(set(sessions.tolist()))} }")
    print("=" * 78)
    models = [m for m in MODEL_VARIANTS if not (args.skip_cnn and m == "cnn1d")]
    cnn_protos = set(x.strip() for x in args.cnn_protocols.split(",") if x.strip())

    def models_for(proto):
        return [m for m in models if m != "cnn1d" or proto in cnn_protos]

    def dump_checkpoint(proto, rows, details):
        fp = os.path.join(C.METRIC_ROOT, f"steady_cv_{proto}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump({"rows": rows, "details": details}, fh, ensure_ascii=False, indent=1)
        print(f"  [checkpoint] -> {C.rel(fp)}")

    # ---------------- 口径① 随机 5 折
    print("\n[口径①] 片段级随机 5 折（偏乐观上限）")
    folds1 = stratified_random_folds(y, n_splits=5, seed=args.seed)
    rows1, det1 = evaluate_protocol("P1_random", folds1, X, y, Xw, seed=args.seed,
                                    models=models_for("P1_random"))
    dump_checkpoint("P1_random", rows1, det1)
    # ---------------- 口径② 按片段分组 5 折（主口径）
    print("\n[口径②] 按片段分组 5 折（主口径）")
    folds2 = M.cv_group_split(groups, n_splits=5, seed=args.seed)
    rows2, det2 = evaluate_protocol("P2_group", folds2, X, y, Xw, seed=args.seed,
                                    models=models_for("P2_group"), save_models=True)
    dump_checkpoint("P2_group", rows2, det2)
    # ---------------- 口径③ 留一会话/批次
    print("\n[口径③] 留一会话/批次交叉验证")
    folds3, sess_uniq = leave_one_session_folds(sessions)
    rows3, det3 = evaluate_protocol("P3_session", folds3, X, y, Xw, seed=args.seed,
                                    models=models_for("P3_session"))
    dump_checkpoint("P3_session", rows3, det3)
    all_rows = rows1 + rows2 + rows3
    all_details = {"P1_random": det1, "P2_group": det2, "P3_session": det3}

    # ---------------- 口径④ 事件级
    print("\n[口径④] 事件级（T3 事件样本，真实工况）")
    ev = build_event_set()
    ev_res = None
    if ev is not None:
        print(f"  事件样本 {ev['y'].size} 个（use_cls=1），"
              f"来源 { {s: int((ev['source'] == s).sum()) for s in sorted(set(ev['source'].tolist()))} }")
        # 事件级只评估"可直接部署"的模型：全特征变体 + CNN 波形模型
        # （fisher30/pca20 变体需先外部应用变换，见 *_transform.npz sidecar）
        pairs = [(m, "full") for m in models if m != "cnn1d"]
        if "cnn1d" in models:
            pairs.append(("cnn1d", "waveform"))
        ev_res = evaluate_events(pairs, ev)
    else:
        print("  T3 事件样本不存在，跳过口径④")

    # ---------------- 资源表（全量最终模型）
    print("\n[资源表]")
    res_rows = []
    for name in models:
        for variant in MODEL_VARIANTS[name]:
            path = os.path.join(MODEL_DIR, f"{name}_{variant}_P2_group.npz")
            if not os.path.exists(path):
                continue
            mdl = MD.load_model(path)
            r = model_resource(mdl, path)
            row2 = next((r_ for r_ in rows2 if r_["model"] == name and r_["variant"] == variant), {})
            res_rows.append({"model": name, "variant": variant, "params": r["params"],
                             "kb": r["kb"],
                             "ms_per_sample": row2.get("infer_ms_per_sample"),
                             "acc_p2": row2.get("acc"),
                             "macro_f1_p2": row2.get("macro_f1"),
                             "model_path": C.rel(path)})
            print(f"  {name:6s} {variant:9s} params={r['params']:>8d} kb={r['kb']:>8.1f} "
                  f"ms/sample={row2.get('infer_ms_per_sample')}")
    with open(os.path.join(MODEL_DIR, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(res_rows, fh, ensure_ascii=False, indent=1)

    # ---------------- 保存 metrics
    compare = {
        "dataset": {"n_samples": int(X.shape[0]), "n_features": int(X.shape[1]),
                    "n_classes": int(len(set(y.tolist()))),
                    "n_groups": int(len(set(groups.tolist()))),
                    "sessions": sorted(set(sessions.tolist()))},
        "protocols": {
            "P1_random": "片段级随机分层 5 折（偏乐观上限）",
            "P2_group": "按片段分组 5 折（group=切分片段，主口径）",
            "P3_session": "留一会话/批次交叉验证",
            "P4_event": "事件级（T3 事件样本，真实工况）",
        },
        "rows": all_rows,
        "resource": res_rows,
        "best_by_protocol": {},
        "elapsed_s": None,
    }
    for p in ("P1_random", "P2_group", "P3_session"):
        sub = [r for r in all_rows if r["protocol"] == p]
        if sub:
            b = max(sub, key=lambda r: r["macro_f1"])
            compare["best_by_protocol"][p] = {"model": b["model"], "variant": b["variant"],
                                              "acc": b["acc"], "macro_f1": b["macro_f1"]}
    compare["elapsed_s"] = round(time.time() - t_all, 1)
    with open(os.path.join(C.METRIC_ROOT, "steady_model_compare.json"), "w",
              encoding="utf-8") as fh:
        json.dump(compare, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(C.METRIC_ROOT, "steady_cv_details.json"), "w",
              encoding="utf-8") as fh:
        json.dump(all_details, fh, ensure_ascii=False, indent=1)

    # ---------------- 每类样本量 vs F1
    best = compare["best_by_protocol"].get("P2_group")
    support_rows = []
    if best:
        rep = all_details["P2_group"][f"{best['model']}:{best['variant']}"]["report"]
        for r in rep["per_class"]:
            support_rows.append({"label": r["label"], "support": r["support"],
                                 "precision": round(r["precision"], 4),
                                 "recall": round(r["recall"], 4), "f1": round(r["f1"], 4)})
        support_rows.sort(key=lambda r: r["support"])
    with open(os.path.join(C.METRIC_ROOT, "steady_class_support.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"best_model": best, "per_class": support_rows}, fh,
                  ensure_ascii=False, indent=1)

    # ---------------- 图
    # 模型对比：每个模型在 3 个口径下的 macro-F1（取各模型最好变体）
    model_names = [m for m in MODEL_VARIANTS if not (args.skip_cnn and m == "cnn1d")]
    lines = []
    for p, col in (("P1_random", (31, 119, 180)), ("P2_group", (214, 39, 40)),
                   ("P3_session", (44, 160, 44))):
        vals = []
        for m in model_names:
            sub = [r for r in all_rows if r["protocol"] == p and r["model"] == m]
            vals.append(max(r["macro_f1"] for r in sub) if sub else 0.0)
        lines.append((np.arange(len(model_names)), np.asarray(vals), {"label": p, "color": col}))
    PL.save(PL.line_plot(lines, title="模型 macro-F1 对比（三档口径）",
                         xlabel="模型（0=knn,1=gnb,2=tree,3=rf,4=mlp,5=cnn1d）",
                         ylabel="macro-F1", size=(1000, 480), ylim=(0, 1.05)),
            os.path.join(FIG_DIR, "model_compare_f1.png"))
    bar_vals, bar_labels = [], []
    for p in ("P1_random", "P2_group", "P3_session"):
        for m in model_names:
            sub = [r for r in all_rows if r["protocol"] == p and r["model"] == m]
            if sub:
                bar_vals.append(max(r["macro_f1"] for r in sub))
                bar_labels.append(f"{p[1]}|{m}")
    PL.save(PL.bar_plot(bar_vals, labels=bar_labels, title="各口径/模型最优 macro-F1",
                        xlabel="macro-F1", horizontal=True, size=(820, 780)),
            os.path.join(FIG_DIR, "model_compare_bar.png"))
    # 混淆矩阵（主口径最好模型）
    if best:
        rep = all_details["P2_group"][f"{best['model']}:{best['variant']}"]["report"]
        plot_confusion(rep["matrix"], rep["labels"],
                       f"主口径 P2 混淆矩阵（{best['model']}:{best['variant']}，acc={rep['accuracy']:.3f}）",
                       os.path.join(FIG_DIR, f"confusion_P2_{best['model']}.png"))
        # 每类 F1
        pc = sorted(rep["per_class"], key=lambda r: r["f1"])
        PL.save(PL.bar_plot([r["f1"] for r in pc],
                            labels=[f"{r['label']}({r['support']})" for r in pc],
                            title=f"每类 F1（{best['model']}，括号内为样本数）",
                            xlabel="F1", horizontal=True, size=(860, 700)),
                os.path.join(FIG_DIR, "class_f1.png"))
        # 样本量 vs F1
        if support_rows:
            PL.save(PL.scatter([r["support"] for r in support_rows],
                               [r["f1"] for r in support_rows],
                               title="每类样本量 vs F1（主口径最好模型）",
                               xlabel="类样本数", ylabel="F1", size=(820, 560), radius=4),
                    os.path.join(FIG_DIR, "support_vs_f1.png"))
    # 事件级混淆矩阵（取事件上 F1 最好的模型）
    if ev_res and ev_res["models"]:
        b = max(ev_res["models"], key=lambda r: r["macro_f1"])
        plot_confusion(b["matrix"], b["labels"],
                       f"口径④ 事件级混淆矩阵（{b['model']}:{b['variant']}，acc={b['acc']:.3f}）",
                       os.path.join(FIG_DIR, f"confusion_event_{b['model']}.png"), size=(820, 780))
        ev_res["best"] = {"model": b["model"], "variant": b["variant"],
                          "acc": b["acc"], "macro_f1": b["macro_f1"]}
        with open(os.path.join(C.METRIC_ROOT, "steady_event_eval.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(ev_res, fh, ensure_ascii=False, indent=1)
    print(f"\n总耗时 {compare['elapsed_s']}s")
    print("s08 完成")


if __name__ == "__main__":
    main()
