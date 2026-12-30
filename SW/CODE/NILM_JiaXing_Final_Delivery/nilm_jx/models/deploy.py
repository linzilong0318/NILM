# -*- coding: utf-8 -*-
"""可部署 kNN 模型：训练（仅训练集 Fisher 选特征 + z-score）→ JSON → Python/C 同口径推理。

模型 JSON 是 Python 离线预测与 C 端固件共用的唯一部署格式（`nilm_knn_deploy_v1`）：
  - selected_indices / selected_features：在 104 维稳态特征中的列索引与名称；
  - scaler_mean / scaler_scale：仅由训练集拟合的标准化参数；
  - prototypes_scaled：训练集标准化后的特征原型（n_train × d）；
  - prototype_labels：每个原型对应的类别索引；
  - classes：类别顺序（与 prototype_labels 对齐）；
  - open_set：训练集留一组（leave-one-group-out）kNN 距离分位标定的拒识门限。

C 端（firmware/src/nilm_knn.c）按同样公式计算：
  z = (f[selected] - mean) / scale
  d2_j = sum_i (z_i - proto[j, i])^2
  取 d2 最小的 k 个原型：w_j = 1/(sqrt(d2_j)+1e-9)，按类别累加并归一化
  score = -sqrt(mean(前 k 个 d2))；accepted = score >= threshold
"""
from __future__ import annotations

import json
import os

import numpy as np

from ..features import selection as SEL
from .base import encode_labels

FORMAT = "nilm_knn_deploy_v1"
DEFAULT_TOPK = 30
DEFAULT_K = 5
TARGET_ACCEPT = 0.95


def _quantile_linear(sorted_vals: np.ndarray, q: float) -> float:
    """等价 numpy.quantile 默认 linear 插值。"""
    v = np.sort(np.asarray(sorted_vals, dtype=np.float64))
    if v.size == 0:
        return float("nan")
    pos = float(q) * (v.size - 1)
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))
    if lo == hi:
        return float(v[lo])
    return float(v[lo] + (v[hi] - v[lo]) * (pos - lo))


def _knn_dist_scores_excluding_groups(Z: np.ndarray, groups: np.ndarray, k: int = 5):
    """训练集留一组（leave-one-group-out）kNN 平均距离分数（不带符号，越小越近）。"""
    Z = np.asarray(Z, dtype=np.float64)
    groups = np.asarray(groups).astype(str)
    n = Z.shape[0]
    if groups.shape != (n,) or np.unique(groups).size < 2:
        raise ValueError("留组标定需要每窗一个组号且至少两个不同组")
    k = int(min(max(1, k), max(1, n - 1)))
    out = np.full(n, np.inf, dtype=np.float64)
    Z2 = (Z ** 2).sum(axis=1)
    for i in range(n):
        d2 = Z2 + Z2[i] - 2.0 * (Z @ Z[i])
        d2 = np.maximum(d2, 0.0)
        d2[groups == groups[i]] = np.inf
        finite = d2[np.isfinite(d2)]
        if finite.size == 0:
            raise ValueError("无有限的组外邻居，无法标定开放集门限")
        kk = min(k, finite.size)
        part = np.partition(finite, kk - 1)[:kk]
        out[i] = float(np.sqrt(max(float(part.mean()), 0.0)))
    return out


def fit_deploy_knn(Xtr: np.ndarray, ytr, topk: int = DEFAULT_TOPK, k: int = DEFAULT_K,
                   groups=None, dataset_name: str = "", target_accept: float = TARGET_ACCEPT,
                   extra_meta=None, feature_set: str = "full104") -> dict:
    """在训练集上拟合可部署 kNN 模型字典（Fisher 选特征、标准化、原型、开放集门限）。"""
    Xtr = np.asarray(Xtr, dtype=np.float64)
    ytr = np.asarray(ytr).astype(str)
    if not np.isfinite(Xtr).all() or k < 1 or not 0 < target_accept <= 1:
        raise ValueError("训练特征须有限，k 为正数，目标接受率在 (0,1] 内")
    topk = int(min(max(1, topk), Xtr.shape[1]))
    sc = SEL.fisher_score(Xtr, ytr)
    cols = np.where(SEL.rank_topk(sc, topk))[0]
    A = Xtr[:, cols]
    classes, y_enc = encode_labels(ytr)
    mean = A.mean(axis=0)
    sd = A.std(axis=0)
    scale = np.where(sd < 1e-8, 1.0, sd)
    Z = (A - mean) / scale
    if groups is None:
        groups = np.arange(Xtr.shape[0]).astype(str)
    else:
        groups = np.asarray(groups).astype(str)
    loo_d = _knn_dist_scores_excluding_groups(Z, groups, k=k)
    scores = -loo_d
    thr = _quantile_linear(scores, 1.0 - target_accept)
    model = {
        "format": FORMAT,
        "dataset": str(dataset_name),
        "feature_set": str(feature_set),
        "input_dim": int(Xtr.shape[1]),
        "feature_names_all": None,  # 由 attach_feature_names 填入
        "model": "knn",
        "k": int(k),
        "weights": "distance",
        "topk": int(cols.size),
        "selected_indices": [int(i) for i in cols],
        "selected_features": None,  # 由 attach_feature_names 填入
        "scaler_mean": [float(v) for v in mean],
        "scaler_scale": [float(v) for v in scale],
        "classes": [str(c) for c in classes],
        "n_classes": int(classes.size),
        "n_prototypes": int(Z.shape[0]),
        "proto_dim": int(Z.shape[1]),
        "prototypes_scaled": [[float(v) for v in row] for row in Z],
        "prototype_labels": [int(v) for v in y_enc],
        "open_set": {
            "enabled": True,
            "k": int(k),
            "target_accept": float(target_accept),
            "threshold": float(thr),
            "threshold_method": "train_group_leave_one_out_quantile(target_accept)",
            "train_loo_score_min": float(np.min(scores)),
            "train_loo_score_max": float(np.max(scores)),
            "train_accept_rate_at_thr": float(np.mean(scores >= thr)),
        },
        "train_info": {
            "n_train": int(Xtr.shape[0]),
            "n_groups": int(len(set(groups.tolist()))),
            "n_classes": int(classes.size),
        },
    }
    if extra_meta:
        model["train_info"].update(extra_meta)
    return model


def attach_feature_names(model: dict, feat_names):
    """把 selected_indices 映射到特征名称（保持与 model 一致）。"""
    fn = [str(x) for x in feat_names]
    model["feature_names_all"] = fn
    model["input_dim"] = int(len(fn))
    model["selected_features"] = [fn[int(i)] for i in model["selected_indices"]]
    return model


def load_deploy_model(path_or_dict):
    if isinstance(path_or_dict, dict):
        m = path_or_dict
    else:
        with open(path_or_dict, encoding="utf-8") as fh:
            m = json.load(fh)
    if m.get("format") != FORMAT:
        raise ValueError("不是 %s 格式: %s" % (FORMAT, m.get("format")))
    m["_proto"] = np.asarray(m["prototypes_scaled"], dtype=np.float64)
    m["_plab"] = np.asarray(m["prototype_labels"], dtype=np.int64)
    m["_idx"] = np.asarray(m["selected_indices"], dtype=np.int64)
    m["_mean"] = np.asarray(m["scaler_mean"], dtype=np.float64)
    m["_scale"] = np.asarray(m["scaler_scale"], dtype=np.float64)
    return m


def open_set_counts(rows, key, classes):
    """仅评有标签样本。已知类需接受且判对，范围外类需拒识。"""
    truth = [r for r in rows if r["true_class"]]
    known = [r for r in truth if r["true_class"] in classes]
    accepted = [r for r in truth if r[key + "_accepted"]]
    hits = sum(r[key + "_accepted"] and r[key + "_pred"] == r["true_class"] for r in known)
    rejected = sum(not r[key + "_accepted"] for r in known)
    unknown_ok = len(truth) - len(accepted) - rejected
    return {
        "known_n": len(known), "known_correct_accepted": hits,
        "known_rejected": rejected, "unknown_n": len(truth) - len(known),
        "unknown_rejected": unknown_ok, "accepted_correct": hits,
        "accepted_accuracy": round(hits / len(accepted), 4) if accepted else None,
        "open_set_accuracy": round((hits + unknown_ok) / len(truth), 4) if truth else None,
    }



def _stable_neighbors(d2, k):
    """仅对入围近邻排序。第 k 位跨界并列时按原型行号打破平局。"""
    if k >= d2.shape[1]:
        return np.argsort(d2, axis=1, kind="stable")
    part = np.argpartition(d2, (k - 1, k), axis=1)[:, :k + 1]
    vals = np.take_along_axis(d2, part, axis=1)
    tie = vals[:, k - 1] == vals[:, k]
    order = np.lexsort((part[:, :k], vals[:, :k]), axis=1)
    idx = np.take_along_axis(part[:, :k], order, axis=1)
    if tie.any():
        idx[tie] = np.argsort(d2[tie], axis=1, kind="stable")[:, :k]
    return idx


def predict_deploy(model: dict, Xall: np.ndarray, batch: int = 512):
    """按与 C 端完全相同的公式推理。

    返回 dict：probs(n,K), top1_label, top2_label, top1_index, top2_index, confidence,
              score, accepted, d2_min, d2_topk_mean。
    """
    m = load_deploy_model(model) if not isinstance(model, dict) or "_proto" not in model else model
    Z = (np.asarray(Xall, dtype=np.float64)[:, m["_idx"]] - m["_mean"]) / m["_scale"]
    valid = np.isfinite(Z).all(axis=1)
    Z[~valid] = 0.0
    P = m["_proto"]
    plab = m["_plab"]
    classes = list(m["classes"])
    K = len(classes)
    k = int(min(m["k"], P.shape[0]))
    n = Z.shape[0]
    probs = np.zeros((n, K), dtype=np.float64)
    scores = np.zeros(n, dtype=np.float64)
    d2min = np.zeros(n, dtype=np.float64)
    d2mean = np.zeros(n, dtype=np.float64)
    P2 = (P ** 2).sum(axis=1)
    for s in range(0, n, batch):
        e = min(s + batch, n)
        Zb = Z[s:e]
        d2 = P2[None, :] - 2.0 * (Zb @ P.T) + (Zb ** 2).sum(axis=1)[:, None]
        np.maximum(d2, 0.0, out=d2)
        # 稳定排序：距离相同时按原型索引，与 C 的稳定选择一致
        idx = _stable_neighbors(d2, k)
        dd = np.take_along_axis(d2, idx, axis=1)
        w = 1.0 / (np.sqrt(dd) + 1e-9)
        lab = plab[idx]
        np.add.at(probs[s:e], (np.arange(e - s)[:, None], lab), w)
        ps = probs[s:e].sum(axis=1, keepdims=True)
        probs[s:e] = np.where(ps > 0, probs[s:e] / np.where(ps > 0, ps, 1.0), 1.0 / K)
        scores[s:e] = -np.sqrt(np.maximum(dd.mean(axis=1), 0.0))
        d2min[s:e] = np.sqrt(np.maximum(dd[:, 0], 0.0))
        d2mean[s:e] = np.sqrt(np.maximum(dd.mean(axis=1), 0.0))
    # 无效窗只给出拒识状态，不能把占位向量的邻居当成真实分类结果。
    scores[~valid] = -np.inf
    d2min[~valid] = d2mean[~valid] = np.inf
    probs[~valid] = 0.0
    top1 = np.argmax(probs, axis=1)
    # 次优（top2）
    Ptmp = probs.copy()
    Ptmp[np.arange(n), top1] = -1.0
    top2 = np.argmax(Ptmp, axis=1)
    thr = float(m["open_set"]["threshold"])
    return {
        "probs": probs,
        "top1_index": top1,
        "top2_index": top2,
        "top1_label": [classes[int(i)] if ok else "" for i, ok in zip(top1, valid)],
        "top2_label": [classes[int(i)] if ok else "" for i, ok in zip(top2, valid)],
        "confidence": probs[np.arange(n), top1],
        "score": scores,
        "accepted": valid & (scores >= thr),
        "valid": valid,
        "threshold": thr,
        "d2_min": d2min,
        "d2_topk_mean": d2mean,
    }


def export_c_model_source_f32(models: list, header_path: str, source_path: str):
    """导出资源受限边端 C 模型数据：float32 原型/标准化参数 + uint8 索引/标签（静态常量，占 flash 不占 RAM）。

    生成头文件声明：
      typedef struct { ... } nilm_model_t;
      extern const nilm_model_t nilm_model_multiload / nilm_model_all21;
    模型特征为紧凑 21 维中的 Fisher Top-16 列（selected_indices 为 0..20 的 uint8）。
    """
    lines_h = [
        "/* 自动生成：scripts/s48_train_test.py（请勿手改）—— 边端静态模型（float32 原型，flash 常量） */",
        "#ifndef NILM_MODEL_H",
        "#define NILM_MODEL_H",
        "",
        "#include <stdint.h>",
        "",
        "#ifdef __cplusplus",
        "extern \"C\" {",
        "#endif",
        "",
        "typedef struct {",
        "    const char *dataset;",
        "    int n_proto;",
        "    int dim;",
        "    int k;",
        "    int n_classes;",
        "    const uint8_t *selected_indices;  /* 紧凑 21 维中的列索引 */",
        "    const float *scaler_mean;",
        "    const float *scaler_scale;",
        "    const char *const *classes;",
        "    const float *proto_scaled;        /* n_proto * dim float32，行优先 */",
        "    const uint8_t *proto_labels;      /* n_proto，类别索引 */",
        "    float open_threshold;",
        "} nilm_model_t;",
        "",
    ]
    lines_c = [
        "/* 自动生成：scripts/s48_train_test.py（请勿手改）—— 边端静态模型（float32 原型，flash 常量） */",
        "#include \"nilm_model.h\"",
        "",
    ]

    def f32lit(v):
        return "%.9gf" % float(np.float32(v))

    for var, m in models:
        m = load_deploy_model(m) if "_proto" not in m else m
        n_proto, dim = int(m["n_prototypes"]), int(m["proto_dim"])
        classes = list(m["classes"])
        lines_c.append("static const uint8_t %s_sel[%d] = {%s};" % (
            var, dim, ", ".join(str(int(v)) for v in m["selected_indices"])))
        lines_c.append("static const float %s_mean[%d] = {%s};" % (
            var, dim, ", ".join(f32lit(v) for v in m["scaler_mean"])))
        lines_c.append("static const float %s_scale[%d] = {%s};" % (
            var, dim, ", ".join(f32lit(v) for v in m["scaler_scale"])))
        lines_c.append("static const char *const %s_classes[%d] = {%s};" % (
            var, len(classes), ", ".join(json.dumps(c, ensure_ascii=False) for c in classes)))
        proto = np.asarray(m["prototypes_scaled"], dtype=np.float32).reshape(-1)
        rows = []
        for r in range(n_proto):
            row = proto[r * dim:(r + 1) * dim]
            rows.append(", ".join("%.9g" % float(v) for v in row))
        lines_c.append("static const float %s_proto[%d] = {" % (var, n_proto * dim))
        lines_c.append("    " + ",\n    ".join(rows))
        lines_c.append("};")
        lines_c.append("static const uint8_t %s_plab[%d] = {%s};" % (
            var, n_proto, ", ".join(str(int(v)) for v in m["prototype_labels"])))
        lines_c.append("const nilm_model_t %s = {" % var)
        lines_c.append("    \"%s\", %d, %d, %d, %d," % (
            str(m["dataset"]), n_proto, dim, int(m["k"]), len(classes)))
        lines_c.append("    %s_sel, %s_mean, %s_scale, %s_classes," % (var, var, var, var))
        lines_c.append("    %s_proto, %s_plab, %s" % (
            var, var, f32lit(m["open_set"]["threshold"])))
        lines_c.append("};")
        lines_c.append("")
        lines_h.append("extern const nilm_model_t %s;" % var)
    lines_h += ["", "#ifdef __cplusplus", "}", "#endif", "", "#endif /* NILM_MODEL_H */", ""]
    os.makedirs(os.path.dirname(header_path), exist_ok=True)
    os.makedirs(os.path.dirname(source_path), exist_ok=True)
    with open(header_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines_h))
    with open(source_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines_c))
    return header_path, source_path


def export_c_model_source(models: list, header_path: str, source_path: str):
    """把若干部署模型导出为 C 头文件 + 数据源文件（模型数组编译进固件）。

    models: [(c_var_name, model_dict), ...]，例如 [("nilm_model_multiload", m1), ...]。
    生成的头文件声明 `extern const nilm_model_t <var>;`，数据源文件给出数组定义。
    """
    lines_h = [
        "/* 自动生成：scripts/s48_train_test.py（请勿手改） */",
        "#ifndef NILM_MODEL_H",
        "#define NILM_MODEL_H",
        "",
        "#include <stdint.h>",
        "",
        "#ifdef __cplusplus",
        "extern \"C\" {",
        "#endif",
        "",
        "typedef struct {",
        "    const char *dataset;",
        "    int n_proto;",
        "    int dim;",
        "    int k;",
        "    int n_classes;",
        "    const int *selected_indices;   /* 在 104 维特征中的列索引 */",
        "    const double *scaler_mean;",
        "    const double *scaler_scale;",
        "    const char *const *classes;",
        "    const double *proto_scaled;    /* n_proto * dim，行优先 */",
        "    const uint8_t *proto_labels;   /* n_proto，类别索引 */",
        "    double open_threshold;",
        "} nilm_model_t;",
        "",
    ]
    lines_c = [
        "/* 自动生成：scripts/s48_train_test.py（请勿手改） */",
        "#include \"nilm_model.h\"",
        "",
    ]
    for var, m in models:
        m = load_deploy_model(m) if "_proto" not in m else m
        n_proto, dim = int(m["n_prototypes"]), int(m["proto_dim"])
        classes = list(m["classes"])
        # selected indices
        lines_c.append("static const int %s_sel[%d] = {%s};" % (
            var, dim, ", ".join(str(int(v)) for v in m["selected_indices"])))
        lines_c.append("static const double %s_mean[%d] = {%s};" % (
            var, dim, ", ".join("%.17g" % float(v) for v in m["scaler_mean"])))
        lines_c.append("static const double %s_scale[%d] = {%s};" % (
            var, dim, ", ".join("%.17g" % float(v) for v in m["scaler_scale"])))
        lines_c.append("static const char *const %s_classes[%d] = {%s};" % (
            var, len(classes), ", ".join(json.dumps(c, ensure_ascii=False) for c in classes)))
        # prototype matrix flattened
        rows = []
        for row in m["prototypes_scaled"]:
            rows.append(", ".join("%.17g" % float(v) for v in row))
        lines_c.append("static const double %s_proto[%d] = {" % (var, n_proto * dim))
        lines_c.append("    " + ",\n    ".join(rows))
        lines_c.append("};")
        lines_c.append("static const uint8_t %s_plab[%d] = {%s};" % (
            var, n_proto, ", ".join(str(int(v)) for v in m["prototype_labels"])))
        lines_c.append("const nilm_model_t %s = {" % var)
        lines_c.append("    \"%s\", %d, %d, %d, %d," % (
            str(m["dataset"]), n_proto, dim, int(m["k"]), len(classes)))
        lines_c.append("    %s_sel, %s_mean, %s_scale, %s_classes," % (var, var, var, var))
        lines_c.append("    %s_proto, %s_plab, %.17g" % (var, var, float(m["open_set"]["threshold"])))
        lines_c.append("};")
        lines_c.append("")
        lines_h.append("extern const nilm_model_t %s;" % var)
    lines_h += ["", "#ifdef __cplusplus", "}", "#endif", "", "#endif /* NILM_MODEL_H */", ""]
    os.makedirs(os.path.dirname(header_path), exist_ok=True)
    os.makedirs(os.path.dirname(source_path), exist_ok=True)
    with open(header_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines_h))
    with open(source_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines_c))
    return header_path, source_path
