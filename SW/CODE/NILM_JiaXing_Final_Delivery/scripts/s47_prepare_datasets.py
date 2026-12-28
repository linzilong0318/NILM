# -*- coding: utf-8 -*-
"""s47_prepare_datasets.py —— 生成直接可用的结构化训练/验证/测试数据集 + 原始采集格式抽样数据。

产物
----
1) datasets/steady_all21/
     - train.csv / val.csv / test.csv   （70/15/15 分层随机划分，含 104 维特征 + 元数据）
     - dataset.npz                      （全量矩阵与标签、分组、source、split、fold、Xw）
     - feature_schema.json / class_map.json / dataset_card.json
   用途：21 类（单负载 20 类 + 多负载 11 类并集）闭集训练/测试；同时提供按片段分组的
   5 折 fold 列用于诚实分组交叉验证（避免同片段窗口泄漏）。
2) datasets/steady_multiload/
     - 11 类多负载现场场景，按片段组（group）分层划分 train/val/test：
       训练集覆盖全部 11 类；单片段稀有类（吸尘器/吹风机/电风扇）整组留在训练集，
       测试集为未见片段组（覆盖 7 类较充分类）；另提供 5 折 group fold。
3) data/raw_format/clips/
     - 从原始切分文件按样本时间窗切出的 1 s 原始采集格式片段：
       .npz 仅含 timestamp / MCB{ch}_V / MCB{ch}_I（与原始采集文件键一致）
     - manifest.csv / manifest.json 记录片段与结构化样本、真值类别、划分的对应关系
       用于 scripts/s49_offline_predict.py 离线抽样预测。

输入依赖：outputs/cache/t2/steady_feats.npz（已随交付包提供）以及本机全量原始切分文件
（仅生成原始格式片段时需要读取；若原始数据不在默认位置，设置环境变量 NILM_DATA_ROOT）。

用法：
  python scripts/s47_prepare_datasets.py
  python scripts/s47_prepare_datasets.py --skip-raw-clips
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C  # noqa: E402
from nilm_jx.evaluate.metrics import cv_group_split  # noqa: E402
from nilm_jx.features import selection as SEL  # noqa: E402
from nilm_jx.features import steady as ST  # noqa: E402
from nilm_jx.features import compact as CP  # noqa: E402

PKG_ROOT = C.CODE_ROOT
FEAT_PATH = os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz")
DS_ROOT = os.path.join(PKG_ROOT, "datasets")
RAW_ROOT = os.path.join(PKG_ROOT, "data", "raw_format")
META_COLS = ["sample_id", "split", "source", "session", "group", "class_label",
             "fold", "p_w", "v_rms", "i_rms", "dominant", "t_center", "raw_file"]
ALL_CLASSES_ORDER = None  # 运行时由排序确定


def clean_session(grp: str) -> str:
    """由 group 解析会话名：split:20261126_multiload_AM/xxx -> AM；single:xxx -> single_load。"""
    g = str(grp)
    if g.startswith("split:"):
        p = g.split(":", 1)[1].split("/")[0]
        p = p.replace("20261126_multiload_", "").replace("20261127_multiload_", "")
        return p
    return "single_load"


def raw_basename(grp: str) -> str:
    g = str(grp)
    return g.split("/")[-1] if "/" in g else g.split(":", 1)[-1]


def stratified_window_split(y: np.ndarray, seed: int = 42, frac_val: float = 0.15,
                            frac_test: float = 0.15):
    """按类别分层、确定性随机划分窗口级 train/val/test（单片段类别也可覆盖）。"""
    rng = np.random.default_rng(seed)
    split = np.empty(y.size, dtype=object)
    for c in sorted(set(y.tolist())):
        idx = np.where(y == c)[0]
        idx = rng.permutation(idx)
        n = idx.size
        n_test = max(1, int(round(frac_test * n)))
        n_val = max(1, int(round(frac_val * n)))
        if n >= 3 and n_test + n_val >= n:
            n_test = max(1, n // 4)
            n_val = max(1, n // 4)
        if n_test + n_val >= n:
            # 样本极少：至少留 1 个训练
            n_val = min(n_val, max(0, n - 1))
            n_test = min(n_test, max(0, n - 1 - n_val))
        split[idx[:n_test]] = "test"
        split[idx[n_test:n_test + n_val]] = "val"
        split[idx[n_test + n_val:]] = "train"
    return split


def group_aware_multiload_split(y: np.ndarray, grp: np.ndarray, seed: int = 42):
    """按片段组分层的多负载 train/val/test 划分。

    规则：
      - 每类片段组数 >=3：约 15% 组给 val、15% 给 test（各至少 1 组），其余 train；
      - 组数 ==2：1 组 train、1 组 test；
      - 组数 ==1：整组保留在 train（稀有类无法同时覆盖训练与未见组测试，已在数据卡说明）。
    """
    rng = np.random.default_rng(seed)
    split = np.empty(y.size, dtype=object)
    split[:] = "train"
    group_info = {}
    for c in sorted(set(y.tolist())):
        gs = sorted(set(grp[y == c].tolist()))
        gs = [gs[i] for i in rng.permutation(len(gs))]
        ng = len(gs)
        if ng >= 3:
            n_test = max(1, int(round(0.15 * ng)))
            n_val = max(1, int(round(0.15 * ng)))
            if n_test + n_val >= ng:
                n_test = 1
                n_val = 1 if ng >= 3 else 0
            val_g = set(gs[:n_val])
            test_g = set(gs[n_val:n_val + n_test])
        elif ng == 2:
            val_g = set()
            test_g = {gs[0]}
        else:
            val_g, test_g = set(), set()
        for g in val_g:
            split[grp == g] = "val"
        for g in test_g:
            split[grp == g] = "test"
        group_info[c] = {"n_groups": ng, "n_val_groups": len(val_g),
                         "n_test_groups": len(test_g)}
    return split, group_info


def attach_folds(X, y, grp, split, seed=0, n_splits=5):
    """生成 5 折分组 fold 列（按 group 分组）；用于训练脚本复算诚实分组 CV。"""
    folds = np.full(y.size, -1, dtype=np.int32)
    for fi, (_, te) in enumerate(cv_group_split(grp, n_splits=n_splits, shuffle=True, seed=seed)):
        folds[te] = fi
    return folds


def write_dataset(out_dir: str, name: str, X: np.ndarray, y: np.ndarray, ids: np.ndarray,
                  grp: np.ndarray, source: np.ndarray, split: np.ndarray, folds: np.ndarray,
                  p_w, v_rms, i_rms, dominant, t_center, raw_files, feat_names,
                  Xw=None, extra_card=None):
    os.makedirs(out_dir, exist_ok=True)
    sess = np.asarray([clean_session(g) for g in grp], dtype=object)
    meta_dict = {
        "sample_id": ids, "split": split, "source": source, "session": sess,
        "group": grp, "class_label": y, "fold": folds.astype(np.int64),
        "p_w": p_w, "v_rms": v_rms, "i_rms": i_rms,
        "dominant": dominant.astype(np.int8), "t_center": t_center,
        "raw_file": raw_files,
    }
    # ---- CSV（train/val/test 分开，UTF-8-SIG 便于 Excel 打开）
    for sp in ("train", "val", "test"):
        m = np.where(split == sp)[0]
        path = os.path.join(out_dir, f"{sp}.csv")
        with open(path, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(META_COLS + list(feat_names))
            for i in m:
                row = [
                    meta_dict["sample_id"][i], sp, str(source[i]), str(sess[i]), str(grp[i]),
                    str(y[i]), int(folds[i]), f"{p_w[i]:.6f}", f"{v_rms[i]:.6f}",
                    f"{i_rms[i]:.6f}", int(dominant[i]), f"{t_center[i]:.4f}", str(raw_files[i]),
                ]
                row += [f"{float(v):.9g}" for v in X[i]]
                w.writerow(row)
    # ---- NPZ（全量矩阵 + 元数据）
    npz_path = os.path.join(out_dir, "dataset.npz")
    save_kw = dict(
        X=np.asarray(X, dtype=np.float64), y=np.asarray(y, dtype=str),
        ids=np.asarray(ids, dtype=str), group=np.asarray(grp, dtype=str),
        source=np.asarray(source, dtype=str), session=np.asarray(sess, dtype=str),
        split=np.asarray(split, dtype=str), fold=np.asarray(folds, dtype=np.int32),
        p_w=np.asarray(p_w, float), v_rms=np.asarray(v_rms, float),
        i_rms=np.asarray(i_rms, float), dominant=np.asarray(dominant, dtype=np.int8),
        t_center=np.asarray(t_center, float), raw_file=np.asarray(raw_files, dtype=str),
        feat_names=np.asarray(feat_names, dtype=str),
    )
    if Xw is not None:
        save_kw["Xw"] = np.asarray(Xw, dtype=np.float32)
    np.savez_compressed(npz_path, **save_kw)

    # ---- 特征 schema
    docs = ST.feature_docs()
    groups = {}
    for gname, names in ST.FEATURE_GROUPS.items():
        for nm in names:
            groups[nm] = gname
    # 训练集 Fisher Top30（仅用于文档/模型参考，不参与划分）
    tr = split == "train"
    sc = SEL.fisher_score(X[tr], y[tr])
    top_idx = np.argsort(sc)[::-1][:30]
    schema = {
        "n_features": int(len(feat_names)),
        "feature_names": list(feat_names),
        "feature_groups": {nm: groups.get(nm, "") for nm in feat_names},
        "docs": {nm: {"desc": docs.get(nm, ("", "", ""))[0],
                      "unit": docs.get(nm, ("", "", ""))[1]}
                 for nm in feat_names},
        "meta_columns": META_COLS,
        "fisher_top30_train_only": [
            {"index": int(i), "name": str(feat_names[i]), "score": round(float(sc[i]), 6)}
            for i in top_idx
        ],
    }
    with open(os.path.join(out_dir, "feature_schema.json"), "w", encoding="utf-8") as fh:
        json.dump(schema, fh, ensure_ascii=False, indent=1)

    # ---- 类别映射
    classes = sorted(set(y.tolist()))
    cmap = {"classes": classes, "n_classes": len(classes), "class_to_index": {c: i for i, c in enumerate(classes)},
            "counts_total": {c: int((y == c).sum()) for c in classes}}
    for sp in ("train", "val", "test"):
        m = split == sp
        cmap[f"counts_{sp}"] = {c: int((y[m] == c).sum()) for c in classes}
    with open(os.path.join(out_dir, "class_map.json"), "w", encoding="utf-8") as fh:
        json.dump(cmap, fh, ensure_ascii=False, indent=1)

    # ---- 数据卡
    n = int(y.size)
    card = {
        "dataset": name,
        "generated_by": "scripts/s47_prepare_datasets.py",
        "n_samples": n, "n_features": int(X.shape[1]), "n_classes": len(classes),
        "classes": classes,
        "split_counts": {sp: int((split == sp).sum()) for sp in ("train", "val", "test")},
        "split_classes": {sp: sorted(set(y[split == sp].tolist())) for sp in ("train", "val", "test")},
        "session_counts": {s: int((sess == s).sum()) for s in sorted(set(sess.tolist()))},
        "source_counts": {s: int((source == s).sum()) for s in sorted(set(source.tolist()))},
        "feature_dim": int(X.shape[1]),
        "feature_names": list(feat_names),
        "files": {
            "train_csv": "train.csv", "val_csv": "val.csv", "test_csv": "test.csv",
            "dataset_npz": "dataset.npz", "feature_schema": "feature_schema.json",
            "class_map": "class_map.json",
        },
        "npz_sha256": hashlib.sha256(open(npz_path, "rb").read()).hexdigest(),
        "notes": "特征为稳态 1 s 窗 104 维特征；CSV 中每列对应 feature_names 顺序；X 已做 nan/inf 清理与 [-1e6,1e6] 裁剪。",
    }
    if extra_card:
        card.update(extra_card)
    with open(os.path.join(out_dir, "dataset_card.json"), "w", encoding="utf-8") as fh:
        json.dump(card, fh, ensure_ascii=False, indent=1)
    return card


def make_raw_clips(z, split_all, ds_multi=None):
    """按指定样本从原始切分文件切出 1 s 原始采集格式片段。"""
    raw_dir = os.path.join(RAW_ROOT, "clips")
    os.makedirs(raw_dir, exist_ok=True)
    y = z["y"].astype(str)
    path = z["path"].astype(str)
    t_center = z["t_center"].astype(float)
    src = z["source"].astype(str)
    grp = z["group"].astype(str)
    ids = z["ids"].astype(str)
    p_w = z["p_w"].astype(float)
    v_rms = z["v_rms"].astype(float)
    i_rms = z["i_rms"].astype(float)
    win = int(round(1.0 * C.FS))
    rows = []
    cache = {}
    selected = []  # (dataset_tag, split_label, class, index)
    # 1) all21 测试集：每类最多 2 个窗
    for c in sorted(set(y.tolist())):
        cand = [int(i) for i in np.where((split_all == "test") & (y == c))[0]]
        if not cand:
            cand = [int(i) for i in np.where((split_all != "train") & (y == c))[0]]
        if not cand:
            cand = [int(i) for i in np.where(y == c)[0]]
        # 取时间上分散的 2 个
        pick = [cand[0], cand[-1]] if len(cand) >= 2 else cand[:1]
        for i in sorted(set(pick)):
            selected.append(("all21", str(split_all[i]), c, i))
    # 2) multiload 测试集：每类最多 2 个窗（可能和 all21 重复样本 → 复用文件只写一条 manifest? 分开目录）
    if ds_multi is not None:
        xm, ym, gm, spm, idsm = ds_multi
        id2idx = {sid: k for k, sid in enumerate(ids.tolist())}
        for c in sorted(set(ym.tolist())):
            cand_m = np.where((spm == "test") & (ym == c))[0]
            if cand_m.size == 0:
                continue
            picked = []
            for j in [int(cand_m[0]), int(cand_m[-1])]:
                idx = id2idx.get(str(idsm[j]))
                if idx is not None and idx not in picked:
                    picked.append(idx)
            for idx in picked:
                hit = np.where(idsm == ids[idx])[0]
                ml_sp = str(spm[int(hit[0])]) if hit.size else ""
                selected.append(("multiload", ml_sp, c, idx))

    seen = {}
    for seq, (tag, sp, c, i) in enumerate(selected, 1):
        fpath = path[i]
        if not os.path.exists(fpath):
            print(f"  [warn] 原始文件不存在，跳过: {fpath}")
            continue
        if fpath not in cache:
            with np.load(fpath, allow_pickle=False) as zz2:
                cache[fpath] = {k: zz2[k] for k in zz2.keys()}
        raw = cache[fpath]
        vkeys = [k for k in raw.keys() if k.endswith("_V") and k.startswith("MCB")]
        if not vkeys:
            vkeys = [k for k in raw.keys() if k.upper() == "V"]
        if not vkeys:
            print(f"  [warn] 未识别电压通道键: {fpath}")
            continue
        vk = sorted(vkeys)[0]
        ch = vk[3] if vk.startswith("MCB") else "0"
        ik = f"MCB{ch}_I" if vk.startswith("MCB") else "I"
        if ik not in raw:
            print(f"  [warn] 缺少电流通道 {ik}: {fpath}")
            continue
        v = raw[vk]; ii = raw[ik]
        nseg = min(v.size, ii.size)
        start = int(round((t_center[i] - 0.5) * C.FS))
        start = max(0, min(start, max(0, nseg - win)))
        end = min(nseg, start + win)
        if end - start < 16:
            print(f"  [warn] 原始片段过短，跳过: {ids[i]}")
            continue
        out_name = f"rawclip_{tag}_{seq:03d}_ch{ch}.npz"
        out_path = os.path.join(raw_dir, out_name)
        save = {"timestamp": raw["timestamp"][start:end] if "timestamp" in raw else np.arange(start, end, dtype=np.float64) / C.FS,
                vk: np.asarray(v[start:end], dtype=np.float64),
                ik: np.asarray(ii[start:end], dtype=np.float64)}
        np.savez_compressed(out_path, **save)
        # 是否为多负载数据集成员
        ml_split = ""
        if ds_multi is not None:
            xm2, ym2, gm2, spm2, idsm2 = ds_multi
            hit = np.where(idsm2 == ids[i])[0]
            if hit.size:
                ml_split = str(spm2[int(hit[0])])
        rows.append({
            "clip_file": f"clips/{out_name}",
            "dataset": tag,
            "split": sp,
            "sample_id": str(ids[i]),
            "true_class": str(c),
            "source": str(src[i]),
            "session": clean_session(grp[i]),
            "group": str(grp[i]),
            "branch": int(ch),
            "raw_file": os.path.basename(fpath),
            "t_center": round(float(t_center[i]), 4),
            "sample_start": int(start),
            "n_samples": int(end - start),
            "fs": int(C.FS),
            "p_w": round(float(p_w[i]), 3),
            "v_rms": round(float(v_rms[i]), 4),
            "i_rms": round(float(i_rms[i]), 5),
            "multiload_dataset_split": ml_split,
            "in_multiload_classes": int(str(c) in set(ym2.tolist())) if ds_multi is not None else 0,
        })
    # 写 manifest
    mpath = os.path.join(RAW_ROOT, "manifest.csv")
    cols = list(rows[0].keys()) if rows else []
    with open(mpath, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(RAW_ROOT, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"n_clips": len(rows), "fs": C.FS, "window_s": 1.0,
                   "format": "npz: timestamp + MCB{ch}_V + MCB{ch}_I (原始采集键名，无额外数组)",
                   "clips": rows}, fh, ensure_ascii=False, indent=1)
    print(f"  -> raw clips: {len(rows)} 个 -> {raw_dir}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-raw-clips", action="store_true", help="只生成结构化数据集，不读取原始文件切片")
    args = ap.parse_args(argv)
    t0 = time.time()
    with np.load(FEAT_PATH, allow_pickle=True) as z:
        z = {k: z[k] for k in z.keys()}
    X = np.asarray(z["X"], float)
    y = np.asarray(z["y"]).astype(str)
    grp = np.asarray(z["group"]).astype(str)
    src = np.asarray(z["source"]).astype(str)
    path = np.asarray(z["path"]).astype(str)
    ids = np.asarray(z["ids"]).astype(str)
    t_center = np.asarray(z["t_center"], float)
    p_w = np.asarray(z["p_w"], float)
    v_rms = np.asarray(z["v_rms"], float)
    i_rms = np.asarray(z["i_rms"], float)
    dominant = np.asarray(z["dominant"], bool)
    feat_names = [str(s) for s in z["feat_names"].tolist()]
    Xw = np.asarray(z["Xw"])
    raw_files = np.asarray([raw_basename(g) for g in grp], dtype=object)
    print("=" * 90)
    print("s47 生成直接可用的结构化训练/测试数据 + 原始采集格式抽样数据")
    print("=" * 90)
    print(f"[in] {FEAT_PATH}: X={X.shape}, classes={len(set(y.tolist()))}, "
          f"source={dict(Counter(src.tolist()))}")

    # ---------------- A. 全部 21 类：分层随机划分（同片段上限口径）+ group 5 折
    split_all = stratified_window_split(y, seed=42)
    folds_all = attach_folds(X, y, grp, split_all, seed=0)
    card_all = write_dataset(
        os.path.join(DS_ROOT, "steady_all21"), "steady_all21", X, y, ids, grp, src,
        split_all, folds_all, p_w, v_rms, i_rms, dominant, t_center, raw_files,
        feat_names, Xw=Xw,
        extra_card={
            "task": "21 类稳态负荷识别（单负载 20 类 + 多负载 11 类并集）",
            "split_protocol": "stratified_window_random(seed=42, 70/15/15)；同片段窗口会同时出现在训练/测试，"
                              "属于单负载同片段上限口径，不能直接当跨片段/跨会话现场精度；"
                              "请同时使用 fold 列复算 5 折分组 CV（honest group CV）。",
            "group_cv_folds": 5,
            "recommended_eval": "scripts/s48_train_test.py 会同时报告固定随机划分指标与 5 折 group CV 指标",
        })
    print(f"[A] steady_all21: n={card_all['n_samples']} classes={card_all['n_classes']} "
          f"splits={card_all['split_counts']} test_classes={len(card_all['split_classes']['test'])}")

    # ---------------- B. 多负载 11 类：按片段组划分（未见片段组测试，更接近现场泛化）
    m_multi = src == "split"
    Xm, ym, gm = X[m_multi], y[m_multi], grp[m_multi]
    idsm = ids[m_multi]
    split_m, ginfo = group_aware_multiload_split(ym, gm, seed=42)
    folds_m = attach_folds(Xm, ym, gm, split_m, seed=0)
    card_m = write_dataset(
        os.path.join(DS_ROOT, "steady_multiload"), "steady_multiload",
        Xm, ym, idsm, gm, src[m_multi], split_m, folds_m,
        p_w[m_multi], v_rms[m_multi], i_rms[m_multi], dominant[m_multi],
        t_center[m_multi], raw_files[m_multi], feat_names, Xw=Xw[m_multi],
        extra_card={
            "task": "多负载现场 11 类稳态负荷识别",
            "split_protocol": "按片段组(group)分层：>=3 组的类按 ~15%/15% 组划 val/test（各至少 1 组）；"
                              "2 组类 1 train/1 test；1 组稀有类（吸尘器/吹风机/电风扇）整组留 train。"
                              "测试集为未见片段组，不含训练片段窗口（无同片段泄漏）。",
            "group_split_detail": ginfo,
            "group_cv_folds": 5,
            "recommended_eval": "固定 group train/val/test + 5 折 group CV（fold 列）；"
                                "单片段稀有类的未见组泛化应通过开放集拒识 + 每类 2 窗入库评估（s45）。",
        })
    print(f"[B] steady_multiload: n={card_m['n_samples']} classes={card_m['n_classes']} "
          f"splits={card_m['split_counts']} test_classes={card_m['split_classes']['test']}")
    # 读 class_map 打印
    cmap_m = json.load(open(os.path.join(DS_ROOT, "steady_multiload", "class_map.json"), encoding="utf-8"))
    for sp in ("train", "val", "test"):
        print(f"    {sp:5s} classes:", {k: v for k, v in cmap_m["counts_" + sp].items() if v})

    # ---------------- B2. 紧凑 21 维特征数据集（104 → 16 维模型输入的资源受限主口径）
    c_cols = [feat_names.index(n) for n in CP.COMPACT_FEATURE_NAMES]
    Xc = X[:, c_cols]
    c_names = list(CP.COMPACT_FEATURE_NAMES)
    print(f"[B2] compact {len(c_names)} dims from 104: {c_names}")
    card_ac = write_dataset(
        os.path.join(DS_ROOT, "steady_all21_compact"), "steady_all21_compact", Xc, y, ids, grp, src,
        split_all, folds_all, p_w, v_rms, i_rms, dominant, t_center, raw_files, c_names, Xw=None,
        extra_card={
            "task": "资源受限边端主口径：21 类稳态识别（紧凑 21 维候选特征，模型 Fisher Top-16）",
            "feature_reduction": "104 维完整特征（含 FFT/STFT/小波/Hilbert）→ 21 维低资源候选 → 模型输入 16 维",
            "split_protocol": "与 steady_all21 完全相同的窗口级分层随机划分（同片段上限口径）；"
                              "请结合 fold 列 5 折分组 CV 一起引用。",
            "group_cv_folds": 5,
        })
    card_mc = write_dataset(
        os.path.join(DS_ROOT, "steady_multiload_compact"), "steady_multiload_compact", Xc[m_multi], ym,
        idsm, gm, src[m_multi], split_m, folds_m, p_w[m_multi], v_rms[m_multi], i_rms[m_multi],
        dominant[m_multi], t_center[m_multi], raw_files[m_multi], c_names, Xw=None,
        extra_card={
            "task": "资源受限边端主口径：多负载 11 类稳态识别（紧凑 21 维候选特征，模型 Fisher Top-16）",
            "feature_reduction": "104 维完整特征 → 21 维低资源候选 → 模型输入 16 维",
            "split_protocol": "与 steady_multiload 完全相同的按片段组划分（无同片段泄漏）",
            "group_cv_folds": 5,
        })
    print(f"[B2] steady_all21_compact: n={card_ac['n_samples']} dims={card_ac['n_features']} | "
          f"steady_multiload_compact: n={card_mc['n_samples']} dims={card_mc['n_features']}")

    # ---------------- B3. 含谐波相位的 27 维扩展特征数据集（20 维备选模型/相位守门）
    p_cols = [feat_names.index(n) for n in CP.PHASE_FEATURE_NAMES]
    Xp = X[:, p_cols]
    p_names = list(CP.PHASE_FEATURE_NAMES)
    card_ap = write_dataset(
        os.path.join(DS_ROOT, "steady_all21_phase27"), "steady_all21_phase27", Xp, y, ids, grp, src,
        split_all, folds_all, p_w, v_rms, i_rms, dominant, t_center, raw_files, p_names, Xw=None,
        extra_card={
            "task": "21 类含谐波相位备选：27 维紧凑扩展（模型 Fisher Top-20 对比 / 开放集守门）",
            "feature_reduction": "104 维完整特征 → 27 维低资源含相位候选（21 紧凑 + h2_cos/h3_cos/h3_sin/h5_sin/vi_minor/vi_aspect）→ 备选 Top-20",
            "split_protocol": "与 steady_all21 相同窗口级分层随机划分；对照 compact16 主口径",
            "group_cv_folds": 5,
        })
    card_mp = write_dataset(
        os.path.join(DS_ROOT, "steady_multiload_phase27"), "steady_multiload_phase27", Xp[m_multi], ym,
        idsm, gm, src[m_multi], split_m, folds_m, p_w[m_multi], v_rms[m_multi], i_rms[m_multi],
        dominant[m_multi], t_center[m_multi], raw_files[m_multi], p_names, Xw=None,
        extra_card={
            "task": "多负载 11 类含谐波相位备选：27 维紧凑扩展（20 维模型对比 / 开放集相位守门）",
            "feature_reduction": "104 维完整特征 → 27 维低资源含相位候选 → 备选 Top-20",
            "split_protocol": "与 steady_multiload 相同按片段组划分",
            "group_cv_folds": 5,
        })
    print(f"[B3] steady_all21_phase27: n={card_ap['n_samples']} dims={card_ap['n_features']} | "
          f"steady_multiload_phase27: n={card_mp['n_samples']} dims={card_mp['n_features']}")

    # ---------------- C. 原始采集格式片段
    if not args.skip_raw_clips:
        print("[C] 生成 1 s 原始采集格式片段（timestamp + MCBx_V/I）...")
        ds_multi_tuple = (Xm, ym, gm, split_m, idsm)
        rows = make_raw_clips(z, split_all, ds_multi=ds_multi_tuple)
        print(f"    manifest -> {os.path.join(RAW_ROOT, 'manifest.csv')} ({len(rows)} 条)")
    else:
        print("[C] 已跳过原始格式片段生成")

    # ---------------- 汇总
    summary = {
        "generated_by": "scripts/s47_prepare_datasets.py",
        "steady_all21": card_all,
        "steady_multiload": card_m,
        "steady_all21_compact": card_ac,
        "steady_multiload_compact": card_mc,
        "steady_all21_phase27": card_ap,
        "steady_multiload_phase27": card_mp,
        "compact_feature_names": c_names,
        "phase_feature_names": p_names,
        "raw_clips": len(rows) if not args.skip_raw_clips else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(DS_ROOT, "datasets_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print(f"[done] elapsed {summary['elapsed_s']} s -> {DS_ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
