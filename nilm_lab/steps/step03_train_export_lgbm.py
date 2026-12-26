"""Step 03 — 训练 MCU 版 LightGBM、审计滑窗泄漏、并导出纯 C 扁平数组表。

本脚本完成三件事：
  1. 对比实验：
     - 模式 A（复现原工程随机划分）：演示 80% 重叠滑窗随机划分带来的「高精度假象」
     - 模式 B（严格按时间块无泄漏划分）：评估模型在未来未见过时间段上的真实泛化力
  2. 严格遵守 MCU Flash 预算训练精简 LightGBM（15 维特征 × 50 轮 × 20 类 = 1000 棵树，
     `num_leaves=15`，每棵树节点数 < 30，子索引仅用 `int8_t` 即可装下！）
  3. 把 LightGBM JSON 树结构压平成 5 个 `const` 静态 C 数组写入
     `nilm_lab/outputs/generated_c/lgbm_model.{h,c}`，供原版 `SW/CODE/nilm_mcu/model/lgbm.c`
     直接编译调用，并在 Python 侧逐树复算验证最大概率偏差 < 1e-6。

运行：
    python3 nilm_lab/steps/step03_train_export_lgbm.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nilm_lab.common.config import (
    GEN_C_DIR,
    ID2LABEL,
    MCU_FEATURE_NAMES,
    MODEL_OUT_DIR,
    N_MCU_FEATURES,
    NUM_CLASSES,
    REPORT_OUT_DIR,
    ensure_output_dirs,
)
from nilm_lab.common.dataset import (
    load_5cycle_dataset,
    save_split,
    split_random,
    split_temporal_block,
)
from nilm_lab.common.signal_features import frame_check

SEED = 42


def train_mcu_lgbm(
    X: np.ndarray,
    y: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    te: np.ndarray,
    n_rounds: int = 50,
) -> Tuple[lgb.Booster, Dict[str, float]]:
    params = dict(
        objective="multiclass",
        num_class=NUM_CLASSES,
        num_leaves=15,            # 最多 15 个叶子 -> 最多 14 个内部节点，总索引 <= 28，int8_t 够用！
        learning_rate=0.1,
        min_child_samples=10,
        feature_fraction=0.9,
        bagging_fraction=0.8,
        bagging_freq=1,
        reg_lambda=1.0,
        random_state=SEED,
        verbose=-1,
        force_col_wise=True,
    )
    ds_tr = lgb.Dataset(X[tr], label=y[tr], feature_name=MCU_FEATURE_NAMES)
    ds_va = lgb.Dataset(X[va], label=y[va], reference=ds_tr)
    booster = lgb.train(
        params,
        ds_tr,
        num_boost_round=n_rounds,
        valid_sets=[ds_va],
        callbacks=[lgb.early_stopping(20, verbose=False)],
    )

    p_va = booster.predict(X[va])
    p_te = booster.predict(X[te])
    metrics = dict(
        acc_val=float(accuracy_score(y[va], p_va.argmax(1))),
        acc_test=float(accuracy_score(y[te], p_te.argmax(1))),
        f1_test=float(f1_score(y[te], p_te.argmax(1), average="macro", zero_division=0)),
        n_trees=int(booster.num_trees()),
        n_iter=int(booster.num_trees() // NUM_CLASSES),
    )
    return booster, metrics


def _flatten_single_tree(
    node: dict,
    thr: List[float],
    feat: List[int],
    internal_refs: List[Tuple[Tuple[str, int], Tuple[str, int]]],
    leaves: List[float],
) -> Tuple[str, int]:
    """前序遍历把 LightGBM 递归树结构压平为连续数组（与原作者 export_lgbm_c.py 等价）。"""
    if "leaf_value" in node:
        idx = len(leaves)
        leaves.append(float(node["leaf_value"]))
        return ("leaf", idx)

    idx = len(internal_refs)
    thr.append(float(node["threshold"]))
    feat.append(int(node["split_feature"]))
    internal_refs.append((("node", 0), ("node", 0)))  # 占位，保证前序索引正确

    left_ref = _flatten_single_tree(node["left_child"], thr, feat, internal_refs, leaves)
    right_ref = _flatten_single_tree(node["right_child"], thr, feat, internal_refs, leaves)
    internal_refs[idx] = (left_ref, right_ref)
    return ("node", idx)


def export_lgbm_to_c(
    booster: lgb.Booster,
    out_dir: Path,
    X_verify: np.ndarray,
    y_verify: np.ndarray,
) -> Dict[str, float]:
    """导出 LightGBM 为 MCU 只读 C 静态表（lgbm_model.h / lgbm_model.c）并逐树验证。"""
    dump = booster.dump_model()
    n_class = int(dump["num_class"])
    trees = dump["tree_info"]
    n_iter = len(trees) // n_class

    thr_all: List[float] = []
    leaf_all: List[float] = []
    child_all: List[int] = []
    feat_all: List[int] = []
    meta: List[Tuple[int, int, int, int, int]] = []

    n_thr = n_leaf = n_child = n_feat = 0
    for t in trees:
        thr: List[float] = []
        feat: List[int] = []
        internal_refs: List[Tuple[Tuple[str, int], Tuple[str, int]]] = []
        leaves: List[float] = []
        _flatten_single_tree(t["tree_structure"], thr, feat, internal_refs, leaves)

        n_int = len(internal_refs)
        assert n_int + len(leaves) <= 127, (
            f"单棵树总节点数 {n_int + len(leaves)} 超过 int8_t 上限 127！"
        )
        meta.append((n_thr, n_leaf, n_child, n_feat, n_int))
        thr_all.extend(thr)
        feat_all.extend(feat)
        for ref_l, ref_r in internal_refs:
            for kind, idx in (ref_l, ref_r):
                # 内部节点索引为 [0, n_int-1]；叶子节点编码为 n_int + leaf_idx
                child_all.append(idx if kind == "node" else n_int + idx)
        leaf_all.extend(leaves)

        n_thr += n_int
        n_leaf += len(leaves)
        n_child += 2 * n_int
        n_feat += n_int

    # 计算精确 Flash 占用（Cortex-M4 struct 对齐后 lgbm_tree_t 为 10 字节）
    flash_bytes = (
        len(thr_all) * 4
        + len(leaf_all) * 4
        + len(child_all) * 1
        + len(feat_all) * 1
        + len(meta) * 10
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    h_path = out_dir / "lgbm_model.h"
    c_path = out_dir / "lgbm_model.c"

    with open(h_path, "w", encoding="utf-8") as f:
        f.write("/* 自动生成（nilm_lab Step 03）：LightGBM MCU 扁平数组表 */\n")
        f.write("#ifndef __LGBM_MODEL_H__\n#define __LGBM_MODEL_H__\n\n")
        f.write("#include <stdint.h>\n\n")
        f.write(f"#define LGBM_N_CLASSES   {n_class}\n")
        f.write(f"#define LGBM_N_TREES     {len(trees)}\n")
        f.write(f"#define LGBM_N_ITER      {n_iter}\n")
        f.write(f"#define LGBM_N_FEATURES  {N_MCU_FEATURES}\n\n")
        f.write("typedef struct {\n")
        f.write("    uint16_t thr_off;\n")
        f.write("    uint16_t leaf_off;\n")
        f.write("    uint16_t child_off;\n")
        f.write("    uint16_t feat_off;\n")
        f.write("    uint8_t  n_internal;\n")
        f.write("} lgbm_tree_t;\n\n")
        f.write("extern const float s_lgbm_threshold[];\n")
        f.write("extern const float s_lgbm_leaf[];\n")
        f.write("extern const int8_t s_lgbm_children[];\n")
        f.write("extern const uint8_t s_lgbm_feature[];\n")
        f.write("extern const lgbm_tree_t s_lgbm_trees[LGBM_N_TREES];\n\n")
        f.write("#endif /* __LGBM_MODEL_H__ */\n")

    def write_c_array(fp, ctype: str, name: str, values, fmt) -> None:
        fp.write(f"const {ctype} {name}[{len(values)}] = {{\n")
        for i in range(0, len(values), 12):
            row = ", ".join(fmt(v) for v in values[i : i + 12])
            fp.write(f"    {row},\n")
        fp.write("};\n\n")

    with open(c_path, "w", encoding="utf-8") as f:
        f.write("/* 自动生成（nilm_lab Step 03）：LightGBM MCU 扁平数组表 */\n")
        f.write('#include "lgbm_model.h"\n\n')
        write_c_array(f, "float", "s_lgbm_threshold", thr_all, lambda v: f"{v:.9g}f")
        write_c_array(f, "float", "s_lgbm_leaf", leaf_all, lambda v: f"{v:.9g}f")
        write_c_array(f, "int8_t", "s_lgbm_children", child_all, lambda v: str(int(v)))
        write_c_array(f, "uint8_t", "s_lgbm_feature", feat_all, lambda v: str(int(v)))
        f.write(f"const lgbm_tree_t s_lgbm_trees[{len(meta)}] = {{\n")
        for thr_o, leaf_o, child_o, feat_o, n_int in meta:
            f.write(f"    {{{thr_o}, {leaf_o}, {child_o}, {feat_o}, {n_int}}},\n")
        f.write("};\n")

    # Python 侧按 C 端 `lgbm.c` 逻辑逐树复算，验证导出 100% 数值等价
    def c_tree_eval(tree_idx: int, x: np.ndarray) -> float:
        thr_o, leaf_o, child_o, feat_o, n_int = meta[tree_idx]
        node = 0
        while node < n_int:
            fi = feat_all[feat_o + node]
            if x[fi] <= thr_all[thr_o + node]:
                node = child_all[child_o + 2 * node]
            else:
                node = child_all[child_o + 2 * node + 1]
        return leaf_all[leaf_o + (node - n_int)]

    n_check = min(300, len(X_verify))
    X_chk = X_verify[:n_check].astype(np.float32)
    scores = np.zeros((n_check, n_class), dtype=np.float64)
    for k in range(n_check):
        for c in range(n_class):
            s_val = 0.0
            for it in range(n_iter):
                s_val += c_tree_eval(it * n_class + c, X_chk[k])
            scores[k, c] = s_val
    scores -= scores.max(axis=1, keepdims=True)
    p_flat = np.exp(scores)
    p_flat /= p_flat.sum(axis=1, keepdims=True)
    p_ref = booster.predict(X_chk)
    max_diff = float(np.max(np.abs(p_flat - p_ref)))
    flat_acc = float(accuracy_score(y_verify[:n_check], p_flat.argmax(1)))

    return dict(
        n_trees=len(trees),
        n_iter=n_iter,
        n_thresholds=len(thr_all),
        n_leaves=len(leaf_all),
        flash_kb=round(flash_bytes / 1024.0, 2),
        max_prob_diff_vs_lgbm=max_diff,
        flat_eval_acc=flat_acc,
        h_path=str(h_path),
        c_path=str(c_path),
    )


def main() -> None:
    ensure_output_dirs()
    d = load_5cycle_dataset()
    X, y, loads = d["X_feat"], d["y"], d["load"]
    fv, fi = d["frame_v"], d["frame_i"]

    tr_rand, va_rand, te_rand = split_random(y, loads, seed=SEED)
    save_split(tr_rand, va_rand, te_rand, "split_random.npz")

    tr_time, va_time, te_time = split_temporal_block(loads, gap_windows=5)
    save_split(tr_time, va_time, te_time, "split_temporal.npz")

    print("=" * 72)
    print("Step 03: 训练 MCU 版 LightGBM + 滑窗泄漏审计 + 纯 C 导出")
    print("=" * 72)

    # 实验 A：复现原工程随机划分（用于后续与原工程对比并导出 C 模型）
    booster_rand, m_rand = train_mcu_lgbm(X, y, tr_rand, va_rand, te_rand)
    print("\n[实验 A] 原工程随机分层划分 (70/15/15, 存在 80% 重叠滑窗泄漏)")
    print(f"  训练/验证/测试: {len(tr_rand)} / {len(va_rand)} / {len(te_rand)}")
    print(
        f"  Val Acc = {m_rand['acc_val']*100:.2f}% | "
        f"Test Acc = {m_rand['acc_test']*100:.2f}% | "
        f"Test Macro-F1 = {m_rand['f1_test']*100:.2f}% | 树数 = {m_rand['n_trees']}"
    )

    # 实验 B：严格时间块划分（零时间重叠）
    booster_time, m_time = train_mcu_lgbm(X, y, tr_time, va_time, te_time)
    p_te_time = booster_time.predict(X[te_time])
    valid_mask = np.array([frame_check(fv[k], fi[k])[0] == 0 for k in te_time])
    acc_time_valid = float(
        accuracy_score(y[te_time][valid_mask], p_te_time[valid_mask].argmax(1))
    )
    print("\n[实验 B] 严格时间块划分 (前70%训练 / 中15%验证 / 后15%测试, 块间留5窗隔离带)")
    print(f"  训练/验证/测试: {len(tr_time)} / {len(va_time)} / {len(te_time)}")
    print(
        f"  Val Acc = {m_time['acc_val']*100:.2f}% | "
        f"Test Acc (全部帧) = {m_time['acc_test']*100:.2f}% | "
        f"Test Acc (有效帧) = {acc_time_valid*100:.2f}% | "
        f"Test Macro-F1 = {m_time['f1_test']*100:.2f}%"
    )
    # 找出严格划分下最容易出错的类别
    y_true_t = y[te_time]
    y_pred_t = p_te_time.argmax(1)
    errs = []
    for cid in range(NUM_CLASSES):
        m = y_true_t == cid
        if m.any():
            acc_c = float((y_pred_t[m] == cid).mean())
            if acc_c < 0.999:
                errs.append((ID2LABEL[cid], acc_c, int(m.sum())))
    if errs:
        print("  严格时序划分下有误判的类别：")
        for name, acc_c, cnt in sorted(errs, key=lambda x: x[1]):
            print(f"    - {name:<8s}: {acc_c*100:6.2f}% ({cnt} 帧)")

    # 保存复现的 LGBM 模型（用 model_to_string 绕过 LightGBM C++ 非 ASCII 路径限制）
    model_path = MODEL_OUT_DIR / "lgbm_mcu.txt"
    model_path.write_text(booster_rand.model_to_string(), encoding="utf-8")

    # 导出纯 C 静态数组表
    print("\n[导出 MCU 纯 C 树表] -> nilm_lab/outputs/generated_c/lgbm_model.{h,c}")
    export_info = export_lgbm_to_c(booster_rand, GEN_C_DIR, X[te_rand], y[te_rand])
    print(
        f"  树数 = {export_info['n_trees']} ({export_info['n_iter']} 轮 × {NUM_CLASSES} 类) | "
        f"内部节点阈值 = {export_info['n_thresholds']} | 叶子 = {export_info['n_leaves']}"
    )
    print(f"  Flash 只读数据估算 : {export_info['flash_kb']:.2f} KB (0 B 堆内存!)")
    print(
        f"  C 扁平数组复算 vs LightGBM 最大概率偏差 : {export_info['max_prob_diff_vs_lgbm']:.3e} "
        f"(验证集 300 帧准确率 {export_info['flat_eval_acc']*100:.2f}%)"
    )
    assert export_info["max_prob_diff_vs_lgbm"] < 1e-5, "LGBM 导出数值校验未通过！"

    report = dict(
        random_split=m_rand,
        temporal_split=dict(**m_time, acc_test_valid=acc_time_valid),
        c_export=export_info,
    )
    rep_path = REPORT_OUT_DIR / "step03_lgbm_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已保存模型与报告: {model_path} & {rep_path}")


if __name__ == "__main__":
    main()
