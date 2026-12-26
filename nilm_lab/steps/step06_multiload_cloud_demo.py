"""Step 06 — 附加实验：组合负载差分特征与云端 LightGBM 推理引擎复现。

虽然原仓库未上传原始多负载长波形，但保留了：
  1. `multi_load/outputs/diff_train_data/diff_features.csv`（152 条真实事件差分特征：107 条多负载 + 45 条单负载）
  2. `multi_load/cloud_deploy/`（FastAPI 云端推理引擎 `inference.py` + 模型 + 100 条 30 维测试样本）
  3. `multi_load/outputs/pipeline_results/`（5 个测试场景的事件与电量分解结果）

本脚本带你完整串通「端侧单负载」到「云端多负载」的技术差异：
  - 为什么单负载绝对特征在多负载并发时失效，必须引入 `post - pre` 差分特征
  - 直接调用原工程 `cloud_deploy/inference.py` 在 100 条 30 维测试样本上做端到端推理评估
  - 在 152 条真实差分特征上用严格分层交叉验证重新训练 LightGBM，观察小样本多负载的真实泛化边界
  - 汇总原工程多负载电量分解流水线（事件 -> 差分识别 -> 状态机 -> 用电量 Wh）的产出结果

运行：
    python3 nilm_lab/steps/step06_multiload_cloud_demo.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nilm_lab.common.config import (
    ALGO_DIR,
    CLOUD_DEPLOY_DIR,
    DIFF_TRAIN_DATA_DIR,
    REPORT_OUT_DIR,
    ensure_output_dirs,
)


def main() -> None:
    ensure_output_dirs()
    print("=" * 72)
    print("Step 06: 组合负载差分特征 + 云端 LightGBM 推理复现")
    print("=" * 72)

    # 1. 加载并检查 152 条差分特征数据集
    diff_csv = DIFF_TRAIN_DATA_DIR / "diff_features.csv"
    df_diff = pd.read_csv(diff_csv, encoding="utf-8-sig")
    print(f"\n[1] 差分特征数据集: {diff_csv.name}")
    print(f"    总样本数: {len(df_diff)} 条 (多负载={int((df_diff['source']=='multi').sum())}, "
          f"单负载={int((df_diff['source']=='single').sum())})")
    print(f"    类别覆盖: {df_diff['label'].nunique()} 类，样本最少类别仅 {df_diff['label'].value_counts().min()} 条（电风扇=1）")

    # 2. 调用原工程云端推理引擎 LoadInferenceEngine
    sys.path.insert(0, str(CLOUD_DEPLOY_DIR))
    from inference import FEATURE_NAMES, LoadInferenceEngine  # type: ignore

    engine = LoadInferenceEngine(str(CLOUD_DEPLOY_DIR / "models"))
    df_test = pd.read_csv(CLOUD_DEPLOY_DIR / "test_samples.csv", encoding="utf-8-sig")
    feat_cols_30 = [f"f{i}" for i in range(20)] + [f"r{i}" for i in range(10)]
    X_cloud = df_test[feat_cols_30].values.astype(np.float64)
    y_cloud = df_test["label"].values

    t0 = time.perf_counter()
    results = engine.predict_batch(X_cloud)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    preds = np.array([r["device"] for r in results])
    acc_cloud = float((preds == y_cloud).mean())

    print(f"\n[2] 原工程云端推理引擎评估 (cloud_deploy/inference.py -> test_samples.csv)")
    print(f"    输入格式 : 30 维浮点向量（前 20 维有效差分特征 + 后 10 维预留 0）")
    print(f"    测试样本 : {len(y_cloud)} 条 | 准确率 = {acc_cloud*100:.2f}% | "
          f"平均单条耗时 = {elapsed_ms/len(y_cloud):.3f} ms")
    print("    示例输出（前 3 条）：")
    for k in range(3):
        r = results[k]
        print(
            f"      #{k}: 真实={y_cloud[k]:<6s} -> 预测={r['device']:<6s} "
            f"(置信度={r['confidence']*100:5.1f}%, ΔP={r['device_power']:6.1f}W, "
            f"pre={r['pre_power']:5.1f}W -> post={r['post_power']:6.1f}W)"
        )
    print(
        "    注意：test_samples.csv 的特征行来自 diff_features.csv（与训练源重合），\n"
        "          下面用严格分层交叉验证评估无数据泄漏的真实泛化能力。"
    )

    # 3. 严格 3-fold 分层交叉验证（在样本数 >= 3 的 19 个类别上）
    counts = df_diff["label"].value_counts()
    valid_labels = sorted(counts[counts >= 3].index.tolist())
    df_cv = df_diff[df_diff["label"].isin(valid_labels)].reset_index(drop=True)
    label_to_id = {lab: idx for idx, lab in enumerate(valid_labels)}

    X_cv = df_cv[FEATURE_NAMES].values.astype(np.float64)
    y_cv = df_cv["label"].map(label_to_id).values.astype(np.int32)

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof_preds = np.zeros_like(y_cv)
    for tr_idx, va_idx in skf.split(X_cv, y_cv):
        params = dict(
            objective="multiclass",
            num_class=len(valid_labels),
            num_leaves=7,
            learning_rate=0.05,
            min_child_samples=2,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            verbose=-1,
            force_col_wise=True,
        )
        ds_tr = lgb.Dataset(X_cv[tr_idx], label=y_cv[tr_idx])
        booster = lgb.train(params, ds_tr, num_boost_round=120)
        oof_preds[va_idx] = booster.predict(X_cv[va_idx]).argmax(1)

    cv_acc = float(accuracy_score(y_cv, oof_preds))
    cv_f1 = float(f1_score(y_cv, oof_preds, average="macro", zero_division=0))
    print(f"\n[3] 严格 3-Fold 分层交叉验证（无增强泄漏，{len(df_cv)} 条样本 / {len(valid_labels)} 类）")
    print(f"    Out-of-Fold Acc = {cv_acc*100:.2f}% | Macro-F1 = {cv_f1*100:.2f}%")
    print("    对比解读：真实多负载并发场景下样本稀缺且存在多设备叠加干扰，")
    print("              差分模型泛化难度远高于单负载稳态识别，这也是 NILM 工程落地的核心难点。")

    # 4. 汇总原工程 5 个多负载场景的电量分解产出
    pipe_dir = ALGO_DIR / "multi_load" / "outputs" / "pipeline_results"
    scenarios_summary = []
    print(f"\n[4] 原工程多负载流水线电量分解汇总 ({pipe_dir.relative_to(ALGO_DIR.parent.parent)})")
    for scen_dir in sorted(pipe_dir.iterdir()):
        ev_csv = scen_dir / "events.csv"
        en_csv = scen_dir / "energy_by_device.csv"
        if not ev_csv.exists() or not en_csv.exists():
            continue
        df_ev = pd.read_csv(ev_csv, encoding="utf-8-sig")
        df_en = pd.read_csv(en_csv, encoding="utf-8-sig")
        total_wh = float(df_en["total_energy_wh"].sum()) if len(df_en) else 0.0
        top_dev = df_en.iloc[0]["device"] if len(df_en) else "-"
        print(
            f"    场景 {scen_dir.name:<10s}: 检出事件 {len(df_ev):4d} 次 | "
            f"识别设备 {len(df_en):2d} 种 | 统计电量 {total_wh:9.1f} Wh (Top1: {top_dev})"
        )
        scenarios_summary.append(
            dict(
                scenario=scen_dir.name,
                n_events=int(len(df_ev)),
                n_devices=int(len(df_en)),
                total_energy_wh=round(total_wh, 2),
                top_device=str(top_dev),
            )
        )

    rep_path = REPORT_OUT_DIR / "step06_multiload_cloud_report.json"
    rep_path.write_text(
        json.dumps(
            dict(
                diff_dataset_rows=int(len(df_diff)),
                cloud_test_samples=int(len(y_cloud)),
                cloud_engine_acc=acc_cloud,
                cloud_latency_ms_per_sample=round(elapsed_ms / len(y_cloud), 4),
                strict_3fold_cv_acc=cv_acc,
                strict_3fold_cv_f1=cv_f1,
                pipeline_scenarios=scenarios_summary,
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n已保存报告: {rep_path}")


if __name__ == "__main__":
    main()
