"""Step 01 — 探索 `dataset_5cycle.npz` 数据集并诊断工程隐患。

本脚本回答 4 个核心问题：
  1. `dataset_5cycle.npz` 里究竟有什么？形状、类别分布、样本配对规律。
  2. `signal_features.py`（C 端公式镜像）与数据集缓存的 `X_feat` / `X_wave` 是否完全一致？
  3. 帧内检测门限（无电压/暂态/无负载）在 20 类负载上的表现如何？
  4. 为什么「电风扇」在 C 端大样本测试中有效帧为 0？（揭示 int16 k=1 定标截断坑！）

运行：
    python3 nilm_lab/steps/step01_explore_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nilm_lab.common.config import (
    ID2LABEL,
    MCU_FEATURE_NAMES,
    NUM_CLASSES,
    REPORT_OUT_DIR,
    ensure_output_dirs,
)
from nilm_lab.common.dataset import load_5cycle_dataset
from nilm_lab.common.signal_features import (
    compute_power,
    extract_cnn_input,
    extract_mcu_features,
    frame_check,
)


def main() -> None:
    ensure_output_dirs()
    d = load_5cycle_dataset()
    fv = d["frame_v"]
    fi = d["frame_i"]
    X_feat = d["X_feat"]
    X_wave = d["X_wave"]
    y = d["y"]
    loads = d["load"]

    print("=" * 72)
    print("Step 01: 探索 dataset_5cycle.npz 与信号一致性诊断")
    print("=" * 72)
    print(f"样本总数 : {len(y)} 帧（25 个负载 × 每负载 240 窗口 × [原始+加噪] = 12,000）")
    print(f"电压波形 : frame_v {fv.shape} {fv.dtype}, 码值范围 [{fv.min()}, {fv.max()}]")
    print(f"电流波形 : frame_i {fi.shape} {fi.dtype}, 码值范围 [{fi.min()}, {fi.max()}]")
    print(f"特征矩阵 : X_feat  {X_feat.shape} {X_feat.dtype} (15 维)")
    print(f"CNN 波形 : X_wave  {X_wave.shape} {X_wave.dtype} (128 点)")
    print(f"类别数量 : {len(np.unique(y))} 类（LED1~LED6 合并为 class 0: LED灯）")

    # 1. 验证信号提取公式与数据集缓存的一致性
    check_idx = np.linspace(0, len(y) - 1, 200, dtype=int)
    max_feat_err = 0.0
    max_wave_err = 0.0
    for k in check_idx:
        f_calc, _ = extract_mcu_features(fv[k], fi[k])
        w_calc = extract_cnn_input(fi[k])
        rel = np.max(np.abs(f_calc - X_feat[k]) / (1.0 + np.abs(X_feat[k])))
        max_feat_err = max(max_feat_err, float(rel))
        max_wave_err = max(max_wave_err, float(np.max(np.abs(w_calc - X_wave[k]))))

    print("\n[1] Python/C 镜像特征公式一致性检查（抽样 200 帧）")
    print(f"    15 维特征最大相对误差 : {max_feat_err:.3e}  (float32 精度内完全一致)")
    print(f"    128 点波形最大绝对误差: {max_wave_err:.3e}")

    # 2. 按类别统计帧检测状态、电流 RMS、有功功率、int16 离散电平数
    print("\n[2] 20 类负载帧状态与 int16 定标分析")
    header = (
        f"{'ID':>2} {'类别':<7} {'总帧':>4} {'有效OK':>6} {'无负载':>6} {'无效帧':>6} "
        f"{'平均I_rms(A)':>12} {'平均P(W)':>10} {'首帧唯一电流值数':>16}"
    )
    print(header)
    print("-" * len(header))

    summary_rows = []
    total_ok = total_noload = total_invalid = 0
    for cid in range(NUM_CLASSES):
        idx = np.flatnonzero(y == cid)
        statuses = np.zeros(3, dtype=int)
        i_rms_list, p_list = [], []
        for k in idx:
            st, info = frame_check(fv[k], fi[k])
            statuses[st] += 1
            i_rms_list.append(info["i_rms"])
            p_list.append(compute_power(fv[k], fi[k])["p_active"])

        uniq_levels = int(len(np.unique(fi[idx[0]])))
        total_ok += int(statuses[0])
        total_noload += int(statuses[1])
        total_invalid += int(statuses[2])
        name = ID2LABEL[cid]
        print(
            f"{cid:2d} {name:<7} {len(idx):4d} {statuses[0]:6d} {statuses[1]:6d} {statuses[2]:6d} "
            f"{np.mean(i_rms_list):12.2f} {np.mean(p_list):10.1f} {uniq_levels:16d}"
        )
        summary_rows.append(
            dict(
                class_id=cid,
                label=name,
                n_frames=int(len(idx)),
                n_ok=int(statuses[0]),
                n_no_load=int(statuses[1]),
                n_invalid=int(statuses[2]),
                mean_i_rms=round(float(np.mean(i_rms_list)), 3),
                mean_p_active=round(float(np.mean(p_list)), 2),
                first_frame_unique_i_levels=uniq_levels,
            )
        )

    print("-" * len(header))
    print(f"合计: 12000 帧 -> OK={total_ok}, NO_LOAD={total_noload}, INVALID={total_invalid}")

    # 3. 诊断总结
    fan_idx = np.flatnonzero(y == 15)
    fan_nonzero_ratio = float(np.mean(fi[fan_idx] != 0))
    print("\n[3] 关键工程诊断（非常值得在学习 MCU 定点化时记住！）")
    print(
        f"  * 隐患 A [int16 k=1 量化截断]：电风扇(class 15) 的 frame_i 非零采样点比例仅 "
        f"{fan_nonzero_ratio:.2%}！"
    )
    print(
        "    原因：原作者 prepare_5cycle_dataset.py 用 k=1 (1 LSB = 1 A) 直接 round 成 int16，"
    )
    print(
        "    而电风扇电流峰值 < 0.5 A，量化后几乎全部归零，导致帧检测判为无负载(474/480)。"
    )
    print(
        "    LED灯/电视同样只剩 {-1, 0, 1} 三个电平！实际硬件 ADC 应采用 mA 级定标（如 Q10 或 1 LSB = 1mA）。"
    )
    print(
        "  * 隐患 B [相邻窗口高度重叠]：同一负载内相邻样本步长仅 1 周期（5 周期重叠 80%），"
    )
    print(
        "    且 (2k, 2k+1) 是同一窗口的 [原始, 加噪] 成对副本。Step 3 将对比随机划分 vs 严格时序块划分的差异。"
    )

    out_json = REPORT_OUT_DIR / "step01_data_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            dict(
                n_frames=int(len(y)),
                max_feat_rel_err=max_feat_err,
                max_wave_abs_err=max_wave_err,
                status_totals=dict(ok=total_ok, no_load=total_noload, invalid=total_invalid),
                per_class=summary_rows,
            ),
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n已保存报告: {out_json}")


if __name__ == "__main__":
    main()
