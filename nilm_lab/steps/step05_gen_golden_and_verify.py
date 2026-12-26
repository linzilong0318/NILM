"""Step 05 — 生成端到端金标向量 + 编译并运行真实 MCU C 引擎做 bit 级比对。

本脚本闭环验证整条「Python 算法 -> C 模型导出 -> MCU 固件推理」链路：
  1. 用 Step 3 复现的 LightGBM 与 Step 4 复现的 CNN1D（浮点参考 + INT8 仿真）
     生成两套金标测试数据（写入 `nilm_lab/outputs/generated_c/`）：
       - `golden_vectors.h` : 43 帧（20 类 × 2 帧 + 无电压 / 无负载 / 投切暂态 3 个边界用例）
       - `golden_large.bin` : 1000 帧（从测试集等间隔抽样每类 50 帧，格式与原 `test_large.c` 100% 兼容）
  2. 调用本机 C 编译器编译原版 `SW/CODE/nilm_mcu/` 核心固件：
       - 模式 1 (`MODEL=reproduced`): 链接我们在 Step 3~4 刚刚生成的 `lgbm_model.c` 与 `weights_cnn1d.h`
       - 模式 2 (`MODEL=original`)  : 链接原作者的权重文件，作为对照基线
  3. 跑完 `test_pipeline.c`（43 帧含边界）、`test_large.c`（1000 帧大规模评估）和 `demo_trace.c`（单帧全链路解剖）。

运行：
    python3 nilm_lab/steps/step05_gen_golden_and_verify.py
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nilm_lab.common.config import (
    FRAME_LEN,
    GEN_C_DIR,
    LAB_DIR,
    MODEL_OUT_DIR,
    N_MCU_FEATURES,
    NUM_CLASSES,
    REPORT_OUT_DIR,
    W_CNN,
    W_LGBM,
    ensure_output_dirs,
)
from nilm_lab.common.dataset import load_5cycle_dataset, load_split
from nilm_lab.common.signal_features import (
    extract_cnn_input,
    extract_mcu_features,
    frame_check,
)
from nilm_lab.steps.step04_train_quantize_cnn1d import MCUCNN1D


def _cfloat(v: float) -> str:
    s = f"{float(v):.7g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def load_reproduced_models():
    lgbm_path = MODEL_OUT_DIR / "lgbm_mcu.txt"
    cnn_path = MODEL_OUT_DIR / "cnn1d_float.npz"
    if not lgbm_path.exists() or not cnn_path.exists():
        raise FileNotFoundError("请先运行 Step 03 和 Step 04 训练并导出模型！")

    booster = lgb.Booster(model_str=lgbm_path.read_text(encoding="utf-8"))
    cnn = MCUCNN1D(seed=42)
    with np.load(cnn_path) as z:
        cnn.load_state({k: z[k] for k in z.files})
    return booster, cnn


def generate_small_golden(d: dict, te: np.ndarray, booster: lgb.Booster, cnn: MCUCNN1D) -> Path:
    """生成 43 帧 `golden_vectors.h`（每类 2 帧 + 3 个硬件异常边界帧）。"""
    fv, fi, y = d["frame_v"], d["frame_i"], d["y"]

    picks = []
    for c in range(NUM_CLASSES):
        picks.extend(te[y[te] == c][:2].tolist())

    frames_v = [fv[k].copy() for k in picks]
    frames_i = [fi[k].copy() for k in picks]
    true_labels = [int(y[k]) for k in picks]

    # 3 个硬件边界用例：无电压、无负载、帧内投切暂态
    k0 = picks[0]
    frames_v.append(np.zeros(FRAME_LEN, dtype=np.int16))
    frames_i.append(fi[k0].copy())
    true_labels.append(-2)

    frames_v.append(fv[k0].copy())
    frames_i.append(np.zeros(FRAME_LEN, dtype=np.int16))
    true_labels.append(-1)

    trans_i = fi[picks[4]].copy()  # 吹风机高电流帧，前两周期清零模拟上电瞬间
    trans_i[:256] = 0
    frames_v.append(fv[picks[4]].copy())
    frames_i.append(trans_i)
    true_labels.append(-2)

    n = len(frames_v)
    status = np.zeros(n, dtype=np.int32)
    power = np.zeros(n, dtype=np.float64)
    feats = np.zeros((n, N_MCU_FEATURES), dtype=np.float64)
    waves = np.zeros((n, 128), dtype=np.float32)

    for k in range(n):
        st, _ = frame_check(frames_v[k], frames_i[k])
        status[k] = st
        vec, pw = extract_mcu_features(frames_v[k], frames_i[k])
        feats[k] = vec
        power[k] = pw["p_active"]
        waves[k] = extract_cnn_input(frames_i[k])

    p_lgbm = booster.predict(feats)
    p_cnn = cnn.predict_proba(waves).astype(np.float64)
    fused = W_LGBM * p_lgbm + W_CNN * p_cnn
    fused_label = fused.argmax(1)
    for k in range(n):
        if status[k] == 1:
            fused_label[k] = -1
        elif status[k] == 2:
            fused_label[k] = -2

    out_path = GEN_C_DIR / "golden_vectors.h"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("/* 自动生成（nilm_lab Step 05）：43 帧端到端金标向量（含 3 个边界用例） */\n")
        f.write("#ifndef __GOLDEN_VECTORS_H__\n#define __GOLDEN_VECTORS_H__\n\n")
        f.write("#include <stdint.h>\n\n")
        f.write(f"#define GOLDEN_N_FRAMES {n}\n\n")

        f.write(f"static const int16_t golden_v[{n}][640] = {{\n")
        for row in frames_v:
            f.write("    {" + ", ".join(str(int(x)) for x in row) + "},\n")
        f.write("};\n\n")

        f.write(f"static const int16_t golden_i[{n}][640] = {{\n")
        for row in frames_i:
            f.write("    {" + ", ".join(str(int(x)) for x in row) + "},\n")
        f.write("};\n\n")

        f.write(f"static const int golden_status[{n}] = {{" + ", ".join(str(int(x)) for x in status) + "};\n")
        f.write(f"static const int golden_label[{n}] = {{" + ", ".join(str(int(x)) for x in fused_label) + "};\n")
        f.write(f"static const float golden_power[{n}] = {{" + ", ".join(_cfloat(x) for x in power) + "};\n\n")

        f.write(f"static const float golden_feats[{n}][15] = {{\n")
        for row in feats:
            f.write("    {" + ", ".join(_cfloat(v) for v in row) + "},\n")
        f.write("};\n\n")

        f.write(f"static const float golden_lgbm[{n}][20] = {{\n")
        for row in p_lgbm:
            f.write("    {" + ", ".join(_cfloat(v) for v in row) + "},\n")
        f.write("};\n\n")

        f.write(f"static const float golden_cnn[{n}][20] = {{\n")
        for row in p_cnn:
            f.write("    {" + ", ".join(_cfloat(v) for v in row) + "},\n")
        f.write("};\n\n")

        f.write("#endif /* __GOLDEN_VECTORS_H__ */\n")
    return out_path


def generate_large_golden(d: dict, te: np.ndarray, booster: lgb.Booster, cnn: MCUCNN1D) -> Path:
    """生成 1000 帧（20 类 × 50 帧）二进制金标 `golden_large.bin`，供 `test_large.c` 读取。"""
    fv, fi, y = d["frame_v"], d["frame_i"], d["y"]
    test_set = set(te.tolist())
    per_class = 50

    idx = []
    for c in range(NUM_CLASSES):
        cand = np.array([i for i in np.flatnonzero(y == c) if int(i) in test_set], dtype=np.int64)
        pick = np.linspace(0, len(cand) - 1, per_class).astype(np.int64)
        idx.extend(cand[pick].tolist())
    idx_arr = np.array(idx, dtype=np.int64)

    V, I, Y = fv[idx_arr], fi[idx_arr], y[idx_arr].astype(np.int64)
    n = len(idx_arr)
    feats = np.zeros((n, N_MCU_FEATURES), dtype=np.float64)
    power = np.zeros(n, dtype=np.float64)
    status = np.zeros(n, dtype=np.int64)
    waves = np.zeros((n, 128), dtype=np.float32)

    for k in range(n):
        vec, pw = extract_mcu_features(V[k], I[k])
        feats[k] = vec
        power[k] = pw["p_active"]
        status[k] = frame_check(V[k], I[k])[0]
        waves[k] = extract_cnn_input(I[k])

    p_lgbm = booster.predict(feats)
    p_cnn = cnn.predict_proba(waves).astype(np.float64)
    p_fused = W_LGBM * p_lgbm + W_CNN * p_cnn

    pred_lgbm = p_lgbm.argmax(1)
    pred_cnn = p_cnn.argmax(1)
    pred_fused = p_fused.argmax(1)

    ok = status == 0
    print(f"  1000 帧金标统计: 有效帧={int(ok.sum())}, 拒识帧={int((~ok).sum())}")
    print(f"  Python 浮点参考精度(有效帧): LGBM={(pred_lgbm[ok]==Y[ok]).mean()*100:.2f}% | "
          f"CNN1D={(pred_cnn[ok]==Y[ok]).mean()*100:.2f}% | "
          f"融合={(pred_fused[ok]==Y[ok]).mean()*100:.2f}%")

    out_path = GEN_C_DIR / "golden_large.bin"
    with open(out_path, "wb") as f:
        f.write(b"NLGB")
        f.write(struct.pack("<4I", n, FRAME_LEN, N_MCU_FEATURES, NUM_CLASSES))
        for k in range(n):
            f.write(np.ascontiguousarray(V[k], dtype="<i2").tobytes())
            f.write(np.ascontiguousarray(I[k], dtype="<i2").tobytes())
            f.write(
                struct.pack(
                    "<5B3x",
                    int(Y[k]),
                    int(status[k]),
                    int(pred_lgbm[k]),
                    int(pred_cnn[k]),
                    int(pred_fused[k]),
                )
            )
            f.write(struct.pack("<f", float(power[k])))
            f.write(np.ascontiguousarray(feats[k], dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(p_lgbm[k], dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(p_cnn[k], dtype="<f4").tobytes())
    return out_path


def run_make(model_mode: str, target: str) -> str:
    c_sim_dir = LAB_DIR / "c_sim"
    cmd = ["make", "-C", str(c_sim_dir), f"MODEL={model_mode}", target]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return proc.stdout


def main() -> None:
    ensure_output_dirs()
    d = load_5cycle_dataset()
    _, _, te = load_split("split_random.npz")
    booster, cnn = load_reproduced_models()

    print("=" * 72)
    print("Step 05: 生成端到端金标 + 编译运行真实 MCU C 固件验证")
    print("=" * 72)

    h_small = generate_small_golden(d, te, booster, cnn)
    print(f"[1] 已生成 43 帧边界金标头文件: {h_small}")
    b_large = generate_large_golden(d, te, booster, cnn)
    print(f"[2] 已生成 1000 帧大规模金标 : {b_large} ({b_large.stat().st_size/1024/1024:.2f} MB)\n")

    print("[3] 编译并运行 MCU C 固件 — 使用本实验复现导出的 C 模型 (MODEL=reproduced)")
    out_repro_small = run_make("reproduced", "test-small")
    # 打印关键摘要（过滤 NNoM 冗长逐层日志，保留最终结果段）
    idx = out_repro_small.find("===== 结果 =====")
    print(out_repro_small[idx:] if idx >= 0 else out_repro_small)

    out_repro_large = run_make("reproduced", "test-large")
    idx = out_repro_large.find("===== 大规模金标评估")
    print(out_repro_large[idx:] if idx >= 0 else out_repro_large)

    print("[4] 编译并运行 MCU C 固件 — 对照原作者原始模型 (MODEL=original)")
    out_orig_large = run_make("original", "test-large")
    idx = out_orig_large.find("===== 大规模金标评估")
    print(out_orig_large[idx : idx + 620] if idx >= 0 else out_orig_large)

    print("[5] 运行目标文件内存/代码段大小统计 (make size)")
    out_size = run_make("reproduced", "size")
    print(out_size)

    rep_path = REPORT_OUT_DIR / "step05_c_verification.txt"
    rep_path.write_text(
        "=== MODEL=reproduced (test_pipeline.c) ===\n"
        + out_repro_small
        + "\n=== MODEL=reproduced (test_large.c) ===\n"
        + out_repro_large
        + "\n=== MODEL=original (test_large.c) ===\n"
        + out_orig_large
        + "\n=== size ===\n"
        + out_size,
        encoding="utf-8",
    )
    print(f"已保存完整 C 验证日志: {rep_path}")


if __name__ == "__main__":
    main()
