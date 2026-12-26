"""全局配置：统一管理路径、信号参数、类别表、门限与特征定义。

本文件的所有常量与 MCU 端 C 头文件 `SW/CODE/nilm_mcu/config/nilm_config.h`
及 `SW/CODE/nilm_mcu/app/nilm.c` 保持严格一一对应（Single Source of Truth）。
"""
from __future__ import annotations

from pathlib import Path

# ── 路径配置（全部使用相对仓库根的动态路径，跨平台兼容 macOS/Linux/Windows） ──
COMMON_DIR = Path(__file__).resolve().parent
LAB_DIR = COMMON_DIR.parent
REPO_ROOT = LAB_DIR.parent

SW_CODE_DIR = REPO_ROOT / "SW" / "CODE"
MCU_DIR = SW_CODE_DIR / "nilm_mcu"
ALGO_DIR = SW_CODE_DIR / "nilm_algorithm"

# 唯一完整可用的波形数据集：12,000 帧 × 640 点 int16 原始电压/电流波形
DATASET_5CYCLE_PATH = MCU_DIR / "data" / "dataset_5cycle.npz"

# 多负载差分特征现存数据（用于 Step 6 组合负载与云端推理复现）
DIFF_TRAIN_DATA_DIR = ALGO_DIR / "multi_load" / "outputs" / "diff_train_data"
CLOUD_DEPLOY_DIR = ALGO_DIR / "multi_load" / "cloud_deploy"

# 本实验套件的输出目录（所有步骤自动写入此处，不污染原仓库文件）
OUTPUT_DIR = LAB_DIR / "outputs"
DATA_OUT_DIR = OUTPUT_DIR / "data"
MODEL_OUT_DIR = OUTPUT_DIR / "models"
GEN_C_DIR = OUTPUT_DIR / "generated_c"
REPORT_OUT_DIR = OUTPUT_DIR / "reports"

# ── 信号采样参数（对应 nilm_config.h） ──────────────────────────────────────
FS = 6400                    # 采样率 Hz
F0 = 50.0                    # 固定工频 Hz（6400 / 50 = 128 整数倍，无频谱泄漏）
PERIOD = 128                 # 每工频周期采样点数
CYCLES = 5                   # 一帧包含的工频周期数（5 × 20ms = 100ms）
FRAME_LEN = PERIOD * CYCLES  # 一帧总点数 = 640

# ── 帧内有效性检测门限（对应 nilm_config.h） ────────────────────────────────
TH_V_RMS = 1.0               # V，低于此值判无电压/无效帧
TH_I_RMS = 0.1               # A，低于此值判无负载
TH_P_ACTIVE = 5.0            # W，有负载判据之一
TH_WAVEFORM = 1.2            # std / mean(|i|)，非线性脉冲负载判据
TH_CYCLE_DEV = 0.25          # 5 周期 RMS 相对极差上限，超过判帧内含投切暂态

# ── V-I 轨迹与 CNN1D 量化参数（对应 nilm_config.h） ─────────────────────────
VI_BINS = 128                # V-I 位图分辨率：128×128 bit = 2KB RAM
CNN_INPUT_LEN = 128          # 中间 1 个工频周期
CNN_QSCALE = 128.0           # Q7 输入缩放因子（2^7）

# ── 融合权重（原 0.4/0.3/0.3 去掉 CNN2D 后按比例重归一化） ──────────────────
W_LGBM = 0.4 / 0.7           # 0.5714286
W_CNN = 0.3 / 0.7            # 0.4285714

# ── 20 类负载标签（严格按 Unicode 排序，与 nilm.c 中 s_label_names 顺序一致） ─
LABELS = [
    "LED灯", "吸尘器", "吹风机", "微波炉", "抽油烟机",
    "水泵", "洗碗机", "洗衣机含泵", "烘干机", "烤箱",
    "烧水壶", "电压力锅", "电取暖器", "电磁炉", "电视",
    "电风扇", "电饭煲", "空气炸锅", "空调", "跑步机",
]
NUM_CLASSES = len(LABELS)
LABEL2ID = {name: idx for idx, name in enumerate(LABELS)}
ID2LABEL = {idx: name for idx, name in enumerate(LABELS)}

# ── MCU 15 维特征顺序（严格对应 nilm_config.h 中 nilm_feature_index_t） ─────
MCU_FEATURE_NAMES = [
    "y1_mag",
    "q_reactive",
    "h3_abs",
    "v_rms",
    "vi_eccentricity",
    "h2_abs",
    "hr9",
    "h5_abs",
    "hr3",
    "h9_abs",
    "vi_major_axis_angle",
    "vi_symmetry_y",
    "vi_aspect_ratio",
    "h7_abs",
    "hr5",
]
N_MCU_FEATURES = len(MCU_FEATURE_NAMES)


def ensure_output_dirs() -> None:
    """确保实验输出子目录存在。"""
    for d in (OUTPUT_DIR, DATA_OUT_DIR, MODEL_OUT_DIR, GEN_C_DIR, REPORT_OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)
