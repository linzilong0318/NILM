"""NILM 单负载辨识算法 — 全局配置。

路径、负载定义、采样参数、模型超参数等集中管理。
"""
import os

# ── 路径 ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
SPLIT_DIR = os.path.join(PROJECT_DIR, '单负载切分')          # 25 个单负载 npz
RAW_DATA_DIR = os.path.join(PROJECT_DIR, '单负载数据')        # 原始采集 npz
EVENT_ALGO_DIR = os.path.join(PROJECT_DIR, '事件检测算法')
# 新采集数据 (单支线: timestamp_ms/Ub/Ib/LoadStatus, 2026-11-30 ~ 12-04)
NEW_DATA_DIR = os.path.normpath(os.path.join(PROJECT_DIR, '..', 'data'))

OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
MODEL_DIR = os.path.join(BASE_DIR, 'models', 'saved')
CACHE_DIR = os.path.join(OUTPUT_DIR, 'cache')
FIG_DIR = os.path.join(OUTPUT_DIR, 'figures')

for _d in (OUTPUT_DIR, MODEL_DIR, CACHE_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)

# ── 采样参数 ──────────────────────────────────────────
FS = 7200                  # 采样率 Hz
F0 = 50.0                  # 工频 Hz
BIN = 720                  # 每 bin 采样点数 (0.1 s = 5 工频周期)
PERIOD = int(FS / F0)      # 每周期采样点数 144

# ── 负载定义: 新采集数据标签体系 (设备 + 运行模式) ─────
# 单一来源: stream_pipeline/new_data_adapter.py 由文件名解析生成
import sys
_SP_DIR = os.path.join(PROJECT_DIR, 'stream_pipeline')
if _SP_DIR not in sys.path:
    sys.path.append(_SP_DIR)

import new_data_adapter as _NDA

LOAD_FILES = _NDA.LOAD_FILES        # {label: (label, 代表文件, 通道=1)}
LABELS = list(_NDA.LABELS)
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}
ID2LABEL = {i: lab for lab, i in LABEL2ID.items()}
NUM_CLASSES = len(LABELS)
UNKNOWN = _NDA.UNKNOWN

# ── 特征参数 ──────────────────────────────────────────
# 稳态差分窗
SETTLE = 2.0            # 窗距投切沿间距 (s)
WIN_LEN = 3.0           # 稳态窗长 (s)

# 稳态波形（1个工频周期，用于CNN1D）
STEADY_WAVEFORM_LEN = PERIOD  # 144点

# 频域
N_HARMONICS = 10        # 绝对幅值取前10次谐波

# V-I 轨迹
VI_CYCLES = 5           # 取 5 个工频周期
VI_IMG_SIZE = 128       # 图像尺寸（128×128 足够，224 过大）

# ── 数据增强 ──────────────────────────────────────────
AUG_SLIDE_STEP = 0.5    # 滑窗步长 (s) — 缩短步长获取更多窗口
AUG_SLIDE_MAX_WINS = 3  # 最多取3个滑窗作为不同基准
AUG_NOISE_SNR_DB = (20, 40)   # 高斯白噪 SNR 范围
AUG_NOISE_N = 5
AUG_PHASE_N = 3
AUG_SCALE_RANGE = (0.95, 1.05)
AUG_SCALE_N = 3
AUG_VI_ROT_N = 4

# ── 模型超参数 ────────────────────────────────────────
# LightGBM — 小样本场景下降低复杂度，增加正则化
LGBM_PARAMS = dict(
    objective='multiclass',
    num_class=NUM_CLASSES,
    num_leaves=15,            # 降低复杂度（31→15）
    learning_rate=0.03,       # 更小的学习率
    n_estimators=300,         # 增加迭代次数补偿小学习率
    min_child_samples=2,      # 极小样本场景
    subsample=0.7,
    colsample_bytree=0.7,
    reg_alpha=0.1,            # L1 正则化
    reg_lambda=1.0,           # L2 正则化
    random_state=42,
    verbose=-1,
)

# 1D CNN — 简化模型，减少参数量
CNN1D_INPUT_LEN = STEADY_WAVEFORM_LEN  # 144点（1个工频周期）
CNN1D_BATCH = 32
CNN1D_EPOCHS = 30            # 有EarlyStopping，不需要太多
CNN1D_LR = 5e-4              # 降低学习率

# 2D CNN — 简化模型，减少参数量
CNN2D_INPUT_SIZE = VI_IMG_SIZE
CNN2D_BATCH = 32
CNN2D_EPOCHS = 15            # 减少epochs，CNN2D收敛快
CNN2D_LR = 1e-3

# 融合权重
FUSION_WEIGHTS = dict(lgbm=0.4, cnn1d=0.3, cnn2d=0.3)

# ── 训练 ──────────────────────────────────────────────
N_SPLITS = 25           # 交叉验证折数（LOO 时等于样本数）
LOO = True              # 使用 Leave-One-Out 交叉验证
RANDOM_STATE = 42
