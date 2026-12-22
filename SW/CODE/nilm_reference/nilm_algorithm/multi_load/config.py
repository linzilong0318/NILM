"""多负载 NILM 全局配置。

采样参数、事件检测参数、场景定义、负载定义等集中管理。
"""
import os

# ── 路径 ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))

# 数据目录
MULTI_LOAD_DATA_DIR = os.path.join(PROJECT_DIR, '多负载数据')
MULTI_LOAD_SPLIT_DIR = os.path.join(PROJECT_DIR, '多负载切分')
SINGLE_LOAD_SPLIT_DIR = os.path.join(PROJECT_DIR, '单负载切分')

# 输出目录
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
FIG_DIR = os.path.join(OUTPUT_DIR, 'figures')

for _d in (OUTPUT_DIR, MODEL_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)

# ── 采样参数 ──────────────────────────────────────────
FS = 7200                  # 采样率 Hz
F0 = 50.0                  # 工频 Hz
BIN = 720                  # 每箱采样点数 (0.1 s = 5 工频周期)
BIN_S = BIN / FS           # 每箱秒数
PERIOD = int(FS / F0)      # 每周期采样点数 144

# ── 事件检测参数 ──────────────────────────────────────
POWER_THRESHOLD = 50.0     # 默认功率变化阈值 (W)，低于此值的事件忽略
GLRT_THRESHOLD = 5.0       # GLRT 检测阈值 (σ)
GLRT_WINDOW = 10           # GLRT 窗口大小 (bin 数, 10 bin = 1 s)
GLRT_WINDOW_LONG = 30      # 长窗口 GLRT (3 s)，用于软启动检测
BASELINE_WINDOW_S = 30.0   # 自适应基线滑窗长度 (s)
MIN_EVENT_GAP_S = 3.0      # 同通道同类型事件最小间隔 (s)，用于合并重复检测
SETTLE_SKIP_S = 1.0        # 事件后跳过的过渡时间 (s)
STEADY_WINDOW_S = 3.0      # 稳态测量窗口长度 (s)
PERSISTENCE = 3            # 触发持续性要求 (bin 数)

# 多信号融合权重（P=有功, Q=无功, RMS=电流, HARM=谐波能量）
MULTI_SIG_WEIGHTS = dict(p=1.0, q=0.3, rms=0.3, harm=0.2)

# 通道自适应功率阈值 (W)
CH_POWER_THRESHOLDS = {
    1: 30.0,   # CH1-插座：小功率负载多（电视70W/跑步机65W/台式机60W）
    2: 50.0,   # CH2-厨房A：大功率负载为主
    3: 30.0,   # CH3-照明：LED 52-156W
    4: 50.0,   # CH4-卫生间：中等功率
    5: 50.0,   # CH5-空调
    6: 100.0,  # CH6-厨房B：温控循环噪声多，提高阈值
}

# 通道自适应 GLRT 阈值 (σ)
CH_GLRT_THRESHOLDS = {
    1: 5.0,   # CH1-插座：标准
    2: 5.0,   # CH2-厨房A：标准
    3: 5.0,   # CH3-照明：标准
    4: 5.0,   # CH4-卫生间：标准
    5: 5.0,   # CH5-空调
    6: 6.0,   # CH6-厨房B：提高阈值减少温控循环FP
}

# 周期性循环抑制参数
CYCLING_MIN_REPEATS = 3    # 检测循环所需的最少重复次数
CYCLING_DP_TOL = 0.30      # ΔP 相似容差（相对值）
CYCLING_INTERVAL_TOL = 0.50  # 间隔相似容差（相对值）
CYCLING_MAX_INTERVAL_S = 180.0  # 循环最大间隔 (s)

# ── 稳态差分特征参数 ──────────────────────────────────
DELTA_PRE_S = 5.0          # 事件前稳态窗距事件的时间 (s)
DELTA_PRE_WIN_S = 3.0      # 事件前稳态窗长 (s)
DELTA_POST_S = 2.0         # 事件后稳态窗距事件的时间 (s)
DELTA_POST_WIN_S = 3.0     # 事件后稳态窗长 (s)

# ── 通道定义 ──────────────────────────────────────────
CH_NAMES = {
    1: 'CH1-插座',
    2: 'CH2-厨房A',
    3: 'CH3-照明',
    4: 'CH4-卫生间',
    5: 'CH5-空调',
    6: 'CH6-厨房B',
}
NUM_CHANNELS = 6

# ── 负载定义（20 类，LED1~6 合并） ─────────────────────
LABELS = sorted([
    'LED灯', '电视', '吸尘器', '电取暖器', '电风扇', '跑步机',
    '微波炉', '电压力锅', '烤箱', '烧水壶', '洗碗机', '电饭煲',
    '洗衣机含泵', '吹风机', '烘干机', '水泵', '空调',
    '抽油烟机', '空气炸锅', '电磁炉',
])
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}
ID2LABEL = {i: lab for lab, i in LABEL2ID.items()}
NUM_CLASSES = len(LABELS)

# ── 多负载场景定义 ────────────────────────────────────
SCENARIOS = [
    {
        'name': 'AM',
        'label': '上午场景 (2026-11-26)',
        'date': '2026-11-26',
        'csv': os.path.join(MULTI_LOAD_DATA_DIR, '20261126_multiload_AM',
                            'ground_truth_multi_am_20261126_window.csv'),
        'dirs': [os.path.join(MULTI_LOAD_DATA_DIR, '20261126_multiload_AM')],
        'format': 'am_pm',
    },
    {
        'name': 'PM_batch1',
        'label': 'PM batch1 (2026-11-26 15:10-16:38)',
        'date': '2026-11-26',
        'csv': os.path.join(MULTI_LOAD_DATA_DIR, '20261126_multiload_PM_two_batch',
                            'docs', 'ground_truth_multi_pm_20261126_window.csv'),
        'dirs': [
            os.path.join(MULTI_LOAD_DATA_DIR, '20261126_multiload_PM_two_batch', 'batch1_1510'),
            os.path.join(MULTI_LOAD_DATA_DIR, '20261126_multiload_PM_two_batch', 'batch1_recovered'),
        ],
        'format': 'am_pm',
    },
    {
        'name': 'PM_batch2',
        'label': 'PM batch2 补采 (2026-11-26 17:20-17:55)',
        'date': '2026-11-26',
        'csv': os.path.join(MULTI_LOAD_DATA_DIR, '20261126_multiload_PM_two_batch',
                            'docs', 'ground_truth_multi_pm2_20261126_window.csv'),
        'dirs': [os.path.join(MULTI_LOAD_DATA_DIR, '20261126_multiload_PM_two_batch', 'batch2_1720')],
        'format': 'am_pm',
    },
    {
        'name': 'ScenarioA',
        'label': 'ScenarioA (2026-11-27 13:20-13:51)',
        'date': '2026-11-27',
        'csv': os.path.join(MULTI_LOAD_DATA_DIR, '20261127_multiload_PM_scenarioA',
                            'docs', 'ground_truth_1127_pm_scenarioA.csv'),
        'dirs': [os.path.join(MULTI_LOAD_DATA_DIR, '20261127_multiload_PM_scenarioA', 'dataset')],
        'format': 'scenario',
    },
    {
        'name': 'ScenarioB',
        'label': 'ScenarioB (2026-11-27 14:31-15:01)',
        'date': '2026-11-27',
        'csv': os.path.join(MULTI_LOAD_DATA_DIR, '20261127_multiload_PM_scenarioB',
                            'docs', 'ground_truth_1127_pm_scenarioB.csv'),
        'dirs': [os.path.join(MULTI_LOAD_DATA_DIR, '20261127_multiload_PM_scenarioB', 'session_20261127_143110')],
        'format': 'scenario',
    },
]

# ── 评估参数 ──────────────────────────────────────────
EVAL_TOL_S = 20.0          # 事件匹配时间容差 (s)
EVAL_POWER_FILTER = 50.0   # 评估时过滤 GT 中功率低于此值的事件 (W)
