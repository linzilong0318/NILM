"""多负载 NILM 完整方案 - 全局配置.

数据流: 事件检测基于原始连续波形; 识别与电量基于稳态切分数据。
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
FIG_DIR = os.path.join(OUTPUT_DIR, 'figures')
METRIC_DIR = os.path.join(OUTPUT_DIR, 'metrics')
for _d in (OUTPUT_DIR, FIG_DIR, METRIC_DIR):
    os.makedirs(_d, exist_ok=True)

# 原始数据 (事件检测输入)
RAW_DIR = os.path.join(PROJECT_DIR, '多负载数据')
# 稳态切分 (识别/电量输入)
SPLIT_DIR = os.path.join(PROJECT_DIR, '多负载切分')
# 新采集数据 (单支线: timestamp_ms/Ub/Ib/LoadStatus, 2026-11-30 ~ 12-04)
NEW_DATA_DIR = os.path.normpath(os.path.join(PROJECT_DIR, '..', 'data'))
# 单设备模板库来源: 新采集数据 (原单负载切分已废弃)
SINGLE_SPLIT_DIR = NEW_DATA_DIR

# 采样参数 (新数据实测: 7200 Hz, 1 ms 时间戳量化)
FS = 7200
F0 = 50.0
BIN = 720               # 720 点 = 5 工频周期 = 0.1 s
BIN_S = BIN / FS
PERIOD = FS // int(F0)  # 144

# 事件检测
MIN_POWER_W = 4.0        # 最小等效功率变化 (新数据口径 4W, 未标定)

# 经验标定: counts^2 -> 等效瓦 (未标定, 仅内部阈值/相对比较)
SU = 3214.0              # 电压 counts/V
SI = 7730.0              # 电流 counts/A
POWER_SCALE = 1.0 / (SU * SI)
MERGE_GAP_S = 3.0        # 同通道同向事件合并窗口
SHORT_WIN = 5            # 短窗差分 0.5 s
VAR_WIN = 10             # 滑窗方差 1.0 s
CUSUM_K = 0.3
CUSUM_H = 8.0
SETTLE_S = 1.0           # 事件后稳态跳过
STEADY_S = 3.0           # 稳态测量窗
BASELINE_S = 30.0
EVAL_TOL_S = 20.0        # 事件匹配容差 (F: 另做波形真值修正)

# 识别: 差分特征 + 模板匹配 (单支线单通道, 无通道先验)
DELTA_WIN_S = 3.0
REJECT_DIST = 0.85       # 归一化距离拒识阈值 -> 未知类

# 标签体系: 由新采集数据文件名解析 (设备 + 运行模式), 单一来源见 new_data_adapter
import new_data_adapter as _NDA

UNKNOWN = _NDA.UNKNOWN
LABELS = list(_NDA.LABELS)
LABEL2ID = {x: i for i, x in enumerate(LABELS)}
LOAD_FILES = _NDA.LOAD_FILES        # {label: (label, 代表文件, 1)}
LABEL_FILES = _NDA.LABEL_FILES      # {label: [文件, ...]} 模板来源
SCENARIOS = _NDA.SCENARIOS          # 每个录制文件 = 一个场景 (fmt='ls')
