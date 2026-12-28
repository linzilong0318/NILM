# -*- coding: utf-8 -*-
"""全局配置：路径、采样率、通道、类别体系、输出目录。

设计原则
--------
1) 只读数据源：DATA_ROOT 下的 npz / manifest / analysis_*.json 一律不修改。
2) 所有中间产物写到 OUTPUT_ROOT，可随时删除重算。
3) 通道语义（来自 manifest）：
     id=1 插座回路(U相)  id=2 厨房回路A(U相)  id=3 照明回路(V相)
     id=4 卫生间回路(V相) id=5 空调回路(W相)   id=6 厨房回路B(W相)
     id=7 「备用」= 合成总线（stored=False，不落盘，由 6 条支路合成）
"""
from __future__ import annotations

import os

# ---------------------------------------------------------------- 路径
CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("NILM_DATA_ROOT", r"F:\Project\NILM\Data\NILM-JiaXing")
OUTPUT_ROOT = os.path.join(CODE_ROOT, "outputs")
CACHE_ROOT = os.path.join(OUTPUT_ROOT, "cache")
FIG_ROOT = os.path.join(OUTPUT_ROOT, "figures")
METRIC_ROOT = os.path.join(OUTPUT_ROOT, "metrics")
REPORT_ROOT = os.path.join(CODE_ROOT, "reports")
LOG_ROOT = os.path.join(CODE_ROOT, "logs")

for _d in (OUTPUT_ROOT, CACHE_ROOT, FIG_ROOT, METRIC_ROOT, REPORT_ROOT, LOG_ROOT):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------- 采样
FS = 6400              # Hz（全部批次一致）
F_MAINS = 50.0         # Hz
SPC = int(round(FS / F_MAINS))  # 128 采样点 = 1 工频周期
POWER_WIN = FS         # 1 s 功率窗
FINE_WIN = 1280        # 0.2 s 细粒度窗（10 个周期）

# ---------------------------------------------------------------- 通道
CHANNELS = {
    1: {"name": "插座回路", "phase": "U", "role": "branch"},
    2: {"name": "厨房回路A", "phase": "U", "role": "branch"},
    3: {"name": "照明回路", "phase": "V", "role": "branch"},
    4: {"name": "卫生间回路", "phase": "V", "role": "branch"},
    5: {"name": "空调回路", "phase": "W", "role": "branch"},
    6: {"name": "厨房回路B", "phase": "W", "role": "branch"},
}
BRANCH_IDS = (1, 2, 3, 4, 5, 6)
PHASE_OF = {cid: CHANNELS[cid]["phase"] for cid in BRANCH_IDS}
PHASE_CHANNELS = {  # 相位 -> 该相支路（同相内瞬时电流可直接相加）
    "U": (1, 2),
    "V": (3, 4),
    "W": (5, 6),
}
BUS_REF_CH = 1          # 总线电压参考支路
SYNTH_BUS = {
    "v_from": BUS_REF_CH,
    "i_sum": list(BRANCH_IDS),
    "note": "manifest 规定的合成总线：V 取 1 号支路相电压，I 为 6 条支路算术和（等效单相工程口径）",
}

# ---------------------------------------------------------------- 数据目录
SINGLE_LOAD_DIR = os.path.join(DATA_ROOT, "NILM_嘉兴(切分)", "单负载切分")
SPLIT_ROOT = os.path.join(DATA_ROOT, "NILM_嘉兴(切分)")
MULTILOAD_SPLIT_DIR = os.path.join(SPLIT_ROOT, "多负载切分")
SINGLE_LOAD_NEW_DIR = os.path.join(DATA_ROOT, "20261113_SingleLoadNew")

# 多负载「原始整段」批次（含 6 支路 + 真值 analysis_*.json）
MULTILOAD_SESSIONS = {
    "PM_1126_batch1": os.path.join(DATA_ROOT, "20261126_multiload_PM_two_batch", "batch1_1510"),
    "PM_1126_batch2": os.path.join(DATA_ROOT, "20261126_multiload_PM_two_batch", "batch2_1720"),
    "AM_1126": os.path.join(DATA_ROOT, "20261126_multiload_AM"),
    "AM_1127_super": os.path.join(DATA_ROOT, "20261127_multiload_AM_superposition", "session_20261127_113215"),
    "PM_1127_A": os.path.join(DATA_ROOT, "20261127_multiload_PM_scenarioA", "dataset"),
    "PM_1127_B": os.path.join(DATA_ROOT, "20261127_multiload_PM_scenarioB", "session_20261127_143110"),
}
# 每个批次对应的真值分析文件（事件 + 稳态功率标注）
TRUTH_FILES = {
    "PM_1126_batch1": os.path.join(DATA_ROOT, "20261126_multiload_PM_two_batch", "docs", "analysis_1510_pm.json"),
    "PM_1126_batch2": os.path.join(DATA_ROOT, "20261126_multiload_PM_two_batch", "docs", "analysis_1720_pm.json"),
    "AM_1127_super": os.path.join(DATA_ROOT, "20261127_multiload_AM_superposition", "docs", "analysis_1127_am.json"),
    "PM_1127_A": os.path.join(DATA_ROOT, "20261127_multiload_PM_scenarioA", "docs", "analysis_1127_pm.json"),
    "PM_1127_B": os.path.join(DATA_ROOT, "20261127_multiload_PM_scenarioB", "docs", "analysis_1127_pm_b.json"),
}

# ---------------------------------------------------------------- 类别体系
# 单体负载类别（单负载切分片段 -> 规范类名）
SINGLE_LOAD_CLASSES = {
    "LED1": "LED照明", "LED2": "LED照明", "LED3": "LED照明",
    "LED4": "LED照明", "LED5": "LED照明", "LED6": "LED照明",
    "吸尘器": "吸尘器",
    "吹风机": "吹风机",
    "微波炉": "微波炉",
    "抽油烟机": "抽油烟机",
    "水泵": "水泵",
    "洗碗机": "洗碗机",
    "洗衣机含水泵": "洗衣机",
    "烘干机": "烘干机",
    "烤箱": "烤箱",
    "烧水壶": "烧水壶",
    "电压力锅": "电压力锅",
    "电取暖器": "电取暖器",
    "电磁炉": "电磁炉",
    "电视": "电视",
    "电风扇": "电风扇",
    "电饭煲": "电饭煲",
    "空气炸锅": "空气炸锅",
    "空调": "空调",
    "跑步机": "跑步机",
}

# 负荷物理大类（用于暂态/稳态预识别与粗分类）
CLASS_GROUP = {
    "LED照明": "照明", "电视": "电子", "台式机": "电子",
    "吸尘器": "电机", "吹风机": "阻性-电机混合", "电风扇": "电机",
    "微波炉": "变压器/整流", "电磁炉": "电力电子", "空气炸锅": "阻性",
    "电烤箱": "阻性", "烤箱": "阻性", "烧水壶": "阻性", "电饭煲": "阻性-控温",
    "电压力锅": "阻性-控温", "电取暖器": "阻性", "烘干机": "阻性-电机混合",
    "洗碗机": "电机-加热", "洗衣机": "电机-加热", "水泵": "电机", "跑步机": "电机",
    "空调": "压缩机", "抽油烟机": "电机", "冰箱": "压缩机",
}

# 输出电压/电流正常范围（用于异常检测与标定校验）
V_RMS_RANGE = (180.0, 260.0)
I_RMS_MAX = 80.0
P_MAX = 20000.0

# 事件检测默认参数（可在脚本中覆盖）
EVENT_DEFAULTS = {
    "p_win_s": 1.0,          # 功率平滑窗
    "detect_thr_w": 8.0,     # 最小可检测阶跃（W）
    "min_gap_s": 3.0,        # 相邻事件最小间隔
    "candidate_thr": 4.0,    # 候选阈值（低于 detect_thr）
    "match_tol_s": 60.0,     # 与真值匹配的容差
}

CACHE_VERSION = "v1"


def rel(path: str) -> str:
    """输出用于报告/日志的短路径。"""
    try:
        return os.path.relpath(path, CODE_ROOT)
    except ValueError:
        return path
