"""新采集数据适配层 (2026-11-30 ~ 2026-12-04 单支线数据).

npz 字段:
    timestamp_ms : int64, epoch 毫秒
    Ub           : int32, 电压原始 ADC counts
    Ib           : int32, 电流原始 ADC counts
    LoadStatus   : uint8, 255=空闲, 0=开脉冲, 1=关脉冲,
                   16/2=模式切换, 18=加热时段脉冲

数据特点与处理约定:
    - 单支线、单通道; 7200 Hz; 每 bin 720 点 = 5 工频周期 = 0.1 s
    - 时间戳按 1 ms 量化, 相邻点存在 dt=0, 不能再用逐点 dt 估计采样率
    - Ub/Ib 含直流偏置, 必须逐 bin 去均值后再算 P/Q/RMS/谐波
    - 功率按经验标定换算成"等效瓦"(未标定, 仅用于内部阈值与相对比较):
          P_eqW = P_counts^2 / (SU * SI)
"""
from __future__ import annotations

import os
import re
import glob

import numpy as np

# ── 采样与标定参数 ──────────────────────────────────────
FS = 7200                  # 采样率 Hz
F0 = 50.0                  # 工频 Hz
BIN = 720                  # 每 bin 采样点数 (0.1 s)
BIN_S = BIN / FS           # 0.1 s
PERIOD = int(round(FS / F0))  # 每周期 144 点

SU = 3214.0                # 电压 counts/V (经验标定, 未标定)
SI = 7730.0                # 电流 counts/A (经验标定, 未标定)
POWER_SCALE = 1.0 / (SU * SI)  # counts^2 -> 等效瓦

DATA_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')
)

# ── 文件名解析 ──────────────────────────────────────────

_ACTION_SPLIT_PAT = re.compile(r'(待机|稳态|稳定运行|稳定|开关|开启|关闭|运行\s*\d+\s*s|运行)')


def parse_filename(path: str) -> dict:
    """解析文件名: 支线_编码XY_类别，设备，动作_时间戳.npz.

    Returns dict:
        branch      支线编码 (01/02/25/41/44/46/47/62/68/71/72)
        category    电阻类/混合类/电子类/照明类/电机类
        device      含功率前缀的完整设备描述
        device_key  去掉功率前缀后的设备名 (成组灯具去重后)
        power_w     铭牌功率 (W), 未知为 None
        count       成组数量, 默认 1
        action      动作/场景描述
        mode        模式 (括号内容或"稳态/运行"前缀), 可能为空
        action_type on_off/toggle/steady/standby/mode/other
    """
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split('_')
    branch = parts[1][:2] if len(parts) > 1 else ''
    body = '_'.join(parts[2:])
    body = re.sub(r'_\d{10,}$', '', body)       # 去掉尾部 epoch ms

    chunks = [c.strip() for c in body.split('，') if c.strip()]
    category = chunks[0] if chunks else ''
    if len(chunks) >= 3:
        device_full = chunks[1]
        action = '，'.join(chunks[2:])
    elif len(chunks) == 2:
        device_full, action = _split_device_action(chunks[1])
    else:
        device_full = chunks[1] if len(chunks) > 1 else ''
        action = ''

    count, power_w, device_key = _parse_device(device_full)
    return dict(
        branch=branch,
        category=category,
        device=device_full,
        device_key=device_key,
        power_w=power_w,
        count=count,
        action=action,
        mode=_parse_mode(action),
        action_type=_parse_action_type(action),
    )


def _split_device_action(seg: str):
    """设备与动作粘在一起时 (如 '800W微蒸烤一体机微波模式运行30s') 的切分."""
    matches = list(_ACTION_SPLIT_PAT.finditer(seg))
    # 跳过出现在开头的动作词, 取第一个有设备前缀的
    for m in matches:
        if m.start() > 0:
            return seg[:m.start()], seg[m.start():]
    return seg, ''


def _parse_device(dev: str):
    """拆出成组数量/铭牌功率/设备名."""
    m = re.match(r'^(\d+)个(\d+)W(.+)$', dev)
    if m:
        cnt = int(m.group(1))
        return cnt, cnt * int(m.group(2)), m.group(3).strip()
    m = re.match(r'^(\d+)W(.+)$', dev)
    if m:
        return 1, int(m.group(1)), m.group(2).strip()
    return 1, None, dev.strip()


def _parse_mode(action: str) -> str:
    m = re.search(r'（(.+?)）', action)
    if m:
        return m.group(1).strip()
    for kw in ('稳态运行', '稳定运行', '稳态', '稳定'):
        if kw in action:
            return action.split(kw)[0].strip('，')
    m = re.match(r'^(.+?)\s*运行\s*\d+\s*s$', action)
    if m:
        return m.group(1).strip('，')
    return ''


def _parse_action_type(action: str) -> str:
    if '待机' in action:
        return 'standby'
    if '稳态' in action or '稳定' in action:
        return 'steady'
    if '运行' in action and '开启' not in action and '关闭' not in action:
        return 'steady'
    if '开关' in action:
        return 'toggle'
    if '开启' in action or '关闭' in action or '充电' in action:
        return 'on_off'
    if '模式' in action:
        return 'mode'
    return 'other'


# ── 加载与对齐检查 ──────────────────────────────────────

def iter_new_files(data_dir: str = DATA_DIR):
    """按文件名排序遍历新数据 npz."""
    return sorted(glob.glob(os.path.join(data_dir, '**', '*.npz'), recursive=True),
                  key=os.path.basename)


def load_new_npz(path: str) -> dict:
    """加载单个新数据 npz, 时间戳转为秒."""
    with np.load(path) as z:
        ts = np.asarray(z['timestamp_ms'], dtype=np.float64) / 1000.0
        v = np.asarray(z['Ub'], dtype=np.float32)
        i = np.asarray(z['Ib'], dtype=np.float32)
        ls = np.asarray(z['LoadStatus']).astype(np.int16)
    return dict(path=path, ts=ts, v=v, i=i, ls=ls, meta=parse_filename(path))


def check_alignment_new(ts: np.ndarray, v: np.ndarray, i: np.ndarray,
                        fs: int = FS) -> tuple:
    """验证新数据时间戳/波形对齐 (容忍 dt=0 的 1 ms 量化重复点)."""
    if not (len(ts) == len(v) == len(i)):
        return False, 'length mismatch'
    if len(ts) < 2:
        return False, 'too short'
    d = np.diff(ts)
    if (d < -1e-9).any():
        return False, 'non-monotonic timestamp'
    span = float(ts[-1] - ts[0])
    if span <= 0:
        return False, 'zero duration'
    fs_est = (len(ts) - 1) / span
    if abs(fs_est - fs) > fs * 0.02:
        return False, f'fs mismatch ({fs_est:.1f} Hz)'
    return True, 'ok'


# ── 分箱特征 ────────────────────────────────────────────

def bin_features_new(v: np.ndarray, i: np.ndarray, fs: int = FS,
                     bin_size: int = BIN,
                     power_scale: float = POWER_SCALE) -> dict | None:
    """逐 bin 去直流 -> P(等效瓦)/Q/RMS/谐波.

    返回 dict: p, q, rms, harm, i3, i5, i7 (均为 1D ndarray)
        p/q  : 等效瓦 (未标定)
        rms  : 交流 RMS (原始 counts)
        i3/5/7: 3/5/7 次谐波幅值 (原始 counts)
    """
    n = len(v) // bin_size
    if n < 2:
        return None
    V = np.asarray(v[:n * bin_size], dtype=np.float64).reshape(n, bin_size)
    I = np.asarray(i[:n * bin_size], dtype=np.float64).reshape(n, bin_size)
    V -= V.mean(axis=1, keepdims=True)
    I -= I.mean(axis=1, keepdims=True)

    p = (V * I).mean(axis=1) * power_scale
    rms = np.sqrt((I * I).mean(axis=1))

    fft_i = np.fft.rfft(I, axis=1)
    fft_v = np.fft.rfft(V, axis=1)
    k1 = int(round(F0 / (fs / bin_size)))          # 5
    v1, i1 = fft_v[:, k1], fft_i[:, k1]
    # 复功率 S = 0.5*V1*conj(I1), 实/虚部 -> P/Q
    s = 0.5 * v1 * np.conj(i1) * (2.0 / bin_size) ** 2
    p_fund = s.real * power_scale
    q = s.imag * power_scale
    # 谐波幅值 |Ih| = (2/N)*|FFT_k|
    h = [k1 * m for m in (3, 5, 7)]
    i3 = np.abs(fft_i[:, h[0]]) * (2.0 / bin_size)
    i5 = np.abs(fft_i[:, h[1]]) * (2.0 / bin_size)
    i7 = np.abs(fft_i[:, h[2]]) * (2.0 / bin_size)
    return dict(p=p_fund, p_time=p, q=q, rms=rms,
                harm=i3 + i5 + i7, i3=i3, i5=i5, i7=i7)


# ── LoadStatus 弱真值 ──────────────────────────────────

_LS_TYPE = {0: 'on', 1: 'off', 16: 'switch', 2: 'switch'}


def ls_events(ts: np.ndarray, ls: np.ndarray) -> list:
    """将 LoadStatus 脉冲段转为弱真值事件列表.

    0=开, 1=关, 16/2=模式切换 (时间匹配, 不区分方向).
    18=加热时段, 视为状态而非投切事件, 忽略.
    """
    events = []
    n = len(ls)
    k = 0
    while k < n:
        val = int(ls[k])
        j = k
        while j + 1 < n and int(ls[j + 1]) == val:
            j += 1
        if val in _LS_TYPE:
            events.append(dict(
                t=float(ts[k]),
                type=_LS_TYPE[val],
                ls=val,
                dur=float(ts[j] - ts[k]),
            ))
        k = j + 1
    return events


def file_events(rec: dict) -> list:
    """从 load_new_npz 结果提取弱真值事件."""
    return ls_events(rec['ts'], rec['ls'])


# ── 标签体系 (device + mode) ────────────────────────────
UNKNOWN = '未知'

# 运行模式的同义写法 -> 规范模式 (文件名里同一种模式有多种写法)
_MODE_ALIAS = {
    '冷风风速低档': '冷风低', '冷风风速低': '冷风低',
    '冷风风速高档': '冷风高', '冷风风速高': '冷风高',
    '暖风一档风速低档': '暖风一档低', '暖风一档风速低': '暖风一档低',
    '暖风一档风速高档': '暖风一档高', '暖风一档风速高': '暖风一档高',
    '暖风二档风速低档': '暖风二档低', '暖风二档风速低': '暖风二档低',
    '暖风二档风速高档': '暖风二档高', '暖风二档风速高': '暖风二档高',
    '大火档位': '大火', '小火档位': '小火', '火锅档位': '火锅',
    '炒菜240模式': '炒菜240', '炒菜60模式': '炒菜60',
    'C01模式180℃': 'C01',
    '热水模式': '热水',
    '保温状态': '保温', '保温模式': '保温',
    '低于设定温度就加热，加热到设定温度就停止': '保温',
    'P01烧水模式': '烧水', 'P1烧水模式': '烧水', '烧水模式': '烧水',
    '煮饭': '煮饭', '烧水': '烧水', '自清洁': '自清洁',
    '暖光': '暖光', '暖白光': '暖白光', '白光': '白光',
    '1档': '1档', '2档': '2档', '3档': '3档',
    '进入节电模式': '', '开盖时': '',
}

# 设备名里粘了模式词的特例 -> (规范设备名, 模式)
_DEVICE_OVERRIDE = {'微蒸烤一体机微波模式': ('微蒸烤一体机', '微波')}

_ALIAS_BY_LEN = sorted(_MODE_ALIAS, key=len, reverse=True)


def _match_mode(text: str) -> str:
    if not text:
        return ''
    if text in _MODE_ALIAS:
        return _MODE_ALIAS[text]
    for alias in _ALIAS_BY_LEN:
        if alias and alias in text:
            return _MODE_ALIAS[alias]
    return ''


def canonical_mode(meta: dict) -> str:
    """提取规范运行模式; 模式字段为空时按动作类型回退到动作描述."""
    raw = (meta.get('mode') or '').strip()
    if raw:
        return _match_mode(raw)
    if meta.get('action_type') in ('other', 'mode'):
        return _match_mode(meta.get('action') or '')
    return ''


def label_of(meta: dict) -> str:
    """文件名元数据 -> 识别标签 (设备 + 运行模式)."""
    dev, mode = meta['device_key'], canonical_mode(meta)
    if dev in _DEVICE_OVERRIDE:
        dev, mode = _DEVICE_OVERRIDE[dev]
    return f'{dev}·{mode}' if mode else dev


def is_load_file(meta: dict) -> bool:
    """是否可作识别模板来源: 纯待机录制不算负载 (含'稳态...进入待机'的除外)."""
    action = (meta.get('action') or '').strip()
    if action.startswith('待机'):
        return False
    if meta.get('action_type') == 'standby' and not action.startswith(('稳态', '稳定')):
        return False
    return True


def build_label_files(data_dir: str = DATA_DIR) -> dict:
    """{label: [相对路径, ...]}; 每个录制文件一个模板来源 (按日期子目录组织)."""
    out = {}
    for f in iter_new_files(data_dir):
        meta = parse_filename(f)
        if not is_load_file(meta):
            continue
        out.setdefault(label_of(meta), []).append(os.path.relpath(f, data_dir))
    return out


LABEL_FILES = build_label_files()
LABELS = sorted(LABEL_FILES)
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}


def _pick_rep(files: list) -> str:
    """训练用代表文件: 优先稳态录制, 否则取第一个."""
    for f in files:
        if '稳态' in f or '稳定运行' in f:
            return f
    return files[0]


# 识别标签 -> (标签, 代表文件, 通道); 兼容旧 LOAD_FILES 结构 (单支线恒为 ch=1)
LOAD_FILES = {lab: (lab, _pick_rep(fs), 1) for lab, fs in LABEL_FILES.items()}


def build_scenarios(data_dir: str = DATA_DIR) -> list:
    """新数据每个录制文件视为一个场景 (单支线单设备, 非连续时间线)."""
    scenes = []
    for f in iter_new_files(data_dir):
        meta = parse_filename(f)
        scenes.append(dict(
            name=os.path.splitext(os.path.basename(f))[0],
            file=os.path.basename(f), rel=os.path.relpath(f, data_dir),
            path=f, files=[f], raw_dirs=[data_dir],
            branch=meta['branch'], category=meta['category'],
            device=meta['device'], mode=canonical_mode(meta),
            label=label_of(meta), action=meta['action'],
            action_type=meta['action_type'], power_w=meta['power_w'],
            fmt='ls', gt=None,
        ))
    return scenes


SCENARIOS = build_scenarios()
