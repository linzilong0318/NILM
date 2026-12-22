"""按稳态组合切分多负载数据。

算法：
1. 从 ground_truth 解析所有负载事件（开/关时刻），按时间排序
2. 每次开/关事件产生一个分段点，相邻两个分段点之间是一个候选稳态区间
3. 对每个候选区间，用电流 RMS 检测稳态段（跳过过渡过程）
4. 按通道分别输出（同一稳态区间内，每个有负载的通道各输出一个文件）

输出：多负载切分/<数据集名>/<负载组合>_<通道>_<时长>s.npz
      键为 timestamp + MCBx_V / MCBx_I
      多负载切分/<数据集名>/预览图/<负载组合>_<通道>_<时长>s.png
"""
import glob
import os
import re
import csv
import datetime
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'd:\Workspace\PythonSpace\NILM_嘉兴'
OUT_DIR = os.path.join(ROOT, '多负载切分')
FS = 6400
BIN_S = 0.1          # RMS 窗口
MARGIN = 2.0         # 稳态段前后余量 (s)
MIN_STEADY = 2.0     # 最小稳态时长 (s)，短于此则跳过
RMS_TOL = 0.03       # RMS 变化容忍度（相对值），低于此认为稳态
ABS_TOL = 0.02       # RMS 绝对变化容忍度 (A)，低于此认为稳态
SETTLE_SKIP = 0.5    # 每次投切后跳过的过渡时间 (s)


# ── 时间解析 ──────────────────────────────────────────────

def time_str_to_epoch(date_str, t):
    """处理多种时间格式。"""
    if not t:
        return None
    t = str(t).strip()
    if not t:
        return None
    if re.match(r'\d{4}-\d{2}-\d{2} \d{1,2}:\d{2}:\d{2}', t):
        dt = datetime.datetime.strptime(t[:19], '%Y-%m-%d %H:%M:%S')
        return dt.timestamp()
    if re.match(r'\d{1,2}:\d{2}:\d{2}', t):
        dt = datetime.datetime.strptime(f'{date_str} {t}', '%Y-%m-%d %H:%M:%S')
        return dt.timestamp()
    return None


def parse_channel(ch_str):
    m = re.search(r'CH(\d+)', str(ch_str))
    return int(m.group(1)) if m else None


# ── NPZ 索引与加载 ────────────────────────────────────────

def build_npz_index(npz_dirs):
    """构建 npz 文件索引，按时间排序，去重重叠文件。"""
    files = []
    seen = set()
    for d in npz_dirs:
        for p in sorted(glob.glob(os.path.join(d, '*.npz'))):
            bn = os.path.basename(p)
            if bn in seen:
                if 'recovered' in p.lower():
                    files = [(pp, t0, t1) if os.path.basename(pp) != bn
                             else (p, None, None) for pp, t0, t1 in files]
                    continue
                else:
                    continue
            seen.add(bn)
            files.append((p, None, None))

    indexed = []
    for p, _, _ in files:
        z = np.load(p, mmap_mode='r')
        ts = z['timestamp']
        indexed.append((p, float(ts[0]), float(ts[-1])))
        del z
    indexed.sort(key=lambda x: x[1])
    return indexed


def load_window(files_index, t0, t1, ch):
    """加载 [t0, t1] 内指定通道的 timestamp / V / I。"""
    ts_parts, v_parts, i_parts = [], [], []
    for p, f0, f1 in files_index:
        if f1 < t0 or f0 > t1:
            continue
        z = np.load(p)
        ts = z['timestamp']
        v = z[f'MCB{ch}_V']
        i = z[f'MCB{ch}_I']
        m = (ts >= t0) & (ts <= t1)
        if m.any():
            ts_parts.append(ts[m])
            v_parts.append(v[m])
            i_parts.append(i[m])
        del z
    if not ts_parts:
        return None
    return (np.concatenate(ts_parts), np.concatenate(v_parts),
            np.concatenate(i_parts))


# ── RMS 稳态检测 ──────────────────────────────────────────

def compute_rms(i_signal, fs=FS, bin_s=BIN_S):
    """计算 0.1s 窗口 RMS 序列。返回 (rms_array, n_per_bin)。"""
    b = int(fs * bin_s)
    n = len(i_signal) // b
    if n < 2:
        return np.array([]), b
    trimmed = i_signal[:n * b]
    rms = np.sqrt((trimmed.reshape(n, b) ** 2).mean(axis=1))
    # 中值滤波去尖峰
    pad = np.pad(rms, 2, mode='edge')
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)
    rms = np.where(rms > med * 4.0 + 0.02, med, rms)
    return rms, b


def find_steady_segment(ts, i_signal, t0, t1):
    """在 [t0, t1] 时间段内找到稳态部分的起止索引。

    策略：
    1. 计算 RMS 序列
    2. 跳过开头 SETTLE_SKIP 秒（过渡过程）
    3. 用滑动窗口检测 RMS 是否稳定
    4. 找到最长的连续稳定段
    5. 跳过结尾 SETTLE_SKIP 秒（下一次投切的过渡）
    """
    rms, b = compute_rms(i_signal)
    if len(rms) < 5:
        return None

    rms_times = ts[:len(rms) * b:b]
    # 实际的 rms 对应时间（每 bin 的起始时刻）
    bin_ts = np.array([ts[j * b] for j in range(len(rms))])

    # 跳过开头的过渡
    settle_bins = max(1, int(SETTLE_SKIP / BIN_S))
    # 跳过结尾的过渡
    end_skip = max(1, int(SETTLE_SKIP / BIN_S))

    # 计算变化率：用 1s 窗口的中值差分
    k = int(round(1.0 / BIN_S))  # 10 bins = 1s
    if len(rms) < 3 * k:
        # 数据太短，直接取中间部分
        mid = len(rms) // 2
        half = max(1, min(mid - settle_bins, len(rms) - mid - end_skip))
        s_idx = max(0, mid - half)
        e_idx = min(len(rms), mid + half)
        if e_idx - s_idx < max(2, int(MIN_STEADY / BIN_S)):
            return None
        return s_idx * b, e_idx * b

    # 计算每个点的前后 1s 中值差异
    changes = np.zeros(len(rms))
    for j in range(k, len(rms) - k):
        d = abs(float(np.median(rms[j:j + k]) - np.median(rms[j - k:j])))
        changes[j] = d

    # 稳态判定：变化量低于阈值
    rms_median = float(np.median(rms))
    threshold = max(rms_median * RMS_TOL, ABS_TOL)

    # 从 settle_bins 开始扫描，找最长连续稳态段
    is_steady = changes <= threshold
    # 边界不算
    is_steady[:settle_bins] = False
    is_steady[-end_skip:] = False

    # 找最长连续 True 段
    best_start, best_len = 0, 0
    cur_start, cur_len = 0, 0
    for j in range(len(is_steady)):
        if is_steady[j]:
            if cur_len == 0:
                cur_start = j
            cur_len += 1
        else:
            if cur_len > best_len:
                best_start, best_len = cur_start, cur_len
            cur_len = 0
    if cur_len > best_len:
        best_start, best_len = cur_start, cur_len

    min_bins = max(2, int(MIN_STEADY / BIN_S))
    if best_len < min_bins:
        return None

    return best_start * b, (best_start + best_len) * b


# ── 事件解析 ──────────────────────────────────────────────

def parse_am_pm_events(csv_path, date_str):
    """解析 AM/PM 格式的 ground_truth（有 start_time, end_time, combo_id 列）。
    返回事件列表: [{device, ch, t_on, t_off}]
    """
    events = []
    with open(csv_path, encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            ch = parse_channel(row.get('channel', ''))
            if ch is None:
                continue
            device = row.get('device', '').strip()
            t_on = time_str_to_epoch(date_str, row.get('start_time', ''))
            t_off_str = row.get('end_time', '').strip()
            t_off = time_str_to_epoch(date_str, t_off_str) if t_off_str else None

            # 跳过 combo_id 为 "-" 的无组合事件（背景负载如 LED、冰箱等）
            # 但仍保留有 combo_id 的事件
            if not device:
                continue
            events.append({
                'device': device,
                'ch': ch,
                't_on': t_on,
                't_off': t_off,
            })
    return events


def parse_scenario_events(csv_path, date_str):
    """解析 ScenarioA/B 格式（no,planned,actual,ch,device,action,...）。
    返回事件列表: [{device, ch, t_on, t_off}]
    """
    device_events = defaultdict(list)
    with open(csv_path, encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            verdict = row.get('verdict', '').strip()
            # 跳过异常事件
            if verdict in ('未投运', '未执行', '部分'):
                continue

            actual = row.get('actual', '').strip()
            ch_str = row.get('ch', '').strip()
            device = row.get('device', '').strip()
            action = row.get('action', '').strip()
            ch = parse_channel(ch_str)
            if ch is None:
                continue

            t = time_str_to_epoch(date_str, actual)
            if t is None:
                continue

            key = (device, ch)
            device_events[key].append({'t': t, 'action': action})

    # 配对开/关
    events = []
    for (device, ch), evts in device_events.items():
        evts.sort(key=lambda x: x['t'])
        open_t = None
        for e in evts:
            act = e['action']
            is_open = any(k in act for k in ['开', '启动', '复开']) and '关' not in act
            is_close = '关' in act and '开' not in act
            if '提速' in act:
                continue
            if is_open:
                open_t = e['t']
            elif is_close:
                if open_t is not None:
                    events.append({'device': device, 'ch': ch,
                                   't_on': open_t, 't_off': e['t']})
                    open_t = None
        if open_t is not None:
            events.append({'device': device, 'ch': ch,
                           't_on': open_t, 't_off': None})
    return events


# ── 稳态区间扫描 ──────────────────────────────────────────

def scan_steady_intervals(events):
    """从事件列表扫描稳态区间。

    返回: [{t0, t1, loads: [(device, ch), ...], channels: set()}]
    每个区间内活跃负载组合不变。
    """
    # 收集所有时间点（开和关）
    time_points = set()
    for e in events:
        if e['t_on'] is not None:
            time_points.add(e['t_on'])
        if e['t_off'] is not None:
            time_points.add(e['t_off'])
    time_points = sorted(time_points)

    if len(time_points) < 2:
        return []

    intervals = []
    for i in range(len(time_points) - 1):
        seg_t0 = time_points[i]
        seg_t1 = time_points[i + 1]
        mid = (seg_t0 + seg_t1) / 2

        # 找出该时刻活跃的负载
        active = []
        for e in events:
            t_on = e['t_on'] if e['t_on'] is not None else float('-inf')
            t_off = e['t_off'] if e['t_off'] is not None else float('inf')
            if t_on <= mid < t_off:
                active.append((e['device'], e['ch']))

        if not active:
            continue

        # 合并相邻的相同负载组合段
        active_key = frozenset(active)
        if intervals and intervals[-1]['loads_key'] == active_key:
            intervals[-1]['t1'] = seg_t1
        else:
            channels = set(ch for _, ch in active)
            intervals.append({
                't0': seg_t0,
                't1': seg_t1,
                'loads': active,
                'loads_key': active_key,
                'channels': channels,
            })
    return intervals


# ── 切分与保存 ────────────────────────────────────────────

def make_label(loads, ch):
    """生成文件名标签：负载组合（同通道的负载）。"""
    ch_loads = sorted(set(dev for dev, c in loads if c == ch))
    return '+'.join(ch_loads) if ch_loads else 'unknown'


def split_and_save(dataset_name, events, npz_dirs):
    """切分并保存。"""
    out_dir = os.path.join(OUT_DIR, dataset_name)
    preview_dir = os.path.join(out_dir, '预览图')
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(preview_dir, exist_ok=True)

    files_index = build_npz_index(npz_dirs)
    if not files_index:
        print(f'  [警告] {dataset_name}: 未找到 npz 文件')
        return

    data_t0 = files_index[0][1]
    data_t1 = files_index[-1][2]
    print(f'  数据时间范围: {datetime.datetime.fromtimestamp(data_t0):%H:%M:%S} '
          f'~ {datetime.datetime.fromtimestamp(data_t1):%H:%M:%S}')

    # 扫描稳态区间
    intervals = scan_steady_intervals(events)
    print(f'  候选稳态区间数: {len(intervals)}')

    # 对每个区间，按通道检测稳态并输出
    file_count = 0
    rows_total = 0
    print(f'  {"负载组合":<20}{"通道":<6}{"起始":<10}{"结束":<10}{"时长s":>7}{"行数":>10}  文件')

    # 用于处理同名文件冲突
    name_counter = defaultdict(int)

    for interval in intervals:
        t0 = max(interval['t0'], data_t0)
        t1 = min(interval['t1'], data_t1)
        if t1 - t0 < MIN_STEADY:
            continue

        for ch in sorted(interval['channels']):
            # 加载该通道的数据
            w = load_window(files_index, t0, t1, ch)
            if w is None:
                continue
            ts, v, i = w

            # 检测稳态段
            result = find_steady_segment(ts, i, t0, t1)
            if result is None:
                continue

            s_idx, e_idx = result
            steady_ts = ts[s_idx:e_idx]
            steady_v = v[s_idx:e_idx]
            steady_i = i[s_idx:e_idx]

            dur = steady_ts[-1] - steady_ts[0]
            if dur < MIN_STEADY:
                continue

            # 加前后余量
            margin_start = max(0, int(MARGIN * FS))
            margin_end = max(0, int(MARGIN * FS))
            s_final = max(0, s_idx - margin_start)
            e_final = min(len(ts), e_idx + margin_end)

            final_ts = ts[s_final:e_final]
            final_v = v[s_final:e_final]
            final_i = i[s_final:e_final]
            final_dur = int(round(final_ts[-1] - final_ts[0]))

            if final_dur < 1:
                continue

            # 生成文件名
            label = make_label(interval['loads'], ch)
            base_name = f'{label}_CH{ch}_{final_dur}s'
            # 处理重名
            name_counter[base_name] += 1
            if name_counter[base_name] > 1:
                base_name = f'{base_name}_{name_counter[base_name]}'
            out_name = f'{base_name}.npz'
            out_path = os.path.join(out_dir, out_name)

            np.savez(out_path,
                     timestamp=final_ts,
                     **{f'MCB{ch}_V': final_v, f'MCB{ch}_I': final_i})
            file_count += 1
            rows_total += len(final_ts)

            t0_s = datetime.datetime.fromtimestamp(final_ts[0]).strftime('%H:%M:%S')
            t1_s = datetime.datetime.fromtimestamp(final_ts[-1]).strftime('%H:%M:%S')
            print(f'  {label:<20}CH{ch:<5}{t0_s:<10}{t1_s:<10}{final_dur:7d}{len(final_ts):10d}  {out_name}')

            # 生成预览图
            try:
                plot_preview(out_path, ch, preview_dir, base_name, final_dur)
            except Exception as e:
                print(f'    预览图生成失败: {e}')

            del w, ts, v, i

    print(f'\n  共输出 {file_count} 个文件，{rows_total} 行，目录: {out_dir}')


def plot_preview(npz_path, ch, preview_dir, base_name, dur):
    """生成预览图。"""
    z = np.load(npz_path)
    ts = z['timestamp']
    n = len(ts)
    step = max(1, n // 500_000)
    sl = slice(None, None, step)
    ts_plot = ts[sl]
    x = pd.to_datetime(ts_plot, unit='s', utc=True) \
        .tz_convert('Asia/Shanghai').tz_localize(None)
    v = z[f'MCB{ch}_V'][sl]
    i = z[f'MCB{ch}_I'][sl]

    fig, (ax_v, ax_i) = plt.subplots(2, 1, figsize=(15, 6), sharex=True,
                                     constrained_layout=True)
    ax_v.plot(x, v, lw=0.3, color='C0')
    ax_i.plot(x, i, lw=0.3, color='C1')
    ax_v.set_ylabel(f'CH{ch} 电压 (V)')
    ax_i.set_ylabel(f'CH{ch} 电流 (A)')
    ax_v.grid(alpha=0.3)
    ax_i.grid(alpha=0.3)
    ax_i.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
    ax_i.set_xlabel('时间')
    fig.suptitle(f'{base_name} ({dur}s)  CH{ch}  {n} 行', fontsize=10)

    png_path = os.path.join(preview_dir, f'{base_name}.png')
    fig.savefig(png_path, dpi=100)
    plt.close(fig)
    del z


# ── 主流程 ────────────────────────────────────────────────

def main():
    datasets = [
        {
            'name': '20261126_multiload_AM',
            'label': 'AM 上午场景 (2026-11-26)',
            'csv': os.path.join(ROOT, '多负载数据', '20261126_multiload_AM',
                                'ground_truth_multi_am_20261126_window.csv'),
            'date': '2026-11-26',
            'dirs': [os.path.join(ROOT, '多负载数据', '20261126_multiload_AM')],
            'parser': 'am_pm',
        },
        {
            'name': '20261126_multiload_PM_batch1',
            'label': 'PM batch1 (2026-11-26 15:10-16:38)',
            'csv': os.path.join(ROOT, '多负载数据', '20261126_multiload_PM_two_batch',
                                'docs', 'ground_truth_multi_pm_20261126_window.csv'),
            'date': '2026-11-26',
            'dirs': [
                os.path.join(ROOT, '多负载数据', '20261126_multiload_PM_two_batch', 'batch1_1510'),
                os.path.join(ROOT, '多负载数据', '20261126_multiload_PM_two_batch', 'batch1_recovered'),
            ],
            'parser': 'am_pm',
        },
        {
            'name': '20261126_multiload_PM_batch2',
            'label': 'PM batch2 补采 (2026-11-26 17:20-17:55)',
            'csv': os.path.join(ROOT, '多负载数据', '20261126_multiload_PM_two_batch',
                                'docs', 'ground_truth_multi_pm2_20261126_window.csv'),
            'date': '2026-11-26',
            'dirs': [os.path.join(ROOT, '多负载数据', '20261126_multiload_PM_two_batch', 'batch2_1720')],
            'parser': 'am_pm',
        },
        {
            'name': '20261127_multiload_PM_scenarioA',
            'label': 'ScenarioA (2026-11-27 13:20-13:51)',
            'csv': os.path.join(ROOT, '多负载数据', '20261127_multiload_PM_scenarioA',
                                'docs', 'ground_truth_1127_pm_scenarioA.csv'),
            'date': '2026-11-27',
            'dirs': [os.path.join(ROOT, '多负载数据', '20261127_multiload_PM_scenarioA', 'dataset')],
            'parser': 'scenario',
        },
        {
            'name': '20261127_multiload_PM_scenarioB',
            'label': 'ScenarioB (2026-11-27 14:31-15:01)',
            'csv': os.path.join(ROOT, '多负载数据', '20261127_multiload_PM_scenarioB',
                                'docs', 'ground_truth_1127_pm_scenarioB.csv'),
            'date': '2026-11-27',
            'dirs': [os.path.join(ROOT, '多负载数据', '20261127_multiload_PM_scenarioB', 'session_20261127_143110')],
            'parser': 'scenario',
        },
    ]

    for idx, ds in enumerate(datasets, 1):
        print('=' * 70)
        print(f'[{idx}/{len(datasets)}] {ds["label"]}')

        if ds['parser'] == 'am_pm':
            events = parse_am_pm_events(ds['csv'], ds['date'])
        else:
            events = parse_scenario_events(ds['csv'], ds['date'])

        print(f'  解析到 {len(events)} 个负载事件')
        for e in sorted(events, key=lambda x: x['t_on'] or 0):
            on_s = datetime.datetime.fromtimestamp(e['t_on']).strftime('%H:%M:%S') if e['t_on'] else '?'
            off_s = datetime.datetime.fromtimestamp(e['t_off']).strftime('%H:%M:%S') if e['t_off'] else '?'
            print(f'    {e["device"]:<15} CH{e["ch"]} {on_s} ~ {off_s}')

        split_and_save(ds['name'], events, ds['dirs'])

    print('\n' + '=' * 70)
    print('全部完成！输出目录:', OUT_DIR)


if __name__ == '__main__':
    main()
