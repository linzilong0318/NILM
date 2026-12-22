"""上位机电量后处理: 读取嵌入式状态流 CSV，统计分项电量.

输入为 nilm_app_v4 --csv 输出的长表:
    ts_ms,label_id,label,confidence,power,active_power,residual_power,
    active_count,load_count,load_idx,load_label_id,load_label,load_power,
    load_on_time_ms,load_confidence,load_uncertain

每 0.2 s 一条状态，每个活跃负载一行 (load_idx>=0)；无负载时 load_idx=-1。

统计口径:
  - 按状态快照做左矩形积分: 每个活跃负载功率 × 到下一快照的时长；
  - 电量单位 eqWh（等效瓦时，未标定）；不输出物理 kWh；
  - 温控循环 session 合并: 同一设备断开 <= --merge-gap 秒后重新出现，
    合并为一次 session，但 gap 内不计电量；
  - 输出分设备/分 session/分钟/小时聚合。

用法:
  python stream_pipeline/energy_postprocess.py build/test_kettle.csv
  python stream_pipeline/energy_postprocess.py in.csv --out-dir outputs/energy
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime

import pandas as pd


def _ts_str(ms: float) -> str:
    return datetime.fromtimestamp(ms / 1000.0).strftime('%Y-%m-%d %H:%M:%S')


def load_snapshots(csv_path: str) -> list:
    """读取长表 -> [(ts_ms, {device: power}), ...]，按时间排序."""
    df = pd.read_csv(csv_path)
    if 'load_idx' not in df.columns:
        raise ValueError('CSV 缺少 load_idx 列')
    df = df[pd.to_numeric(df['load_idx'], errors='coerce').fillna(-1) >= 0]
    snaps = []
    for ts, g in df.groupby('ts_ms', sort=True):
        loads = {}
        for _, r in g.iterrows():
            dev = str(r.get('load_label', '') or '未知')
            if dev in ('', 'nan', 'None'):
                dev = '未知'
            try:
                p = float(r.get('load_power', 0.0))
            except (TypeError, ValueError):
                p = 0.0
            loads[dev] = loads.get(dev, 0.0) + abs(p)
        snaps.append((float(ts), loads))
    snaps.sort(key=lambda x: x[0])
    return snaps


def integrate(snaps):
    """返回 (per-device eqWh, per-device active intervals [(t0,t1)])."""
    energy = defaultdict(float)
    intervals = []
    started = {}
    prev_loads = {}
    for i in range(len(snaps) - 1):
        t0, loads = snaps[i]
        t1 = snaps[i + 1][0]
        dt = max(0.0, (t1 - t0) / 1000.0)
        for dev, p in loads.items():
            energy[dev] += p * dt / 3600.0
        for dev in loads:
            if dev not in prev_loads:
                started[dev] = t0
        for dev in prev_loads:
            if dev not in loads and dev in started:
                intervals.append((dev, started.pop(dev), t0))
        prev_loads = loads
    if snaps:
        t_last = snaps[-1][0]
        for dev, t0 in started.items():
            intervals.append((dev, t0, t_last))
    return dict(energy), intervals


def merge_sessions(intervals, gap_s=600.0):
    """同设备相邻区间间隔 <= gap_s 合并为 session."""
    by_dev = defaultdict(list)
    for dev, t0, t1 in intervals:
        by_dev[dev].append((t0, t1))
    sessions = []
    for dev, lst in by_dev.items():
        lst.sort()
        cur0, cur1 = lst[0]
        for t0, t1 in lst[1:]:
            if (t0 - cur1) / 1000.0 <= gap_s:
                cur1 = max(cur1, t1)
            else:
                sessions.append((dev, cur0, cur1))
                cur0, cur1 = t0, t1
        sessions.append((dev, cur0, cur1))
    sessions.sort(key=lambda x: (x[0], x[1]))
    return sessions


def session_energy(snaps, sessions):
    """按 session 时间窗对快照积分，得到每个 session 的电量."""
    out = []
    for dev, t0, t1 in sessions:
        e = 0.0
        dur = 0.0
        for i in range(len(snaps) - 1):
            a, loads = snaps[i]
            b = snaps[i + 1][0]
            if b <= t0 or a >= t1:
                continue
            p = loads.get(dev, 0.0)
            seg0, seg1 = max(a, t0), min(b, t1)
            dt = max(0.0, (seg1 - seg0) / 1000.0)
            e += p * dt / 3600.0
            dur += dt
        out.append(dict(device=dev, t_on_ms=int(t0), t_off_ms=int(t1),
                        t_on=_ts_str(t0), t_off=_ts_str(t1),
                        duration_s=round((t1 - t0) / 1000.0, 3),
                        active_s=round(dur, 3),
                        energy_eqwh=round(e, 6),
                        avg_power_eqw=round(e * 3600.0 / dur, 3) if dur > 0 else 0.0))
    return out


def distribute_bins(snaps, bin_s):
    """按时间重叠把各设备电量拆分到分钟/小时桶."""
    bins = defaultdict(float)   # (bucket_epoch_s, device) -> eqWh
    for i in range(len(snaps) - 1):
        t0, loads = snaps[i]
        t1 = snaps[i + 1][0]
        if t1 <= t0:
            continue
        for dev, p in loads.items():
            cur = t0 / 1000.0
            end = t1 / 1000.0
            while cur < end:
                bucket = int(cur // bin_s) * bin_s
                nxt = min(end, (bucket + bin_s))
                dt = nxt - cur
                bins[(int(bucket), dev)] += p * dt / 3600.0
                cur = nxt
    return bins


def save_csv(path, rows, fields):
    with open(path, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv_path')
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--merge-gap', type=float, default=600.0,
                    help='session 合并的最大断开秒数 (默认 600)')
    args = ap.parse_args()
    out_dir = args.out_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.csv_path)), 'energy')
    os.makedirs(out_dir, exist_ok=True)

    snaps = load_snapshots(args.csv_path)
    if not snaps:
        raise SystemExit('无有效状态快照')
    energy, intervals = integrate(snaps)
    sessions = merge_sessions(intervals, args.merge_gap)
    sess_rows = session_energy(snaps, sessions)

    by_dev = []
    dev_sess = defaultdict(list)
    for r in sess_rows:
        dev_sess[r['device']].append(r)
    for dev in sorted(energy):
        rows = dev_sess.get(dev, [])
        dur = sum(r['active_s'] for r in rows)
        e = sum(r['energy_eqwh'] for r in rows)
        by_dev.append(dict(device=dev, energy_eqwh=round(e, 6),
                           active_s=round(dur, 3),
                           avg_power_eqw=round(e * 3600.0 / dur, 3) if dur > 0 else 0.0,
                           sessions=len(rows)))
    by_dev.sort(key=lambda x: -x['energy_eqwh'])

    minute_bins = distribute_bins(snaps, 60)
    hour_bins = distribute_bins(snaps, 3600)
    minute_rows = [dict(time_bin=datetime.fromtimestamp(b).strftime('%Y-%m-%d %H:%M'),
                        device=d, energy_eqwh=round(e, 6))
                   for (b, d), e in sorted(minute_bins.items())]
    hour_rows = [dict(time_bin=datetime.fromtimestamp(b).strftime('%Y-%m-%d %H:00'),
                      device=d, energy_eqwh=round(e, 6))
                 for (b, d), e in sorted(hour_bins.items())]

    save_csv(os.path.join(out_dir, 'energy_by_device.csv'), by_dev,
             ['device', 'energy_eqwh', 'active_s', 'avg_power_eqw', 'sessions'])
    save_csv(os.path.join(out_dir, 'energy_sessions.csv'), sess_rows,
             ['device', 't_on_ms', 't_off_ms', 't_on', 't_off', 'duration_s',
              'active_s', 'energy_eqwh', 'avg_power_eqw'])
    save_csv(os.path.join(out_dir, 'energy_minute.csv'), minute_rows,
             ['time_bin', 'device', 'energy_eqwh'])
    save_csv(os.path.join(out_dir, 'energy_hour.csv'), hour_rows,
             ['time_bin', 'device', 'energy_eqwh'])

    total = sum(r['energy_eqwh'] for r in by_dev)
    summary = dict(source=os.path.abspath(args.csv_path),
                   snapshots=len(snaps),
                   total_eqwh=round(total, 6),
                   unit='eqWh (未标定等效瓦时)',
                   by_device=by_dev,
                   merge_gap_s=args.merge_gap)
    with open(os.path.join(out_dir, 'energy_summary.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print(f'快照 {len(snaps)} 条, 总电量 {total:.4f} eqWh (未标定)')
    for r in by_dev:
        print(f"  {r['device']:16s} {r['energy_eqwh']:10.4f} eqWh  "
              f"active={r['active_s']:8.1f}s  sessions={r['sessions']}")
    print(f'结果目录: {out_dir}')


if __name__ == '__main__':
    main()
