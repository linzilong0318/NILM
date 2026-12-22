"""电量统计: 单设备稳态功率 × 运行时长 (用户确认 C/a).

- 设备分项 kWh = 事件 on/off 配对 -> 运行时长 × 稳态功率 (由识别结果给出)
- 总 kWh = 各分项之和
- 输出分钟级/小时级聚合
"""
from __future__ import annotations
import csv
import numpy as np
import config as C


def pair_onoff(events, label, tol_s=600):
    """按设备配对 on/off -> [(t_on, t_off, power)]."""
    es = sorted([e for e in events if e.get('label') == label], key=lambda x: x['t'])
    pairs = []
    pending = None
    for e in es:
        if e.get('kind') == 'on':
            if pending is None:
                pending = e
        else:
            if pending is not None and e['t'] - pending['t'] <= tol_s:
                pairs.append((pending['t'], e['t'], pending.get('power', 0)))
                pending = None
    return pairs


def compute_energy(events, dt_min=1, dt_hour=60):
    """events: list of dict(t, label, kind, power, ch).

    Returns dict(total_kwh, by_device, minute, hour).
    """
    by_device = {}
    rows = []
    for label in sorted(set(e.get('label') for e in events)):
        if label in (None, C.UNKNOWN):
            continue
        pairs = pair_onoff(events, label)
        kwh = 0.0
        for t0, t1, pw in pairs:
            dkwh = abs(pw) * (t1 - t0) / 3600.0 / 1000.0
            kwh += dkwh
            rows.append(dict(label=label, t0=t0, t1=t1, duration_s=t1 - t0,
                             power_w=pw, kwh=dkwh))
        by_device[label] = kwh
    total = sum(by_device.values())
    # 时间聚合
    minute = {}
    hour = {}
    for r in rows:
        m = int(r['t0'] // 60) * 60
        h = int(r['t0'] // 3600) * 3600
        minute[m] = minute.get(m, 0) + r['kwh']
        hour[h] = hour.get(h, 0) + r['kwh']
    return dict(total_kwh=total, by_device=by_device, rows=rows,
                minute=minute, hour=hour)


def save_energy(result, out_dir, scene=None):
    """保存单场景电量明细/分钟/小时聚合.

    scene 给定时文件名带场景前缀, 避免多场景互相覆盖; 同时不传 scene 时
    兼容旧调用写通用文件名。
    """
    os_path = __import__('os').path
    tag = f'{scene}_' if scene else ''
    with open(os_path.join(out_dir, f'{tag}energy_detail.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=['label', 't0', 't1', 'duration_s', 'power_w', 'kwh'])
        w.writeheader()
        for r in result['rows']:
            w.writerow(r)
    for name, key in (('energy_minute.csv', 'minute'), ('energy_hour.csv', 'hour')):
        with open(os_path.join(out_dir, f'{tag}{name}'), 'w', newline='', encoding='utf-8-sig') as fh:
            w = csv.writer(fh)
            w.writerow(['timestamp', 'kwh'])
            for t, v in sorted(result[key].items()):
                w.writerow([t, v])


def save_energy_summary(results, out_dir):
    """全场景汇总: 各场景分项 kWh + 总 kWh (results: dict[scene]->result)."""
    os_path = __import__('os').path
    labels = sorted({l for r in results.values() for l in r['by_device']})
    with open(os_path.join(out_dir, 'energy_summary.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['scene'] + labels + ['total_kwh'])
        for s, r in sorted(results.items()):
            w.writerow([s] + [f"{r['by_device'].get(l, 0.0):.6f}" for l in labels]
                       + [f"{r['total_kwh']:.6f}"])


def summarize_by_scene(results):
    """results: dict[scene] -> energy result."""
    out = {}
    for s, r in results.items():
        out[s] = dict(total_kwh=r['total_kwh'], by_device=r['by_device'])
    return out
