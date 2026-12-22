"""GT 解析 + 波形真值修正.

用户 F 确认: GT 记录时间存在事件漏记, 需根据实际 RMS/功率判断事件真实存在性.
流程:
  1) 解析 window / scenario 两种 GT -> 事件时刻 + 设备/通道/功率
  2) 用原始波形分箱 P 在该时刻附近找真实阶跃, 修正时间 (实测偏差可达 63~110s)
  3) 在 GT 未标注处检测显著阶跃 -> 补漏 (标记 source='wave')
  4) 输出修正后的真值事件集, 供事件检测 P/R/F1 评估
"""
from __future__ import annotations
import os
import re
import csv
import datetime
import numpy as np
import config as C


def _to_epoch(date_str, t):
    if t is None:
        return None
    t = str(t).strip()
    if not t or '未' in t or '采集前' in t:
        return None
    for fmt in ('%Y-%m-%d %H:%M:%S', '%H:%M:%S', '%H:%M'):
        try:
            s = t if len(t) > 8 else f'{date_str} {t}'
            f = '%Y-%m-%d %H:%M:%S' if len(t) > 8 else ('%Y-%m-%d %H:%M:%S' if fmt == '%H:%M:%S' else '%Y-%m-%d %H:%M')
            return datetime.datetime.strptime(s, f).timestamp()
        except ValueError:
            continue
    return None


def parse_gt(scene):
    """解析场景 GT -> list of dict(t, ch, device, power, kind, source='gt')."""
    if scene.get('fmt') == 'ls':
        return _parse_ls(scene)
    out = []
    with open(scene['gt'], encoding='utf-8-sig', errors='replace') as fh:
        rows = list(csv.DictReader(fh))
    date = scene['date']
    if scene['fmt'] == 'window':
        for r in rows:
            dev = (r.get('device') or '').strip()
            ch_m = re.search(r'CH(\d)', r.get('channel', ''))
            ch = int(ch_m.group(1)) if ch_m else 0
            pw = float(r.get('power_est') or 0)
            for key, kind in (('start_time', 'on'), ('end_time', 'off')):
                t = _to_epoch(date, r.get(key))
                if t is not None and dev and dev not in ('其余负载',):
                    out.append(dict(t=t, ch=ch, device=dev, power=pw, kind=kind, source='gt'))
    else:
        for r in rows:
            dev = (r.get('device') or '').strip()
            ch_m = re.search(r'CH(\d)', r.get('ch', ''))
            ch = int(ch_m.group(1)) if ch_m else 0
            act = r.get('actual') or ''
            t = _to_epoch(date, act)
            act_txt = str(r.get('action') or '')
            if t is None or not dev:
                continue
            if any(x in act_txt for x in ('关', 'Off', 'OFF', '停')):
                kind = 'off'
            else:
                kind = 'on'
            step = r.get('step_w') or ''
            pw = abs(float(step)) if step.replace('-', '').replace('.', '').isdigit() else 0.0
            out.append(dict(t=t, ch=ch, device=dev, power=pw, kind=kind, source='gt'))
    return sorted(out, key=lambda x: x['t'])


def _parse_ls(scene):
    """新数据弱真值: LoadStatus 0/1 脉冲 -> on/off 事件.

    16/2 为模式切换, 18 为加热时段, 均不作为投切事件; 设备标签取场景标签.
    """
    import new_data_adapter as A
    rec = A.load_new_npz(scene['files'][0])
    label = scene.get('label') or A.UNKNOWN
    out = []
    for e in A.file_events(rec):
        if e['type'] not in ('on', 'off'):
            continue
        out.append(dict(t=e['t'], ch=1, device=label, power=0.0,
                        kind=e['type'], source='ls'))
    return sorted(out, key=lambda x: x['t'])


def wave_verify_and_augment(scene, gt_events, bin_store, tol=C.EVAL_TOL_S):
    """用 RMS/P 波形验证 GT 事件真实存在性并补漏.

    bin_store: dict[ch] = dict(t, p, rms)  (该场景所有原始文件拼接后的分箱序列)
    """
    # 弱真值 (LoadStatus) 场景: 脉冲时刻即投切标记, 比旧人工 GT 更准,
    # 既不做波形回退 (会被邻近大瞬变拉偏), 也不做补漏 (会把内部功率脉冲当成漏检)
    if scene.get('fmt') == 'ls':
        return sorted(gt_events, key=lambda x: x['t'])

    verified = []
    for ev in gt_events:
        ch = ev['ch']
        if ch not in bin_store:
            verified.append(dict(ev, verified=False))
            continue
        d = bin_store[ch]
        t, p = d['t'], d['p']
        if len(t) < 5:
            verified.append(dict(ev, verified=False))
            continue
        i0 = np.searchsorted(t, ev['t'])
        lo = max(0, i0 - int(tol / C.BIN_S))
        hi = min(len(t), i0 + int(tol / C.BIN_S) + 1)
        seg = p[lo:hi]
        # 找窗口内最大单 bin 差分 (真实投切)
        if len(seg) < 3:
            verified.append(dict(ev, verified=False))
            continue
        dif = np.abs(np.diff(seg))
        j = int(np.argmax(dif)) + lo
        jump = float(dif.max())
        if jump >= C.MIN_POWER_W:
            t_real = float(t[j + 1])
            verified.append(dict(ev, t=t_real, verified=True,
                                 wave_jump=jump, source='gt_wave'))
        else:
            verified.append(dict(ev, verified=False, wave_jump=jump))
    # 补漏: 在整条波形上找未被 GT 覆盖的显著阶跃
    gt_times = {}
    for e in verified:
        if e.get('verified'):
            gt_times.setdefault(e['ch'], []).append(e['t'])
    wave_events = []
    win = max(2, int(C.STEADY_S / C.BIN_S))
    settle = max(1, int(C.SETTLE_S / C.BIN_S))
    for ch, d in bin_store.items():
        p, t = d['p'], d['t']
        if len(p) < 10:
            continue
        covered = gt_times.get(ch, [])
        # 粗筛: 单 bin 差分 >= 阈值/2 的候选
        dif = np.abs(np.diff(p))
        cand = np.where(dif >= C.MIN_POWER_W * 0.5)[0]
        for j in cand:
            k = j + 1
            if k < settle + win or k >= len(p) - settle - win:
                continue
            # 稳态验证: 前后 3s 中位数差必须 >= 阈值 (过滤毛刺/噪声)
            pre = float(np.median(p[k - settle - win:k - settle]))
            post = float(np.median(p[k + settle:k + settle + win]))
            dp = post - pre
            if abs(dp) < C.MIN_POWER_W:
                continue
            tj = float(t[k])
            if any(abs(tj - g) <= C.MERGE_GAP_S for g in covered):
                continue
            if any(abs(tj - w['t']) <= C.MERGE_GAP_S for w in wave_events if w['ch'] == ch):
                continue
            wave_events.append(dict(t=tj, ch=ch, device='(波形补漏)',
                                    power=abs(dp), kind='on' if dp > 0 else 'off',
                                    source='wave', verified=True, wave_jump=abs(dp)))
    all_ev = [e for e in verified if e.get('verified')] + wave_events
    return sorted(all_ev, key=lambda x: x['t'])


def save_events(events, path):
    cols = ['t', 'ch', 'device', 'power', 'kind', 'source', 'verified', 'wave_jump']
    with open(path, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for e in events:
            w.writerow(e)
