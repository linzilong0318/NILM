"""事件检测公共模块：特征提取、真值事件、评估。

特征（0.1 s 分箱，相量均为峰值相量 X=(2/BIN)·Σx·e^{-j2πkf0n/FS}）：
    rms      电流 RMS (A)
    y        50 Hz 复导纳 Y1 = I1/V1（每文件固定参考频率，I1、V1 使用
             同一参考，比值可消除工频漂移的相位影响）
    p, q     基波有功/无功 (W/var)：S = 0.5·V1·conj(I1)，P=Re(S)，Q=Im(S)
    i3/i5/i7 3/5/7 次谐波电流幅值 (A)
"""
import glob
import os
import datetime
from collections import namedtuple

import numpy as np

FS = 6400
BIN = 640                      # 0.1 s
BIN_S = BIN / FS
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = r'd:\Workspace\PythonSpace\NILM_嘉兴\单负载数据'
CACHE = os.path.join(HERE, 'features_cache.npz')

CH_NAMES = {1: 'CH1 插座', 2: 'CH2 厨房A', 3: 'CH3 照明',
            4: 'CH4 卫生间', 5: 'CH5 空调', 6: 'CH6 厨房B'}

# 真值：下午轮 25 个负载的投切时刻（与切分结果一致，单位 s 精度 0.1 s）
GT = [
    (1, '电视',      '13:31:54.6', '13:34:11.6'),
    (1, '吸尘器',    '13:34:14.3', '13:36:10.5'),
    (1, '电取暖器',  '13:37:00.7', '13:39:14.8'),
    (1, '电风扇',    '13:39:17.0', '13:41:02.3'),
    (1, '跑步机',    '13:41:03.3', '13:44:32.0'),
    (2, '抽油烟机',  '13:44:46.4', '13:46:55.5'),
    (2, '空气炸锅',  '13:47:04.5', '13:49:02.5'),
    (2, '电磁炉',    '13:49:20.4', '13:51:07.8'),
    (3, 'LED1',      '13:51:13.9', '13:51:25.0'),
    (3, 'LED2',      '13:51:26.6', '13:51:36.2'),
    (3, 'LED3',      '13:51:38.6', '13:51:46.6'),
    (3, 'LED4',      '13:51:49.3', '13:51:57.2'),
    (3, 'LED5',      '13:51:59.8', '13:52:08.5'),
    (3, 'LED6',      '13:52:11.7', '13:52:22.8'),
    (4, '洗衣机含泵', '13:53:10.1', '14:26:33.0'),
    (4, '吹风机',    '14:27:08.9', '14:29:08.4'),
    (4, '烘干机',    '14:29:09.9', '14:31:01.2'),
    (4, '水泵',      '14:46:33.1', '15:13:48.2'),
    (5, '空调',      '14:31:28.3', '14:34:19.2'),
    (6, '微波炉',    '14:35:01.5', '14:37:01.0'),
    (6, '电压力锅',  '14:38:20.8', '14:40:05.1'),
    (6, '烤箱',      '14:40:25.5', '14:42:10.5'),
    (6, '烧水壶',    '14:42:21.7', '14:45:46.1'),
    (6, '洗碗机',    '14:47:01.6', '15:09:12.0'),
    (6, '电饭煲',    '15:15:28.2', '15:25:06.5'),
]


def ep(s):
    """'13:31:54.6' -> epoch 秒"""
    return datetime.datetime.strptime('2026-11-13 ' + s, '%Y-%m-%d %H:%M:%S.%f').timestamp()


def gt_epoch():
    return [(ch, name, ep(on), ep(off)) for ch, name, on, off in GT]


def est_f0(v):
    """由电压谱峰估计工频。"""
    n = len(v)
    x = (v - v.mean()) * np.hanning(n)
    N = 1 << int(np.ceil(np.log2(n * 8)))
    X = np.abs(np.fft.rfft(x, N))
    f = np.fft.rfftfreq(N, 1 / FS)
    band = np.where((f > 48) & (f < 52))[0]
    k = band[np.argmax(X[band])]
    y0, y1, y2 = np.log(X[k - 1]), np.log(X[k]), np.log(X[k + 1])
    d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return float(f[k] + d * (f[1] - f[0]))


def _rolling_median(x, w=5):
    pad = np.pad(x, w // 2, mode='edge')
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, w), axis=1)


def _clean_bins(rms):
    """找出孤立毛刺 bin（远大于邻域中值且连续长度<=2），返回布尔掩码。"""
    med = _rolling_median(rms, 5)
    bad = rms > med * 8.0
    # 只保留连续长度 <=2 的段
    out = np.zeros_like(bad)
    i = 0
    n = len(bad)
    while i < n:
        if bad[i]:
            j = i
            while j < n and bad[j]:
                j += 1
            if j - i <= 2:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


_HARM = (3, 5, 7)
_EXTRA_KEYS = tuple([f'{k}{ch}' for k in ('p', 'q') for ch in range(1, 7)] +
                    [f'i{h}_{ch}' for h in _HARM for ch in range(1, 7)])

Features = namedtuple('Features', 't rms y p q i3 i5 i7')


def extract_features(force=False):
    """从原始 npz 提取逐 0.1s 特征并缓存，返回 Features。

    每通道特征（0.1 s 分箱，相量均为峰值相量 X=(2/BIN)·Σx·e^{-j2πkf0n/FS}）：
        rms       电流 RMS (A)
        y         基波复导纳 I1/V1
        p, q      基波有功 (W) / 无功 (var)，S = 0.5·V1·conj(I1)
        i3, i5, i7  3/5/7 次谐波电流幅值 (A)
    旧缓存缺少功率/谐波键时自动重新提取。
    """
    if os.path.exists(CACHE) and not force:
        z = np.load(CACHE)
        if all(k in z.files for k in _EXTRA_KEYS):
            t = z['t']
            rms = {ch: z[f'rms{ch}'] for ch in range(1, 7)}
            y = {ch: z[f'yr{ch}'] + 1j * z[f'yi{ch}'] for ch in range(1, 7)}
            p = {ch: z[f'p{ch}'] for ch in range(1, 7)}
            q = {ch: z[f'q{ch}'] for ch in range(1, 7)}
            ih = {h: {ch: z[f'i{h}_{ch}'] for ch in range(1, 7)} for h in _HARM}
            return Features(t, rms, y, p, q, ih[3], ih[5], ih[7])
        print('特征缓存缺少功率/谐波特征，重新提取 ...')

    files = sorted(glob.glob(os.path.join(DATA_DIR, '*.npz')))
    keys = ('rms', 'yr', 'yi', 'p', 'q') + tuple(f'i{h}' for h in _HARM)
    parts = {k: {ch: [] for ch in range(1, 7)} for k in keys}
    t_parts = []
    nb = np.arange(BIN)
    for fi, fp in enumerate(files, 1):
        z = np.load(fp)
        ts = z['timestamp']
        n = len(ts)
        m = n // BIN
        tb = ts[:m * BIN].reshape(m, BIN).mean(axis=1)
        f0 = est_f0(z['MCB1_V'][:min(n, 30 * FS)])
        refs = {h: np.exp(-2j * np.pi * h * f0 * nb / FS) for h in (1,) + _HARM}
        t_parts.append(tb)
        for ch in range(1, 7):
            v = z[f'MCB{ch}_V'][:m * BIN].reshape(m, BIN)
            i = z[f'MCB{ch}_I'][:m * BIN].reshape(m, BIN)
            rms = np.sqrt((i ** 2).mean(axis=1))
            bad = _clean_bins(rms)
            if bad.any():
                idx = np.where(~bad)[0]
                if len(idx) > 1:
                    rms = np.interp(np.arange(m), idx, rms[idx])
                    v = v.copy()
                    i = i.copy()
                    v[bad] = np.interp(np.where(bad)[0], idx, v[idx].mean(axis=1))[:, None]
                    i[bad] = np.interp(np.where(bad)[0], idx, i[idx].mean(axis=1))[:, None]
            i1 = (i * refs[1]).sum(axis=1)
            v1 = (v * refs[1]).sum(axis=1)
            ok = np.abs(v1) > np.median(np.abs(v1)) * 0.3
            y = np.full(m, np.nan + 1j * np.nan)
            y[ok] = i1[ok] / v1[ok]
            # 基波复功率（峰值相量）：S = 0.5 · V1 · conj(I1)，P=Re，Q=Im
            s = 0.5 * (2.0 / BIN * v1) * np.conj(2.0 / BIN * i1)
            pw = np.full(m, np.nan)
            qw = np.full(m, np.nan)
            pw[ok] = s.real[ok]
            qw[ok] = s.imag[ok]
            if (~ok).any():
                iok, ibad = np.where(ok)[0], np.where(~ok)[0]
                y[ibad] = np.interp(ibad, iok, y[iok].real) + \
                          1j * np.interp(ibad, iok, y[iok].imag)
                pw[ibad] = np.interp(ibad, iok, pw[iok])
                qw[ibad] = np.interp(ibad, iok, qw[iok])
            parts['rms'][ch].append(np.sqrt((i ** 2).mean(axis=1)))
            parts['yr'][ch].append(y.real)
            parts['yi'][ch].append(y.imag)
            parts['p'][ch].append(pw)
            parts['q'][ch].append(qw)
            for h in _HARM:
                parts[f'i{h}'][ch].append(np.abs((i * refs[h]).sum(axis=1)) * (2.0 / BIN))
        del z, ts
        print(f'  特征提取 {fi}/{len(files)}')

    t = np.concatenate(t_parts)
    rms = {ch: np.concatenate(parts['rms'][ch]) for ch in range(1, 7)}
    y = {ch: np.concatenate(parts['yr'][ch]) + 1j * np.concatenate(parts['yi'][ch])
         for ch in range(1, 7)}
    p = {ch: np.concatenate(parts['p'][ch]) for ch in range(1, 7)}
    q = {ch: np.concatenate(parts['q'][ch]) for ch in range(1, 7)}
    ih = {h: {ch: np.concatenate(parts[f'i{h}'][ch]) for ch in range(1, 7)}
          for h in _HARM}
    np.savez(CACHE, t=t,
             **{f'rms{ch}': rms[ch] for ch in range(1, 7)},
             **{f'yr{ch}': y[ch].real for ch in range(1, 7)},
             **{f'yi{ch}': y[ch].imag for ch in range(1, 7)},
             **{f'p{ch}': p[ch] for ch in range(1, 7)},
             **{f'q{ch}': q[ch] for ch in range(1, 7)},
             **{f'i{h}_{ch}': ih[h][ch] for h in _HARM for ch in range(1, 7)})
    return Features(t, rms, y, p, q, ih[3], ih[5], ih[7])


def state_machine(t, z, trig, pers=3, close_z=10.0, close_bins=10, min_dur=1.0,
                  refractory=0.2, rel_ratio=0.6, rel_bins=100, rel_fast=0.15,
                  backtrack=None):
    """由触发序列生成开/关事件。

    三级判停，用于把间歇性启停负载分裂为多个事件：
      1) 背景快速判停：z < close_z 持续 close_bins（负载关闭回到背景
         附近，容忍背景局部漂移）；
      2) 相对快速判停：z < rel_fast * level 持续 close_bins（电流掉到
         运行水平的一个零头——覆盖关断后背景残余偏高的情形，如
         |Y1| 特征在电视关断后仍有 z≈13~23 的漂移）；
      3) 相对慢速判停：z < rel_ratio * level 持续 rel_bins（负载降到
         待机/低位但未回背景，如洗衣机的注水阀、洗碗机的漂洗待机）。
    level 为激活期间 z 的 EMA（仅在 z 不低于 rel_ratio*level 时更新，
    防止静默段把水平拉低导致永不判停）。

    backtrack: 可选数组，触发时若 backtrack[i] >= 0 则事件起点取
    backtrack[i]（如 CUSUM 的 last_zero），否则用当前 i。
    """
    events = []
    active = False
    start = 0
    low = 0
    rlow = 0
    level = 0.0
    last_end = -1e18
    last_end_bin = -1
    trig = np.asarray(trig)
    for i in range(len(t)):
        if not active:
            if t[i] - last_end < refractory:
                continue
            if trig[i] and i >= pers - 1 and trig[i - pers + 1:i + 1].all():
                active = True
                if backtrack is not None and backtrack[i] >= 0:
                    start = max(0, int(backtrack[i]))
                else:
                    start = i
                if last_end_bin >= 0 and start < last_end_bin:
                    start = last_end_bin    # 回溯不得进入前一个事件
                low = 0
                rlow = 0
                # 运行水平初值用触发点前 post 窗中值：对浪涌尖峰稳健
                # （浪涌峰值会被误当作运行水平，导致稳态被判"过低"而误停）
                level = max(float(np.median(z[max(0, i - 10):i + 1])), 1.0)
        else:
            if z[i] >= rel_ratio * level:
                level = 0.9 * level + 0.1 * float(z[i])
                rlow = 0
            else:
                rlow += 1
            if z[i] < close_z or z[i] < rel_fast * level:
                low += 1
            else:
                low = 0
            end = -1
            if low >= close_bins:
                end = i - close_bins + 1
            elif rlow >= rel_bins:
                end = i - rel_bins + 1
            if end >= 0:
                last_end_bin = end
                if t[end] - t[start] >= min_dur:
                    events.append((t[start], t[end]))
                    last_end = t[end]
                active = False
                low = 0
                rlow = 0
    if active:
        events.append((t[start], t[-1]))
    return events


def evaluate(events_by_ch, tol=20.0):
    """按开启事件评估。

    口径（间歇负载分裂版）：
      TP   检测事件起点与 GT 开启时刻差 <= tol
      FN   无匹配
      FP   与该通道任何 GT 窗口（开启-tol ~ 关断+tol）都无重叠的检测事件
      sub  GT 窗口内有重叠但未被 TP 匹配的事件数（间歇启停分裂出的
           子事件、提前触发/关断尾等，不计 FP）
    """
    gt = gt_epoch()
    total = len(gt)
    used = {ch: set() for ch in range(1, 7)}
    tp = 0
    lat = []
    missed = []
    for ch, name, on, off in gt:
        det = events_by_ch.get(ch, [])
        best = None
        for j, (a, b) in enumerate(det):
            if j in used[ch]:
                continue
            d = abs(a - on)
            if d <= tol and (best is None or d < best[0]):
                best = (d, j)
        if best is None:
            missed.append(f'{name}(CH{ch})')
        else:
            tp += 1
            used[ch].add(best[1])
            lat.append(abs(det[best[1]][0] - on))
    fp = 0
    sub = 0
    for ch in range(1, 7):
        wins = [(on - tol, off + tol) for c, _, on, off in gt if c == ch]
        for j, (a, b) in enumerate(events_by_ch.get(ch, [])):
            overlap = any(a <= w1 and b >= w0 for w0, w1 in wins)
            if not overlap:
                fp += 1
            elif j not in used[ch]:
                sub += 1
    lat = np.array(lat)
    return dict(TP=tp, FN=total - tp, FP=fp, sub=sub, recall=tp / total,
                precision=tp / max(tp + fp, 1),
                lat_mean=float(lat.mean()) if len(lat) else float('nan'),
                lat_med=float(np.median(lat)) if len(lat) else float('nan'),
                lat_max=float(lat.max()) if len(lat) else float('nan'),
                missed=missed)
