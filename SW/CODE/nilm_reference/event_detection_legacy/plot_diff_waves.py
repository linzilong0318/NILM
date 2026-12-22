"""负载事件前后差分波形可视化：时域直接差分 vs 频域相量差分。

每个负载一张图（3 行 2 列，第一行跨两列）：
    第一行   负载运行时段的原始电流（0.02 s min/max 包络，剔除孤立
             尖峰）；绿带=GT 运行区间，蓝虚线=启动差分位置，
             橙虚线=停止差分位置
    第二行   左：启动沿差分信号谐波频谱（1~25 次，峰值幅值）
             右：停止沿差分信号谐波频谱
    第三行   左：启动沿差分波形（灰=各周期差分波族，红=时域逐周期
             差分中值，蓝虚=频域相量差分反变换，两方法差异 RMS
             标注于标题）；右：停止沿差分波形（同左）

差分窗口（每沿前后各 10 个工频周期，避开暂态）：
    pre  = [e - 1.2 s, e - 1.0 s]
    post = [e + 0.8 s, e + 1.0 s]

沿时刻选择：候选 = {GT 端点, 最近的同类型检测沿（方案 A）}，取前后
RMS 阶跃最大者——规避两类方向相反的已知沿错位（空调检测关断比
GT 晚 31.5 s、电饭煲 GT 标注比真实上电晚 41 s，固定用任一方都会
有一类画错）。

两种差分方法（基一致：同 f0、整周期截断，数学上等价）：
    时域   d_k(n) = post_k(n) - pre_k(n)（同序号周期对齐），取中值
    频域   D(k) = median(FFT(post_k) - FFT(pre_k))，反变换回时域；
           谐波幅值 = 2|D(k)|/B（峰值相量）
第三行双曲线的重合程度即两方法等价性的直观验证。

输出：事件检测算法/差分波形可视化/NN_CHx_负载名.png
"""
import datetime
import glob
import os
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import common
from common import CH_NAMES, GT, gt_epoch, est_f0
import detectors as D

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '差分波形可视化')

FS = 6400
ENV_S = 0.02      # 第一行包络分箱宽度 (s)
NCYC = 10         # 差分窗周期数
PRE_OFF = 1.2     # pre 段起点距沿 (s)
POST_OFF = 0.8    # post 段起点距沿 (s)
MARGIN = 60.0     # 第一行包络展示余量 (s)

_raw_index = None


def _raw_files():
    global _raw_index
    if _raw_index is None:
        idx = []
        for p in sorted(glob.glob(os.path.join(common.DATA_DIR, '*.npz'))):
            z = np.load(p)
            ts = z['timestamp']
            idx.append((p, float(ts[0]), float(ts[-1])))
            del z, ts
        _raw_index = idx
    return _raw_index


def load_seg(ch, t0, t1):
    """读取通道 ch 在 [t0, t1] 的原始数据，返回 (ts, v, i) 或 None。"""
    tss, vs, cur = [], [], []
    for p, f0, f1 in _raw_files():
        if f1 < t0 or f0 > t1:
            continue
        z = np.load(p)
        ts = z['timestamp']
        m = (ts >= t0) & (ts <= t1)
        if m.any():
            tss.append(ts[m])
            vs.append(z[f'MCB{ch}_V'][m])
            cur.append(z[f'MCB{ch}_I'][m])
        del z, ts, m
    if not tss:
        return None
    return np.concatenate(tss), np.concatenate(vs), np.concatenate(cur)


def despeckle(bmin, bmax, ratio=3.0, add=0.05):
    """剔除孤立尖峰（远大于邻域中值的分箱峰值），返回显示上限与清理后包络。"""
    peak = np.maximum(bmax, -bmin)
    pad = np.pad(peak, 5, mode='edge')
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 11), axis=1)
    thr = med * ratio + add
    bmax_d = np.where(bmax > thr, med, bmax)
    bmin_d = np.where(-bmin > thr, -med, bmin)
    top = max(float(np.percentile(np.maximum(bmax_d, -bmin_d), 99.9)) * 1.05, 0.05)
    return top, bmin_d, bmax_d


def envelope(ts, cur):
    """0.02 s min/max 包络，返回 (包络中心时刻, min, max) 或 None。"""
    b = int(FS * ENV_S)
    k = len(ts) // b
    if k == 0:
        return None
    ib = cur[:k * b].reshape(k, b)
    tb = ts[:k * b].reshape(k, b).mean(axis=1)
    return tb, ib.min(axis=1), ib.max(axis=1)


def fmt(e):
    return datetime.datetime.fromtimestamp(e).strftime('%H:%M:%S.%f')[:-3]


def pick_edge(t, rms_ch, gt_t, edges):
    """沿时刻选择：候选 = {GT 端点} ∪ {最近同类型检测沿}，取阶跃最大者。

    返回 (选定时刻, 来源说明)。阶跃 = |median(post 窗 RMS) - median(pre 窗 RMS)|，
    用 0.1 s 特征缓存计算（真实切换点阶跃最大，错位时刻趋 0）。
    """
    cands = [(float(gt_t), 'GT')]
    if edges:
        near = float(min(edges, key=lambda x: abs(x - gt_t)))
        if abs(near - gt_t) > 0.05:
            cands.append((near, '检测沿'))

    def step(c):
        mp = (t >= c - PRE_OFF) & (t <= c - PRE_OFF + NCYC * 0.02)
        mq = (t >= c + POST_OFF) & (t <= c + POST_OFF + NCYC * 0.02)
        if mp.sum() < 1 or mq.sum() < 1:
            return 0.0
        return abs(float(np.median(rms_ch[mq]) - np.median(rms_ch[mp])))

    best, src = max(cands, key=lambda cs: step(cs[0]))
    return best, f'{src}(阶跃{step(best):.3f}A)'


def diff_at(seg, e):
    """沿 e 的差分：时域逐周期差分 + 频域相量差分。

    pre/post 各取 NCYC 个整周期（同一 f0、同周期长 B），返回 dict 或 None。
    """
    ts, volt, cur = seg
    # 基频：沿附近 4 s 电压谱峰（pre/post 用同一组基，保证差分可相减）
    j0 = int(np.searchsorted(ts, e - 2.0))
    j1 = min(len(ts), j0 + 4 * FS)
    f0 = est_f0(volt[max(j0, 0):max(j1, 1)])
    B = int(round(FS / f0))
    ip = int(np.searchsorted(ts, e - PRE_OFF))
    pre = cur[ip:ip + NCYC * B]
    iq = int(np.searchsorted(ts, e + POST_OFF))
    post = cur[iq:iq + NCYC * B]
    if len(pre) < NCYC * B or len(post) < NCYC * B:
        return None
    pre = pre.reshape(NCYC, B)
    post = post.reshape(NCYC, B)
    d_cycles = post - pre                        # 时域逐周期差分
    dA = np.median(d_cycles, axis=0)
    D = np.median(np.fft.fft(post, axis=1) - np.fft.fft(pre, axis=1), axis=0)
    dB = np.real(np.fft.ifft(D))
    harm = np.array([2.0 * abs(D[k]) / B for k in range(1, 26)])
    return dict(f0=f0, B=B, d_cycles=d_cycles, dA=dA, dB=dB, harm=harm,
                rms_pre=float(np.sqrt((pre ** 2).mean())),
                rms_post=float(np.sqrt((post ** 2).mean())))


def plot_spectrum(ax, d, e, tag):
    ks = np.arange(1, 26)
    colors = ['C0' if k % 2 else '0.75' for k in ks]
    ax.bar(ks, d['harm'], color=colors, width=0.8)
    ax.set_xticks(ks[::2])
    ax.set_xlabel('谐波次数（奇次=蓝，偶次=灰）')
    ax.set_ylabel('差分幅值 (A, 峰值)')
    ax.set_title(f"{tag}沿 {fmt(e)}　ΔRMS = "
                 f"{d['rms_post'] - d['rms_pre']:+.3f} A", fontsize=10)
    ax.grid(alpha=0.3, axis='y')


def plot_wave(ax, d, tag):
    B = d['B']
    x = np.arange(2 * B) / FS * 1000.0
    for row in d['d_cycles']:
        ax.plot(x, np.tile(row, 2), color='gray', alpha=0.22, lw=0.6)
    ax.plot(x, np.tile(d['dA'], 2), color='C3', lw=1.7,
            label='时域逐周期差分（中值）')
    ax.plot(x, np.tile(d['dB'], 2), color='C0', lw=1.1, ls='--',
            label='频域相量差分反变换')
    diff_rms = float(np.sqrt(np.mean((d['dB'] - d['dA']) ** 2)))
    ax.set_xlabel('时间 (ms)，2 个工频周期')
    ax.set_ylabel('差分电流 (A)')
    ax.set_title(f'{tag}沿差分波形　两方法差异 RMS = {diff_rms:.4f} A',
                 fontsize=10)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(alpha=0.3)


def plot_one(path, idx, ch, name, gt_on, gt_off, t_on_str, t_off_str,
             seg, e_on, e_off, d_on, d_off):
    ts, volt, cur = seg
    dur = gt_off - gt_on
    fig = plt.figure(figsize=(16, 11), constrained_layout=True)
    gs = fig.add_gridspec(3, 2)
    ax0 = fig.add_subplot(gs[0, :])
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1])
    ax3 = fig.add_subplot(gs[2, 0])
    ax4 = fig.add_subplot(gs[2, 1])

    # ---- 第一行：原始电流包络 ----
    env = envelope(ts, cur)
    if env is not None:
        et, lo, hi = env
        top, lo_d, hi_d = despeckle(lo, hi)
        raw_peak = float(max(hi.max(), -lo.min()))
        ax0.fill_between(et - gt_on, lo_d, hi_d, color='C0', alpha=0.35,
                         lw=0, step='mid', label='原始电流 min/max 包络 (0.02 s)')
        ax0.set_ylim(-top * 1.05, top * 1.05)
        if raw_peak > top * 1.5:
            ax0.text(0.99, 0.92, f'显示已剔除孤立尖峰，原始电流峰值 {raw_peak:.0f} A',
                     transform=ax0.transAxes, ha='right', va='top',
                     fontsize=8, color='dimgray')
    ax0.axvspan(0, dur, color='green', alpha=0.10, zorder=0)
    ax0.axvline(0, color='green', ls='--', lw=1.0, alpha=0.7)
    ax0.axvline(dur, color='green', ls='--', lw=1.0, alpha=0.7)
    ax0.plot([], [], color='green', ls='--', label='真值开启/关断')
    ax0.axvline(e_on - gt_on, color='tab:blue', ls='--', lw=1.4)
    ax0.axvline(e_off - gt_on, color='tab:orange', ls='--', lw=1.4)
    ax0.plot([], [], color='tab:blue', ls='--', label='启动差分位置')
    ax0.plot([], [], color='tab:orange', ls='--', label='停止差分位置')
    ax0.set_xlim(float(ts[0]) - gt_on, float(ts[-1]) - gt_on)
    ax0.set_xlabel('相对真值开启时刻 (s)')
    ax0.set_ylabel('电流 (A)')
    ax0.grid(alpha=0.3)
    ax0.legend(loc='upper right', fontsize=8, ncol=3)
    ax0.set_title(f'{idx:02d} {name} — CH{ch} {CH_NAMES[ch]}　'
                  f'真值 {t_on_str} – {t_off_str}（{dur:.0f} s）', fontsize=12)

    # ---- 第二行：差分谐波频谱 ----
    if d_on:
        plot_spectrum(ax1, d_on, e_on, '启动')
    else:
        ax1.text(0.5, 0.5, '启动沿差分窗口数据不足', transform=ax1.transAxes,
                 ha='center', va='center', color='dimgray')
    if d_off:
        plot_spectrum(ax2, d_off, e_off, '停止')
    else:
        ax2.text(0.5, 0.5, '停止沿差分窗口数据不足', transform=ax2.transAxes,
                 ha='center', va='center', color='dimgray')

    # ---- 第三行：差分波形（时域 vs 频域） ----
    if d_on:
        plot_wave(ax3, d_on, '启动')
    if d_off:
        plot_wave(ax4, d_off, '停止')

    fig.suptitle('事件差分波形：时域直接差分 vs 频域相量差分（前后各 10 个工频周期）',
                 fontsize=13)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    print('读取特征 ...')
    F = common.extract_features()
    t = F.t
    gt = gt_epoch()
    print('运行方案 A 事件检测 ...')
    ev_A = D.detect_A(t, F.rms)

    for idx, (ch, name, gt_on, gt_off) in enumerate(gt, 1):
        st = time.time()
        evs = ev_A.get(ch, [])
        e_on, src_on = pick_edge(t, F.rms[ch], gt_on, [a for a, _ in evs])
        e_off, src_off = pick_edge(t, F.rms[ch], gt_off, [b for _, b in evs])
        # 读取原始段：覆盖第一行包络窗与两个差分窗
        t0 = min(gt_on - MARGIN, e_on - 3.0)
        t1 = max(gt_off + MARGIN, e_off + 3.0)
        seg = load_seg(ch, t0, t1)
        if seg is None:
            print(f'  [{idx:02d}/25] {name} (CH{ch})：无原始数据，跳过')
            continue
        d_on = diff_at(seg, e_on)
        d_off = diff_at(seg, e_off)
        path = os.path.join(OUT, f'{idx:02d}_CH{ch}_{name}.png')
        plot_one(path, idx, ch, name, gt_on, gt_off, GT[idx - 1][2],
                 GT[idx - 1][3], seg, e_on, e_off, d_on, d_off)
        print(f'  [{idx:02d}/25] {name} (CH{ch}) 完成 {time.time() - st:.1f}s　'
              f'启动沿 {src_on}　停止沿 {src_off}')
    print(f'\n全部完成，图片保存在：{OUT}')


if __name__ == '__main__':
    main()
