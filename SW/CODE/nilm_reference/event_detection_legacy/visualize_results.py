"""将 A/B/C/D/C+B+A 五种方案在每条单负载数据（真值段）上的检测结果可视化。

每条真值负载一张图（三行）：
    顶行   原始电流波形（6400 Hz 采样按 0.02 s 做 min/max 包络，并剔除
           孤立尖峰避免启动浪涌拉平 y 轴）
    中行   0.1s 电流 RMS 与基波导纳幅值 |Y1|（检测所依据的特征）
    底行   5 条泳道，各方案的检出区间：绿=TP，橙=GT 窗口内子事件
           （间歇启停分裂出的分段），红=误报（所有 GT 窗口外），
           灰=同通道其他负载的 TP 事件；右侧标注检出时延/漏检/子事件数/FP 数
横轴为相对真值开启时刻的秒数（0 = 开启时刻），绿色竖带为真值运行区间。

输出：事件检测算法/检测结果可视化/NN_CHx_负载名.png
"""
import glob
import os
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import common
from common import CH_NAMES, GT, gt_epoch
import detectors as D

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '检测结果可视化')
TOL = 20.0        # 与 run_eval 一致的匹配容差 (s)
MARGIN = 60.0     # 真值段前后展示余量 (s)
FS = 6400         # 原始采样率 (Hz)
ENV_S = 0.02      # 原始波形包络分箱宽度 (s)

_RAW_INDEX = None  # [(路径, 首样本时刻, 末样本时刻)]，惰性建立


def _raw_files():
    global _RAW_INDEX
    if _RAW_INDEX is None:
        idx = []
        for p in sorted(glob.glob(os.path.join(common.DATA_DIR, '*.npz'))):
            z = np.load(p)
            ts = z['timestamp']
            idx.append((p, float(ts[0]), float(ts[-1])))
            del z, ts
        _RAW_INDEX = idx
    return _RAW_INDEX


def load_raw_env(ch, t0, t1):
    """读取 [t0, t1] 内通道 ch 的原始电流，返回 0.02 s min/max 包络。

    返回 (包络中心时刻, 最小值, 最大值)；无数据返回 None。
    """
    b = int(FS * ENV_S)
    pts, los, his = [], [], []
    for p, f0, f1 in _raw_files():
        if f1 < t0 or f0 > t1:
            continue
        z = np.load(p)
        ts = z['timestamp']
        i = z[f'MCB{ch}_I']
        m = (ts >= t0) & (ts <= t1)
        if m.any():
            tsm, im = ts[m], i[m]
            k = len(tsm) // b
            if k:
                ib = im[:k * b].reshape(k, b)
                pts.append(tsm[:k * b].reshape(k, b).mean(axis=1))
                los.append(ib.min(axis=1))
                his.append(ib.max(axis=1))
        del z, ts, i, m
    if not pts:
        return None
    return np.concatenate(pts), np.concatenate(los), np.concatenate(his)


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


def classify_events(events_by_ch, gt):
    """与 evaluate 相同口径的事件分类。

    返回 (tp_list, sub_by_ch, fp_by_ch)：
        tp_list[i]   第 i 个真值段匹配的检出事件下标（None=漏检）
        sub_by_ch    每通道「落在某 GT 窗口内但未被 TP 匹配」的事件下标集合
                     （间歇启停分裂出的子事件、开关沿残余等，不计误报）
        fp_by_ch     每通道「与所有 GT 窗口均无重叠」的事件下标集合（真误报）
    """
    used = {ch: set() for ch in range(1, 7)}
    tp = []
    for ch, name, on, off in gt:
        det = events_by_ch.get(ch, [])
        best = None
        for j, (a, b) in enumerate(det):
            if j in used[ch]:
                continue
            d = abs(a - on)
            if d <= TOL and (best is None or d < best[0]):
                best = (d, j)
        if best is None:
            tp.append(None)
        else:
            used[ch].add(best[1])
            tp.append(best[1])
    sub, fp = {}, {}
    for ch in range(1, 7):
        wins = [(on - TOL, off + TOL) for c, _, on, off in gt if c == ch]
        s, f = set(), set()
        for j, (a, b) in enumerate(events_by_ch.get(ch, [])):
            if j in used[ch]:
                continue
            if any(a <= w1 and b >= w0 for w0, w1 in wins):
                s.add(j)
            else:
                f.add(j)
        sub[ch] = s
        fp[ch] = f
    return tp, sub, fp


def plot_one(path, idx, ch, name, on, off, t_on_str, t_off_str,
             t, rms, y, lanes):
    """lanes: [(方案名, 事件列表, TP下标或None, 子事件下标集, FP下标集), ...]"""
    x0 = max(t[0], on - MARGIN)
    x1 = min(t[-1], off + MARGIN)
    m = (t >= x0) & (t <= x1)
    tr = t[m] - on
    dur = off - on

    fig, (ax0, ax1, ax2) = plt.subplots(
        3, 1, figsize=(14, 10.5), sharex=True,
        gridspec_kw=dict(height_ratios=[1.1, 1.7, 1.0]), constrained_layout=True)

    # ---- 顶行：原始电流波形（0.02 s min/max 包络） ----
    raw = load_raw_env(ch, x0, x1)
    if raw is not None:
        et, elo, ehi = raw
        top_i, lo_d, hi_d = despeckle(elo, ehi)
        raw_peak = float(max(ehi.max(), -elo.min()))
        ax0.fill_between(et - on, lo_d, hi_d, color='C0', alpha=0.35, lw=0,
                         step='mid', label='原始电流 min/max 包络 (0.02 s)')
        ax0.set_ylim(-top_i * 1.05, top_i * 1.05)
        ax0.legend(loc='upper right', fontsize=9)
        if raw_peak > top_i * 1.5:
            ax0.text(0.99, 0.88,
                     f'显示已剔除孤立尖峰，原始电流峰值 {raw_peak:.0f} A',
                     transform=ax0.transAxes, ha='right', va='top',
                     fontsize=8, color='dimgray')
    else:
        ax0.text(0.5, 0.5, '未取到原始数据', transform=ax0.transAxes,
                 ha='center', va='center', color='dimgray')
    ax0.axvspan(0, dur, color='green', alpha=0.12, zorder=0)
    ax0.axvline(0, color='green', ls='--', lw=1.0, alpha=0.7)
    ax0.axvline(dur, color='green', ls='--', lw=1.0, alpha=0.7)
    ax0.set_ylabel('电流 (A)')
    ax0.grid(alpha=0.3)
    ax0.set_title(
        f'{idx:02d} {name} — CH{ch} {CH_NAMES[ch]}   '
        f'真值 {t_on_str} – {t_off_str}（{dur:.0f} s）', fontsize=12)

    # ---- 中行：特征曲线 ----
    ax1.plot(tr, rms[ch][m], color='C0', lw=0.7, label='电流 RMS (A)')
    axr = ax1.twinx()
    axr.plot(tr, np.abs(y[ch][m]), color='C1', lw=0.7, alpha=0.85,
             label='|Y1| 基波导纳幅值')
    ax1.axvspan(0, dur, color='green', alpha=0.12, zorder=0)
    ax1.axvline(0, color='green', ls='--', lw=1.0, alpha=0.7)
    ax1.axvline(dur, color='green', ls='--', lw=1.0, alpha=0.7)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = axr.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=9)
    ax1.set_ylabel('RMS (A)', color='C0')
    axr.set_ylabel('|Y1|', color='C1')
    ax1.tick_params(axis='y', labelcolor='C0')
    axr.tick_params(axis='y', labelcolor='C1')
    ax1.grid(alpha=0.3)

    # ---- 底行：方案泳道 ----
    n = len(lanes)
    ax2.axvspan(0, dur, color='green', alpha=0.12, zorder=0)
    ax2.axvline(0, color='green', ls='--', lw=1.0, alpha=0.7)
    ax2.axvline(dur, color='green', ls='--', lw=1.0, alpha=0.7)
    for r, (label, evs, tp_idx, subs, fps) in enumerate(lanes):
        yy = n - 1 - r
        for j, (a, b) in enumerate(evs):
            if b < x0 or a > x1:
                continue
            aa = max(a, x0) - on
            bb = min(b, x1) - on
            if j == tp_idx:
                color, alpha = 'tab:green', 0.9
            elif j in fps:
                color, alpha = 'tab:red', 0.85
            elif j in subs:
                color, alpha = 'tab:orange', 0.85
            else:
                color, alpha = 'gray', 0.6
            ax2.broken_barh([(aa, bb - aa)], (yy - 0.28, 0.56),
                            color=color, alpha=alpha)
        # 右侧结果标注
        nsub = sum(1 for j in subs if evs[j][1] >= x0 and evs[j][0] <= x1)
        nfp = sum(1 for j in fps if evs[j][1] >= x0 and evs[j][0] <= x1)
        if tp_idx is not None:
            lag = evs[tp_idx][0] - on
            txt, color = f'TP {lag:+.1f}s', 'tab:green'
        else:
            txt, color = '漏检', 'tab:red'
        if nsub:
            txt += f' 子×{nsub}'
        if nfp:
            txt += f' FP×{nfp}'
        ax2.text(1.01, yy, txt, transform=ax2.get_yaxis_transform(),
                 va='center', fontsize=9, color=color)
    ax2.set_yticks(range(n))
    ax2.set_yticklabels([label for label, *_ in lanes][::-1], fontsize=10)
    ax2.set_ylim(-0.7, n - 0.3)
    ax2.set_xlabel('相对真值开启时刻 (s)')
    ax2.grid(alpha=0.3, axis='x')
    ax2.set_title('绿=TP　橙=GT窗口内子事件（间歇启停分裂）　红=误报（窗口外）　灰=其他负载',
                  fontsize=8.5, loc='right', color='dimgray')

    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    print('读取特征 ...')
    t0 = time.time()
    F = common.extract_features()
    t, rms, y = F.t, F.rms, F.y
    print(f'特征就绪：{len(t)} 个 0.1s 分箱，用时 {time.time() - t0:.1f}s')

    schemes = [
        ('A 双窗GLRT', lambda: D.detect_A(t, rms)),
        ('B CUSUM', lambda: D.detect_B(t, rms)),
        ('C 背景残差', lambda: D.detect_C(t, y)),
        ('D 多尺度', lambda: D.detect_D(t, rms)),
        ('C+B+A 融合', lambda: D.detect_fusion(t, y)),
    ]
    gt = gt_epoch()
    results = {}
    matched = {}
    for label, fn in schemes:
        st = time.time()
        results[label] = fn()
        matched[label] = classify_events(results[label], gt)
        print(f'  {label}: {sum(1 for v in matched[label][0] if v is not None)}/25 '
              f'检出，用时 {time.time() - st:.2f}s')

    for i, (ch, name, on, off) in enumerate(gt):
        lanes = [(label, results[label].get(ch, []),
                  matched[label][0][i], matched[label][1][ch],
                  matched[label][2][ch])
                 for label, _ in schemes]
        path = os.path.join(OUT, f'{i + 1:02d}_CH{ch}_{name}.png')
        plot_one(path, i + 1, ch, name, on, off,
                 GT[i][2], GT[i][3], t, rms, y, lanes)
        print(f'  [{i + 1:02d}/25] {name} (CH{ch}) 完成')
    print(f'\n全部完成，图片保存在：{OUT}')


if __name__ == '__main__':
    main()
