"""连续（未拆分）数据的事件检测可视化：方案 A 与 C，每条数据独立检测。

与 run_eval 的区别：run_eval 把 12 条未拆分数据拼接成整条时间轴检测
（背景归一化借用全程统计）；本脚本把每条数据（约 10 分钟）当作一段
独立的连续记录——背景归一化、双窗 GLRT、三级判停状态机都只用该条内
该通道的数据，模拟"拿到一段采集数据就开机检测"的冷启动场景。

绘图范围：仅绘制"有效"通道——该文件时段内有 GT 负载接入，或任一
方案检出事件（含误报，便于核查）的通道；纯静默通道跳过不绘图
（统计表中仍记录）。

图面（每通道一张，三行，风格同 检测结果可视化/）：
    第一行   原始电流波形（0.02 s min/max 包络，剔除孤立尖峰）
    第二行   0.1 s 电流 RMS（左轴）与 |Y1| 基波导纳幅值（右轴）
    第三行   两条泳道：方案 A / 方案 C 的检出区间
    浅绿底带 = 该通道 GT 负载真实运行区间（第一行标注负载名）
    泳道配色：绿=TP（起点距某 GT 开启 <=20 s）、橙=GT 窗口内（子事件
    /跨文件负载的中间切换）、红=GT 窗口外（误报）；右侧标注事件统计

输出：
    事件检测算法/连续检测可视化/NN_HHMMSS_CHx_通道名.png
    事件检测算法/连续检测统计.csv（每条×每通道的事件数与分类统计）
"""
import datetime
import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator
from matplotlib.transforms import blended_transform_factory

import common
from common import CH_NAMES, gt_epoch
from detectors import normalize, two_window_stat, residual_z, state_machine

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '连续检测可视化')
TOL = 20.0            # TP 匹配容差 (s)，与 run_eval 一致
THR_A, THR_C = 4.5, 5.0
FS = 6400
ENV_S = 0.02          # 原始波形包络分箱宽度 (s)


def file_spans():
    """[(路径, 首样本时刻, 末样本时刻)]，按文件名排序。"""
    out = []
    for p in sorted(glob.glob(os.path.join(common.DATA_DIR, '*.npz'))):
        z = np.load(p)
        ts = z['timestamp']
        out.append((p, float(ts[0]), float(ts[-1])))
        del z, ts
    return out


def classify_events(events, gt_ch):
    """事件分类（与 run_eval.evaluate 同口径）。

    TP=起点距某未匹配 GT 开启 <=TOL；窗口内=与某 GT 窗口重叠（子事件）；
    窗口外=误报。返回 [((a, b), 类别, 负载名)]。
    """
    used = set()
    res = []
    for a, b in events:
        best = None
        for gi, (name, on, off) in enumerate(gt_ch):
            if gi in used:
                continue
            d = abs(a - on)
            if d <= TOL and (best is None or d < best[0]):
                best = (d, gi)
        if best is not None:
            used.add(best[1])
            res.append(((a, b), 'TP', gt_ch[best[1]][0]))
            continue
        hit = next((w for w in gt_ch if a <= w[2] + TOL and b >= w[1] - TOL), None)
        res.append(((a, b), '窗口内' if hit else '窗口外', hit[0] if hit else ''))
    return res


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


def envelope(z, ch):
    """文件 npz 内通道 ch 的 0.02 s min/max 包络，返回 (中心时刻, min, max)。"""
    ts = z['timestamp']
    cur = z[f'MCB{ch}_I']
    b = int(FS * ENV_S)
    k = len(ts) // b
    ib = cur[:k * b].reshape(k, b)
    tb = ts[:k * b].reshape(k, b).mean(axis=1)
    return tb, ib.min(axis=1), ib.max(axis=1)


def fmt_ts(e):
    return datetime.datetime.fromtimestamp(e).strftime('%H:%M:%S')


CLS_COLOR = {'TP': 'tab:green', '窗口内': 'tab:orange', '窗口外': 'tab:red'}


def plot_channel(path, fi, t0, t1, ch, tc, env, rms, y1, lanes, gt_ch):
    """三行图：原始包络 / RMS+|Y1| 双轴 / 方案泳道。"""
    fig, (ax0, ax1, ax2) = plt.subplots(
        3, 1, figsize=(14, 10.5), sharex=True,
        gridspec_kw=dict(height_ratios=[1.1, 1.7, 1.0]), constrained_layout=True)
    vis = sorted((w for w in gt_ch if w[2] >= t0 and w[1] <= t1),
                 key=lambda w: w[1])

    # ---- 第一行：原始电流波形（0.02 s min/max 包络） ----
    et, elo, ehi = env
    top_i, lo_d, hi_d = despeckle(elo, ehi)
    raw_peak = float(max(ehi.max(), -elo.min()))
    ax0.fill_between(et, lo_d, hi_d, color='C0', alpha=0.35, lw=0,
                     step='mid', label='原始电流 min/max 包络 (0.02 s)')
    ax0.set_ylim(-top_i * 1.05, top_i * 1.05)
    if raw_peak > top_i * 1.5:
        ax0.text(0.99, 0.88, f'显示已剔除孤立尖峰，原始电流峰值 {raw_peak:.0f} A',
                 transform=ax0.transAxes, ha='right', va='top',
                 fontsize=8, color='dimgray')
    for name, on, off in vis:
        ax0.axvspan(max(on, t0), min(off, t1), color='green', alpha=0.12, zorder=0)
        ax0.axvline(max(on, t0), color='green', ls='--', lw=1.0, alpha=0.7)
        ax0.axvline(min(off, t1), color='green', ls='--', lw=1.0, alpha=0.7)
    tr0 = blended_transform_factory(ax0.transData, ax0.transAxes)
    span = t1 - t0
    for i, (name, on, off) in enumerate(vis):      # 负载名两层错开
        ax0.text(max(on, t0) + span * 0.004,
                 0.97 if i % 2 == 0 else 0.80, name,
                 transform=tr0, fontsize=8, color='green', va='top')
    ax0.set_ylabel('电流 (A)')
    ax0.grid(alpha=0.3)
    ax0.legend(loc='upper right', fontsize=9)
    ax0.set_title(f'{fi:02d}　{fmt_ts(t0)} – {fmt_ts(t1)}　CH{ch} {CH_NAMES[ch]}'
                  f'　GT 负载 {len(vis)} 个', fontsize=12)

    # ---- 第二行：特征曲线（RMS 左轴 + |Y1| 右轴） ----
    ax1.plot(tc, rms, color='C0', lw=0.7, label='电流 RMS (A)')
    axr = ax1.twinx()
    axr.plot(tc, y1, color='C1', lw=0.7, alpha=0.85,
             label='|Y1| 基波导纳幅值')
    for name, on, off in vis:
        ax1.axvspan(max(on, t0), min(off, t1), color='green', alpha=0.12, zorder=0)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = axr.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=9)
    ax1.set_ylabel('RMS (A)', color='C0')
    axr.set_ylabel('|Y1|', color='C1')
    ax1.tick_params(axis='y', labelcolor='C0')
    axr.tick_params(axis='y', labelcolor='C1')
    ax1.grid(alpha=0.3)

    # ---- 第三行：方案泳道 ----
    n = len(lanes)
    for name, on, off in vis:
        ax2.axvspan(max(on, t0), min(off, t1), color='green', alpha=0.12, zorder=0)
    for r, (label, cl) in enumerate(lanes):
        yy = n - 1 - r
        for (a, b), cls, _ in cl:
            if b < t0 or a > t1:
                continue
            ax2.broken_barh([(max(a, t0), min(b, t1) - max(a, t0))],
                            (yy - 0.28, 0.56),
                            color=CLS_COLOR[cls], alpha=0.85)
        ntp = sum(1 for _, c, _ in cl if c == 'TP')
        nsub = sum(1 for _, c, _ in cl if c == '窗口内')
        nfp = sum(1 for _, c, _ in cl if c == '窗口外')
        txt = f'事件 {len(cl)}'
        if ntp:
            txt += f'　TP {ntp}'
        if nsub:
            txt += f'　子×{nsub}'
        if nfp:
            txt += f'　FP×{nfp}'
        ax2.text(1.01, yy, txt, transform=ax2.get_yaxis_transform(),
                 va='center', fontsize=9,
                 color='tab:red' if nfp else 'dimgray')
    ax2.set_yticks(range(n))
    ax2.set_yticklabels([label for label, _ in lanes][::-1], fontsize=10)
    ax2.set_ylim(-0.7, n - 0.3)
    ax2.set_xlabel('时间')
    ax2.grid(alpha=0.3, axis='x')
    ax2.set_title('绿=TP　橙=GT窗口内子事件（间歇启停分裂）　红=误报（窗口外）',
                  fontsize=8.5, loc='right', color='dimgray')
    ax2.xaxis.set_major_locator(MultipleLocator(60))
    ax2.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _:
                      datetime.datetime.fromtimestamp(x).strftime('%H:%M:%S')))
    fig.suptitle('每条数据独立检测（冷启动，不借用其他文件统计）', fontsize=10)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in glob.glob(os.path.join(OUT, '*.png')):   # 清理旧图
        os.remove(f)
    print('读取特征缓存 ...')
    F = common.extract_features()
    t = F.t
    gt = gt_epoch()
    gt_by_ch = {ch: [(n, on, off) for c, n, on, off in gt if c == ch]
                for ch in range(1, 7)}
    spans = file_spans()
    print(f'共 {len(spans)} 条未拆分数据，逐条独立检测 ...')

    rows = []
    cov = {'A': set(), 'C': set()}
    drawn = skipped = 0
    for fi, (path, t0, t1) in enumerate(spans, 1):
        m = (t >= t0) & (t <= t1)
        tc = t[m]
        per_ch = {}
        z = None
        for ch in range(1, 7):
            zA, _, _ = normalize(F.rms[ch][m])
            evA = state_machine(tc, zA, two_window_stat(zA) > THR_A, pers=3)
            zC, _, _ = residual_z(F.y[ch][m])
            evC = state_machine(tc, zC, two_window_stat(zC) > THR_C, pers=3)
            clA = classify_events(evA, gt_by_ch[ch])
            clC = classify_events(evC, gt_by_ch[ch])
            cov['A'].update((ch, nm) for _, cls, nm in clA if cls == 'TP')
            cov['C'].update((ch, nm) for _, cls, nm in clC if cls == 'TP')
            gt_hit = any(off >= t0 and on <= t1 for _, on, off in gt_by_ch[ch])
            draw = bool(gt_hit or clA or clC)
            per_ch[ch] = (clA, clC, draw)
            nA = {k: sum(1 for _, c, _ in clA if c == k)
                  for k in ('TP', '窗口内', '窗口外')}
            nC = {k: sum(1 for _, c, _ in clC if c == k)
                  for k in ('TP', '窗口内', '窗口外')}
            rows.append({'文件': f'{fi:02d}', '起始': fmt_ts(t0),
                         '通道': f'CH{ch}', 'GT负载接入': int(gt_hit),
                         '绘图': int(draw),
                         'A事件': len(clA), **{f'A_{k}': nA[k] for k in nA},
                         'C事件': len(clC), **{f'C_{k}': nC[k] for k in nC}})
        todo = [ch for ch in range(1, 7) if per_ch[ch][2]]
        if todo:
            z = np.load(path)                     # 惰性按通道读取原始数据
        for ch in todo:
            clA, clC, _ = per_ch[ch]
            env = envelope(z, ch)
            plot_channel(
                os.path.join(
                    OUT, f'{fi:02d}_{datetime.datetime.fromtimestamp(t0).strftime("%H%M%S")}'
                    f'_CH{ch}_{CH_NAMES[ch].split()[-1]}.png'),
                fi, t0, t1, ch, tc, env, F.rms[ch][m], np.abs(F.y[ch][m]),
                [('A 双窗GLRT', clA), ('C 背景残差', clC)], gt_by_ch[ch])
            drawn += 1
        skipped += 6 - len(todo)
        del z
        print(f'  [{fi:02d}/{len(spans)}] {fmt_ts(t0)} – {fmt_ts(t1)} '
              f'绘制 {len(todo)} 通道')
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, '连续检测统计.csv'), index=False,
              encoding='utf-8-sig')

    print('\n===== 汇总（每条数据独立检测，冷启动） =====')
    for s in ('A', 'C'):
        tot = int(df[f'{s}事件'].sum())
        tp = int(df[f'{s}_TP'].sum())
        sub = int(df[f'{s}_窗口内'].sum())
        fp = int(df[f'{s}_窗口外'].sum())
        print(f'方案 {s}：事件 {tot}（TP {tp} / 窗口内 {sub} / 窗口外 {fp}），'
              f'GT 开启覆盖 {len(cov[s])}/25')
    miss = {s: [nm for c, nm, _, _ in gt if (c, nm) not in cov[s]]
            for s in ('A', 'C')}
    for s in ('A', 'C'):
        if miss[s]:
            print(f'方案 {s} 未覆盖 GT：{", ".join(miss[s])}')
    print(f'\n绘制 {drawn} 张图（跳过 {skipped} 个静默通道），保存在 {OUT}')
    print('统计表：连续检测统计.csv')


if __name__ == '__main__':
    main()
