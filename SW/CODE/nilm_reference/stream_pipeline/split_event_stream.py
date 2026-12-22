"""切分数据多负载事件检测 - 流式结果输出.

输入: 多负载切分/ 下的 401 个 npz (每个仅单通道 V/I).
处理: 复用 workbuddy 4W 等效瓦检测器 detect_events, 并叠加 RMS/功率双阶跃真实性判定
      (真实投切必须 P 与 I_RMS 同向、且幅度均显著), 去除稳态段噪声伪事件.
输出: 每个切分片段一张三行子图 (电流包络 / P+RMS 双轴 / 事件), 全场景全片段.

用法:
  python split_event_stream.py --limit 3      # 试跑前 3 个片段
  python split_event_stream.py --all          # 全部 401 个片段
  python split_event_stream.py --scene PM_batch1
"""
from __future__ import annotations
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
from matplotlib.lines import Line2D

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

import config as C
import data_loader as DL
import event_detector as ED

# 输出目录 (workbuddy/ 下新建子目录)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'event_split', 'outputs')
FIG_DIR = os.path.join(OUT_DIR, 'figures')
METRIC_DIR = os.path.join(OUT_DIR, 'metrics')
for _d in (OUT_DIR, FIG_DIR, METRIC_DIR):
    os.makedirs(_d, exist_ok=True)

ENV_S = 0.02                       # 原始电流包络分箱 (s)
CH_NAMES = {
    1: 'CH1-插座', 2: 'CH2-厨房A', 3: 'CH3-照明',
    4: 'CH4-卫生间', 5: 'CH5-空调', 6: 'CH6-厨房B',
}
SCENE_DIRS = {
    'AM': '20261126_multiload_AM',
    'PM_batch1': '20261126_multiload_PM_batch1',
    'PM_batch2': '20261126_multiload_PM_batch2',
    'ScenarioA': '20261127_multiload_PM_scenarioA',
    'ScenarioB': '20261127_multiload_PM_scenarioB',
}


def fmt_ts(ts):
    import datetime
    return datetime.datetime.fromtimestamp(float(ts)).strftime('%H:%M:%S')


def parse_name(bn):
    """LED1~6_CH3_120s_2.npz -> (combo='LED1~6', ch=3)."""
    m = re.match(r'(.+?)_CH(\d+)_(\d+)s(?:_\d+)?\.npz$', bn)
    return (m.group(1), int(m.group(2))) if m else (os.path.splitext(bn)[0], None)


def compute_envelope(ts, i_raw, bin_s=ENV_S):
    """0.02s min/max 电流包络."""
    b = int(C.FS * bin_s)
    n = len(i_raw) // b
    if n == 0:
        return ts, i_raw, i_raw
    ib = i_raw[:n * b].reshape(n, b)
    tb = ts[:n * b].reshape(n, b).mean(axis=1)
    return tb, ib.min(axis=1), ib.max(axis=1)


def despeckle(bmin, bmax, ratio=3.0, add=0.05):
    """剔除孤立尖峰, 返回显示上限与清理后的包络."""
    peak = np.maximum(bmax, -bmin)
    pad = np.pad(peak, 5, mode='edge')
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 11), axis=1)
    thr = med * ratio + add
    bmax_d = np.where(bmax > thr, med, bmax)
    bmin_d = np.where(-bmin > thr, -med, bmin)
    top = max(float(np.percentile(np.maximum(bmax_d, -bmin_d), 99.9)) * 1.05, 0.05)
    return top, bmin_d, bmax_d


def verify_by_rms_power_step(t, p, rms, ev, min_power=C.MIN_POWER_W):
    """RMS/功率双阶跃真实性判定.

    真实投切要求: 在事件点前后稳态窗, 功率与电流 RMS 均发生显著且同向的阶跃.
    返回 (verified, delta_p, delta_rms, pre_p, post_p, pre_rms, post_rms).
    """
    n = len(p)
    j = int(np.searchsorted(t, ev['t']))
    j = min(max(j, 1), n - 1)
    # 稳态窗随片段长度自适应 (短片段缩小窗口)
    total = n
    win = max(2, min(int(C.STEADY_S / C.BIN_S), total // 8))
    settle = max(1, min(int(C.SETTLE_S / C.BIN_S), total // 16))
    if j < settle + win or j > n - settle - win - 1:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    pre_p = float(np.median(p[j - settle - win:j - settle]))
    post_p = float(np.median(p[j + settle:j + settle + win]))
    pre_rms = float(np.median(rms[j - settle - win:j - settle]))
    post_rms = float(np.median(rms[j + settle:j + settle + win]))
    dp = post_p - pre_p
    dr = post_rms - pre_rms
    # 功率门槛 + RMS 相对/绝对门槛 + 同向
    rms_floor = max(0.05, 0.08 * float(np.median(rms)))
    ok = (abs(dp) >= min_power and abs(dr) >= rms_floor and np.sign(dp) == np.sign(dr))
    return bool(ok), dp, dr, pre_p, post_p, pre_rms, post_rms


def detect_segment(v, i, ts):
    """单通道片段 -> (bin_feats, 已验证事件列表)."""
    feats = DL.bin_features(v, i)
    if feats is None or len(feats['p']) < 40:
        return feats, []
    n = len(feats['p'])
    p, rms = feats['p'], feats['rms']
    t = ts[:n * C.BIN:C.BIN].astype(np.float64)
    # 候选源 A: 复用 workbuddy 4W 等效瓦检测器 (宽检测 + 稳态阶跃复核 + 去重)
    cand = ED.detect_events(t, p)
    # 候选源 B: 稳态前后差扫描 (捕获检测器短窗差分漏掉的渐变事件, 如 LED 缓启)
    win = max(2, min(int(C.STEADY_S / C.BIN_S), n // 8))
    settle = max(1, min(int(C.SETTLE_S / C.BIN_S), n // 16))
    hp = np.full(n, np.nan)
    hr = np.full(n, np.nan)
    for j in range(settle + win, n - settle - win):
        hp[j] = np.median(p[j + settle:j + settle + win]) - np.median(p[j - settle - win:j - settle])
        hr[j] = np.median(rms[j + settle:j + settle + win]) - np.median(rms[j - settle - win:j - settle])
    strong = np.where(np.abs(hp) >= C.MIN_POWER_W)[0]
    # 每个强阶跃区段取 |ΔP| 最大的点作为候选 (多阶段保留, 邻近合并)
    local_best = []
    for j in strong:
        if local_best and j - local_best[-1] <= C.MERGE_GAP_S / C.BIN_S:
            if abs(hp[j]) > abs(hp[local_best[-1]]):
                local_best[-1] = j
        else:
            local_best.append(j)
    cand = cand + [dict(t=float(t[j]), kind='on' if hp[j] > 0 else 'off', delta_p=float(hp[j]))
                   for j in local_best]
    # 双阶跃真实性判定 (P 与 RMS 同向且显著)
    verified = []
    used = []
    for ev in sorted(cand, key=lambda e: e['t']):
        ok, dp, dr, pre_p, post_p, pre_rms, post_rms = verify_by_rms_power_step(t, p, rms, ev)
        if not ok:
            continue
        if any(abs(ev['t'] - u) <= C.MERGE_GAP_S for u in used):
            continue
        used.append(ev['t'])
        verified.append(dict(
            t=float(ev['t']), kind='on' if dp > 0 else 'off',
            delta_p=float(dp), delta_rms=float(dr),
            pre_p=pre_p, post_p=post_p, pre_rms=pre_rms, post_rms=post_rms,
        ))
    return feats, verified


def plot_segment(out_path, scene, combo, ch, ts, v, i, feats, events):
    """单片段三行子图 (附图样式)."""
    t0, t1 = float(ts[0]), float(ts[-1])
    et, elo, ehi = compute_envelope(ts, i)
    top_i, lo_d, hi_d = despeckle(elo, ehi)
    ch_name = CH_NAMES.get(ch, 'CH{}'.format(ch))

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 9), sharex=True,
                                        gridspec_kw=dict(height_ratios=[3, 3, 1.4], hspace=0.12))

    # ---- 第1行: 原始电流包络 ----
    ax1.fill_between(et, lo_d, hi_d, color='#377eb8', alpha=0.35, lw=0,
                     step='mid', label='电流 min/max 包络 (0.02s)')
    ax1.set_ylim(-top_i * 1.05, top_i * 1.05)
    ax1.set_ylabel('电流 (A)', fontsize=11)
    ax1.grid(alpha=0.3)
    ax1.legend(loc='upper right', fontsize=8)
    ax1.set_title('{}  {}  {} ~ {}'.format(combo, ch_name, fmt_ts(t0), fmt_ts(t1)),
                  fontsize=12, fontweight='bold')

    # ---- 第2行: P + RMS 双轴 ----
    if feats is not None:
        nb = len(feats['p'])
        bt = ts[:nb * C.BIN:C.BIN].astype(np.float64)
        bp, brms = feats['p'], feats['rms']
        ax2.plot(bt, bp, color='#1976D2', lw=0.8, alpha=0.85, label='有功 P (W)')
        ax2.set_ylabel('功率 (W)', fontsize=11, color='#1976D2')
        ax2.tick_params(axis='y', labelcolor='#1976D2')
        ax2r = ax2.twinx()
        ax2r.plot(bt, brms, color='#FF8F00', lw=0.6, alpha=0.7, label='电流 RMS (A)')
        ax2r.set_ylabel('RMS (A)', fontsize=11, color='#FF8F00')
        ax2r.tick_params(axis='y', labelcolor='#FF8F00')
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=8)
    ax2.grid(alpha=0.3)
    for ev in events:
        color = '#2E7D32' if ev['kind'] == 'on' else '#C62828'
        ax2.axvline(ev['t'], color=color, lw=0.8, alpha=0.4, ls='--')

    # ---- 第3行: 事件检测结果 ----
    ax3.set_ylabel('事件', fontsize=11)
    for ev in events:
        color = '#2E7D32' if ev['kind'] == 'on' else '#C62828'
        marker = '^' if ev['kind'] == 'on' else 'v'
        ax3.axvline(ev['t'], color=color, lw=1.2, alpha=0.7)
        ax3.plot(ev['t'], 0.5, marker=marker, color=color, markersize=8,
                 transform=ax3.get_xaxis_transform())
        label = '{:.0f}W'.format(ev['delta_p'])
        ax3.text(ev['t'], 0.85 if ev['kind'] == 'on' else 0.15, label,
                 transform=ax3.get_xaxis_transform(), ha='center',
                 va='top' if ev['kind'] == 'on' else 'bottom',
                 fontsize=6, color=color, fontweight='bold', rotation=90)
    legend_elems = [
        Line2D([0], [0], color='#2E7D32', lw=1.5, marker='^', markersize=6, label='on'),
        Line2D([0], [0], color='#C62828', lw=1.5, marker='v', markersize=6, label='off'),
    ]
    ax3.legend(handles=legend_elems, loc='upper right', fontsize=8)
    ax3.set_ylim(0, 1)
    ax3.set_yticks([])
    ax3.grid(alpha=0.3, axis='x')
    # 刻度间隔自适应: 长片段 60s, 短片段按跨度缩放 (保证至少 3~4 个刻度)
    span = t1 - t0
    tick_s = 60
    for cand in (60, 30, 20, 15, 10, 5, 2, 1):
        if span / cand >= 3:
            tick_s = cand
            break
    ax3.xaxis.set_major_locator(MultipleLocator(tick_s))
    ax3.xaxis.set_major_formatter(FuncFormatter(lambda x, _: fmt_ts(x)))
    ax3.set_xlabel('时间', fontsize=11)

    fig.suptitle('{} | {} | {}  事件数: {}'.format(
        scene, os.path.basename(OUT_PATH_HOLDER[0]) if OUT_PATH_HOLDER else '',
        ch_name, len(events)), fontsize=11, y=0.995)
    fig.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)


OUT_PATH_HOLDER = []


def collect_files(scene=None):
    rows = []
    for sc, dname in SCENE_DIRS.items():
        if scene and sc != scene:
            continue
        d = os.path.join(C.SPLIT_DIR, dname)
        for f in sorted(glob.glob(os.path.join(d, '*.npz'))):
            rows.append((sc, f))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--scene', default=None)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    files = collect_files(args.scene)
    if args.limit:
        files = files[:args.limit]
    print('切分片段数:', len(files), flush=True)

    detail = []
    summary = []
    for k, (scene, f) in enumerate(files, 1):
        combo, ch = parse_name(os.path.basename(f))
        z = np.load(f)
        ts = z['timestamp']
        if ch is None:
            # 兜底: 从 npz 键推断
            vk = [x for x in z.files if x.startswith('MCB') and x.endswith('_V')]
            ch = int(vk[0][3]) if vk else 1
        key_v = 'MCB{}_V'.format(ch)
        key_i = 'MCB{}_I'.format(ch)
        if key_v not in z.files or key_i not in z.files:
            z.close()
            continue
        v, i = z[key_v], z[key_i]
        feats, events = detect_segment(v, i, ts)
        z.close()

        # 绘图 (副标题用文件名)
        OUT_PATH_HOLDER[:] = [f]
        fig_name = '{:03d}_{}_{}_CH{}.png'.format(k, scene, combo, ch)
        fig_path = os.path.join(FIG_DIR, fig_name)
        plot_segment(fig_path, scene, combo, ch, ts, v, i, feats, events)

        summary.append(dict(scene=scene, file=os.path.basename(f), combo=combo, ch=ch,
                            t0=fmt_ts(ts[0]), t1=fmt_ts(ts[-1]), n_events=len(events),
                            figure=fig_name))
        for ev in events:
            detail.append(dict(scene=scene, file=os.path.basename(f), combo=combo, ch=ch,
                               t=fmt_ts(ev['t']), kind=ev['kind'],
                               delta_p=round(ev['delta_p'], 1),
                               delta_rms=round(ev['delta_rms'], 3),
                               pre_p=round(ev['pre_p'], 1), post_p=round(ev['post_p'], 1),
                               pre_rms=round(ev['pre_rms'], 3), post_rms=round(ev['post_rms'], 3)))
        if k % 20 == 0 or k == len(files):
            print('  [{}/{}] 事件 {} | {}'.format(k, len(files), len(events), fig_name), flush=True)

    # 保存明细
    with open(os.path.join(METRIC_DIR, 'split_events_detail.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=['scene', 'file', 'combo', 'ch', 't', 'kind',
                                           'delta_p', 'delta_rms', 'pre_p', 'post_p',
                                           'pre_rms', 'post_rms'])
        w.writeheader()
        for r in detail:
            w.writerow(r)
    with open(os.path.join(METRIC_DIR, 'split_events_summary.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=['scene', 'file', 'combo', 'ch', 't0', 't1',
                                           'n_events', 'figure'])
        w.writeheader()
        for r in summary:
            w.writerow(r)
    n_ev = sum(r['n_events'] for r in summary)
    print('完成: 片段 {} 张图, 验证事件 {} 个'.format(len(summary), n_ev), flush=True)
    print('输出:', OUT_DIR, flush=True)


if __name__ == '__main__':
    main()
