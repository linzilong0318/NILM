"""事件检测可视化 Pipeline。

在 5 个多负载场景上运行 V3 事件检测器，逐文件逐通道绘制：
  第 1 行：原始电流波形（0.02s min/max 包络）
  第 2 行：事件检测结果（on=绿色竖线，off=红色竖线，标注 ΔP）

输出图像保存到 multi_load/outputs/figures/event_detection/
"""
import os
import sys
import glob
import datetime
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
import matplotlib.dates as mdates

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from nilm_algorithm.multi_load.config import (
    SCENARIOS, CH_NAMES, FS, EVAL_POWER_FILTER, EVAL_TOL_S,
    FIG_DIR,
)
from nilm_algorithm.multi_load.event_detector import (
    MultiLoadEventDetector,
    parse_ground_truth,
    filter_gt_by_power,
    build_gt_windows,
)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.join(FIG_DIR, 'event_detection')
ENV_S = 0.02  # 原始波形包络分箱宽度 (s)


def find_npz_files(dirs):
    files = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for p in sorted(glob.glob(os.path.join(d, '*.npz'))):
            files.append(p)
    return files


def fmt_ts(ts):
    return datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')


def compute_envelope(ts, i_raw, bin_s=ENV_S):
    """计算 0.02s min/max 包络。"""
    b = int(FS * bin_s)
    n = len(ts) // b
    if n == 0:
        return ts, i_raw, i_raw
    ib = i_raw[:n * b].reshape(n, b)
    tb = ts[:n * b].reshape(n, b).mean(axis=1)
    return tb, ib.min(axis=1), ib.max(axis=1)


def despeckle(bmin, bmax, ratio=3.0, add=0.05):
    """剔除孤立尖峰。"""
    peak = np.maximum(bmax, -bmin)
    pad = np.pad(peak, 5, mode='edge')
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 11), axis=1)
    thr = med * ratio + add
    bmax_d = np.where(bmax > thr, med, bmax)
    bmin_d = np.where(-bmin > thr, -med, bmin)
    top = max(float(np.percentile(np.maximum(bmax_d, -bmin_d), 99.9)) * 1.05, 0.05)
    return top, bmin_d, bmax_d


def plot_channel(ax1, ax2, t0, t1, ch, env, events, gt_wins):
    """绘制单通道的两行子图。

    ax1: 原始电流包络
    ax2: 事件检测结果（竖线 + 标注）
    """
    et, elo, ehi = env
    top_i, lo_d, hi_d = despeckle(elo, ehi)

    # ---- 第 1 行：原始电流波形 ----
    ax1.fill_between(et, lo_d, hi_d, color='C0', alpha=0.35, lw=0,
                     step='mid', label='电流 min/max 包络 (0.02s)')
    ax1.set_ylim(-top_i * 1.05, top_i * 1.05)

    # GT 窗口背景
    for t_on, t_off, device in gt_wins:
        if t_off < t0 or t_on > t1:
            continue
        ax1.axvspan(max(t_on, t0), min(t_off, t1),
                    color='green', alpha=0.08, zorder=0)

    ax1.set_ylabel('电流 (A)', fontsize=11)
    ax1.grid(alpha=0.3)
    ax1.legend(loc='upper right', fontsize=8)
    ax1.set_title(
        '{}  {} ~ {}'.format(
            CH_NAMES.get(ch, 'CH{}'.format(ch)),
            fmt_ts(t0), fmt_ts(t1)
        ),
        fontsize=12, fontweight='bold'
    )

    # ---- 第 2 行：事件检测结果 ----
    # 功率曲线（右轴，用于参考）
    ax2.set_ylabel('事件', fontsize=11)

    # 绘制 GT 窗口背景
    for t_on, t_off, device in gt_wins:
        if t_off < t0 or t_on > t1:
            continue
        ax2.axvspan(max(t_on, t0), min(t_off, t1),
                    color='green', alpha=0.08, zorder=0)
        # 标注 GT 负载名
        mid_t = (max(t_on, t0) + min(t_off, t1)) / 2
        ax2.text(mid_t, 0.95, device, transform=ax2.get_xaxis_transform(),
                 ha='center', va='top', fontsize=7, color='green', alpha=0.8)

    # 绘制检测到的事件
    for e in events:
        if e.timestamp < t0 or e.timestamp > t1:
            continue
        if e.event_type == 'on':
            color = '#2E7D32'  # 绿色
            marker = '^'
        else:
            color = '#C62828'  # 红色
            marker = 'v'

        ax2.axvline(e.timestamp, color=color, linewidth=1.2, alpha=0.7)
        ax2.plot(e.timestamp, 0.5, marker=marker, color=color, markersize=8,
                 transform=ax2.get_xaxis_transform())

        # 标注 ΔP
        label_text = '{:.0f}W'.format(e.delta_p)
        ax2.text(e.timestamp, 0.85 if e.event_type == 'on' else 0.15,
                 label_text, transform=ax2.get_xaxis_transform(),
                 ha='center', va='top' if e.event_type == 'on' else 'bottom',
                 fontsize=6, color=color, fontweight='bold',
                 rotation=90)

    # 图例
    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], color='#2E7D32', linewidth=1.5, marker='^',
               markersize=6, label='开启事件 (on)'),
        Line2D([0], [0], color='#C62828', linewidth=1.5, marker='v',
               markersize=6, label='关断事件 (off)'),
    ]
    ax2.legend(handles=legend_elems, loc='upper right', fontsize=8)

    ax2.set_ylim(0, 1)
    ax2.set_yticks([])
    ax2.grid(alpha=0.3, axis='x')
    ax2.xaxis.set_major_locator(MultipleLocator(60))
    ax2.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: datetime.datetime.fromtimestamp(x).strftime('%H:%M:%S'))
    )


def run_scenario(scenario, detector, out_dir):
    """运行单个场景的可视化。"""
    name = scenario['name']
    label = scenario['label']

    print('\n' + '=' * 70)
    print('  {}: {}'.format(name, label))
    print('=' * 70)

    if not os.path.exists(scenario['csv']):
        print('  [跳过] CSV 不存在')
        return

    # 解析 GT
    gt_events = parse_ground_truth(scenario['csv'], scenario['date'], scenario['format'])
    gt_filtered = filter_gt_by_power(gt_events, EVAL_POWER_FILTER)
    gt_windows = build_gt_windows(gt_filtered, EVAL_POWER_FILTER)
    print('  GT 事件: {} (过滤后 >= {}W: {})'.format(
        len(gt_events), EVAL_POWER_FILTER, len(gt_filtered)))

    # 查找 npz 文件
    npz_files = find_npz_files(scenario['dirs'])
    if not npz_files:
        print('  [跳过] 未找到 npz 文件')
        return
    print('  数据文件: {} 个'.format(len(npz_files)))

    # 逐文件检测+绘图
    scenario_out = os.path.join(out_dir, name)
    os.makedirs(scenario_out, exist_ok=True)

    for fi, fp in enumerate(npz_files, 1):
        z = np.load(fp)
        ts = z['timestamp']
        t0 = float(ts[0])
        t1 = float(ts[-1])

        print('  [{}/{}] {} ({}) ...'.format(
            fi, len(npz_files), os.path.basename(fp), fmt_ts(t0)))

        # 检测事件
        events = detector.detect_from_npz(fp)

        # 绘制有事件或有 GT 的通道
        has_gt_chs = set()
        for e in gt_filtered:
            if t0 - EVAL_TOL_S <= e.timestamp <= t1 + EVAL_TOL_S:
                has_gt_chs.add(e.channel)

        has_det_chs = set(e.channel for e in events)

        plot_chs = sorted(has_gt_chs | has_det_chs)
        if not plot_chs:
            continue

        # 创建子图
        n_ch = len(plot_chs)
        fig, axes = plt.subplots(n_ch * 2, 1, figsize=(16, 4 * n_ch),
                                 sharex=True,
                                 gridspec_kw=dict(hspace=0.15))
        if n_ch == 1:
            axes = [axes[0], axes[1]]

        for idx, ch in enumerate(plot_chs):
            ax1 = axes[idx * 2]
            ax2 = axes[idx * 2 + 1]

            key_v = 'MCB{}_V'.format(ch)
            key_i = 'MCB{}_I'.format(ch)
            if key_i not in z:
                ax1.set_visible(False)
                ax2.set_visible(False)
                continue

            i_raw = z[key_i]
            env = compute_envelope(ts, i_raw)
            ch_events = [e for e in events if e.channel == ch]
            ch_gt_wins = gt_windows.get(ch, [])

            plot_channel(ax1, ax2, t0, t1, ch, env, ch_events, ch_gt_wins)

        # 底部 x 轴标签
        axes[-1].set_xlabel('时间', fontsize=11)

        fig.suptitle(
            '{} - {}  {}  事件数: {}'.format(
                name, fmt_ts(t0), os.path.basename(fp)[:40], len(events)
            ),
            fontsize=13, fontweight='bold', y=0.98
        )

        out_path = os.path.join(
            scenario_out,
            '{:02d}_{}.png'.format(fi, fmt_ts(t0).replace(':', ''))
        )
        fig.savefig(out_path, dpi=120, bbox_inches='tight')
        plt.close(fig)
        print('    保存: {}  事件: {}'.format(os.path.basename(out_path), len(events)))

        del z

    # 场景汇总
    print('  场景 {} 完成，图像保存到: {}'.format(name, scenario_out))


def main():
    """主流程。"""
    os.makedirs(OUT_DIR, exist_ok=True)

    detector = MultiLoadEventDetector()
    print('多负载事件检测器 (V3) 已初始化')
    print('  GLRT阈值: {}σ  功率阈值: {}W  循环抑制: {}'.format(
        detector.glrt_threshold, detector.power_threshold,
        '开启(min_repeats={})'.format(detector.cycling_min_repeats)))

    all_results = []

    for scenario in SCENARIOS:
        run_scenario(scenario, detector, OUT_DIR)

    print('\n' + '=' * 70)
    print('全部场景完成！图像保存到: {}'.format(OUT_DIR))
    print('=' * 70)


if __name__ == '__main__':
    main()
