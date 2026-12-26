"""事件检测可视化 Pipeline V5。

使用 V5 两阶段检测器，每个通道绘制三行子图：
  第 1 行：原始电流波形（0.02s min/max 包络）
  第 2 行：功率 P + 电流 RMS 双轴曲线（0.1s 分箱）
  第 3 行：事件检测结果（on=绿色竖线，off=红色竖线，标注 ΔP）

输出图像保存到 multi_load/outputs/figures/event_detection_v5/
"""
import os
import sys
import glob
import datetime
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from nilm_algorithm.multi_load.config import (
    SCENARIOS, CH_NAMES, FS, BIN, EVAL_POWER_FILTER, EVAL_TOL_S, FIG_DIR,
)
from nilm_algorithm.multi_load.event_detector_v5 import (
    MultiLoadEventDetector,
    parse_ground_truth,
    filter_gt_by_power,
    build_gt_windows,
)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.join(FIG_DIR, 'event_detection_v5')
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


def compute_bin_features(v, i, ts, detector):
    """提取 0.1s 分箱 P / RMS。"""
    feat = detector._extract_features(v, i, ts)
    if feat is None:
        return None, None, None
    return feat.t, feat.p, feat.rms


def plot_channel(ax1, ax2, ax3, t0, t1, ch, env, bin_data, events, gt_wins):
    """绘制单通道的三行子图。

    ax1: 原始电流包络
    ax2: 功率 P (左轴) + 电流 RMS (右轴)
    ax3: 事件检测结果
    """
    # ---- 第 1 行：原始电流波形 ----
    et, elo, ehi = env
    top_i, lo_d, hi_d = despeckle(elo, ehi)

    ax1.fill_between(et, lo_d, hi_d, color='C0', alpha=0.35, lw=0,
                     step='mid', label='电流 min/max 包络 (0.02s)')
    ax1.set_ylim(-top_i * 1.05, top_i * 1.05)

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

    # ---- 第 2 行：功率 P + RMS 双轴 ----
    if bin_data is not None:
        bt, bp, brms = bin_data
        # 功率曲线（左轴）
        ax2.plot(bt, bp, color='#1976D2', lw=0.8, alpha=0.85, label='有功 P (W)')
        ax2.set_ylabel('功率 (W)', fontsize=11, color='#1976D2')
        ax2.tick_params(axis='y', labelcolor='#1976D2')

        # RMS 曲线（右轴）
        ax2r = ax2.twinx()
        ax2r.plot(bt, brms, color='#FF8F00', lw=0.6, alpha=0.7, label='电流 RMS (A)')
        ax2r.set_ylabel('RMS (A)', fontsize=11, color='#FF8F00')
        ax2r.tick_params(axis='y', labelcolor='#FF8F00')

        # GT 窗口背景
        for t_on, t_off, device in gt_wins:
            if t_off < t0 or t_on > t1:
                continue
            ax2.axvspan(max(t_on, t0), min(t_off, t1),
                        color='green', alpha=0.08, zorder=0)

        # 合并图例
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=8)

    ax2.grid(alpha=0.3)

    # ---- 第 3 行：事件检测结果 ----
    ax3.set_ylabel('事件', fontsize=11)

    # GT 窗口背景 + 负载名
    for t_on, t_off, device in gt_wins:
        if t_off < t0 or t_on > t1:
            continue
        ax3.axvspan(max(t_on, t0), min(t_off, t1),
                    color='green', alpha=0.08, zorder=0)
        mid_t = (max(t_on, t0) + min(t_off, t1)) / 2
        ax3.text(mid_t, 0.95, device, transform=ax3.get_xaxis_transform(),
                 ha='center', va='top', fontsize=7, color='green', alpha=0.8)

    # 检测事件竖线
    for e in events:
        if e.timestamp < t0 or e.timestamp > t1:
            continue
        if e.event_type == 'on':
            color = '#2E7D32'
            marker = '^'
        else:
            color = '#C62828'
            marker = 'v'

        # 在第2行也画竖线（便于对照功率变化）
        ax2.axvline(e.timestamp, color=color, linewidth=0.8, alpha=0.4, linestyle='--')

        ax3.axvline(e.timestamp, color=color, linewidth=1.2, alpha=0.7)
        ax3.plot(e.timestamp, 0.5, marker=marker, color=color, markersize=8,
                 transform=ax3.get_xaxis_transform())

        label_text = '{:.0f}W'.format(e.delta_p)
        ax3.text(e.timestamp, 0.85 if e.event_type == 'on' else 0.15,
                 label_text, transform=ax3.get_xaxis_transform(),
                 ha='center', va='top' if e.event_type == 'on' else 'bottom',
                 fontsize=6, color=color, fontweight='bold', rotation=90)

    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], color='#2E7D32', linewidth=1.5, marker='^',
               markersize=6, label='开启 (on)'),
        Line2D([0], [0], color='#C62828', linewidth=1.5, marker='v',
               markersize=6, label='关断 (off)'),
    ]
    ax3.legend(handles=legend_elems, loc='upper right', fontsize=8)

    ax3.set_ylim(0, 1)
    ax3.set_yticks([])
    ax3.grid(alpha=0.3, axis='x')
    ax3.xaxis.set_major_locator(MultipleLocator(60))
    ax3.xaxis.set_major_formatter(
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

    gt_events = parse_ground_truth(scenario['csv'], scenario['date'], scenario['format'])
    gt_filtered = filter_gt_by_power(gt_events, EVAL_POWER_FILTER)
    gt_windows = build_gt_windows(gt_filtered, EVAL_POWER_FILTER)
    print('  GT 事件: {} (过滤后 >= {}W: {})'.format(
        len(gt_events), EVAL_POWER_FILTER, len(gt_filtered)))

    npz_files = find_npz_files(scenario['dirs'])
    if not npz_files:
        print('  [跳过] 未找到 npz 文件')
        return
    print('  数据文件: {} 个'.format(len(npz_files)))

    scenario_out = os.path.join(out_dir, name)
    os.makedirs(scenario_out, exist_ok=True)

    for fi, fp in enumerate(npz_files, 1):
        z = np.load(fp)
        ts = z['timestamp']
        t0 = float(ts[0])
        t1 = float(ts[-1])

        print('  [{}/{}] {} ({}) ...'.format(
            fi, len(npz_files), os.path.basename(fp), fmt_ts(t0)))

        events = detector.detect_from_npz(fp)

        # 确定要绘制的通道
        has_gt_chs = set()
        for e in gt_filtered:
            if t0 - EVAL_TOL_S <= e.timestamp <= t1 + EVAL_TOL_S:
                has_gt_chs.add(e.channel)
        has_det_chs = set(e.channel for e in events)
        plot_chs = sorted(has_gt_chs | has_det_chs)
        if not plot_chs:
            continue

        n_ch = len(plot_chs)
        fig, axes = plt.subplots(n_ch * 3, 1, figsize=(16, 4.5 * n_ch),
                                 sharex=True,
                                 gridspec_kw=dict(hspace=0.12))
        if n_ch == 1:
            axes = [axes[0], axes[1], axes[2]]

        for idx, ch in enumerate(plot_chs):
            ax1 = axes[idx * 3]
            ax2 = axes[idx * 3 + 1]
            ax3 = axes[idx * 3 + 2]

            key_v = 'MCB{}_V'.format(ch)
            key_i = 'MCB{}_I'.format(ch)
            if key_i not in z:
                for ax in (ax1, ax2, ax3):
                    ax.set_visible(False)
                continue

            v = z[key_v]
            i = z[key_i]

            # 包络
            env = compute_envelope(ts, i)

            # 分箱 P / RMS
            bin_data = compute_bin_features(v, i, ts, detector)

            # 事件
            ch_events = [e for e in events if e.channel == ch]
            ch_gt_wins = gt_windows.get(ch, [])

            plot_channel(ax1, ax2, ax3, t0, t1, ch, env, bin_data, ch_events, ch_gt_wins)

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

    print('  场景 {} 完成'.format(name))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    detector = MultiLoadEventDetector()
    print('V5 事件检测可视化')
    print('  最小功率: {}W'.format(detector.min_power))

    for scenario in SCENARIOS:
        run_scenario(scenario, detector, OUT_DIR)

    print('\n' + '=' * 70)
    print('全部完成！图像保存到: {}'.format(OUT_DIR))
    print('=' * 70)


if __name__ == '__main__':
    main()
