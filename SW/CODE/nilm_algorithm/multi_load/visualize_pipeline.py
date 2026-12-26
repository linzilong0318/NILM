"""Pipeline 可视化：每个有事件的通道绘制 4 行子图。

  第 1 行：原始电流波形（0.02s min/max 包络）
  第 2 行：功率 P + 电流 RMS 双轴曲线（0.1s 分箱）
  第 3 行：事件检测结果（on=绿色竖线，off=红色竖线，标注 ΔP 和识别设备名）
  第 4 行：活跃负荷甘特图（每个负载一条横条，标注设备名和功率）
"""
import os
import sys
import glob
import datetime

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from nilm_algorithm.multi_load.config import (
    SCENARIOS, CH_NAMES, FS, FIG_DIR, LABELS, LABEL2ID,
)
from nilm_algorithm.multi_load.nilm_pipeline import NILMPipeline
from nilm_algorithm.multi_load.step_detector import StepDetector

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.join(FIG_DIR, 'pipeline_visualization')
ENV_S = 0.02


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
    b = int(FS * bin_s)
    n = len(ts) // b
    if n == 0:
        return ts, i_raw, i_raw
    ib = i_raw[:n * b].reshape(n, b)
    tb = ts[:n * b].reshape(n, b).mean(axis=1)
    return tb, ib.min(axis=1), ib.max(axis=1)


def despeckle(bmin, bmax, ratio=3.0, add=0.05):
    peak = np.maximum(bmax, -bmin)
    pad = np.pad(peak, 5, mode='edge')
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 11), axis=1)
    thr = med * ratio + add
    bmax_d = np.where(bmax > thr, med, bmax)
    bmin_d = np.where(-bmin > thr, -med, bmin)
    top = max(float(np.percentile(np.maximum(bmax_d, -bmin_d), 99.9)) * 1.05, 0.05)
    return top, bmin_d, bmax_d


# 20 类负载颜色（tab20 色板）
LABEL_COLORS = {}
cmap = plt.cm.tab20
for i, label in enumerate(LABELS):
    LABEL_COLORS[label] = cmap(i / max(len(LABELS), 1))


def plot_channel_4rows(ax1, ax2, ax3, ax4, t0, t1, ch, env, bin_data,
                       events, load_intervals):
    """绘制单通道的 4 行子图。"""
    # ── 第 1 行：原始电流波形 ──
    et, elo, ehi = env
    # 降采样：最多保留 5000 个点
    n_pts = len(et)
    if n_pts > 5000:
        step = n_pts // 5000
        et = et[::step]
        elo = elo[::step]
        ehi = ehi[::step]
    top_i, lo_d, hi_d = despeckle(elo, ehi)
    ax1.fill_between(et, lo_d, hi_d, color='C0', alpha=0.35, lw=0,
                     step='mid', label='电流 min/max (0.02s)')
    ax1.set_ylim(-top_i * 1.05, top_i * 1.05)
    ax1.set_ylabel('电流 (A)', fontsize=10)
    ax1.grid(alpha=0.3)
    ax1.legend(loc='upper right', fontsize=7)
    ax1.set_title('{}  {} ~ {}'.format(
        CH_NAMES.get(ch, 'CH{}'.format(ch)), fmt_ts(t0), fmt_ts(t1)),
        fontsize=11, fontweight='bold')

    # ── 第 2 行：功率 P + RMS 双轴 ──
    if bin_data is not None:
        bt, bp, brms = bin_data
        # 降采样
        n_pts2 = len(bt)
        if n_pts2 > 5000:
            step2 = n_pts2 // 5000
            bt = bt[::step2]
            bp = bp[::step2]
            brms = brms[::step2]
        ax2.plot(bt, bp, color='#1976D2', lw=0.7, alpha=0.9)
        ax2.set_ylabel('功率 (W)', fontsize=10, color='#1976D2')
        ax2.tick_params(axis='y', labelcolor='#1976D2')
        ax2r = ax2.twinx()
        ax2r.plot(bt, brms, color='#FF8F00', lw=0.5, alpha=0.6)
        ax2r.set_ylabel('RMS (A)', fontsize=10, color='#FF8F00')
        ax2r.tick_params(axis='y', labelcolor='#FF8F00')
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2r.get_legend_handles_labels()
        legend_items = [
            Line2D([0], [0], color='#1976D2', lw=1.5, label='功率 P'),
            Line2D([0], [0], color='#FF8F00', lw=1.5, label='RMS'),
        ]
        ax2.legend(handles=legend_items, loc='upper right', fontsize=7)
    ax2.grid(alpha=0.3)

    # 事件竖线（也在功率图上标注）
    for ev in events:
        if ev['timestamp'] < t0 or ev['timestamp'] > t1:
            continue
        color = '#2E7D32' if ev['type'] == 'on' else '#C62828'
        ax2.axvline(ev['timestamp'], color=color, linewidth=0.8, alpha=0.4, linestyle='--')

    # ── 第 3 行：事件检测结果 ──
    ax3.set_ylabel('事件', fontsize=10)
    for ev in events:
        if ev['timestamp'] < t0 or ev['timestamp'] > t1:
            continue
        color = '#2E7D32' if ev['type'] == 'on' else '#C62828'
        marker = '^' if ev['type'] == 'on' else 'v'
        ax3.axvline(ev['timestamp'], color=color, linewidth=1.0, alpha=0.7)
        ax3.plot(ev['timestamp'], 0.5, marker=marker, color=color, markersize=7,
                 transform=ax3.get_xaxis_transform())
        # 标注：设备名 + ΔP
        label_text = '{}\n{:.0f}W'.format(ev.get('device', '?')[:6], ev['delta_p'])
        y_pos = 0.82 if ev['type'] == 'on' else 0.18
        ax3.text(ev['timestamp'], y_pos, label_text,
                 transform=ax3.get_xaxis_transform(),
                 ha='center', va='top' if ev['type'] == 'on' else 'bottom',
                 fontsize=5, color=color, fontweight='bold', rotation=90)

    legend_items = [
        Line2D([0], [0], color='#2E7D32', marker='^', markersize=5, lw=1, label='on'),
        Line2D([0], [0], color='#C62828', marker='v', markersize=5, lw=1, label='off'),
    ]
    ax3.legend(handles=legend_items, loc='upper right', fontsize=7)
    ax3.set_ylim(0, 1)
    ax3.set_yticks([])
    ax3.grid(alpha=0.3, axis='x')

    # ── 第 4 行：活跃负荷甘特图 ──
    ax4.set_ylabel('负荷', fontsize=10)
    ax4.set_xlabel('时间', fontsize=10)

    # 收集本通道的活跃负载区间
    ch_intervals = [li for li in load_intervals if li['channel'] == ch]
    # 按设备名分组，每个设备一行
    devices = []
    for li in ch_intervals:
        if li['device'] not in devices:
            devices.append(li['device'])

    for row_idx, dev in enumerate(devices):
        y = len(devices) - 1 - row_idx  # 从上往下
        dev_intervals = [li for li in ch_intervals if li['device'] == dev]
        color = LABEL_COLORS.get(dev, '#888888')
        for li in dev_intervals:
            x_start = max(li['on_time'], t0)
            x_end = min(li['off_time'], t1)
            if x_end <= x_start:
                continue
            width = x_end - x_start
            ax4.barh(y, width, left=x_start, height=0.6,
                     color=color, alpha=0.7, edgecolor='white', linewidth=0.5)
            # 标注功率
            mid = (x_start + x_end) / 2
            if width > 30:  # 够宽才标注
                ax4.text(mid, y, '{:.0f}W'.format(li['power']),
                         ha='center', va='center', fontsize=5, color='white',
                         fontweight='bold')

    ax4.set_yticks(range(len(devices)))
    ax4.set_yticklabels(devices[::-1], fontsize=7)
    ax4.set_ylim(-0.5, len(devices) - 0.5)
    ax4.grid(alpha=0.3, axis='x')

    # x 轴格式
    ax4.xaxis.set_major_locator(MultipleLocator(60))
    ax4.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: datetime.datetime.fromtimestamp(x).strftime('%H:%M:%S'))
    )


def run_scenario(scenario, pipeline, out_dir):
    """运行单个场景的可视化。"""
    name = scenario['name']
    label = scenario['label']

    print('\n' + '=' * 70)
    print('  {}: {}'.format(name, label))
    print('=' * 70)

    npz_files = find_npz_files(scenario['dirs'])
    if not npz_files:
        return
    print('  数据文件: {} 个'.format(len(npz_files)))

    scenario_out = os.path.join(out_dir, name)
    os.makedirs(scenario_out, exist_ok=True)

    # 重置 pipeline 状态
    pipeline.state_manager = type(pipeline.state_manager)()

    all_events = []
    all_intervals = []

    for fi, fp in enumerate(npz_files, 1):
        z = np.load(fp)
        ts = z['timestamp']
        t0 = float(ts[0])
        t1 = float(ts[-1])

        print('  [{}/{}] {} ...'.format(fi, len(npz_files), fmt_ts(t0)), end=' ')

        # 处理文件
        results = pipeline.process_npz(fp)
        all_events.extend(results)

        # 确定有事件的通道
        has_chs = set(r['channel'] for r in results)
        if not has_chs:
            print('无事件')
            z.close()
            continue

        # 从 state_manager 获取活跃负载区间（本文件时段内）
        event_history = pipeline.state_manager.event_history
        # 构建 load intervals
        for ev in event_history:
            if ev['type'] == 'on' and t0 <= ev['timestamp'] <= t1 + 300:
                off_ev = None
                for ev2 in event_history:
                    if (ev2['type'] == 'off' and
                        ev2['channel'] == ev['channel'] and
                        ev2.get('event_id', 0) > ev['event_id'] and
                        ev2.get('on_time', 0) == ev['timestamp']):
                        off_ev = ev2
                        break
                off_time = off_ev['timestamp'] if off_ev else ev['timestamp'] + 600
                all_intervals.append({
                    'channel': ev['channel'],
                    'device': ev['device'],
                    'on_time': ev['timestamp'],
                    'off_time': off_time,
                    'power': abs(ev['delta_p']),
                })

        plot_chs = sorted(has_chs)
        # 限制每张图最多 4 个通道（避免图像过大）
        if len(plot_chs) > 4:
            plot_chs = plot_chs[:4]
        n_ch = len(plot_chs)

        # 创建 4 行 x n_ch 列的子图
        fig, axes = plt.subplots(n_ch * 4, 1, figsize=(16, 3.0 * n_ch),
                                 sharex=True,
                                 gridspec_kw=dict(hspace=0.12))
        if n_ch == 1:
            axes = [axes[0], axes[1], axes[2], axes[3]]

        for idx, ch in enumerate(plot_chs):
            ax1 = axes[idx * 4]
            ax2 = axes[idx * 4 + 1]
            ax3 = axes[idx * 4 + 2]
            ax4 = axes[idx * 4 + 3]

            key_i = 'MCB{}_I'.format(ch)
            if key_i not in z:
                for ax in (ax1, ax2, ax3, ax4):
                    ax.set_visible(False)
                continue

            v = z[key_i.replace('_I', '_V')]
            i = z[key_i]

            # 包络
            env = compute_envelope(ts, i)
            # 分箱
            bt, bp, brms = pipeline.detector._extract_p_rms(v, i, ts)
            bin_data = (bt, bp, brms) if bt is not None else None

            # 本通道事件
            ch_events = [r for r in results if r['channel'] == ch]

            # 本通道活跃区间
            ch_intervals = [li for li in all_intervals if li['channel'] == ch
                           and li['off_time'] >= t0 and li['on_time'] <= t1]

            plot_channel_4rows(ax1, ax2, ax3, ax4, t0, t1, ch, env, bin_data,
                              ch_events, ch_intervals)

        axes[-1].set_xlabel('时间', fontsize=10)
        fig.suptitle(
            '{} - {}  事件: {}'.format(
                name, fmt_ts(t0), len(results)),
            fontsize=12, fontweight='bold', y=0.99)

        out_path = os.path.join(
            scenario_out,
            '{:02d}_{}.png'.format(fi, fmt_ts(t0).replace(':', '')))
        fig.savefig(out_path, dpi=100)
        plt.close(fig)
        print('保存 {} 事件:{}'.format(os.path.basename(out_path), len(results)))

        z.close()

    print('  场景 {} 完成'.format(name))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print('Pipeline 可视化')
    pipeline = NILMPipeline()
    print('Pipeline 初始化完成\n')

    for scenario in SCENARIOS:
        run_scenario(scenario, pipeline, OUT_DIR)

    print('\n' + '=' * 70)
    print('全部完成！图像保存到: {}'.format(OUT_DIR))
    print('=' * 70)


if __name__ == '__main__':
    main()
