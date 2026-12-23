"""纯阶跃检测可视化。

每个有事件的通道绘制两行：
  第 1 行：功率 P 曲线（0.1s 分箱）+ 事件竖线标注
  第 2 行：电流 RMS 曲线（0.1s 分箱）+ 事件竖线标注

不使用任何 GT 标签，纯看功率/RMS 阶跃与检测结果的吻合度。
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
import matplotlib.dates as mdates

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from nilm_algorithm.multi_load.config import SCENARIOS, CH_NAMES, FS, FIG_DIR
from nilm_algorithm.multi_load.step_detector import StepDetector

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.join(FIG_DIR, 'step_detection')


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


def plot_channel(ax_p, ax_r, t0, t1, ch, bin_data, events):
    """绘制功率和 RMS 两行子图。"""
    bt, bp, brms = bin_data

    # ---- 第 1 行：功率 P ----
    ax_p.plot(bt, bp, color='#1976D2', lw=0.8, alpha=0.9, label='有功 P (W)')
    ax_p.set_ylabel('功率 (W)', fontsize=11, color='#1976D2')
    ax_p.tick_params(axis='y', labelcolor='#1976D2')
    ax_p.grid(alpha=0.3)

    # 事件竖线
    for e in events:
        if e.timestamp < t0 or e.timestamp > t1:
            continue
        color = '#2E7D32' if e.event_type == 'on' else '#C62828'
        ax_p.axvline(e.timestamp, color=color, linewidth=1.2, alpha=0.7, linestyle='--')
        ax_p.text(e.timestamp, 0.95, '{:.0f}W'.format(e.delta_p),
                  transform=ax_p.get_xaxis_transform(),
                  ha='center', va='top', fontsize=6, color=color,
                  fontweight='bold', rotation=90)

    ax_p.set_title('{}  {} ~ {}'.format(
        CH_NAMES.get(ch, 'CH{}'.format(ch)), fmt_ts(t0), fmt_ts(t1)),
        fontsize=12, fontweight='bold')

    # 图例
    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], color='#1976D2', linewidth=1.5, label='功率 P'),
        Line2D([0], [0], color='#2E7D32', linewidth=1.5, linestyle='--', label='on 事件'),
        Line2D([0], [0], color='#C62828', linewidth=1.5, linestyle='--', label='off 事件'),
    ]
    ax_p.legend(handles=legend_elems, loc='upper right', fontsize=8)

    # ---- 第 2 行：电流 RMS ----
    ax_r.plot(bt, brms, color='#FF8F00', lw=0.8, alpha=0.9, label='电流 RMS (A)')
    ax_r.set_ylabel('RMS (A)', fontsize=11, color='#FF8F00')
    ax_r.tick_params(axis='y', labelcolor='#FF8F00')
    ax_r.set_xlabel('时间', fontsize=11)
    ax_r.grid(alpha=0.3)

    # 事件竖线
    for e in events:
        if e.timestamp < t0 or e.timestamp > t1:
            continue
        color = '#2E7D32' if e.event_type == 'on' else '#C62828'
        ax_r.axvline(e.timestamp, color=color, linewidth=1.2, alpha=0.7, linestyle='--')

    ax_r.xaxis.set_major_locator(MultipleLocator(60))
    ax_r.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: datetime.datetime.fromtimestamp(x).strftime('%H:%M:%S'))
    )


def run_scenario(scenario, detector, out_dir):
    """运行单个场景。"""
    name = scenario['name']
    label = scenario['label']

    print('\n' + '=' * 70)
    print('  {}: {}'.format(name, label))
    print('=' * 70)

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
        has_det_chs = set(e.channel for e in events)
        plot_chs = sorted(has_det_chs)
        if not plot_chs:
            continue

        n_ch = len(plot_chs)
        fig, axes = plt.subplots(n_ch * 2, 1, figsize=(16, 3.5 * n_ch),
                                 sharex=True,
                                 gridspec_kw=dict(hspace=0.15))
        if n_ch == 1:
            axes = [axes[0], axes[1]]

        for idx, ch in enumerate(plot_chs):
            ax_p = axes[idx * 2]
            ax_r = axes[idx * 2 + 1]

            key_v = 'MCB{}_V'.format(ch)
            key_i = 'MCB{}_I'.format(ch)
            if key_i not in z:
                ax_p.set_visible(False)
                ax_r.set_visible(False)
                continue

            v = z[key_v]
            i = z[key_i]

            # 分箱 P / RMS
            bt, bp, brms = detector._extract_p_rms(v, i, ts)
            if bt is None:
                ax_p.set_visible(False)
                ax_r.set_visible(False)
                continue

            ch_events = [e for e in events if e.channel == ch]
            plot_channel(ax_p, ax_r, t0, t1, ch, (bt, bp, brms), ch_events)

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

    detector = StepDetector()
    print('纯阶跃检测器已初始化')
    print('  最小功率: {}W  窗口: {}s  不应期: {}s  WBF: {}s'.format(
        detector.min_power,
        detector.window * 0.1,
        detector.refractory * 0.1,
        detector.merge_window * 0.1))

    for scenario in SCENARIOS:
        run_scenario(scenario, detector, OUT_DIR)

    print('\n' + '=' * 70)
    print('全部完成！图像保存到: {}'.format(OUT_DIR))
    print('=' * 70)


if __name__ == '__main__':
    main()
