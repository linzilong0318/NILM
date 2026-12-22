"""可视化: 每条数据流的 4 合 1 图.

子图: 原始电流波形 / 电流RMS与功率波形 / 事件检测结果 / 识别结果.
中文字体修复: SimHei / Microsoft YaHei.
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import datetime
import config as C

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_stream(out_path, rec):
    """rec: dict(name, t, i, rms, p, events, recognitions, scene).

    events: [{t, kind, delta_p, matched}]  recognitions: [{t, label, dist}]
    """
    name = rec['name']
    t = rec['t']
    i = rec.get('i')
    rms = rec.get('rms')
    p = rec.get('p')
    events = rec.get('events', [])
    recs = rec.get('recognitions', [])
    if len(t) < 2:
        return False
    # 统一裁剪所有序列到相同长度
    n = len(t)
    if i is not None:
        n = min(n, len(i))
    if rms is not None:
        n = min(n, len(rms))
    if p is not None:
        n = min(n, len(p))
    t = np.asarray(t)[:n]
    i = np.asarray(i)[:n] if i is not None else np.zeros(n)
    rms = np.asarray(rms)[:n] if rms is not None else None
    p = np.asarray(p)[:n] if p is not None else None
    td = [datetime.datetime.fromtimestamp(float(x)) for x in t]
    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True,
                             gridspec_kw=dict(height_ratios=[2, 2, 2, 1.2]))
    # 原始电流 (降采样到 <=8000 点)
    step = max(1, n // 8000)
    axes[0].plot(td[::step], i[::step], lw=0.35, color='#377eb8')
    axes[0].set_ylabel('电流 (A)')
    axes[0].set_title(f'{name} — 原始电流波形')
    axes[0].grid(alpha=0.25)
    # RMS + P
    ax2 = axes[1]
    if rms is not None and len(rms) == len(t):
        ax2.plot(td, rms, lw=1.0, color='#ff7f00', label='电流 RMS (A)')
        ax2.set_ylabel('RMS (A)', color='#ff7f00')
    ax2b = ax2.twinx()
    if p is not None and len(p) == len(t):
        ax2b.plot(td, p, lw=0.9, color='#4daf4a', label='总功率 P (W)')
        ax2b.set_ylabel('P (W)', color='#4daf4a')
    ax2.set_title('电流 RMS / 功率波形')
    ax2.grid(alpha=0.25)
    # 事件检测
    axes[2].plot(td, p if p is not None else np.zeros(len(t)), lw=0.8, color='#666666')
    for ev in events:
        xe = datetime.datetime.fromtimestamp(float(ev['t']))
        c = '#d62728' if ev.get('matched') else '#ff7f0e'
        axes[2].axvline(xe, color=c, lw=1.2, alpha=0.85)
        axes[2].text(xe, axes[2].get_ylim()[1] * 0.92,
                     f"{ev.get('kind', '?')}\n{ev.get('delta_p', 0):.0f}W",
                     fontsize=7, color=c, rotation=0)
    axes[2].set_ylabel('事件检测')
    axes[2].set_title(f'事件检测结果 (红=匹配真值, 橙=未匹配, 共 {len(events)} 个)')
    axes[2].grid(alpha=0.25)
    # 识别结果 (表格)
    ax4 = axes[3]
    ax4.axis('off')
    txt = '识别结果:\n'
    if recs:
        for r in recs[-12:]:
            ts = datetime.datetime.fromtimestamp(float(r['t'])).strftime('%H:%M:%S')
            txt += f"  {ts}  {r['label']}  (d={r.get('dist', 0):.2f})\n"
    else:
        txt += '  (无识别结果)'
    ax4.text(0.01, 0.98, txt, va='top', ha='left', fontsize=9,
             transform=ax4.transAxes)
    ax4.set_title('负荷识别结果')
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    plt.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    return True
