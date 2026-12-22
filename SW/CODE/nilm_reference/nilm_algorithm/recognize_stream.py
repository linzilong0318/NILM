"""流式推理：将完整信号按2s窗口/1s步长逐步输入，
每个窗口先做负载接入检测，有负载时才送入模型识别。

每个负载生成一张图（3行子图）：
  第1行：原始电流信号波形 + 稳态段标注 + 负载接入检测结果
  第2行：4个模型的 Top-1 概率时序曲线（无负载窗口概率为0）
  第3行：识别标签时序色带（无负载段灰色，有负载段对应类别颜色）
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

from feature_extraction import steady_state, fft_features, vi_trajectory
from feature_extraction.steady_state import find_steady_segment
from models import LGBMClassifier, CNN1DClassifier, CNN2DClassifier
from load_detection import estimate_background_rms, detect_load_presence

# 流式窗口参数
WIN_S = 2.0
STEP_S = 1.0

# "无负载"标签ID（不参与20类，用-1表示）
NO_LOAD_ID = -1
NO_LOAD_LABEL = '无负载'


def load_signal(filepath, channel):
    z = np.load(filepath)
    v = z[f'MCB{channel}_V'].astype(np.float64)
    i = z[f'MCB{channel}_I'].astype(np.float64)
    z.close()
    return v, i


def extract_window_features(v_win, i_win, fs=FS, f0=F0):
    """对一个窗口的 (v, i) 提取三路特征。"""
    power = steady_state.extract_power_features(v_win, i_win, fs=fs, f0=f0)
    fft_feat = fft_features.extract_fft_features(i_win, fs=fs, f0=f0)
    vi_stats = vi_trajectory.vi_trajectory_stats(v_win, i_win)
    trad_feat = {**power, **fft_feat, **vi_stats}
    waveform = steady_state.extract_steady_waveform(v_win, i_win, fs=fs, f0=f0)
    vi_img = vi_trajectory.vi_trajectory_image(v_win, i_win)
    return trad_feat, waveform, vi_img


def run_window_inference(models, selected_features, trad_feat, waveform, vi_img):
    """对单窗口推理，返回4个模型的概率向量。"""
    X_trad = np.array([[trad_feat[k] for k in selected_features]])
    proba_lgbm = models['lgbm'].predict_proba(X_trad)[0]

    X_wave = waveform.reshape(1, -1)
    proba_cnn1d = models['cnn1d'].predict_proba(X_wave)[0]

    X_img = vi_img[np.newaxis, ...]
    proba_cnn2d = models['cnn2d'].predict_proba(X_img)[0]

    w = FUSION_WEIGHTS
    w_sum = w['lgbm'] + w['cnn1d'] + w['cnn2d']
    proba_fused = (w['lgbm'] * proba_lgbm +
                   w['cnn1d'] * proba_cnn1d +
                   w['cnn2d'] * proba_cnn2d) / w_sum

    return {
        'lgbm': proba_lgbm,
        'cnn1d': proba_cnn1d,
        'cnn2d': proba_cnn2d,
        'fused': proba_fused,
    }


def plot_stream_recognition(load_name, true_label, i_signal, fs,
                            time_axis, proba_series, pred_series,
                            active_flags, bg_rms, save_path):
    """绘制3行子图：
    第1行：原始电流信号 + 稳态段 + 负载接入检测段标注
    第2行：4个模型 Top-1 概率时序曲线
    第3行：识别标签时序色带（灰色=无负载，彩色=有负载）
    """
    labels = LABELS
    n_windows = len(time_axis)
    model_names = ['LightGBM', '1D CNN', '2D CNN', '融合']
    model_keys = ['lgbm', 'cnn1d', 'cnn2d', 'fused']
    model_colors = ['#1976D2', '#43A047', '#FB8C00', '#D32F2F']

    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(3, 1, height_ratios=[3, 2.5, 1.5], hspace=0.35)

    # ── 第1行：原始电流信号 ──
    ax1 = fig.add_subplot(gs[0])
    t_full = np.arange(len(i_signal)) / fs
    if len(i_signal) > 50000:
        step = len(i_signal) // 30000
        ax1.plot(t_full[::step], i_signal[::step], linewidth=0.3, color='#2196F3', alpha=0.8)
    else:
        ax1.plot(t_full, i_signal, linewidth=0.3, color='#2196F3', alpha=0.8)

    ax1.set_ylabel('电流 (A)', fontsize=12)
    ax1.set_xlabel('时间 (s)', fontsize=11)
    ax1.set_title(f'流式识别 — 负载: {load_name} (真实类别: {true_label})',
                  fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # 标注稳态段
    start, end = find_steady_segment(i_signal, fs)
    ax1.axvspan(start / fs, end / fs, alpha=0.1, color='#4CAF50', label='稳态段')

    # 标注无负载段（红色半透明）
    for k in range(n_windows):
        if not active_flags[k]:
            t_s = time_axis[k] - WIN_S / 2
            t_e = time_axis[k] + WIN_S / 2
            ax1.axvspan(t_s, t_e, alpha=0.15, color='#F44336')

    # 图例
    from matplotlib.patches import Patch as P
    legend_elems = [
        plt.Line2D([0], [0], color='#2196F3', linewidth=1, label='电流信号'),
        P(facecolor='#4CAF50', alpha=0.3, label='稳态段'),
        P(facecolor='#F44336', alpha=0.3, label='无负载段'),
    ]
    ax1.legend(handles=legend_elems, fontsize=9, loc='upper right')

    # ── 第2行：4个模型 Top-1 概率时序曲线 ──
    ax2 = fig.add_subplot(gs[1])
    for key, name, color in zip(model_keys, model_names, model_colors):
        top1_probs = []
        for k in range(n_windows):
            if active_flags[k]:
                top1_probs.append(proba_series[key][k][pred_series[key][k]])
            else:
                top1_probs.append(0.0)  # 无负载时概率为0
        ax2.plot(time_axis, top1_probs, marker='o', markersize=3, linewidth=1.5,
                 label=name, color=color, alpha=0.85)

    ax2.set_ylabel('Top-1 概率', fontsize=12)
    ax2.set_xlabel('窗口中心时间 (s)', fontsize=11)
    ax2.set_title('各模型 Top-1 识别概率时序（无负载窗口=0）', fontsize=13)
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend(fontsize=10, loc='lower right', ncol=4)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.4)

    # ── 第3行：识别标签时序色带 ──
    ax3 = fig.add_subplot(gs[2])

    label2color = {i: plt.cm.tab20(i / max(len(labels), 1)) for i in range(len(labels))}
    no_load_color = '#9E9E9E'  # 灰色

    fused_preds = []
    for k in range(n_windows):
        if active_flags[k]:
            fused_preds.append(int(pred_series['fused'][k]))
        else:
            fused_preds.append(NO_LOAD_ID)

    # 画色带
    for k in range(n_windows):
        pred_lab = fused_preds[k]
        if pred_lab == NO_LOAD_ID:
            color = no_load_color
        else:
            color = label2color[pred_lab]
        t_start = time_axis[k] - WIN_S / 2
        t_end = time_axis[k] + WIN_S / 2
        ax3.axvspan(t_start, t_end, alpha=0.7, color=color)

    # 标注真实类别
    true_id = LABEL2ID.get(true_label, -1)
    if true_id >= 0:
        true_color = label2color[true_id]
        ax3.axhline(y=0.5, color=true_color, linewidth=3, alpha=0.5, label=f'真实: {true_label}')

    # 在色带上标注预测标签变化
    prev_label = None
    for k in range(n_windows):
        pred_lab = fused_preds[k]
        if pred_lab != prev_label:
            label_text = NO_LOAD_LABEL if pred_lab == NO_LOAD_ID else labels[pred_lab]
            ax3.text(time_axis[k], 0.85, label_text,
                     fontsize=8, ha='left', va='top',
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
            prev_label = pred_lab

    ax3.set_ylim(0, 1)
    ax3.set_ylabel('识别标签', fontsize=12)
    ax3.set_xlabel('时间 (s)', fontsize=11)
    ax3.set_title('融合识别结果时序（灰色=无负载）', fontsize=13)
    ax3.set_yticks([])
    ax3.legend(fontsize=10, loc='upper right')

    # 统计
    n_active = sum(1 for f in active_flags if f)
    n_inactive = n_windows - n_active
    n_correct = sum(1 for k in range(n_windows)
                    if active_flags[k] and fused_preds[k] == true_id)
    n_wrong = n_active - n_correct
    stats = (f'有负载: {n_active} 窗口 (正确 {n_correct}, 错误 {n_wrong}) | '
             f'无负载: {n_inactive} 窗口 | '
             f'背景RMS: {bg_rms:.4f}A')
    ax3.text(0.01, 0.5, stats,
             transform=ax3.transAxes, fontsize=9, va='center',
             bbox=dict(boxstyle='round', facecolor='#E3F2FD', alpha=0.9))

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    """主流程：加载模型 → 逐个负载流式推理（含负载接入检测）→ 绘图保存。"""
    # ── 1. 加载模型 ──
    print('=' * 60)
    print('加载模型')
    print('=' * 60)

    model_dir = os.path.join(MODEL_DIR, 'final')
    lgbm = LGBMClassifier()
    lgbm.load(os.path.join(model_dir, 'lgbm.txt'))
    cnn1d = CNN1DClassifier()
    cnn1d.load(os.path.join(model_dir, 'cnn1d.keras'))
    cnn2d = CNN2DClassifier()
    cnn2d.load(os.path.join(model_dir, 'cnn2d.keras'))
    models = dict(lgbm=lgbm, cnn1d=cnn1d, cnn2d=cnn2d)

    with open(os.path.join(model_dir, 'selected_features.txt'), 'r', encoding='utf-8') as f:
        selected_features = [line.strip() for line in f]
    print('  模型加载完成')

    win_n = int(WIN_S * FS)
    step_n = int(STEP_S * FS)

    save_dir = os.path.join(FIG_DIR, 'recognition_stream')
    os.makedirs(save_dir, exist_ok=True)

    summary_rows = []

    # ── 2. 逐个负载流式推理 ──
    print('\n' + '=' * 60)
    print(f'流式推理 + 负载接入检测 (窗口={WIN_S}s, 步长={STEP_S}s)')
    print('=' * 60)

    for load_name, (true_label, filename, channel) in LOAD_FILES.items():
        filepath = os.path.join(SPLIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f'  [跳过] {filename}')
            continue

        v, i = load_signal(filepath, channel)
        n_total = len(i)
        n_windows = max(0, (n_total - win_n) // step_n + 1)

        # 估计背景噪声RMS
        bg_rms = estimate_background_rms(i, FS, bg_duration=0.5)

        print(f'  {load_name} ({true_label}): {n_total/FS:.1f}s → {n_windows} 窗口, '
              f'bg_rms={bg_rms:.4f}A ...', end=' ')

        # 流式处理
        time_axis = []
        proba_series = {'lgbm': [], 'cnn1d': [], 'cnn2d': [], 'fused': []}
        pred_series = {'lgbm': [], 'cnn1d': [], 'cnn2d': [], 'fused': []}
        active_flags = []

        for w_idx in range(n_windows):
            s = w_idx * step_n
            e = s + win_n
            v_win = v[s:e]
            i_win = i[s:e]

            # ── 前置判断：负载接入检测 ──
            is_active, metrics, thresholds = detect_load_presence(v_win, i_win, bg_rms, FS)
            active_flags.append(is_active)

            if is_active:
                # 有负载：提取特征 + 模型推理
                trad_feat, waveform, vi_img = extract_window_features(v_win, i_win, FS, F0)
                proba_dict = run_window_inference(models, selected_features,
                                                  trad_feat, waveform, vi_img)
            else:
                # 无负载：概率全0，预测为NO_LOAD
                proba_dict = {
                    'lgbm': np.zeros(len(LABELS)),
                    'cnn1d': np.zeros(len(LABELS)),
                    'cnn2d': np.zeros(len(LABELS)),
                    'fused': np.zeros(len(LABELS)),
                }

            # 记录
            t_center = (s + e) / 2 / FS
            time_axis.append(t_center)
            for key in proba_series:
                proba_series[key].append(proba_dict[key])
                pred_series[key].append(np.argmax(proba_dict[key]) if is_active else NO_LOAD_ID)

        # 绘图
        save_path = os.path.join(save_dir, f'{load_name}.png')
        plot_stream_recognition(load_name, true_label, i, FS,
                                time_axis, proba_series, pred_series,
                                active_flags, bg_rms, save_path)

        # 统计
        true_id = LABEL2ID[true_label]
        n_active = sum(active_flags)
        n_inactive = n_windows - n_active
        n_correct = sum(1 for k in range(n_windows)
                        if active_flags[k] and int(pred_series['fused'][k]) == true_id)
        fused_acc = n_correct / n_active if n_active > 0 else 0

        # 最终预测：取最后5个有负载窗口的众数
        final_active_preds = [int(pred_series['fused'][k])
                              for k in range(n_windows) if active_flags[k]]
        if final_active_preds:
            from collections import Counter
            final_pred_id = Counter(final_active_preds[-5:]).most_common(1)[0][0]
            final_pred = LABELS[final_pred_id]
        else:
            final_pred = NO_LOAD_LABEL

        summary_rows.append({
            'load_name': load_name,
            'true_label': true_label,
            'n_windows': n_windows,
            'n_active': n_active,
            'n_inactive': n_inactive,
            'n_correct': n_correct,
            'active_accuracy': fused_acc,
            'bg_rms': bg_rms,
            'final_pred': final_pred,
        })
        print(f'有负载={n_active}/{n_windows}, 正确={n_correct}/{n_active} ({fused_acc:.1%}), '
              f'最终={final_pred}')

    # ── 3. 保存汇总 ──
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(save_dir, 'stream_summary.csv')
    summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')

    print('\n' + '=' * 60)
    n_all_correct = sum(1 for r in summary_rows if r['final_pred'] == r['true_label'])
    total_active = sum(r['n_active'] for r in summary_rows)
    total_correct = sum(r['n_correct'] for r in summary_rows)
    total_inactive = sum(r['n_inactive'] for r in summary_rows)
    print(f'最终预测正确: {n_all_correct}/{len(summary_rows)}')
    print(f'有负载窗口正确率: {total_correct}/{total_active} ({total_correct/total_active*100:.1f}%)' if total_active else '')
    print(f'无负载窗口数: {total_inactive}')
    print(f'图像已保存到: {save_dir}/')
    print(f'汇总表: {summary_path}')


if __name__ == '__main__':
    main()
