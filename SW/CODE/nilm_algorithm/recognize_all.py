"""对25个原始单负载数据进行推理，生成三行子图：
  第1行：原始电流信号波形
  第2行：三个模型的识别概率热力条
  第3行：识别结果文字标注

每张图保存为 负载名.png 到 outputs/figures/recognition/ 目录。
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
from matplotlib.colors import LinearSegmentedColormap

# 中文支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

from feature_extraction import steady_state, fft_features, vi_trajectory
from feature_extraction.steady_state import find_steady_segment
from models import LGBMClassifier, CNN1DClassifier, CNN2DClassifier


def load_signal(filepath, channel):
    """加载 npz 文件，返回 (v, i)。"""
    z = np.load(filepath)
    v = z[f'MCB{channel}_V'].astype(np.float64)
    i = z[f'MCB{channel}_I'].astype(np.float64)
    z.close()
    return v, i


def extract_features(v, i, fs=FS, f0=F0):
    """对一段 (v, i) 提取三路特征。"""
    # 稳态段
    start, end = find_steady_segment(i, fs)
    v_seg = v[start:end]
    i_seg = i[start:end]

    # 传统特征
    power = steady_state.extract_power_features(v, i, fs=fs, f0=f0)
    fft_feat = fft_features.extract_fft_features(i_seg, fs=fs, f0=f0)
    vi_stats = vi_trajectory.vi_trajectory_stats(v_seg, i_seg)
    trad_feat = {**power, **fft_feat, **vi_stats}

    # 稳态周期波形
    waveform = steady_state.extract_steady_waveform(v, i, fs=fs, f0=f0)

    # V-I 轨迹图
    vi_img = vi_trajectory.vi_trajectory_image(v_seg, i_seg)

    return trad_feat, waveform, vi_img


def run_inference(models, selected_features, trad_feat, waveform, vi_img):
    """三路模型推理，返回各模型概率和融合概率。"""
    # LGBM
    X_trad = np.array([[trad_feat[k] for k in selected_features]])
    proba_lgbm = models['lgbm'].predict_proba(X_trad)[0]  # (20,)

    # CNN1D
    X_wave = waveform.reshape(1, -1)
    proba_cnn1d = models['cnn1d'].predict_proba(X_wave)[0]  # (20,)

    # CNN2D
    X_img = vi_img[np.newaxis, ...]
    proba_cnn2d = models['cnn2d'].predict_proba(X_img)[0]  # (20,)

    # 融合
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


def plot_recognition(load_name, true_label, i_signal, fs, proba_dict, labels, save_path):
    """绘制三行子图：
    第1行：原始电流信号
    第2行：概率热力条
    第3行：识别结果文字
    """
    fig = plt.figure(figsize=(14, 8))
    gs = gridspec.GridSpec(3, 1, height_ratios=[3, 2, 1.2], hspace=0.35)

    # ── 第1行：原始电流信号 ──
    ax1 = fig.add_subplot(gs[0])
    t = np.arange(len(i_signal)) / fs
    ax1.plot(t, i_signal, linewidth=0.3, color='#2196F3', alpha=0.8)
    ax1.set_ylabel('电流 (A)', fontsize=12)
    ax1.set_xlabel('时间 (s)', fontsize=11)
    ax1.set_title(f'负载: {load_name} (真实类别: {true_label})', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # 标注稳态段
    start, end = find_steady_segment(i_signal, fs)
    ax1.axvspan(start / fs, end / fs, alpha=0.15, color='#4CAF50', label='稳态段')
    ax1.legend(fontsize=10, loc='upper right')

    # ── 第2行：概率热力条 ──
    ax2 = fig.add_subplot(gs[1])
    model_names = ['LightGBM', '1D CNN', '2D CNN', '融合']
    proba_keys = ['lgbm', 'cnn1d', 'cnn2d', 'fused']
    proba_matrix = np.array([proba_dict[k] for k in proba_keys])  # (4, 20)

    # 自定义色图：白色→蓝色
    cmap = LinearSegmentedColormap.from_list('prob_cmap', ['#ffffff', '#1976D2', '#0D47A1'])
    im = ax2.imshow(proba_matrix, aspect='auto', cmap=cmap, vmin=0, vmax=1, interpolation='nearest')

    # 设置刻度
    ax2.set_yticks(range(len(model_names)))
    ax2.set_yticklabels(model_names, fontsize=11)
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax2.set_title('各模型识别概率分布', fontsize=13)

    # 在热力条上标注概率值（仅标注 >0.01 的）
    for row in range(len(model_names)):
        for col in range(len(labels)):
            val = proba_matrix[row, col]
            if val > 0.01:
                color = 'white' if val > 0.5 else 'black'
                ax2.text(col, row, f'{val:.2f}', ha='center', va='center',
                         fontsize=7, color=color, fontweight='bold' if val > 0.5 else 'normal')

    # 标注真实类别位置
    true_id = LABEL2ID.get(true_label, -1)
    if true_id >= 0:
        ax2.add_patch(plt.Rectangle((true_id - 0.5, -0.5), 1, len(model_names),
                                     fill=False, edgecolor='#F44336', linewidth=2.5))

    # 颜色条
    cbar = plt.colorbar(im, ax=ax2, fraction=0.02, pad=0.02)
    cbar.set_label('概率', fontsize=10)

    # ── 第3行：识别结果文字 ──
    ax3 = fig.add_subplot(gs[2])
    ax3.axis('off')

    # 各模型预测结果
    results = []
    for name, key in zip(model_names, proba_keys):
        pred_id = np.argmax(proba_dict[key])
        pred_label = labels[pred_id]
        pred_prob = proba_dict[key][pred_id]
        is_correct = '✓' if pred_label == true_label else '✗'
        results.append(f'{name}: {pred_label} (p={pred_prob:.4f}) {is_correct}')

    # 融合结果
    fused_pred_id = np.argmax(proba_dict['fused'])
    fused_pred_label = labels[fused_pred_id]
    fused_prob = proba_dict['fused'][fused_pred_id]
    fused_correct = '✓ 正确' if fused_pred_label == true_label else '✗ 错误'

    text = '  |  '.join(results)
    text += f'\n融合识别结果: {fused_pred_label} (置信度={fused_prob:.4f})  [{fused_correct}]'

    ax3.text(0.5, 0.7, text, transform=ax3.transAxes,
             fontsize=12, ha='center', va='center',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#E3F2FD', edgecolor='#1976D2', alpha=0.8))

    # 如果识别错误，用红色标注
    if fused_pred_label != true_label:
        ax3.text(0.5, 0.15, f'⚠ 误识别: 真实={true_label}, 预测={fused_pred_label}',
                 transform=ax3.transAxes, fontsize=11, ha='center', va='center',
                 color='#D32F2F', fontweight='bold')

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    """主流程：加载模型 → 逐个负载推理 → 绘图保存。"""
    # ── 1. 加载模型 ──
    print('=' * 60)
    print('加载训练好的模型')
    print('=' * 60)

    model_dir = os.path.join(MODEL_DIR, 'final')

    lgbm = LGBMClassifier()
    lgbm.load(os.path.join(model_dir, 'lgbm.txt'))
    print('  LGBM 已加载')

    cnn1d = CNN1DClassifier()
    cnn1d.load(os.path.join(model_dir, 'cnn1d.keras'))
    print('  CNN1D 已加载')

    cnn2d = CNN2DClassifier()
    cnn2d.load(os.path.join(model_dir, 'cnn2d.keras'))
    print('  CNN2D 已加载')

    models = dict(lgbm=lgbm, cnn1d=cnn1d, cnn2d=cnn2d)

    # 读取筛选特征列表
    feat_path = os.path.join(model_dir, 'selected_features.txt')
    with open(feat_path, 'r', encoding='utf-8') as f:
        selected_features = [line.strip() for line in f]
    print(f'  筛选特征: {selected_features}')

    labels = LABELS

    # ── 2. 逐个负载推理 ──
    print('\n' + '=' * 60)
    print('逐个负载推理与绘图')
    print('=' * 60)

    save_dir = os.path.join(FIG_DIR, 'recognition')
    os.makedirs(save_dir, exist_ok=True)

    summary_rows = []

    for load_name, (true_label, filename, channel) in LOAD_FILES.items():
        filepath = os.path.join(SPLIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f'  [跳过] 文件不存在: {filename}')
            continue

        print(f'  推理中: {load_name} ({true_label}) ...', end=' ')

        # 加载信号
        v, i = load_signal(filepath, channel)

        # 提取特征
        trad_feat, waveform, vi_img = extract_features(v, i, FS, F0)

        # 三路推理
        proba_dict = run_inference(models, selected_features, trad_feat, waveform, vi_img)

        # 绘图保存
        save_path = os.path.join(save_dir, f'{load_name}.png')
        plot_recognition(load_name, true_label, i, FS, proba_dict, labels, save_path)

        # 汇总结果
        fused_pred_id = np.argmax(proba_dict['fused'])
        fused_pred_label = labels[fused_pred_id]
        fused_prob = proba_dict['fused'][fused_pred_id]
        correct = fused_pred_label == true_label

        row = {
            'load_name': load_name,
            'true_label': true_label,
            'pred_lgbm': labels[np.argmax(proba_dict['lgbm'])],
            'prob_lgbm': proba_dict['lgbm'][np.argmax(proba_dict['lgbm'])],
            'pred_cnn1d': labels[np.argmax(proba_dict['cnn1d'])],
            'prob_cnn1d': proba_dict['cnn1d'][np.argmax(proba_dict['cnn1d'])],
            'pred_cnn2d': labels[np.argmax(proba_dict['cnn2d'])],
            'prob_cnn2d': proba_dict['cnn2d'][np.argmax(proba_dict['cnn2d'])],
            'pred_fused': fused_pred_label,
            'prob_fused': fused_prob,
            'correct': correct,
        }
        summary_rows.append(row)

        status = '✓' if correct else '✗'
        print(f'融合预测: {fused_pred_label} ({fused_prob:.4f}) {status}')

    # ── 3. 保存汇总表 ──
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(save_dir, 'recognition_summary.csv')
    summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')

    n_correct = summary_df['correct'].sum()
    n_total = len(summary_df)
    print('\n' + '=' * 60)
    print(f'推理完成: {n_correct}/{n_total} 正确 ({n_correct/n_total*100:.1f}%)')
    print(f'图像已保存到: {save_dir}/')
    print(f'汇总表已保存到: {summary_path}')


if __name__ == '__main__':
    main()
