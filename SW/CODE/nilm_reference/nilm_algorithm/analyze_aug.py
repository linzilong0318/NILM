"""分析增强样本与原始样本的特征差异。

检查问题：LOO 下被留出的负载在训练集中只有增强样本，
模型是否能从增强样本中学到正确的特征模式？
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
import numpy as np
import pandas as pd
from feature_extraction import steady_state, fft_features, vi_trajectory
from data_augmentation.augment import augment_sample

rng = np.random.default_rng(RANDOM_STATE)

print("="*80)
print("分析各负载：原始样本 vs 增强样本的特征差异")
print("="*80)

# 对每个负载，提取原始特征和增强特征，对比差异
results = []
for load_name, (label, filename, channel) in LOAD_FILES.items():
    fpath = os.path.join(SPLIT_DIR, filename)
    if not os.path.exists(fpath):
        continue
    z = np.load(fpath)
    v = z[f'MCB{channel}_V'].astype(np.float64)
    i = z[f'MCB{channel}_I'].astype(np.float64)
    z.close()

    # 原始特征
    orig_power = steady_state.extract_power_features(v, i, FS, F0)
    i_steady = fft_features.extract_steady_segment_for_fft(v, i, FS, F0)
    orig_fft = fft_features.extract_fft_features(i_steady, FS, F0, N_HARMONICS)

    # 增强样本
    samples = augment_sample(v, i, fs=FS, rng=rng)

    # 提取增强特征
    aug_i_rms = []
    aug_h1 = []
    aug_hr3 = []
    aug_p = []
    aug_q = []
    for v_aug, i_aug in samples:
        power = steady_state.extract_power_features(v_aug, i_aug, FS, F0)
        i_s = fft_features.extract_steady_segment_for_fft(v_aug, i_aug, FS, F0)
        fft = fft_features.extract_fft_features(i_s, FS, F0, N_HARMONICS)
        aug_i_rms.append(power['i_rms'])
        aug_h1.append(fft['h1_abs'])
        aug_hr3.append(fft['hr3'])
        aug_p.append(power['p_active'])
        aug_q.append(power['q_reactive'])

    orig_i_rms = orig_power['i_rms']
    orig_h1 = orig_fft['h1_abs']
    orig_hr3 = orig_fft['hr3']
    orig_p = orig_power['p_active']
    orig_q = orig_power['q_reactive']

    aug_i_rms = np.array(aug_i_rms)
    aug_h1 = np.array(aug_h1)
    aug_hr3 = np.array(aug_hr3)
    aug_p = np.array(aug_p)
    aug_q = np.array(aug_q)

    row = {
        'load_name': load_name,
        'label': label,
        'orig_i_rms': orig_i_rms,
        'aug_i_rms_mean': aug_i_rms.mean(),
        'aug_i_rms_std': aug_i_rms.std(),
        'i_rms_diff%': abs(aug_i_rms.mean() - orig_i_rms) / max(abs(orig_i_rms), 1e-6) * 100,
        'orig_h1': orig_h1,
        'aug_h1_mean': aug_h1.mean(),
        'h1_diff%': abs(aug_h1.mean() - orig_h1) / max(abs(orig_h1), 1e-6) * 100,
        'orig_hr3': orig_hr3,
        'aug_hr3_mean': aug_hr3.mean(),
        'hr3_diff%': abs(aug_hr3.mean() - orig_hr3) / max(abs(orig_hr3), 1e-6) * 100,
        'n_aug': len(samples),
    }
    results.append(row)

df = pd.DataFrame(results)

print("\n--- 电流RMS对比 ---")
cols = ['load_name', 'label', 'orig_i_rms', 'aug_i_rms_mean', 'aug_i_rms_std', 'i_rms_diff%']
print(df[cols].to_string(index=False))

print("\n--- 基波幅值对比 ---")
cols = ['load_name', 'label', 'orig_h1', 'aug_h1_mean', 'h1_diff%']
print(df[cols].to_string(index=False))

print("\n--- 3次谐波含有率对比 ---")
cols = ['load_name', 'label', 'orig_hr3', 'aug_hr3_mean', 'hr3_diff%']
print(df[cols].to_string(index=False))

print("\n" + "="*80)
print("关键分析：LOO下被留出负载的训练集特征分布")
print("="*80)
print(f"\n增强样本数: {df['n_aug'].iloc[0]} 个/负载")
print(f"\n各负载增强样本的i_rms变异系数(std/mean):")
for _, row in df.iterrows():
    cv = row['aug_i_rms_std'] / max(abs(row['aug_i_rms_mean']), 1e-6)
    print(f"  {row['load_name']:12s}: aug_i_rms={row['aug_i_rms_mean']:.4f}±{row['aug_i_rms_std']:.4f}, CV={cv:.3f}, 与原始偏差={row['i_rms_diff%']:.1f}%")

print("\n--- 问题诊断 ---")
# 检查增强样本i_rms与原始的差异
big_diff = df[df['i_rms_diff%'] > 20]
if len(big_diff) > 0:
    print(f"\n增强样本i_rms与原始偏差>20%的负载 ({len(big_diff)} 个):")
    print(big_diff[['load_name', 'label', 'orig_i_rms', 'aug_i_rms_mean', 'i_rms_diff%']].to_string(index=False))
else:
    print("\n增强样本i_rms与原始偏差均<20%")

# 检查增强样本间的一致性
print(f"\n增强样本间i_rms变异系数:")
for _, row in df.iterrows():
    cv = row['aug_i_rms_std'] / max(abs(row['aug_i_rms_mean']), 1e-6)
    if cv > 0.1:
        print(f"  [高变异] {row['load_name']:12s}: CV={cv:.3f}")
