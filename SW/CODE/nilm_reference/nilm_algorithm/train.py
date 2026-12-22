"""NILM 单负载辨识 — 训练主流程（滑窗切分版）。

流程:
1. 对每个负载的稳态段滑窗切分为多个独立样本（2s窗口，0.5s步长）
2. 对每个滑窗样本做轻量数据增强（加噪+相位扰动）
3. 按负载分层划分训练/验证/测试集（70/15/15）
4. 特征筛选（在训练集上）
5. 训练3个模型(LGBM + 1DCNN + 2DCNN)，加权融合
6. 在测试集上评估
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

from feature_extraction import steady_state, fft_features, vi_trajectory
from feature_extraction.steady_state import find_steady_segment
from feature_selection.select_features import run_feature_selection as _run_feat_selection
from models import LGBMClassifier, CNN1DClassifier, CNN2DClassifier

# 滑窗参数
WIN_S = 2.0       # 每个窗口2秒
STEP_S = 0.5      # 步长0.5秒
# 增强参数（轻量增强）
AUG_NOISE_SNR = (25, 40)  # 加噪SNR范围
AUG_PHASE_SHIFTS = 2      # 相位扰动次数


def _load_npz(filepath, channel):
    """加载 npz 文件，返回 (v, i) 数组 (兼容新采集数据 Ub/Ib)."""
    z = np.load(filepath)
    if 'Ub' in z.files and 'Ib' in z.files:
        v = z['Ub'].astype(np.float64)
        i = z['Ib'].astype(np.float64)
    else:
        v = z[f'MCB{channel}_V'].astype(np.float64)
        i = z[f'MCB{channel}_I'].astype(np.float64)
    z.close()
    return v, i


def _extract_features_from_segment(v_seg, i_seg, fs=FS, f0=F0):
    """对一个稳态段 (v_seg, i_seg) 提取全部特征。

    返回:
        trad_feat: dict, 传统特征（功率9维 + 谐波28维 + V-I统计15维 = 52维）
        waveform:  np.ndarray (128,), 稳态周期波形
        vi_image:  np.ndarray (128, 128), V-I 轨迹图
    """
    # 功率/导纳特征
    power_feat = steady_state.extract_power_features(v_seg, i_seg, fs=fs, f0=f0)

    # 频域特征（直接用整段信号）
    fft_feat = fft_features.extract_fft_features(i_seg, fs=fs, f0=f0,
                                                 n_harmonics=N_HARMONICS)

    # V-I 轨迹统计和图像
    vi_stats = vi_trajectory.vi_trajectory_stats(v_seg, i_seg)
    vi_img = vi_trajectory.vi_trajectory_image(v_seg, i_seg, img_size=VI_IMG_SIZE)

    # 稳态周期波形（从段中间取1个周期）
    waveform = _extract_one_period(i_seg)

    # 合并传统特征
    trad_feat = {}
    trad_feat.update(power_feat)
    trad_feat.update(fft_feat)
    trad_feat.update(vi_stats)

    return trad_feat, waveform, vi_img


def _extract_one_period(i_seg, fs=FS, f0=F0):
    """从信号段中间取1个工频周期（144点），归一化。"""
    period = int(round(fs / f0))
    if len(i_seg) < period:
        wave = np.zeros(period)
        wave[:len(i_seg)] = i_seg
        seg = wave
    else:
        mid = len(i_seg) // 2
        idx = mid - (mid % period)
        if idx + period > len(i_seg):
            idx = len(i_seg) - period
        seg = i_seg[idx:idx + period]

    wave = seg.astype(np.float64).copy()
    wave = wave - wave.mean()
    max_abs = np.max(np.abs(wave))
    if max_abs > 1e-12:
        wave = wave / max_abs
    return wave


def _add_noise(i_seg, snr_db, rng):
    """对信号添加高斯白噪。"""
    power = np.mean(i_seg ** 2)
    noise_power = power / (10 ** (snr_db / 10))
    noise = rng.normal(0, np.sqrt(noise_power), len(i_seg))
    return i_seg + noise


def _phase_shift(v_seg, i_seg, shift_samples, fs=FS, f0=F0):
    """对信号做循环移位（模拟相位偏移）。"""
    v_shifted = np.roll(v_seg, shift_samples)
    i_shifted = np.roll(i_seg, shift_samples)
    return v_shifted, i_shifted


def prepare_data():
    """步骤1: 滑窗切分 + 轻量增强，构建样本集。"""
    print('=' * 60)
    print('步骤1: 滑窗切分 + 数据增强')
    print('=' * 60)

    win_n = int(WIN_S * FS)
    step_n = int(STEP_S * FS)
    rng = np.random.default_rng(RANDOM_STATE)

    all_features = []
    all_waveforms = []
    all_images = []
    all_labels = []
    all_load_names = []

    for load_name, (label, filename, channel) in LOAD_FILES.items():
        filepath = os.path.join(NEW_DATA_DIR, filename)
        if not os.path.exists(filepath):
            print(f'  [跳过] 文件不存在: {filename}')
            continue

        v, i = _load_npz(filepath, channel)
        start, end = find_steady_segment(i, FS)
        label_id = LABEL2ID[label]

        # 滑窗切分
        pos = start
        n_win = 0
        while pos + win_n <= end:
            v_seg = v[pos:pos + win_n].copy()
            i_seg = i[pos:pos + win_n].copy()

            # 原始窗口
            feat, wave, img = _extract_features_from_segment(v_seg, i_seg)
            row = {'load_name': load_name, 'label': label, 'label_id': label_id,
                   'sample_type': 'original'}
            row.update(feat)
            all_features.append(row)
            all_waveforms.append(wave)
            all_images.append(img)
            all_labels.append(label_id)
            all_load_names.append(load_name)

            # 轻量增强：加噪1次 + 相位扰动2次 = 3个增强样本
            # 加噪
            snr = rng.uniform(*AUG_NOISE_SNR)
            i_noisy = _add_noise(i_seg, snr, rng)
            feat_n, wave_n, img_n = _extract_features_from_segment(v_seg, i_noisy)
            row_n = {'load_name': load_name, 'label': label, 'label_id': label_id,
                     'sample_type': 'noise'}
            row_n.update(feat_n)
            all_features.append(row_n)
            all_waveforms.append(wave_n)
            all_images.append(img_n)
            all_labels.append(label_id)
            all_load_names.append(load_name)

            # 相位扰动
            for ps in range(AUG_PHASE_SHIFTS):
                shift = rng.integers(1, win_n // 4)
                v_ps, i_ps = _phase_shift(v_seg, i_seg, shift)
                feat_p, wave_p, img_p = _extract_features_from_segment(v_ps, i_ps)
                row_p = {'load_name': load_name, 'label': label, 'label_id': label_id,
                         'sample_type': f'phase_{ps}'}
                row_p.update(feat_p)
                all_features.append(row_p)
                all_waveforms.append(wave_p)
                all_images.append(img_p)
                all_labels.append(label_id)
                all_load_names.append(load_name)

            n_win += 1
            pos += step_n

        print(f'  {load_name:12s} ({label:8s}): {n_win} 窗口 × 4 = {n_win*4} 样本')

    features_df = pd.DataFrame(all_features)
    waveforms_arr = np.stack(all_waveforms, axis=0)
    images_arr = np.stack(all_images, axis=0)
    labels_arr = np.array(all_labels)
    load_names_arr = np.array(all_load_names)

    print(f'\n总样本数: {len(features_df)}')
    print(f'波形矩阵: {waveforms_arr.shape}')
    print(f'图像矩阵: {images_arr.shape}')

    return features_df, waveforms_arr, images_arr, labels_arr, load_names_arr


def split_data(features_df, waveforms, images, labels, load_names):
    """步骤2: 按负载分层划分训练/验证/测试集（70/15/15）。"""
    print('\n' + '=' * 60)
    print('步骤2: 划分训练/验证/测试集 (70/15/15)')
    print('=' * 60)

    n = len(labels)
    indices = np.arange(n)

    # 先分出测试集（15%）
    train_val_idx, test_idx = train_test_split(
        indices, test_size=0.15, random_state=RANDOM_STATE,
        stratify=load_names
    )
    # 再从剩余中分出验证集（15/85 ≈ 17.6%）
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.15/0.85, random_state=RANDOM_STATE,
        stratify=load_names[train_val_idx]
    )

    def _split(arr, idx):
        return arr[idx]

    X_trad_train = features_df.iloc[train_idx].reset_index(drop=True)
    X_trad_val = features_df.iloc[val_idx].reset_index(drop=True)
    X_trad_test = features_df.iloc[test_idx].reset_index(drop=True)

    y_train, y_val, y_test = labels[train_idx], labels[val_idx], labels[test_idx]
    wave_train, wave_val, wave_test = _split(waveforms, train_idx), _split(waveforms, val_idx), _split(waveforms, test_idx)
    img_train, img_val, img_test = _split(images, train_idx), _split(images, val_idx), _split(images, test_idx)

    print(f'  训练集: {len(y_train)} 样本')
    print(f'  验证集: {len(y_val)} 样本')
    print(f'  测试集: {len(y_test)} 样本')

    # 统计各类别在测试集中的分布
    unique, counts = np.unique(y_test, return_counts=True)
    print(f'  测试集类别分布: {dict(zip(unique, counts))}')

    return (X_trad_train, y_train, wave_train, img_train,
            X_trad_val, y_val, wave_val, img_val,
            X_trad_test, y_test, wave_test, img_test)


def run_feature_selection(X_trad_train, y_train):
    """步骤3: 特征筛选（在训练集上）。"""
    print('\n' + '=' * 60)
    print('步骤3: 特征筛选')
    print('=' * 60)

    meta_cols = ['load_name', 'label', 'label_id', 'sample_type']
    feat_cols = [c for c in X_trad_train.columns if c not in meta_cols]
    features_df = X_trad_train[feat_cols].copy()

    selected_features, report = _run_feat_selection(
        features_df, y_train, output_dir=os.path.join(OUTPUT_DIR, 'feature_selection')
    )

    print(f'筛选前特征数: {report["n_before"]}')
    print(f'筛选后特征数: {report["n_after"]}')
    print(f'保留特征: {selected_features}')

    return selected_features


def train_models(X_trad_train, y_train, wave_train, img_train,
                 X_trad_val, y_val, wave_val, img_val,
                 selected_features):
    """步骤4: 训练3个模型。"""
    print('\n' + '=' * 60)
    print('步骤4: 训练模型')
    print('=' * 60)

    final_dir = os.path.join(MODEL_DIR, 'final')
    os.makedirs(final_dir, exist_ok=True)

    # ── LGBM ──
    print('  训练 LGBM ...')
    X_trad_train_sel = X_trad_train[selected_features].values
    X_trad_val_sel = X_trad_val[selected_features].values

    lgbm = LGBMClassifier()
    lgbm.fit(X_trad_train_sel, y_train, X_val=X_trad_val_sel, y_val=y_val)
    lgbm.save(os.path.join(final_dir, 'lgbm.txt'))
    lgbm_proba_val = lgbm.predict_proba(X_trad_val_sel)

    # ── 1D CNN ──
    print('  训练 CNN1D ...')
    cnn1d = CNN1DClassifier()
    cnn1d.fit(wave_train, y_train, X_val=wave_val, y_val=y_val)
    cnn1d.save(os.path.join(final_dir, 'cnn1d.keras'))
    cnn1d_proba_val = cnn1d.predict_proba(wave_val)

    # ── 2D CNN ──
    print('  训练 CNN2D ...')
    cnn2d = CNN2DClassifier()
    cnn2d.fit(img_train, y_train, X_val=img_val, y_val=y_val)
    cnn2d.save(os.path.join(final_dir, 'cnn2d.keras'))
    cnn2d_proba_val = cnn2d.predict_proba(img_val)

    models = dict(lgbm=lgbm, cnn1d=cnn1d, cnn2d=cnn2d)
    proba_val = dict(lgbm=lgbm_proba_val, cnn1d=cnn1d_proba_val, cnn2d=cnn2d_proba_val)

    # 保存筛选特征列表
    feat_path = os.path.join(final_dir, 'selected_features.txt')
    with open(feat_path, 'w', encoding='utf-8') as f:
        for name in selected_features:
            f.write(name + '\n')

    return models, proba_val


def evaluate_models(models, proba_val, X_trad_val, y_val,
                    wave_val, img_val, selected_features):
    """步骤5: 验证集上评估各模型和融合。"""
    print('\n' + '=' * 60)
    print('步骤5: 验证集评估')
    print('=' * 60)

    lgbm_pred = np.argmax(proba_val['lgbm'], axis=1)
    cnn1d_pred = np.argmax(proba_val['cnn1d'], axis=1)
    cnn2d_pred = np.argmax(proba_val['cnn2d'], axis=1)

    # 融合
    w = FUSION_WEIGHTS
    w_sum = w['lgbm'] + w['cnn1d'] + w['cnn2d']
    fused_proba = (w['lgbm'] * proba_val['lgbm'] +
                   w['cnn1d'] * proba_val['cnn1d'] +
                   w['cnn2d'] * proba_val['cnn2d']) / w_sum
    fused_pred = np.argmax(fused_proba, axis=1)

    lgbm_acc = accuracy_score(y_val, lgbm_pred)
    cnn1d_acc = accuracy_score(y_val, cnn1d_pred)
    cnn2d_acc = accuracy_score(y_val, cnn2d_pred)
    fused_acc = accuracy_score(y_val, fused_pred)
    fused_f1 = f1_score(y_val, fused_pred, average='macro', zero_division=0)

    print(f'  LGBM 准确率:   {lgbm_acc:.4f}')
    print(f'  CNN1D 准确率:  {cnn1d_acc:.4f}')
    print(f'  CNN2D 准确率:  {cnn2d_acc:.4f}')
    print(f'  融合准确率:    {fused_acc:.4f}')
    print(f'  融合 F1(macro): {fused_f1:.4f}')

    return fused_pred, dict(lgbm=lgbm_acc, cnn1d=cnn1d_acc, cnn2d=cnn2d_acc,
                            fusion=fused_acc, fusion_f1=fused_f1)


def test_evaluation(models, X_trad_test, y_test, wave_test, img_test,
                    selected_features):
    """步骤6: 测试集上最终评估。"""
    print('\n' + '=' * 60)
    print('步骤6: 测试集评估')
    print('=' * 60)

    X_test_sel = X_trad_test[selected_features].values

    lgbm_proba = models['lgbm'].predict_proba(X_test_sel)
    cnn1d_proba = models['cnn1d'].predict_proba(wave_test)
    cnn2d_proba = models['cnn2d'].predict_proba(img_test)

    lgbm_pred = np.argmax(lgbm_proba, axis=1)
    cnn1d_pred = np.argmax(cnn1d_proba, axis=1)
    cnn2d_pred = np.argmax(cnn2d_proba, axis=1)

    w = FUSION_WEIGHTS
    w_sum = w['lgbm'] + w['cnn1d'] + w['cnn2d']
    fused_proba = (w['lgbm'] * lgbm_proba +
                   w['cnn1d'] * cnn1d_proba +
                   w['cnn2d'] * cnn2d_proba) / w_sum
    fused_pred = np.argmax(fused_proba, axis=1)

    lgbm_acc = accuracy_score(y_test, lgbm_pred)
    cnn1d_acc = accuracy_score(y_test, cnn1d_pred)
    cnn2d_acc = accuracy_score(y_test, cnn2d_pred)
    fused_acc = accuracy_score(y_test, fused_pred)
    fused_f1 = f1_score(y_test, fused_pred, average='macro', zero_division=0)

    print(f'  LGBM 准确率:   {lgbm_acc:.4f}')
    print(f'  CNN1D 准确率:  {cnn1d_acc:.4f}')
    print(f'  CNN2D 准确率:  {cnn2d_acc:.4f}')
    print(f'  融合准确率:    {fused_acc:.4f}')
    print(f'  融合 F1(macro): {fused_f1:.4f}')

    # 逐类别报告
    print('\n  逐类别分类报告（融合）:')
    id2label = {v: k for k, v in LABEL2ID.items()}
    target_names = [id2label[i] for i in range(NUM_CLASSES)]
    print(classification_report(y_test, fused_pred, target_names=target_names,
                                zero_division=0))

    # 保存测试结果
    test_results = pd.DataFrame({
        'load_name': X_trad_test['load_name'].values,
        'y_true': y_test,
        'y_pred_lgbm': lgbm_pred,
        'y_pred_cnn1d': cnn1d_pred,
        'y_pred_cnn2d': cnn2d_pred,
        'y_pred_fusion': fused_pred,
    })
    results_path = os.path.join(OUTPUT_DIR, 'train_results.csv')
    test_results.to_csv(results_path, index=False, encoding='utf-8-sig')
    print(f'\n  测试结果已保存到: {results_path}')

    return dict(lgbm=lgbm_acc, cnn1d=cnn1d_acc, cnn2d=cnn2d_acc,
                fusion=fused_acc, fusion_f1=fused_f1)


def main():
    """主流程。"""
    # 1. 准备数据
    features_df, waveforms, images, labels, load_names = prepare_data()

    # 2. 划分数据集
    (X_trad_train, y_train, wave_train, img_train,
     X_trad_val, y_val, wave_val, img_val,
     X_trad_test, y_test, wave_test, img_test) = split_data(
        features_df, waveforms, images, labels, load_names
    )

    # 3. 特征筛选
    selected_features = run_feature_selection(X_trad_train, y_train)

    # 4. 训练模型
    models, proba_val = train_models(
        X_trad_train, y_train, wave_train, img_train,
        X_trad_val, y_val, wave_val, img_val,
        selected_features
    )

    # 5. 验证集评估
    val_pred, val_metrics = evaluate_models(
        models, proba_val, X_trad_val, y_val,
        wave_val, img_val, selected_features
    )

    # 6. 测试集评估
    test_metrics = test_evaluation(
        models, X_trad_test, y_test, wave_test, img_test,
        selected_features
    )

    # 汇总
    print('\n' + '=' * 60)
    print('最终结果汇总')
    print('=' * 60)
    print(f'  验证集融合准确率: {val_metrics["fusion"]:.4f}')
    print(f'  测试集融合准确率: {test_metrics["fusion"]:.4f}')
    print(f'  测试集融合 F1:    {test_metrics["fusion_f1"]:.4f}')
    print('训练完成！')


if __name__ == '__main__':
    main()
