"""基于差分特征的负荷识别模型训练。

三模型融合：LGBM（传统差分特征）+ CNN1D（差分波形）+ CNN2D（差分V-I轨迹）

流程：
  1. 加载差分特征训练数据
  2. 数据增强（加噪+相位扰动）
  3. 按负载分层划分训练/验证/测试集
  4. 特征筛选（LGBM）
  5. 训练3个模型
  6. 评估
"""
import os
import sys
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from nilm_algorithm.multi_load.config import (
    LABELS, LABEL2ID, ID2LABEL, NUM_CLASSES,
    OUTPUT_DIR, MODEL_DIR, FS, F0, PERIOD,
)

# 模型参数
LGBM_PARAMS = dict(
    objective='multiclass',
    num_class=NUM_CLASSES,
    num_leaves=15,
    learning_rate=0.03,
    n_estimators=300,
    min_child_samples=2,
    subsample=0.7,
    colsample_bytree=0.7,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    verbose=-1,
)

CNN1D_BATCH = 32
CNN1D_EPOCHS = 30
CNN1D_LR = 5e-4

CNN2D_BATCH = 32
CNN2D_EPOCHS = 15
CNN2D_LR = 1e-3

FUSION_WEIGHTS = dict(lgbm=0.4, cnn1d=0.3, cnn2d=0.3)

# 数据增强参数
AUG_NOISE_SNR = (25, 40)
AUG_PHASE_N = 2
AUG_SCALE_RANGE = (0.95, 1.05)
AUG_SCALE_N = 2

RANDOM_STATE = 42


def load_train_data():
    """加载差分特征训练数据。"""
    data_dir = os.path.join(OUTPUT_DIR, 'diff_train_data')

    df = pd.read_csv(os.path.join(data_dir, 'diff_features.csv'), encoding='utf-8-sig')
    waves = np.load(os.path.join(data_dir, 'diff_waveforms.npz'))['waveforms']
    imgs = np.load(os.path.join(data_dir, 'diff_vi_images.npz'))['images']
    labels_df = pd.read_csv(os.path.join(data_dir, 'labels.csv'), encoding='utf-8-sig')

    print('  样本数: {}'.format(len(df)))
    print('  波形: {}'.format(waves.shape))
    print('  V-I 图: {}'.format(imgs.shape))

    return df, waves, imgs


def augment_data(df, waves, imgs, labels, load_names):
    """数据增强：加噪 + 相位扰动 + 功率缩放。"""
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(labels)

    feat_cols = [c for c in df.columns if c not in
                 ('load_name', 'label', 'label_id', 'channel', 'source', 'delta_p_actual')]

    # 用列表收集增强特征行
    aug_rows = []
    aug_waves = []
    aug_imgs = []
    aug_labels = []
    aug_names = []

    # 加噪增强
    for i in range(n):
        snr = rng.uniform(*AUG_NOISE_SNR)
        noise_power = np.mean(waves[i] ** 2) / (10 ** (snr / 10))
        noise = rng.normal(0, np.sqrt(noise_power), len(waves[i]))
        aug_waves.append((waves[i] + noise).astype(np.float32))

        img_noise = rng.normal(0, 0.02, imgs[i].shape).astype(np.float32)
        aug_imgs.append(np.clip(imgs[i] + img_noise, 0, 1))

        row = df.iloc[i][feat_cols].values.astype(np.float64).copy()
        for j, c in enumerate(feat_cols):
            if abs(row[j]) > 1e-6:
                row[j] = row[j] * (1 + rng.normal(0, 0.03))
        aug_rows.append(row)
        aug_labels.append(labels[i])
        aug_names.append(load_names[i])

    # 相位扰动
    for i in range(n):
        for _ in range(AUG_PHASE_N):
            shift = rng.integers(1, PERIOD // 2)
            aug_waves.append(np.roll(waves[i], shift).astype(np.float32))
            aug_imgs.append(imgs[i].copy())
            aug_rows.append(df.iloc[i][feat_cols].values.astype(np.float64))
            aug_labels.append(labels[i])
            aug_names.append(load_names[i])

    # 功率缩放
    for i in range(n):
        for _ in range(AUG_SCALE_N):
            scale = rng.uniform(*AUG_SCALE_RANGE)
            aug_waves.append((waves[i] * scale).astype(np.float32))
            aug_imgs.append(imgs[i].copy())
            row = df.iloc[i][feat_cols].values.astype(np.float64).copy()
            for j, c in enumerate(feat_cols):
                if any(k in c for k in ('p', 'q', 'rms', 'i3', 'i5', 'i7')):
                    row[j] = row[j] * scale
            aug_rows.append(row)
            aug_labels.append(labels[i])
            aug_names.append(load_names[i])

    # 合并
    df_aug = pd.concat([df[feat_cols], pd.DataFrame(aug_rows, columns=feat_cols)], ignore_index=True)
    waves_aug = np.array(list(waves) + aug_waves, dtype=np.float32)
    imgs_aug = np.array(list(imgs) + aug_imgs, dtype=np.float32)
    labels_aug = np.concatenate([labels, np.array(aug_labels)])
    names_aug = np.concatenate([load_names, np.array(aug_names)])

    print('  增强后样本数: {} (原始 {})'.format(len(labels_aug), n))
    return df_aug, waves_aug, imgs_aug, labels_aug, names_aug


def split_data(df, waves, imgs, labels, names):
    """分层划分 70/15/15。"""
    indices = np.arange(len(labels))
    train_val_idx, test_idx = train_test_split(
        indices, test_size=0.15, random_state=RANDOM_STATE, stratify=names)
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.15 / 0.85, random_state=RANDOM_STATE,
        stratify=names[train_val_idx])

    def split_arr(arr, idx):
        return arr[idx]

    X_trad_tr = df.iloc[train_idx].reset_index(drop=True)
    X_trad_val = df.iloc[val_idx].reset_index(drop=True)
    X_trad_te = df.iloc[test_idx].reset_index(drop=True)

    y_tr, y_val, y_te = labels[train_idx], labels[val_idx], labels[test_idx]
    w_tr, w_val, w_te = split_arr(waves, train_idx), split_arr(waves, val_idx), split_arr(waves, test_idx)
    im_tr, im_val, im_te = split_arr(imgs, train_idx), split_arr(imgs, val_idx), split_arr(imgs, test_idx)

    print('  训练: {} 验证: {} 测试: {}'.format(len(y_tr), len(y_val), len(y_te)))
    return (X_trad_tr, y_tr, w_tr, im_tr), (X_trad_val, y_val, w_val, im_val), (X_trad_te, y_te, w_te, im_te)


def feature_selection(X_train, y_train):
    """特征筛选：用 LGBM 重要性排序，选 top 特征。"""
    import lightgbm as lgb

    feat_cols = [c for c in X_train.columns if c not in
                 ('load_name', 'label', 'label_id', 'channel', 'source', 'delta_p_actual')]
    X = X_train[feat_cols].values
    X = np.nan_to_num(X, nan=0.0)

    # 训练一个快速 LGBM 获取重要性
    params = LGBM_PARAMS.copy()
    params['n_estimators'] = 50
    model = lgb.LGBMClassifier(**params)
    model.fit(X, y_train)

    importance = model.feature_importances_
    order = np.argsort(importance)[::-1]

    # 选择重要性 > 0 的特征
    selected = [feat_cols[i] for i in order if importance[i] > 0]
    if len(selected) < 5:
        selected = [feat_cols[i] for i in order[:10]]

    print('  筛选: {} -> {}'.format(len(feat_cols), len(selected)))
    return selected


def train_lgbm(X_train, y_train, X_val, y_val, selected_features):
    """训练 LGBM。"""
    import lightgbm as lgb

    X_tr = np.nan_to_num(X_train[selected_features].values, nan=0.0)
    X_va = np.nan_to_num(X_val[selected_features].values, nan=0.0)

    model = lgb.LGBMClassifier(**LGBM_PARAMS)
    model.fit(X_tr, y_train, eval_set=[(X_va, y_val)],
              callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)])

    proba_val = model.predict_proba(X_va)
    pred_val = np.argmax(proba_val, axis=1)
    acc = accuracy_score(y_val, pred_val)
    print('  LGBM 验证准确率: {:.4f}'.format(acc))
    return model, proba_val


def train_cnn1d(wave_train, y_train, wave_val, y_val):
    """训练 CNN1D。"""
    import tensorflow as tf
    from tensorflow import keras

    X_tr = wave_train[..., np.newaxis]
    X_va = wave_val[..., np.newaxis]
    n_classes = NUM_CLASSES

    model = keras.Sequential([
        keras.layers.Conv1D(16, 5, activation='relu', input_shape=(PERIOD, 1)),
        keras.layers.BatchNormalization(),
        keras.layers.Conv1D(32, 5, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling1D(2),
        keras.layers.Conv1D(64, 3, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.GlobalAveragePooling1D(),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(n_classes, activation='softmax'),
    ])

    model.compile(optimizer=keras.optimizers.Adam(CNN1D_LR),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    model.fit(X_tr, y_train, validation_data=(X_va, y_val),
              epochs=CNN1D_EPOCHS, batch_size=CNN1D_BATCH, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])

    proba_val = model.predict(X_va, verbose=0)
    pred_val = np.argmax(proba_val, axis=1)
    acc = accuracy_score(y_val, pred_val)
    print('  CNN1D 验证准确率: {:.4f}'.format(acc))
    return model, proba_val


def train_cnn2d(img_train, y_train, img_val, y_val):
    """训练 CNN2D。"""
    import tensorflow as tf
    from tensorflow import keras

    X_tr = img_train[..., np.newaxis]
    X_va = img_val[..., np.newaxis]
    n_classes = NUM_CLASSES

    model = keras.Sequential([
        keras.layers.Conv2D(16, 3, activation='relu', input_shape=(128, 128, 1)),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling2D(2),
        keras.layers.Conv2D(32, 3, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling2D(2),
        keras.layers.Conv2D(64, 3, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(n_classes, activation='softmax'),
    ])

    model.compile(optimizer=keras.optimizers.Adam(CNN2D_LR),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    model.fit(X_tr, y_train, validation_data=(X_va, y_val),
              epochs=CNN2D_EPOCHS, batch_size=CNN2D_BATCH, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])

    proba_val = model.predict(X_va, verbose=0)
    pred_val = np.argmax(proba_val, axis=1)
    acc = accuracy_score(y_val, pred_val)
    print('  CNN2D 验证准确率: {:.4f}'.format(acc))
    return model, proba_val


def main():
    """主流程。"""
    print('=' * 60)
    print('差分特征负荷识别模型训练')
    print('=' * 60)

    # 1. 加载数据
    print('\n── 加载训练数据 ──')
    df, waves, imgs = load_train_data()

    # 准备标签
    y = df['label_id'].values
    load_names = df['load_name'].values

    # 2. 数据增强
    print('\n── 数据增强 ──')
    df_aug, waves_aug, imgs_aug, y_aug, names_aug = augment_data(
        df, waves, imgs, y, load_names)

    # 3. 划分
    print('\n── 划分数据集 ──')
    (X_tr, y_tr, w_tr, im_tr), (X_va, y_va, w_va, im_va), (X_te, y_te, w_te, im_te) = \
        split_data(df_aug, waves_aug, imgs_aug, y_aug, names_aug)

    # 4. 特征筛选
    print('\n── 特征筛选 ──')
    selected = feature_selection(X_tr, y_tr)
    print('  选中: {}'.format(selected))

    # 5. 训练
    print('\n── 训练 LGBM ──')
    lgbm_model, lgbm_proba = train_lgbm(X_tr, y_tr, X_va, y_va, selected)

    print('\n── 训练 CNN1D ──')
    cnn1d_model, cnn1d_proba = train_cnn1d(w_tr, y_tr, w_va, y_va)

    print('\n── 训练 CNN2D ──')
    cnn2d_model, cnn2d_proba = train_cnn2d(im_tr, y_tr, im_va, y_va)

    # 6. 融合评估
    print('\n── 融合评估 ──')
    w = FUSION_WEIGHTS
    w_sum = w['lgbm'] + w['cnn1d'] + w['cnn2d']
    fused_proba = (w['lgbm'] * lgbm_proba + w['cnn1d'] * cnn1d_proba + w['cnn2d'] * cnn2d_proba) / w_sum
    fused_pred = np.argmax(fused_proba, axis=1)
    fused_acc = accuracy_score(y_va, fused_pred)
    fused_f1 = f1_score(y_va, fused_pred, average='macro', zero_division=0)
    print('  融合验证准确率: {:.4f}  F1(macro): {:.4f}'.format(fused_acc, fused_f1))

    # 7. 测试集评估
    print('\n── 测试集评估 ──')
    X_te_sel = np.nan_to_num(X_te[selected].values, nan=0.0)
    lgbm_te = lgbm_model.predict_proba(X_te_sel)
    cnn1d_te = cnn1d_model.predict(w_te[..., np.newaxis], verbose=0)
    cnn2d_te = cnn2d_model.predict(im_te[..., np.newaxis], verbose=0)
    fused_te = (w['lgbm'] * lgbm_te + w['cnn1d'] * cnn1d_te + w['cnn2d'] * cnn2d_te) / w_sum
    pred_te = np.argmax(fused_te, axis=1)
    acc_te = accuracy_score(y_te, pred_te)
    f1_te = f1_score(y_te, pred_te, average='macro', zero_division=0)
    print('  测试准确率: {:.4f}  F1(macro): {:.4f}'.format(acc_te, f1_te))

    # 分类报告
    target_names = [ID2LABEL[i] for i in range(NUM_CLASSES)]
    print('\n' + classification_report(y_te, pred_te, target_names=target_names,
                                       zero_division=0))

    # 8. 保存模型
    print('\n── 保存模型 ──')
    model_dir = os.path.join(MODEL_DIR, 'diff_final')
    os.makedirs(model_dir, exist_ok=True)

    lgbm_model.booster_.save_model(os.path.join(model_dir, 'lgbm.txt'))
    cnn1d_model.save(os.path.join(model_dir, 'cnn1d.keras'))
    cnn2d_model.save(os.path.join(model_dir, 'cnn2d.keras'))
    with open(os.path.join(model_dir, 'selected_features.txt'), 'w', encoding='utf-8') as f:
        for s in selected:
            f.write(s + '\n')
    with open(os.path.join(model_dir, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'fusion_weights': FUSION_WEIGHTS,
            'num_classes': NUM_CLASSES,
            'labels': LABELS,
            'period': PERIOD,
            'vi_img_size': 128,
        }, f, ensure_ascii=False, indent=2)

    print('  模型保存到: {}'.format(model_dir))
    print('\n训练完成！')


if __name__ == '__main__':
    main()
