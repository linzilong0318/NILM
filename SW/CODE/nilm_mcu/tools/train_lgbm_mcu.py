"""训练 MCU 版精简 LGBM（5 周期窗口，15 维固定特征）。

运行环境：conda ml_env（lightgbm 4.7.0）
用法：
    conda run -n ml_env python nilm_mcu/tools/train_lgbm_mcu.py

输出：
    nilm_mcu/models/lgbm.txt
    nilm_mcu/data/split_indices.npz   （与 CNN 训练共用同一划分）
    nilm_mcu/models/lgbm_metrics.json
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import mcu_feature_ref as ref

DATA = os.path.join(ROOT, 'nilm_mcu', 'data', 'dataset_5cycle.npz')
MODEL_DIR = os.path.join(ROOT, 'nilm_mcu', 'models')
SEED = 42


def split_indices(y, loads):
    idx = np.arange(len(y))
    tr_val, te = train_test_split(idx, test_size=0.15, random_state=SEED, stratify=loads)
    tr, va = train_test_split(tr_val, test_size=0.176, random_state=SEED, stratify=loads[tr_val])
    return tr, va, te


def main():
    d = np.load(DATA, allow_pickle=True)
    X, y, loads = d['X_feat'], d['y'], d['load']
    tr, va, te = split_indices(y, loads)

    os.makedirs(MODEL_DIR, exist_ok=True)
    np.savez(os.path.join(ROOT, 'nilm_mcu', 'data', 'split_indices.npz'),
             train=tr, val=va, test=te)

    params = dict(
        objective='multiclass',
        num_class=ref.__dict__.get('NUM_CLASSES', 20),
        num_leaves=15,
        learning_rate=0.1,
        n_estimators=50,          # 50 轮 × 20 类 = 1000 棵树，Flash 预算内
        min_child_samples=10,
        feature_fraction=0.9,
        bagging_fraction=0.8,
        bagging_freq=1,
        reg_lambda=1.0,
        random_state=SEED,
        verbose=-1,
        force_col_wise=True,
    )
    params['num_class'] = 20

    ds_tr = lgb.Dataset(X[tr], label=y[tr], feature_name=ref.FEATURE_NAMES)
    ds_va = lgb.Dataset(X[va], label=y[va], reference=ds_tr)
    booster = lgb.train(params, ds_tr, valid_sets=[ds_va],
                        callbacks=[lgb.early_stopping(20, verbose=False)])

    proba_va = booster.predict(X[va])
    proba_te = booster.predict(X[te])
    acc_va = accuracy_score(y[va], proba_va.argmax(1))
    acc_te = accuracy_score(y[te], proba_te.argmax(1))
    f1_te = f1_score(y[te], proba_te.argmax(1), average='macro', zero_division=0)

    print(f'LGBM 验证准确率: {acc_va:.4f}')
    print(f'LGBM 测试准确率: {acc_te:.4f}  F1(macro): {f1_te:.4f}')
    print(f'树数量: {booster.num_trees()}')

    model_path = os.path.join(MODEL_DIR, 'lgbm.txt')
    # LightGBM 原生保存不支持非 ASCII 路径，先写临时目录再移动
    import shutil
    import tempfile
    tmp_path = os.path.join(tempfile.gettempdir(), 'nilm_lgbm_tmp.txt')
    booster.save_model(tmp_path)
    shutil.move(tmp_path, model_path)

    metrics = dict(acc_val=float(acc_va), acc_test=float(acc_te),
                   f1_test=float(f1_te), n_trees=int(booster.num_trees()),
                   n_features=len(ref.FEATURE_NAMES))
    with open(os.path.join(MODEL_DIR, 'lgbm_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    print(f'保存: {model_path}')


if __name__ == '__main__':
    main()
