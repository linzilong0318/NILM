"""生成大规模金标（第一步）：从 5 周期数据集抽样 50 帧/类，计算参考特征/功率/LGBM。

运行环境：conda ml_env
用法：
    conda run -n ml_env python nilm_mcu/tools/gen_golden_large_base.py

输出：
    nilm_mcu/data/golden_large_base.npz
        frame_v/frame_i int16 [1000,640]
        y int32 [1000]                真实类别
        status int32 [1000]           参考帧检测结果 0/1/2
        power float64 [1000]          参考有功功率
        feats float64 [1000,15]       参考特征（与 C 顺序一致）
        lgbm  float64 [1000,20]       参考 LGBM 概率
"""
import os
import shutil
import sys
import tempfile

import numpy as np
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import mcu_feature_ref as ref

DATA = os.path.join(ROOT, 'nilm_mcu', 'data', 'dataset_5cycle.npz')
SPLIT = os.path.join(ROOT, 'nilm_mcu', 'data', 'split_indices.npz')
MODEL = os.path.join(ROOT, 'nilm_mcu', 'models', 'lgbm.txt')
OUT = os.path.join(ROOT, 'nilm_mcu', 'data', 'golden_large_base.npz')

N_CLASS = 20
PER_CLASS = 50


def load_booster():
    tmp = os.path.join(tempfile.gettempdir(), 'nilm_lgbm_large.txt')
    shutil.copyfile(MODEL, tmp)
    return lgb.Booster(model_file=tmp)


def main():
    d = np.load(DATA, allow_pickle=True)
    y = d['y']
    fv, fi = d['frame_v'], d['frame_i']

    # 只在训练时留出的 test 划分上抽样，避免用训练样本评估
    test_idx = set(np.load(SPLIT)['test'].tolist())

    idx = []
    for c in range(N_CLASS):
        cand = np.array([i for i in np.flatnonzero(y == c) if int(i) in test_idx],
                        dtype=np.int64)
        if len(cand) < PER_CLASS:
            raise RuntimeError(f'class {c} 的 test 样本不足 {PER_CLASS} 个（只有 {len(cand)}）')
        # 等间隔抽样：相邻样本至少相隔约 10 个窗口（≈1280 采样点），尽量不重叠
        pick = np.linspace(0, len(cand) - 1, PER_CLASS).astype(np.int64)
        idx.extend(cand[pick].tolist())
    idx = np.array(idx, dtype=np.int64)

    V = fv[idx]
    I = fi[idx]
    Y = y[idx].astype(np.int64)
    n = len(idx)

    feats = np.zeros((n, ref.N_FEATURES), dtype=np.float64)
    power = np.zeros(n, dtype=np.float64)
    status = np.zeros(n, dtype=np.int64)
    for k in range(n):
        v = V[k].astype(np.float64)
        i = I[k].astype(np.float64)
        r = ref.extract_all(v, i)
        feats[k] = r['vector']
        power[k] = r['power']['p_active']
        status[k] = ref.frame_check(v, i)[0]

    booster = load_booster()
    lgbm = booster.predict(feats)

    print(f'样本数={n}, 类别数={N_CLASS}, 每类={PER_CLASS}')
    print(f'参考帧状态分布 [OK, NO_LOAD, INVALID]: {np.bincount(status, minlength=3)}')
    print(f'LGBM 参考精度(全部帧): {(lgbm.argmax(1) == Y).mean():.4f}')

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, frame_v=V, frame_i=I, y=Y, status=status,
                        power=power, feats=feats, lgbm=lgbm)
    print(f'已生成: {OUT}')


if __name__ == '__main__':
    main()
