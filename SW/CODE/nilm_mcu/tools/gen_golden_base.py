"""生成金标向量（第一步）：帧检测/功率/特征/LGBM 期望值。

运行环境：conda ml_env
用法：
    conda run -n ml_env python nilm_mcu/tools/gen_golden_base.py

输出：nilm_mcu/data/golden_base.npz
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import mcu_feature_ref as ref

DATA = os.path.join(ROOT, 'nilm_mcu', 'data', 'dataset_5cycle.npz')
SPLIT = os.path.join(ROOT, 'nilm_mcu', 'data', 'split_indices.npz')
MODEL = os.path.join(ROOT, 'nilm_mcu', 'models', 'lgbm.txt')


def main():
    import shutil
    import tempfile
    import lightgbm as lgb

    d = np.load(DATA, allow_pickle=True)
    FV, FI, y = d['frame_v'], d['frame_i'], d['y']
    s = np.load(SPLIT)
    te = s['test']

    picks = []
    for c in range(20):
        picks.extend(te[y[te] == c][:2].tolist())

    frames_v = [FV[k].copy() for k in picks]
    frames_i = [FI[k].copy() for k in picks]
    labels = [int(y[k]) for k in picks]
    kinds = ['normal'] * len(picks)

    # 边界用例：无电压、无负载、投切暂态
    k0 = picks[0]
    frames_v.append(np.zeros(ref.FRAME_LEN, dtype=np.int16))
    frames_i.append(FI[k0].copy())
    labels.append(-2)
    kinds.append('no_voltage')

    frames_v.append(FV[k0].copy())
    frames_i.append(np.rint(FI[k0] * 0.001).astype(np.int16))
    labels.append(-1)
    kinds.append('no_load')

    fi = FI[k0].copy()
    fi[3 * ref.PERIOD:] = np.rint(fi[3 * ref.PERIOD:] * 0.2).astype(np.int16)
    frames_v.append(FV[k0].copy())
    frames_i.append(fi)
    labels.append(-2)
    kinds.append('transient')

    status, power, feats, lgbm = [], [], [], []
    tmp = os.path.join(tempfile.gettempdir(), 'nilm_golden_lgbm.txt')
    shutil.copyfile(MODEL, tmp)
    booster = lgb.LGBMClassifier()
    booster = lgb.Booster(model_file=tmp)

    for v16, i16, lab in zip(frames_v, frames_i, labels):
        vf = v16.astype(np.float64)
        iff = i16.astype(np.float64)
        st, _ = ref.frame_check(vf, iff)
        allf = ref.extract_all(vf, iff)
        status.append(st)
        power.append(allf['power']['p_active'])
        feats.append(allf['vector'])
        if st == 0:
            lgbm.append(booster.predict(np.asarray(allf['vector'], dtype=np.float32)[None])[0])
        else:
            lgbm.append(np.zeros(20))

    np.savez(os.path.join(ROOT, 'nilm_mcu', 'data', 'golden_base.npz'),
             frame_v=np.asarray(frames_v, dtype=np.int16),
             frame_i=np.asarray(frames_i, dtype=np.int16),
             label=np.asarray(labels, dtype=np.int32),
             kind=np.asarray(kinds),
             status=np.asarray(status, dtype=np.int32),
             power=np.asarray(power, dtype=np.float64),
             feats=np.asarray(feats, dtype=np.float64),
             lgbm=np.asarray(lgbm, dtype=np.float64))
    print(f'金标基础数据: {len(labels)} 帧（含 {kinds.count("no_load")} 无负载、'
          f'{kinds.count("transient")} 投切、{kinds.count("no_voltage")} 无电压）')


if __name__ == '__main__':
    main()
