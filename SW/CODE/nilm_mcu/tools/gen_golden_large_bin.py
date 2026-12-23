"""生成大规模金标（第二步）：追加 float CNN 概率与融合结果，输出 C 可读二进制。

运行环境：conda tf2
用法：
    conda run -n tf2 python nilm_mcu/tools/gen_golden_large_bin.py

输入：nilm_mcu/data/golden_large_base.npz
输出：nilm_mcu/test/golden_large.bin

二进制格式（小端）：
    header: char[4]="NLGB", u32 n, u32 frame_len, u32 n_feat, u32 n_cls
    frame : i16 v[640], i16 i[640],
            u8 true_label, u8 ref_status, u8 ref_lgbm_pred,
            u8 ref_cnn_pred, u8 ref_fused_pred, u8 pad[3],
            f32 ref_power, f32 ref_feat[n_feat],
            f32 ref_lgbm[n_cls], f32 ref_cnn[n_cls]
"""
import os
import struct
import sys

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
from tensorflow import keras

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import mcu_feature_ref as ref

BASE = os.path.join(ROOT, 'nilm_mcu', 'data', 'golden_large_base.npz')
MODEL = os.path.join(ROOT, 'nilm_mcu', 'models', 'cnn1d.keras')
OUT = os.path.join(ROOT, 'nilm_mcu', 'test', 'golden_large.bin')

W_LGBM = 0.4 / 0.7
W_CNN = 0.3 / 0.7


def main():
    d = np.load(BASE, allow_pickle=True)
    V, I = d['frame_v'], d['frame_i']
    Y, status = d['y'], d['status']
    power, feats, lgbm = d['power'], d['feats'], d['lgbm']
    n = len(Y)

    waves = np.asarray([ref.cnn_input(fi.astype(np.float64)) for fi in I], dtype=np.float32)
    model = keras.models.load_model(MODEL)
    cnn = model.predict(waves[..., None], verbose=0).astype(np.float64)

    fused = W_LGBM * lgbm + W_CNN * cnn
    p_lgbm = lgbm.argmax(1)
    p_cnn = cnn.argmax(1)
    p_fused = fused.argmax(1)

    ok = status == 0
    print(f'样本数={n}, 有效帧={int(ok.sum())}, 拒识帧={int((~ok).sum())}')
    print(f'LGBM  float  精度(全部/有效): {(p_lgbm == Y).mean():.4f} / {(p_lgbm[ok] == Y[ok]).mean():.4f}')
    print(f'CNN   float  精度(全部/有效): {(p_cnn == Y).mean():.4f} / {(p_cnn[ok] == Y[ok]).mean():.4f}')
    print(f'融合  float  精度(全部/有效): {(p_fused == Y).mean():.4f} / {(p_fused[ok] == Y[ok]).mean():.4f}')

    with open(OUT, 'wb') as f:
        f.write(b'NLGB')
        f.write(struct.pack('<4I', n, ref.FRAME_LEN, ref.N_FEATURES, 20))
        for k in range(n):
            f.write(np.ascontiguousarray(V[k], dtype='<i2').tobytes())
            f.write(np.ascontiguousarray(I[k], dtype='<i2').tobytes())
            f.write(struct.pack('<5B3x', int(Y[k]), int(status[k]),
                                int(p_lgbm[k]), int(p_cnn[k]), int(p_fused[k])))
            f.write(struct.pack('<f', float(power[k])))
            f.write(np.ascontiguousarray(feats[k], dtype='<f4').tobytes())
            f.write(np.ascontiguousarray(lgbm[k], dtype='<f4').tobytes())
            f.write(np.ascontiguousarray(cnn[k], dtype='<f4').tobytes())

    print(f'已生成: {OUT}（{os.path.getsize(OUT) / 1024 / 1024:.2f} MB）')


if __name__ == '__main__':
    main()
