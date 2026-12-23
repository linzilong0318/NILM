"""生成金标向量（第二步）：追加 CNN 概率与融合结果，输出 C 头文件。

运行环境：conda tf2
用法：
    conda run -n tf2 python nilm_mcu/tools/gen_golden_vectors.py

输出：nilm_mcu/test/golden_vectors.h
"""
import os
import sys

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
from tensorflow import keras

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import mcu_feature_ref as ref

BASE = os.path.join(ROOT, 'nilm_mcu', 'data', 'golden_base.npz')
MODEL = os.path.join(ROOT, 'nilm_mcu', 'models', 'cnn1d.keras')
OUT = os.path.join(ROOT, 'nilm_mcu', 'test', 'golden_vectors.h')

W_LGBM = 0.4 / 0.7
W_CNN = 0.3 / 0.7


def cfloat(v):
    """C 合法浮点字面量：整数值必须带小数点，如 1 -> 1.0。"""
    s = f'{float(v):.7g}'
    if '.' not in s and 'e' not in s and 'E' not in s:
        s += '.0'
    return s + 'f'


def main():
    d = np.load(BASE, allow_pickle=True)
    FV, FI = d['frame_v'], d['frame_i']
    labels, kinds, status = d['label'], d['kind'], d['status']
    power, feats, lgbm = d['power'], d['feats'], d['lgbm']

    waves = np.asarray([ref.cnn_input(fi.astype(np.float64)) for fi in FI], dtype=np.float32)
    model = keras.models.load_model(MODEL)
    cnn = model.predict(waves[..., None], verbose=0).astype(np.float64)

    fused = W_LGBM * lgbm + W_CNN * cnn
    fused_label = fused.argmax(1)
    for k in range(len(labels)):
        if status[k] != 0:
            fused_label[k] = labels[k]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    n = len(labels)
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write('/* 自动生成：端到端金标向量（Python 参考实现） */\n')
        f.write('#ifndef __GOLDEN_VECTORS_H__\n#define __GOLDEN_VECTORS_H__\n\n')
        f.write('#include <stdint.h>\n\n')
        f.write(f'#define GOLDEN_N_FRAMES {n}\n\n')

        f.write(f'static const int16_t golden_v[{n}][640] = {{\n')
        for row in FV:
            f.write('    {' + ', '.join(str(int(x)) for x in row) + '},\n')
        f.write('};\n\n')

        f.write(f'static const int16_t golden_i[{n}][640] = {{\n')
        for row in FI:
            f.write('    {' + ', '.join(str(int(x)) for x in row) + '},\n')
        f.write('};\n\n')

        f.write(f'static const int golden_status[{n}] = {{'
              + ', '.join(str(int(x)) for x in status) + '};\n')
        f.write(f'static const int golden_label[{n}] = {{'
              + ', '.join(str(int(x)) for x in fused_label) + '};\n')
        f.write(f'static const float golden_power[{n}] = {{'
              + ', '.join(cfloat(x) for x in power) + '};\n\n')

        f.write(f'static const float golden_feats[{n}][15] = {{\n')
        for row in feats:
            f.write('    {' + ', '.join(cfloat(v) for v in row) + '},\n')
        f.write('};\n\n')

        f.write(f'static const float golden_lgbm[{n}][20] = {{\n')
        for row in lgbm:
            f.write('    {' + ', '.join(cfloat(v) for v in row) + '},\n')
        f.write('};\n\n')

        f.write(f'static const float golden_cnn[{n}][20] = {{\n')
        for row in cnn:
            f.write('    {' + ', '.join(cfloat(v) for v in row) + '},\n')
        f.write('};\n\n')

        f.write('#endif /* __GOLDEN_VECTORS_H__ */\n')

    print(f'已生成: {OUT}（{n} 帧）')


if __name__ == '__main__':
    main()
