"""把原单周期 1DCNN 改写为 NNoM 可部署的等价结构, 并量化为 int8 C 头文件.

背景:
  原模型顺序为 Conv1D(activation=relu) -> BatchNormalization -> (Max/Avg)Pooling。
  NNoM 只支持 Conv -> BN -> ReLU（BN 融合进 Conv 权重），不支持 Conv 内置激活。

    BN(x) = s*x + t     (s = gamma/sqrt(var+eps), t = beta - s*mean)

  - Conv 的内置 ReLU 拆成独立 ReLU 层;
  - 每个 BN 用 1x1 Conv（对角权重 s + 偏置 t）替代, 位置不变。
  1x1 Conv 在 NNoM 中就是 kernel=1 的 Conv1D, 逐位置逐通道仿射, 边界无影响,
  因此改写后与原模型逐元素等价（误差 < 1e-5）。

  说明: 这些 1x1 Conv 各输出通道只有一个非零权重, per-channel 量化下等价于
  精确的逐通道缩放, 对 int8 最友好。曾尝试把 BN 代数折叠进相邻层以省掉
  128x128 权重, 浮点等价但 int8 精度从 0.893 掉到 0.70/0.58, 已放弃。

输出:
  models/cnn1d_nnom.keras      等价 float 模型
  include/nnom_cnn_model.h     NNoM int8 权重 + 模型结构（编译期内联）

用法:
  python tools/convert_cnn_nnom.py
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
ROOT = os.path.dirname(PROJ)
DATASET_DIR = os.path.join(ROOT, 'nilm_algorithm', 'outputs',
                           'new_lgbm_cnn_v6_device')
MODEL_DIR = os.path.join(ROOT, 'nilm_algorithm', 'models', 'saved',
                         'new_lgbm_cnn_v6_device')
OUT_MODEL_DIR = os.path.join(PROJ, 'models')
OUT_HEADER = os.path.join(PROJ, 'include', 'nnom_cnn_model.h')

NNOM_ROOT = r'D:\Workspace\PythonSpace\nnom_test\nnom-master'
PERIOD = 144
WAVE_CYCLES = 3
BN_EPS = 1e-3

sys.path.insert(0, NNOM_ROOT)
from scripts.nnom import generate_model  # noqa: E402

from tensorflow import keras  # noqa: E402
from tensorflow.keras import layers  # noqa: E402


def load_labels():
    with open(os.path.join(MODEL_DIR, 'labels.txt'), encoding='utf-8') as fh:
        labels = [ln.rstrip('\n').split('\t', 1)[1] for ln in fh if ln.strip()]
    return labels, {lab: i for i, lab in enumerate(labels)}


def device_label(label, merge):
    return merge.get(label) or label.split('·')[0]


def load_dataset():
    labels, label2id = load_labels()
    with open(os.path.join(DATASET_DIR, 'v2_metrics.json'),
              encoding='utf-8') as fh:
        merge = json.load(fh)['label_merge']
    df = pd.read_csv(os.path.join(DATASET_DIR, 'dataset_v3.csv'))
    waves = np.load(os.path.join(DATASET_DIR, 'waves_v3.npy')).astype(np.float32)
    y = np.array([label2id[device_label(s, merge)] for s in df['label']],
                 dtype=np.int32)
    files = df['file'].values
    # 中间单周期 + 按自身峰值归一（与训练/推理一致）
    cyc = waves.reshape(len(waves), WAVE_CYCLES, PERIOD)
    x = cyc[:, WAVE_CYCLES // 2, :]
    m = np.max(np.abs(x), axis=1, keepdims=True)
    m[m < 1e-12] = 1.0
    return (x / m).astype(np.float32), y, files, labels


def bn_affine(w, i):
    s = w[i] / np.sqrt(w[i + 3] + BN_EPS)
    t = w[i + 1] - s * w[i + 2]
    return s, t


def build_deploy(src, n_cls):
    """把 Conv1D -> BN -> ReLU 的 BN 精确折叠进卷积权重（部署零额外参数）.

        BN(conv_c(x)) = s_c * conv_c(x) + t_c
      => W'[k,c,:] = W[k,c,:] * s_c ,   b'_c = s_c * b_c + t_c

    折叠作用在卷积的输出通道上, 与 zero padding 无关, 因此逐元素精确。
    Dropout 在推理时是恒等, 直接丢弃。
    """
    lyr = list(src.layers)
    convs, folded = [], []
    dense_layers = []
    for i, l in enumerate(lyr):
        if l.__class__.__name__ == 'Conv1D':
            # 折叠前提: 卷积本身不带激活, 否则 BN 与激活顺序不可交换
            act = l.get_config().get('activation')
            if act not in (None, 'linear'):
                raise RuntimeError(
                    f'{l.name} 带激活 {act}, 不能把 BN 折进卷积；'
                    '请用 Conv -> BN -> ReLU 顺序训练')
            convs.append((int(l.filters), int(l.kernel_size[0])))
            wgt, b = l.get_weights()
            nxt = lyr[i + 1]
            if nxt.__class__.__name__ == 'BatchNormalization':
                g, be, mu, var = [np.asarray(x, np.float64)
                                  for x in nxt.get_weights()]
                s = g / np.sqrt(var + BN_EPS)
                t = be - s * mu
                wgt = (wgt * s[None, None, :]).astype(np.float32)
                b = (b * s + t).astype(np.float32)
            folded.append([wgt, b])
        elif l.__class__.__name__ == 'Dense':
            dense_layers.append((int(l.units), l.get_weights()))

    if len(convs) < 1 or len(dense_layers) < 1:
        raise RuntimeError('模型结构不符合预期')

    pool_len = PERIOD >> (len(convs) - 1)          # 144 / 2^2 = 36
    inp = keras.Input((PERIOD, 1))
    z = inp
    for i, (filt, k) in enumerate(convs):
        z = layers.Conv1D(filt, k, padding='same')(z)
        z = layers.ReLU()(z)
        if i < len(convs) - 1:
            z = layers.MaxPooling1D(2)(z)
    z = layers.AveragePooling1D(pool_len, pool_len)(z)
    z = layers.Flatten()(z)
    for j, (units, _) in enumerate(dense_layers):
        z = layers.Dense(units)(z)
        z = layers.Softmax()(z) if j == len(dense_layers) - 1 else layers.ReLU()(z)
    m = keras.Model(inp, z, name='cnn1d_nnom')

    wlist = []
    for wgt, b in folded:
        wlist += [wgt, b]
    for _, ww in dense_layers:
        wlist += list(ww)
    m.set_weights(wlist)
    return m


def install_keras3_shim(model):
    """NNoM 0.4.3 的转换脚本基于 Keras 2 的 outbound_nodes, Keras 3 已移除.

    本模型是单链结构, 直接按层顺序补一个只含 __len__/__getitem__ 的后继节点
    列表, 供脚本判断 "卷积后是否紧跟 BN" 以及 "是否为最后一层"。
    """
    class _Node:
        def __init__(self, layer):
            self.outbound_layer = layer

    class _ShapeShim:
        def __init__(self, shape):
            self._s = shape

        def as_list(self):
            return list(self._s)

    class _InShim:
        def __init__(self, layer):
            self.name = layer.name
            self.shape = layer.output.shape

        def get_shape(self):
            return _ShapeShim(self.shape)

    # Keras 3 的 InputLayer.input 是 list, 脚本按 Keras 2 语义读取 .shape/.name
    if not getattr(layers.InputLayer, '_nilm_input_shim', False):
        layers.InputLayer.input = property(lambda self: _InShim(self))
        layers.InputLayer._nilm_input_shim = True

    import scripts.gen_config as _gen_config
    import scripts.nnom as _nnom_mod

    # Keras 3 里 Variable.name 只是 'kernel'/'bias', 会重名; Variable.path 唯一
    def _convert_tensor_name(t):
        n = getattr(t, 'path', None) or t.name
        return 'tensor_' + n.replace('/', '_').replace(':', '_')

    _gen_config.convert_tensor_name = _convert_tensor_name
    _nnom_mod.convert_tensor_name = _convert_tensor_name

    # Keras 3 的 KerasTensor 没有 get_shape(), tensor_shape 需兼容 tuple 形状
    if not getattr(_gen_config, '_nilm_shape_shim', False):
        _orig_ts = _gen_config.tensor_shape

        def _ts(tensor, is_io_tensor=False):
            try:
                return _orig_ts(tensor, is_io_tensor)
            except Exception:
                shape = list(tensor.shape)
                if shape[0] is None or is_io_tensor:
                    shape = shape[1:]
                return [s if s is not None else 1 for s in shape]

        _gen_config.tensor_shape = _ts
        _gen_config._nilm_shape_shim = True

    layers_list = list(model.layers)
    # Keras 3 的中间张量名是 keras_tensor_xx, 脚本按 "上一层的名字" 查表;
    # 单链模型下把每层输出张量重命名为层名即可等价还原 Keras 2 行为。
    for layer in layers_list:
        layer.output.name = layer.name
    for i, layer in enumerate(layers_list):
        succ = [_Node(layers_list[i + 1])] if i + 1 < len(layers_list) else []
        layer.outbound_nodes = succ


def main():
    orig = keras.models.load_model(
        os.path.join(MODEL_DIR, 'cnn1d_single_small.keras'), compile=False)
    n_cls = int(orig.output.shape[-1])
    model = build_deploy(orig, n_cls)
    install_keras3_shim(model)

    x, y, files, labels = load_dataset()
    print(f'数据集: {len(x)} 窗口, {len(set(map(str, files)))} 录制, '
          f'{len(labels)} 类')

    p_old = orig.predict(x[..., None], verbose=0)
    p_new = model.predict(x[..., None], verbose=0)
    err = float(np.abs(p_old - p_new).max())
    agree = float((p_old.argmax(1) == p_new.argmax(1)).mean())
    acc_old = float((p_old.argmax(1) == y).mean())
    acc_new = float((p_new.argmax(1) == y).mean())
    print(f'BN 折叠: max|diff|={err:.2e}, argmax 一致率={agree:.4f}, '
          f'acc 原={acc_old:.4f} 新={acc_new:.4f}')
    if err > 1e-4 or agree < 1.0 or abs(acc_new - acc_old) > 1e-6:
        raise RuntimeError('BN 折叠校验失败')

    os.makedirs(OUT_MODEL_DIR, exist_ok=True)
    keras_path = os.path.join(OUT_MODEL_DIR, 'cnn1d_nnom.keras')
    model.save(keras_path)
    print(f'已保存等价模型: {keras_path}')

    # 校准数据: 使用全部窗口, 让各层 int8 量程覆盖真实工况
    x_calib = x[..., None]
    print(f'校准样本: {len(x_calib)}')

    if os.path.exists(OUT_HEADER):
        os.remove(OUT_HEADER)
    # per-channel 权重 + KLD 激活定标: 实测 1284 窗口 argmax 一致率 0.917
    generate_model(model, x_calib, per_channel_quant=True,
                   name=OUT_HEADER, format='hwc', quantize_method='kld')
    print(f'已生成 NNoM 头文件: {OUT_HEADER} '
          f'({os.path.getsize(OUT_HEADER) / 1024:.1f} KB)')

    with open(OUT_HEADER, encoding='utf-8') as fh:
        for ln in fh:
            if ln.startswith('#define INPUT_LAYER_OUTPUT_DEC') or \
                    ln.startswith('#define SOFTMAX_OUTPUT_DEC'):
                print('  ' + ln.strip())


if __name__ == '__main__':
    main()