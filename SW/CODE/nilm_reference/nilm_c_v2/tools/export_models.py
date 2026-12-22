"""导出 LGBM (18 类设备级) 与单周期 1DCNN 为编译期静态 C 数组.

输入:
  nilm_algorithm/models/saved/new_lgbm_cnn_v6_device/
      lgbm.txt, cnn1d_single.keras, labels.txt, feature_names.txt
输出:
  include/lgbm_data.h / src/lgbm_data.c   (LGBM 树 + 标签名)
  include/cnn_data.h  / src/cnn_data.c    (1DCNN 权重)

同时用导出的扁平结构在 Python 中复算前向, 与原始模型输出比对, 保证解析正确。

用法:
  python tools/export_models.py
"""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)                       # nilm_c_v2
ROOT = os.path.dirname(PROJ)                       # nilm_reference
DEFAULT_MODEL_DIR = os.path.join(
    ROOT, 'nilm_algorithm', 'models', 'saved', 'new_lgbm_cnn_v6_device')


def parse_lgbm_txt(path):
    """解析 LightGBM 文本模型 -> 扁平化树数组."""
    trees = []
    cur = None
    with open(path, 'r', encoding='utf-8', errors='ignore') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith('Tree='):
                cur = {}
                trees.append(cur)
                continue
            if cur is None:
                if line.startswith('num_class='):
                    cur_num_class = int(line.split('=', 1)[1])
                    cur = None
                continue
            if '=' not in line:
                continue
            k, v = line.split('=', 1)
            if k == 'num_leaves':
                cur['num_leaves'] = int(v)
            elif k in ('split_feature', 'threshold', 'decision_type',
                       'left_child', 'right_child', 'leaf_value'):
                cur[k] = v.split()
    return trees


def export_lgbm(model_dir, out_inc, out_src):
    lgbm_path = os.path.join(model_dir, 'lgbm.txt')
    trees = parse_lgbm_txt(lgbm_path)
    with open(os.path.join(model_dir, 'labels.txt'), encoding='utf-8') as fh:
        labels = [ln.rstrip('\n').split('\t', 1)[1] for ln in fh if ln.strip()]

    header = ''
    with open(lgbm_path, encoding='utf-8', errors='ignore') as fh:
        for line in fh:
            line = line.strip()
            if line.startswith('num_class='):
                header = line.split('=', 1)[1]
                break
            if line.startswith('Tree='):
                break
    num_class = int(header) if header else len(labels)
    num_trees = len(trees)
    num_iter = num_trees // num_class if num_class else 0

    feat_arr, thr_arr, left_arr, right_arr, leaf_arr = [], [], [], [], []
    tree_in_off, tree_leaf_off = [], []
    in_total = 0
    leaf_total = 0
    for ti, t in enumerate(trees):
        n_leaves = int(t['num_leaves'])
        n_internal = n_leaves - 1
        tree_in_off.append(in_total)
        tree_leaf_off.append(leaf_total)
        if n_internal > 0:
            sf = [int(x) for x in t['split_feature']]
            th = [float(x) for x in t['threshold']]
            dt = [int(x) for x in t.get('decision_type', ['0'] * n_internal)]
            lc = [int(x) for x in t['left_child']]
            rc = [int(x) for x in t['right_child']]
            lv = [float(x) for x in t['leaf_value']]
            for d in dt:
                if d not in (0, 2):
                    raise RuntimeError(f'Tree {ti}: 不支持的 decision_type={d}')
            feat_arr.extend(sf)
            thr_arr.extend(th)
            left_arr.extend(lc)
            right_arr.extend(rc)
            leaf_arr.extend(lv)
            in_total += n_internal
            leaf_total += len(lv)
        else:
            leaf_arr.extend(float(x) for x in t['leaf_value'])
            leaf_total += len(t['leaf_value'])

    assert len(feat_arr) == len(thr_arr) == len(left_arr) == len(right_arr)
    assert len(leaf_arr) == leaf_total

    # C 端为 float 精度: 阈值/叶值按 float32 导出.
    # 阈值按 "向下取整" 到 float32, 保持 (x <= thr) 的分裂语义
    # (例如 0.9999999728 若四舍五入成 1.0, 会把 1.0 判到错误分支).
    thr_arr = np.asarray(thr_arr, dtype=np.float64)
    thr32 = thr_arr.astype(np.float32)
    up = thr32.astype(np.float64) > thr_arr
    if np.any(up):
        thr32[up] = np.nextafter(thr32[up], np.float32(-np.inf))
    thr_arr = thr32
    leaf_arr = np.asarray(leaf_arr, dtype=np.float64)

    # ── 叶值 int16 量化（每类一个对称 scale）──────────────
    # 每个叶节点属于第 (tree_idx % num_class) 类; 同类共用一个 scale,
    # 量化误差 <= max|leaf|/65534 ≈ 4.5e-5, 300 棵树累加后仍远小于 logit 间距.
    leaf_scale = np.zeros(num_class, dtype=np.float64)
    for k in range(num_trees):
        c = k % num_class
        lo = int(tree_leaf_off[k])
        hi = lo + int(trees[k]['num_leaves'])
        if hi > lo:
            leaf_scale[c] = max(leaf_scale[c],
                                float(np.abs(leaf_arr[lo:hi]).max()))
    for c in range(num_class):
        if leaf_scale[c] < 1e-12:
            leaf_scale[c] = 32767.0
        leaf_scale[c] /= 32767.0
    leaf_q = np.zeros(len(leaf_arr), dtype=np.int16)
    for k in range(num_trees):
        c = k % num_class
        lo = int(tree_leaf_off[k])
        hi = lo + int(trees[k]['num_leaves'])
        if hi > lo:
            leaf_q[lo:hi] = np.clip(
                np.rint(leaf_arr[lo:hi] / leaf_scale[c]),
                -32768, 32767).astype(np.int16)

    # 结构数组取值范围检查（int8 子节点 / uint16 偏移）
    if left_arr and (min(left_arr) < -128 or max(left_arr) > 127 or
                     min(right_arr) < -128 or max(right_arr) > 127):
        raise RuntimeError('子节点索引超出 int8 范围')
    if max(tree_in_off) > 65535 or max(tree_leaf_off) > 65535:
        raise RuntimeError('树偏移超出 uint16 范围')

    # ── Python 复算校验 ─────────────────────────────────
    def tree_pred(base_in, base_leaf, cls, x):
        node = 0
        while True:
            f = feat_arr[base_in + node]
            th = thr_arr[base_in + node]
            child = (left_arr[base_in + node] if x[f] <= th
                     else right_arr[base_in + node])
            if child >= 0:
                node = child
            else:
                q = int(leaf_q[base_leaf + (-child - 1)])
                return q * leaf_scale[cls]

    def raw_predict(x):
        raw = np.zeros(num_class, dtype=np.float32)
        for it in range(num_iter):
            for c in range(num_class):
                k = it * num_class + c
                raw[c] += tree_pred(int(tree_in_off[k]),
                                    int(tree_leaf_off[k]), c, x)
        m = raw.max()
        e = np.exp(raw - m)
        return e / e.sum()

    # 用训练缓存里的实际特征行做校验 (若存在)
    ds = os.path.join(ROOT, 'nilm_algorithm', 'outputs',
                      'new_lgbm_cnn_v6_device', 'dataset_v3.csv')
    if os.path.exists(ds):
        import pandas as pd
        df = pd.read_csv(ds).head(8)
        with open(os.path.join(model_dir, 'feature_names.txt'),
                  encoding='utf-8') as fh:
            fcols = [l.strip() for l in fh if l.strip()]
        X = df[fcols].values.astype(np.float64)
        # C 端特征为 float32: 复算时同步降精度, 与导出阈值/叶值保持一致
        X32 = X.astype(np.float32).astype(np.float64)
        P = np.array([raw_predict(X32[i]) for i in range(len(X))])
        # 与 LightGBM 输出比较: 这里只在有 booster 时校验
        try:
            import lightgbm as lgb
            fd, tmp = tempfile.mkstemp(suffix='.txt')
            os.close(fd)
            shutil.copy2(lgbm_path, tmp)
            booster = lgb.Booster(model_file=tmp)
            os.remove(tmp)
            ref = booster.predict(X)
            err = float(np.abs(P - ref).max())
            flip = int((np.argmax(P, axis=1) !=
                        np.argmax(ref, axis=1)).sum())
            print(f'  LGBM 复算校验: max|diff|={err:.3e}, '
                  f'argmax 不一致 {flip}/{len(X)}')
            if flip > 0:
                raise RuntimeError(f'LGBM float32 导出校验失败: {flip} 个样本分类变化')
        except ImportError:
            pass

    # ── 生成 C 文件 ─────────────────────────────────────
    h = []
    h.append('#ifndef NILM_LGBM_DATA_H')
    h.append('#define NILM_LGBM_DATA_H')
    h.append('')
    h.append('#include <stdint.h>')
    h.append('')
    h.append('#ifdef __cplusplus')
    h.append('extern "C" {')
    h.append('#endif')
    h.append('')
    h.append(f'#define NILM_LGBM_NUM_CLASS   {num_class}')
    h.append(f'#define NILM_LGBM_NUM_TREES   {num_trees}')
    h.append(f'#define NILM_LGBM_NUM_ITER    {num_iter}')
    h.append(f'#define NILM_NUM_LABELS       {len(labels)}')
    h.append('')
    h.append('extern const uint8_t  nilm_lgbm_feat[];')
    h.append('extern const float    nilm_lgbm_thr[];')
    h.append('extern const int8_t   nilm_lgbm_left[];')
    h.append('extern const int8_t   nilm_lgbm_right[];')
    h.append('extern const int16_t  nilm_lgbm_leaf[];')
    h.append('extern const float    nilm_lgbm_leaf_scale[];')
    h.append('extern const uint16_t nilm_lgbm_tree_in_off[];')
    h.append('extern const uint16_t nilm_lgbm_tree_leaf_off[];')
    h.append('extern const char *const nilm_label_names[];')
    h.append('')
    h.append('#ifdef __cplusplus')
    h.append('}')
    h.append('#endif')
    h.append('')
    h.append('#endif /* NILM_LGBM_DATA_H */')
    with open(os.path.join(out_inc, 'lgbm_data.h'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(h) + '\n')

    def fmt_array(ctype, name, vals, fmt, per_line=16):
        out = [f'const {ctype} {name}[{len(vals)}] = {{']
        for i in range(0, len(vals), per_line):
            chunk = vals[i:i + per_line]
            out.append('    ' + ', '.join(fmt % v for v in chunk) + ',')
        out.append('};')
        out.append('')
        return out

    c = ['#include "lgbm_data.h"', '']
    c += fmt_array('uint8_t', 'nilm_lgbm_feat', feat_arr, '%d', 32)
    c += fmt_array('float', 'nilm_lgbm_thr', thr_arr, '%.9g', 8)
    c += fmt_array('int8_t', 'nilm_lgbm_left', left_arr, '%d', 32)
    c += fmt_array('int8_t', 'nilm_lgbm_right', right_arr, '%d', 32)
    c += fmt_array('int16_t', 'nilm_lgbm_leaf', leaf_q, '%d', 16)
    c += fmt_array('float', 'nilm_lgbm_leaf_scale', leaf_scale, '%.9g', 8)
    c += fmt_array('uint16_t', 'nilm_lgbm_tree_in_off', tree_in_off, '%d', 20)
    c += fmt_array('uint16_t', 'nilm_lgbm_tree_leaf_off', tree_leaf_off,
                   '%d', 20)
    c.append(f'const char *const nilm_label_names[{len(labels)}] = {{')
    for lab in labels:
        c.append(f'    "{lab}",')
    c.append('};')
    c.append('')
    with open(os.path.join(out_src, 'lgbm_data.c'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(c))
    print(f'  LGBM: classes={num_class}, trees={num_trees}, '
          f'internal_nodes={len(feat_arr)}, leaves={len(leaf_arr)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', default=DEFAULT_MODEL_DIR)
    ap.add_argument('--out-inc', default=os.path.join(PROJ, 'include'))
    ap.add_argument('--out-src', default=os.path.join(PROJ, 'src'))
    args = ap.parse_args()
    os.makedirs(args.out_inc, exist_ok=True)
    os.makedirs(args.out_src, exist_ok=True)
    print('导出 LGBM 模型...')
    export_lgbm(args.model_dir, args.out_inc, args.out_src)
    print('CNN 由 tools/convert_cnn_nnom.py 导出为 NNoM int8 模型 '
          '(include/nnom_cnn_model.h)')
    print('完成.')


if __name__ == '__main__':
    main()
