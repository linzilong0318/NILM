"""把 LightGBM 模型导出为 MCU 可用的紧凑 C 表。

运行环境：conda ml_env
用法：
    conda run -n ml_env python nilm_mcu/tools/export_lgbm_c.py

输出：
    nilm_mcu/model/lgbm_model.c/.h

数据布局（按树顺序连续存放，避免每节点 16B 对齐浪费）：
    thresholds  float32 [n_internal_total]
    leaf_values float32 [n_leaves_total]
    children    int8    [2 * n_internal_total]   （本树内节点索引）
    features    uint8   [n_internal_total]
    trees       lgbm_tree_t [n_trees]            （各数组起始偏移）
"""
import os
import shutil
import sys
import tempfile

import numpy as np
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MODEL_DIR = os.path.join(ROOT, 'nilm_mcu', 'models')
OUT_DIR = os.path.join(ROOT, 'nilm_mcu', 'model')
DATA = os.path.join(ROOT, 'nilm_mcu', 'data', 'dataset_5cycle.npz')


def load_booster():
    src = os.path.join(MODEL_DIR, 'lgbm.txt')
    tmp = os.path.join(tempfile.gettempdir(), 'nilm_lgbm_load.txt')
    shutil.copyfile(src, tmp)
    return lgb.Booster(model_file=tmp)


def flatten_tree(node, thr, leaf, child, feat, out):
    """DFS 重排：先记录引用，遍历完再统一编号（内部 0..L-1，叶子 L..2L-1）。"""
    if 'leaf_value' in node and 'split_feature' not in node:
        out['leaves'].append(float(node['leaf_value']))
        return ('leaf', len(out['leaves']) - 1)

    my = len(out['internal'])
    out['internal'].append(None)
    feat.append(int(node['split_feature']))
    thr.append(np.float32(node['threshold']))
    left = flatten_tree(node['left_child'], thr, leaf, child, feat, out)
    right = flatten_tree(node['right_child'], thr, leaf, child, feat, out)
    out['internal'][my] = (left, right)
    return ('node', my)


def main():
    booster = load_booster()
    dump = booster.dump_model()
    n_class = dump['num_class']
    trees = dump['tree_info']
    n_class_per_iter = dump['num_tree_per_iteration']
    n_iter = len(trees) // n_class if n_class else len(trees)

    thr_all, leaf_all, child_all, feat_all = [], [], [], []
    meta = []
    n_thr = n_leaf = n_child = n_feat = 0

    for t in trees:
        out = {'internal': [], 'leaves': []}
        thr, leaf, child, feat = [], [], [], []
        flatten_tree(t['tree_structure'], thr, leaf, child, feat, out)

        n_int = len(out['internal'])
        meta.append((n_thr, n_leaf, n_child, n_feat, n_int))
        thr_all.extend(thr)
        feat_all.extend(feat)
        for ref_l, ref_r in out['internal']:
            for ref in (ref_l, ref_r):
                kind, idx = ref
                child_all.append(idx if kind == 'node' else n_int + idx)
        leaf_all.extend(out['leaves'])
        n_thr += n_int
        n_leaf += len(out['leaves'])
        n_child += 2 * n_int
        n_feat += n_int

    print(f'树数={len(trees)}, 类别={n_class}, 迭代={n_iter}')
    print(f'阈值={n_thr}, 叶子={n_leaf}, 子索引={n_child}, 特征={n_feat}')
    print(f'数据量约 {(n_thr * 4 + n_leaf * 4 + n_child + n_feat) / 1024:.1f} KB')

    os.makedirs(OUT_DIR, exist_ok=True)
    h_path = os.path.join(OUT_DIR, 'lgbm_model.h')
    c_path = os.path.join(OUT_DIR, 'lgbm_model.c')

    with open(h_path, 'w', encoding='utf-8') as f:
        f.write('/* 自动生成：LightGBM 精简模型（5 周期 / 15 维特征） */\n')
        f.write('#ifndef __LGBM_MODEL_H__\n#define __LGBM_MODEL_H__\n\n')
        f.write('#include <stdint.h>\n\n')
        f.write(f'#define LGBM_N_CLASSES   {n_class}\n')
        f.write(f'#define LGBM_N_TREES     {len(trees)}\n')
        f.write(f'#define LGBM_N_ITER      {n_iter}\n')
        f.write(f'#define LGBM_N_FEATURES  15\n\n')
        f.write('typedef struct {\n')
        f.write('    uint16_t thr_off;\n')
        f.write('    uint16_t leaf_off;\n')
        f.write('    uint16_t child_off;\n')
        f.write('    uint16_t feat_off;\n')
        f.write('    uint8_t  n_internal;\n')
        f.write('} lgbm_tree_t;\n\n')
        f.write('extern const float s_lgbm_threshold[];\n')
        f.write('extern const float s_lgbm_leaf[];\n')
        f.write('extern const int8_t s_lgbm_children[];\n')
        f.write('extern const uint8_t s_lgbm_feature[];\n')
        f.write('extern const lgbm_tree_t s_lgbm_trees[LGBM_N_TREES];\n\n')
        f.write('#endif /* __LGBM_MODEL_H__ */\n')

    def write_array(f, ctype, name, values, fmt):
        f.write(f'const {ctype} {name}[{len(values)}] = {{\n')
        for i in range(0, len(values), 12):
            row = ', '.join(fmt(v) for v in values[i:i + 12])
            f.write(f'    {row},\n')
        f.write('};\n\n')

    with open(c_path, 'w', encoding='utf-8') as f:
        f.write('/* 自动生成：LightGBM 精简模型数据表 */\n')
        f.write('#include "lgbm_model.h"\n\n')
        write_array(f, 'float', 's_lgbm_threshold', thr_all, lambda v: f'{v:.9g}f')
        write_array(f, 'float', 's_lgbm_leaf', leaf_all, lambda v: f'{v:.9g}f')
        write_array(f, 'int8_t', 's_lgbm_children', child_all, lambda v: str(int(v)))
        write_array(f, 'uint8_t', 's_lgbm_feature', feat_all, lambda v: str(int(v)))
        f.write(f'const lgbm_tree_t s_lgbm_trees[{len(meta)}] = {{\n')
        for thr_o, leaf_o, child_o, feat_o, n_int in meta:
            f.write(f'    {{{thr_o}, {leaf_o}, {child_o}, {feat_o}, {n_int}}},\n')
        f.write('};\n')

    # Python 侧复算，验证导出结构与 booster.predict 一致
    d = np.load(DATA, allow_pickle=True)
    X, yv = d['X_feat'], d['y']
    s = np.load(os.path.join(ROOT, 'nilm_mcu', 'data', 'split_indices.npz'))
    te = s['test'][:300]

    def tree_eval(ti, x):
        thr_o, leaf_o, child_o, feat_o, n_int = meta[ti]
        node = 0
        while node < n_int:
            fi = feat_all[feat_o + node]
            if x[fi] <= thr_all[thr_o + node]:
                node = child_all[child_o + 2 * node]
            else:
                node = child_all[child_o + 2 * node + 1]
        return leaf_all[leaf_o + (node - n_int)]

    scores = np.zeros((len(te), n_class), dtype=np.float64)
    for k, i in enumerate(te):
        for c in range(n_class):
            ssum = 0.0
            for it in range(n_iter):
                ssum += tree_eval(it * n_class + c, X[i])
            scores[k, c] = ssum
    p = np.exp(scores - scores.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    ref = booster.predict(X[te])
    print(f'导出复算与 LightGBM 最大概率偏差: {np.abs(p - ref).max():.3e}')
    print(f'导出复算准确率: {(p.argmax(1) == yv[te]).mean():.4f}')
    print(f'已生成: {h_path}')
    print(f'已生成: {c_path}')


if __name__ == '__main__':
    main()

