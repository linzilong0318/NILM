"""NILM 负荷识别服务测试客户端。

演示如何调用 /predict 和 /predict/batch 接口，
以及使用 test_samples.csv 进行批量准确率测试。

运行：
  python test_client.py              # 运行全部测试
  python test_client.py --csv-only   # 仅运行 CSV 批量测试
"""
import os
import sys
import argparse

import requests
import pandas as pd

BASE_URL = 'http://127.0.0.1:8000'
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_samples.csv')


def test_single():
    """测试单条推理。"""
    # 构造 30 维特征向量（前 20 维有效，后 10 维填 0）
    # 示例：一个约 2000W 的负载开启事件
    features = [
        2200.0,    # 0  post_p      事件后有功功率
        150.0,     # 1  post_q      事件后无功功率
        30.0,      # 2  pre_q       事件前无功功率
        200.0,     # 3  pre_p       事件前有功功率
        0.02,      # 4  delta_i5_ratio
        0.01,      # 5  delta_i3
        2000.0,    # 6  delta_p     有功功率变化量
        120.0,     # 7  delta_q     无功功率变化量
        0.01,      # 8  delta_i3_ratio
        0.003,     # 9  delta_y_imag
        2003.6,    # 10 delta_s     视在功率变化量
        0.91,      # 11 p_ratio     功率变化比
        0.005,     # 12 delta_i7
        0.008,     # 13 delta_i7_ratio
        15.0,      # 14 delta_y_angle
        0.004,     # 15 delta_y_mag
        8.7,       # 16 delta_rms   电流RMS变化
        0.02,      # 17 delta_i5
        0.001,     # 18 delta_y_real
        0.998,     # 19 delta_pf    功率因数变化
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  # 20~29 预留
    ]

    resp = requests.post('{}/predict'.format(BASE_URL), json={'features': features})
    data = resp.json()

    print('── 单条推理结果 ──')
    print('  设备: {} (ID={})'.format(data['device'], data['label_id']))
    print('  置信度: {:.4f}'.format(data['confidence']))
    print('  负载功率: {} W'.format(data['device_power']))
    print('  事件前功率: {} W'.format(data['pre_power']))
    print('  事件后功率: {} W'.format(data['post_power']))

    # 打印 Top-5 概率
    probs = sorted(data['probabilities'].items(), key=lambda x: -x[1])
    print('  Top-5 概率:')
    for name, prob in probs[:5]:
        print('    {}: {:.6f}'.format(name, prob))


def test_batch():
    """测试批量推理。"""
    features_list = [
        # 示例 1
        [2200, 150, 30, 200, 0.02, 0.01, 2000, 120, 0.01, 0.003,
         2003, 0.91, 0.005, 0.008, 15, 0.004, 8.7, 0.02, 0.001, 0.998,
         0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        # 示例 2
        [250, 80, 20, 100, 0.15, 0.03, 150, 60, 0.12, 0.008,
         161.6, 0.6, 0.02, 0.06, 35, 0.009, 0.65, 0.04, 0.005, 0.928,
         0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ]

    resp = requests.post('{}/predict/batch'.format(BASE_URL),
                         json={'features_list': features_list})
    data = resp.json()

    print('\n── 批量推理结果 ──')
    for i, r in enumerate(data['results']):
        print('  [{}] {} (置信度 {:.4f}, 功率 {}W)'.format(
            i, r['device'], r['confidence'], r['device_power']))


def test_csv_batch():
    """使用 test_samples.csv 进行批量准确率测试。

    CSV 格式：f0~f19, r0~r9, label
    共 100 条样本，覆盖 19 个负载类别。
    """
    if not os.path.exists(CSV_PATH):
        print('  [跳过] 未找到 test_samples.csv: {}'.format(CSV_PATH))
        return

    df = pd.read_csv(CSV_PATH, encoding='utf-8-sig')
    print('  加载 {} 条测试样本'.format(len(df)))

    # 提取 30 维特征
    feat_cols = ['f{}'.format(i) for i in range(20)] + ['r{}'.format(i) for i in range(10)]
    features_list = df[feat_cols].values.tolist()
    true_labels = df['label'].tolist()

    # 分批调用（每批最多 50 条）
    batch_size = 50
    all_results = []
    for start in range(0, len(features_list), batch_size):
        batch = features_list[start:start + batch_size]
        resp = requests.post('{}/predict/batch'.format(BASE_URL),
                             json={'features_list': batch})
        data = resp.json()
        all_results.extend(data['results'])

    # 统计准确率
    correct = 0
    wrong_details = []
    for i, (true_label, result) in enumerate(zip(true_labels, all_results)):
        pred_label = result['device']
        if pred_label == true_label:
            correct += 1
        else:
            wrong_details.append({
                'idx': i,
                'true': true_label,
                'pred': pred_label,
                'conf': result['confidence'],
                'power': result['device_power'],
            })

    acc = correct / len(true_labels)
    print('\n── CSV 批量测试结果 ──')
    print('  总样本: {}'.format(len(true_labels)))
    print('  正确: {}'.format(correct))
    print('  错误: {}'.format(len(wrong_details)))
    print('  准确率: {:.2%}'.format(acc))

    # 平均置信度
    avg_conf = sum(r['confidence'] for r in all_results) / len(all_results)
    print('  平均置信度: {:.4f}'.format(avg_conf))

    if wrong_details:
        print('\n  错误样本明细:')
        for d in wrong_details:
            print('    [{}] 真实={} 预测={} conf={:.4f} power={}W'.format(
                d['idx'], d['true'], d['pred'], d['conf'], d['power']))

    # 按类别统计
    print('\n  类别统计:')
    by_label = {}
    for true_label, result in zip(true_labels, all_results):
        if true_label not in by_label:
            by_label[true_label] = {'total': 0, 'correct': 0}
        by_label[true_label]['total'] += 1
        if result['device'] == true_label:
            by_label[true_label]['correct'] += 1

    for label in sorted(by_label.keys()):
        s = by_label[label]
        rate = s['correct'] / s['total']
        print('    {}: {}/{} ({:.0%})'.format(label, s['correct'], s['total'], rate))


def test_info():
    """测试信息接口。"""
    print('── 健康检查 ──')
    print('  ', requests.get('{}/health'.format(BASE_URL)).json())

    print('── 负载类别 ──')
    labels = requests.get('{}/labels'.format(BASE_URL)).json()
    print('  共 {} 类: {}'.format(labels['num_classes'], labels['labels']))

    print('── 特征定义 ──')
    feats = requests.get('{}/features'.format(BASE_URL)).json()
    print('  输入维度: {} (有效 {} + 预留 {})'.format(
        feats['input_dim'], feats['effective_dim'], feats['reserved_dim']))
    for i, name in enumerate(feats['feature_names']):
        print('    [{}] {}'.format(i, name))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='NILM 负荷识别服务测试客户端')
    parser.add_argument('--csv-only', action='store_true', help='仅运行 CSV 批量测试')
    args = parser.parse_args()

    if args.csv_only:
        test_csv_batch()
    else:
        test_info()
        test_single()
        test_batch()
        print('\n── CSV 批量准确率测试 ──')
        test_csv_batch()
