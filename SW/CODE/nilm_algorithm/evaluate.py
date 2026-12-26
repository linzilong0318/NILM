"""NILM 单负载辨识 — 评估与可视化。

功能:
1. 加载训练结果，计算总体指标
2. 绘制混淆矩阵
3. 生成分类报告 (每类 precision/recall/F1)
4. 特征重要性可视化
5. 端到端准确率统计
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)

# ── matplotlib 中文支持 ──────────────────────────────────
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


# ══════════════════════════════════════════════════════════
#  混淆矩阵
# ══════════════════════════════════════════════════════════
def plot_confusion_matrix(y_true, y_pred, labels=None, title='混淆矩阵',
                          save_path=None):
    """绘制混淆矩阵热力图。

    参数:
        y_true    : 真实标签（ID 或名称均可，名称时需传入 labels）
        y_pred    : 预测标签
        labels    : 类标签名称列表，默认使用 config.LABELS
        title     : 图标题
        save_path : 保存路径，为 None 时不保存
    """
    if labels is None:
        labels = LABELS

    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        cbar=True,
        square=True,
        linewidths=0.5,
    )
    ax.set_xlabel('预测标签', fontsize=13)
    ax.set_ylabel('真实标签', fontsize=13)
    ax.set_title(title, fontsize=15)
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


# ══════════════════════════════════════════════════════════
#  分类报告可视化
# ══════════════════════════════════════════════════════════
def plot_classification_report(y_true, y_pred, labels=None, save_path=None):
    """绘制分类报告（每类 P/R/F1 的分组条形图）。

    参数:
        y_true    : 真实标签
        y_pred    : 预测标签
        labels    : 类标签名称列表
        save_path : 保存路径
    """
    if labels is None:
        labels = LABELS

    # 生成分类报告字典
    report = classification_report(
        y_true,
        y_pred,
        labels=range(len(labels)),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )

    # 转为 DataFrame，只取每类行（排除 avg/total 行）
    rows = []
    for lab in labels:
        if lab in report:
            rows.append({
                '类别': lab,
                '精确率(P)': report[lab]['precision'],
                '召回率(R)': report[lab]['recall'],
                'F1': report[lab]['f1-score'],
            })
    df = pd.DataFrame(rows)

    # 分组条形图
    n_classes = len(df)
    x = np.arange(n_classes)
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(14, n_classes * 0.8), 7))
    bars1 = ax.bar(x - width, df['精确率(P)'], width, label='精确率(P)',
                   color='#4C72B0')
    bars2 = ax.bar(x, df['召回率(R)'], width, label='召回率(R)',
                   color='#55A868')
    bars3 = ax.bar(x + width, df['F1'], width, label='F1',
                   color='#C44E52')

    ax.set_xlabel('负载类别', fontsize=13)
    ax.set_ylabel('分数', fontsize=13)
    ax.set_title('分类报告 — 每类 Precision / Recall / F1', fontsize=15)
    ax.set_xticks(x)
    ax.set_xticklabels(df['类别'], rotation=45, ha='right', fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)

    # 在条形上方标注数值
    for bars in (bars1, bars2, bars3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                        f'{h:.2f}', ha='center', va='bottom', fontsize=7)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


# ══════════════════════════════════════════════════════════
#  完整评估报告
# ══════════════════════════════════════════════════════════
def generate_report(y_true_all, y_pred_all, fold_results=None,
                    save_dir=None):
    """生成完整评估报告。

    参数:
        y_true_all   : 全部样本的真实标签（1D 数组）
        y_pred_all   : 全部样本的预测标签（1D 数组）
        fold_results : 每折的准确率列表，如 [0.95, 0.93, ...]
        save_dir     : 保存目录，默认 FIG_DIR

    输出文件（保存到 save_dir）:
        - confusion_matrix.png       混淆矩阵
        - classification_report.png  分类报告图
        - classification_report.csv  分类报告表
        - summary.txt                总体指标摘要
    """
    if save_dir is None:
        save_dir = FIG_DIR
    os.makedirs(save_dir, exist_ok=True)

    labels = LABELS

    # ── 1. 混淆矩阵 ──────────────────────────────────
    cm_path = os.path.join(save_dir, 'confusion_matrix.png')
    plot_confusion_matrix(y_true_all, y_pred_all, labels=labels,
                          title='混淆矩阵 (全部样本)', save_path=cm_path)
    print(f'[evaluate] 混淆矩阵已保存: {cm_path}')

    # ── 2. 分类报告图 ────────────────────────────────
    cr_png_path = os.path.join(save_dir, 'classification_report.png')
    plot_classification_report(y_true_all, y_pred_all, labels=labels,
                               save_path=cr_png_path)
    print(f'[evaluate] 分类报告图已保存: {cr_png_path}')

    # ── 3. 分类报告 CSV ──────────────────────────────
    report = classification_report(
        y_true_all,
        y_pred_all,
        labels=range(len(labels)),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report).T
    cr_csv_path = os.path.join(save_dir, 'classification_report.csv')
    report_df.to_csv(cr_csv_path, encoding='utf-8-sig', float_format='%.4f')
    print(f'[evaluate] 分类报告表已保存: {cr_csv_path}')

    # ── 4. summary.txt ───────────────────────────────
    overall_acc = accuracy_score(y_true_all, y_pred_all)
    f1_macro = f1_score(y_true_all, y_pred_all, average='macro',
                        zero_division=0)
    f1_weighted = f1_score(y_true_all, y_pred_all, average='weighted',
                           zero_division=0)

    # 每类 F1，找最佳/最差
    per_class_f1 = {}
    for lab in labels:
        if lab in report:
            per_class_f1[lab] = report[lab]['f1-score']
    best_class = max(per_class_f1, key=per_class_f1.get) if per_class_f1 else 'N/A'
    worst_class = min(per_class_f1, key=per_class_f1.get) if per_class_f1 else 'N/A'

    lines = []
    lines.append('=' * 60)
    lines.append('NILM 单负载辨识 — 评估摘要')
    lines.append('=' * 60)
    lines.append('')
    lines.append(f'样本总数      : {len(y_true_all)}')
    lines.append(f'类别数        : {len(labels)}')
    lines.append(f'总体准确率    : {overall_acc:.4f}  ({overall_acc*100:.2f}%)')
    lines.append(f'宏平均 F1     : {f1_macro:.4f}')
    lines.append(f'加权平均 F1   : {f1_weighted:.4f}')
    lines.append('')

    if fold_results is not None and len(fold_results) > 0:
        lines.append('─ K 折交叉验证结果 ─')
        for i, acc in enumerate(fold_results):
            lines.append(f'  Fold {i+1}: 准确率 = {acc:.4f}')
        mean_acc = np.mean(fold_results)
        std_acc = np.std(fold_results)
        lines.append(f'  平均准确率  : {mean_acc:.4f} ± {std_acc:.4f}')
        lines.append('')

    lines.append('─ 最佳 / 最差类别 (按 F1) ─')
    if per_class_f1:
        lines.append(f'  最佳: {best_class}  (F1 = {per_class_f1[best_class]:.4f})')
        lines.append(f'  最差: {worst_class}  (F1 = {per_class_f1[worst_class]:.4f})')
    lines.append('')

    lines.append('─ 每类详细指标 ─')
    lines.append(f'{"类别":<12s}{"Precision":>10s}{"Recall":>10s}{"F1":>10s}'
                 f'{"Support":>10s}')
    lines.append('-' * 52)
    for lab in labels:
        if lab in report:
            r = report[lab]
            lines.append(f'{lab:<12s}{r["precision"]:>10.4f}{r["recall"]:>10.4f}'
                         f'{r["f1-score"]:>10.4f}{int(r["support"]):>10d}')
    lines.append('')
    lines.append('=' * 60)

    summary_text = '\n'.join(lines)
    summary_path = os.path.join(save_dir, 'summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary_text)
    print(f'[evaluate] 摘要已保存: {summary_path}')

    # 打印摘要到控制台
    print(summary_text)

    return {
        'overall_accuracy': overall_acc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'best_class': best_class,
        'worst_class': worst_class,
        'fold_results': fold_results,
    }


# ══════════════════════════════════════════════════════════
#  模型对比
# ══════════════════════════════════════════════════════════
def compare_models(results_dict, save_path=None):
    """对比多个模型的性能。

    参数:
        results_dict : {model_name: {'y_true':..., 'y_pred':...,
                         'accuracy': float, 'f1_macro': float}}
        save_path    : 保存路径

    绘制分组条形图：x 轴为模型名，y 轴为准确率/F1。
    """
    model_names = list(results_dict.keys())
    accuracies = [results_dict[m].get('accuracy', 0) for m in model_names]
    f1_macros = [results_dict[m].get('f1_macro', 0) for m in model_names]

    # 若未提供 accuracy/f1_macro，则从 y_true/y_pred 计算
    for i, m in enumerate(model_names):
        rd = results_dict[m]
        if 'accuracy' not in rd and 'y_true' in rd and 'y_pred' in rd:
            accuracies[i] = accuracy_score(rd['y_true'], rd['y_pred'])
        if 'f1_macro' not in rd and 'y_true' in rd and 'y_pred' in rd:
            f1_macros[i] = f1_score(rd['y_true'], rd['y_pred'],
                                    average='macro', zero_division=0)

    x = np.arange(len(model_names))
    width = 0.3

    fig, ax = plt.subplots(figsize=(max(10, len(model_names) * 2), 7))
    bars1 = ax.bar(x - width / 2, accuracies, width, label='准确率',
                   color='#4C72B0')
    bars2 = ax.bar(x + width / 2, f1_macros, width, label='宏平均 F1',
                   color='#55A868')

    ax.set_xlabel('模型', fontsize=13)
    ax.set_ylabel('分数', fontsize=13)
    ax.set_title('模型性能对比', fontsize=15)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)

    # 标注数值
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                f'{h:.4f}', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                f'{h:.4f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


# ══════════════════════════════════════════════════════════
#  特征重要性可视化
# ══════════════════════════════════════════════════════════
def plot_feature_importance(importances, feature_names=None, top_n=30,
                            title='特征重要性', save_path=None):
    """绘制特征重要性条形图（取 top_n 个最重要特征）。

    参数:
        importances    : 特征重要性数组 (1D)
        feature_names  : 特征名列表
        top_n          : 显示前 N 个重要特征
        title          : 图标题
        save_path      : 保存路径
    """
    importances = np.asarray(importances)
    if feature_names is None:
        feature_names = [f'feat_{i}' for i in range(len(importances))]

    # 排序取 top_n
    indices = np.argsort(importances)[::-1][:top_n]
    top_names = [feature_names[i] for i in indices]
    top_vals = importances[indices]

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))
    ax.barh(range(len(top_vals)), top_vals[::-1], color='#4C72B0')
    ax.set_yticks(range(len(top_vals)))
    ax.set_yticklabels(top_names[::-1], fontsize=9)
    ax.set_xlabel('重要性', fontsize=12)
    ax.set_title(f'{title} (Top {top_n})', fontsize=14)
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


# ══════════════════════════════════════════════════════════
#  主流程
# ══════════════════════════════════════════════════════════
def main():
    """主流程:
    1. 加载 train_results.csv（每行1个样本的LOO预测结果）
    2. 计算各模型和融合的总体指标
    3. 生成混淆矩阵和分类报告
    """
    # 训练结果文件路径
    results_csv = os.path.join(OUTPUT_DIR, 'train_results.csv')

    if not os.path.exists(results_csv):
        print(f'[evaluate] 训练结果文件不存在: {results_csv}')
        print('[evaluate] 请先运行训练流程生成 train_results.csv')
        print('[evaluate] 预期 CSV 格式: 每行包含 sample_idx, y_true, y_pred_lgbm, y_pred_cnn1d, y_pred_cnn2d, y_pred_fusion')
        return

    # 加载训练结果
    df = pd.read_csv(results_csv)
    print(f'[evaluate] 已加载训练结果: {results_csv}')
    print(f'[evaluate] 共 {len(df)} 条记录')
    print(f'[evaluate] 列名: {list(df.columns)}')

    # 提取真实标签和各模型预测标签
    y_true_all = df['y_true'].values

    # 定义需要评估的模型列表
    model_cols = {
        'LGBM': 'y_pred_lgbm',
        'CNN1D': 'y_pred_cnn1d',
        'CNN2D': 'y_pred_cnn2d',
        '融合': 'y_pred_fusion',
    }

    # 计算并打印各模型总体指标
    print('\n' + '=' * 60)
    print('各模型 LOO 交叉验证总体指标')
    print('=' * 60)
    model_metrics = {}
    for name, col in model_cols.items():
        if col not in df.columns:
            print(f'  [跳过] 列 {col} 不存在')
            continue
        y_pred = df[col].values
        acc = accuracy_score(y_true_all, y_pred)
        f1_macro = f1_score(y_true_all, y_pred, average='macro', zero_division=0)
        f1_weighted = f1_score(y_true_all, y_pred, average='weighted', zero_division=0)
        model_metrics[name] = {
            'y_true': y_true_all,
            'y_pred': y_pred,
            'accuracy': acc,
            'f1_macro': f1_macro,
        }
        print(f'  {name:<8s} 准确率: {acc:.4f}  F1(macro): {f1_macro:.4f}  F1(weighted): {f1_weighted:.4f}')

    # 为融合模型生成完整评估报告（混淆矩阵 + 分类报告）
    fusion_pred = df['y_pred_fusion'].values
    metrics = generate_report(y_true_all, fusion_pred, fold_results=None,
                              save_dir=FIG_DIR)

    # 为各单独模型也生成混淆矩阵
    for name, col in model_cols.items():
        if col not in df.columns or col == 'y_pred_fusion':
            continue
        y_pred = df[col].values
        cm_path = os.path.join(FIG_DIR, f'confusion_matrix_{name}.png')
        plot_confusion_matrix(y_true_all, y_pred, labels=LABELS,
                              title=f'混淆矩阵 — {name} (LOO)', save_path=cm_path)
        print(f'[evaluate] {name} 混淆矩阵已保存: {cm_path}')

    # 模型对比图
    compare_path = os.path.join(FIG_DIR, 'model_comparison.png')
    compare_models(model_metrics, save_path=compare_path)
    print(f'[evaluate] 模型对比图已保存: {compare_path}')

    print('\n[evaluate] 评估完成！')
    print(f'  融合总体准确率: {metrics["overall_accuracy"]:.4f}')
    print(f'  融合宏平均 F1: {metrics["f1_macro"]:.4f}')
    print(f'  最佳类别: {metrics["best_class"]}')
    print(f'  最差类别: {metrics["worst_class"]}')


if __name__ == '__main__':
    main()
