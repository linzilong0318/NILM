"""特征筛选：方差过滤 → 相关性过滤 → LGBM 重要性排序。

将 ~116 维特征通过 3 步筛选降至 30~50 维。
"""
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif

# 将 nilm_algorithm 目录加入搜索路径，以便 import config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LGBM_PARAMS


def variance_filter(X, feature_names, threshold=1e-6):
    """Step1: 方差过滤，剔除近零方差特征。

    使用 sklearn.feature_selection.VarianceThreshold，方差低于 threshold
    的特征被视为常数/近常数特征并剔除。

    参数:
        X: np.ndarray 或 pd.DataFrame, 形状 (n_samples, n_features)
        feature_names: list of str, 与 X 列对应的特征名
        threshold: float, 方差阈值，默认 1e-6

    返回:
        X_filtered: np.ndarray, 过滤后的特征矩阵
        selected_names: list of str, 保留的特征名
        report: dict, 包含:
            - 'method': 'variance_threshold'
            - 'threshold': 阈值
            - 'n_before': 输入特征数
            - 'n_after': 保留特征数
            - 'dropped': 被剔除的特征名列表
            - 'variances': dict {特征名: 方差}
    """
    # 转为 numpy 数组
    X_arr = np.asarray(X, dtype=float)
    selector = VarianceThreshold(threshold=threshold)
    selector.fit(X_arr)

    # 获取保留列的布尔掩码
    mask = selector.get_support()
    selected_names = [feature_names[i] for i in range(len(feature_names)) if mask[i]]
    dropped_names = [feature_names[i] for i in range(len(feature_names)) if not mask[i]]

    # 记录每个特征的方差
    variances = selector.variances_
    var_dict = {feature_names[i]: float(variances[i]) for i in range(len(feature_names))}

    X_filtered = selector.transform(X_arr)
    report = {
        'method': 'variance_threshold',
        'threshold': threshold,
        'n_before': len(feature_names),
        'n_after': len(selected_names),
        'dropped': dropped_names,
        'variances': var_dict,
    }
    return X_filtered, selected_names, report


def correlation_filter(X, y, feature_names, threshold=0.95):
    """Step2: 相关性过滤，剔除 |r|>threshold 的冗余特征对。

    计算特征间 Pearson 相关系数矩阵，对相关性超过阈值的特征对，
    保留与目标 y 互信息更大的一个，剔除另一个。

    参数:
        X: np.ndarray 或 pd.DataFrame, 形状 (n_samples, n_features)
        y: np.ndarray, 标签数组 (整数编码)
        feature_names: list of str, 与 X 列对应的特征名
        threshold: float, 相关系数阈值，默认 0.95

    返回:
        X_filtered: np.ndarray, 过滤后的特征矩阵
        selected_names: list of str, 保留的特征名
        report: dict, 包含:
            - 'method': 'correlation_filter'
            - 'threshold': 阈值
            - 'n_before': 输入特征数
            - 'n_after': 保留特征数
            - 'dropped': 被剔除的特征名列表
            - 'mutual_info': dict {特征名: 与 y 的互信息}
    """
    X_arr = np.asarray(X, dtype=float)
    n_features = X_arr.shape[1]

    # 计算与目标的互信息
    mi = mutual_info_classif(X_arr, y, random_state=42)
    mi_dict = {feature_names[i]: float(mi[i]) for i in range(n_features)}

    # 计算 Pearson 相关性矩阵（取绝对值）
    corr_matrix = np.corrcoef(X_arr, rowvar=False)
    corr_matrix = np.abs(corr_matrix)

    # 贪心剔除：对每对高相关特征，保留互信息更大的
    dropped_set = set()
    for i in range(n_features):
        if i in dropped_set:
            continue
        for j in range(i + 1, n_features):
            if j in dropped_set:
                continue
            if corr_matrix[i, j] > threshold:
                # 保留互信息更大的，剔除另一个
                if mi[i] >= mi[j]:
                    dropped_set.add(j)
                else:
                    dropped_set.add(i)
                    break  # i 被剔除，不再以 i 为基准比较

    selected_idx = [i for i in range(n_features) if i not in dropped_set]
    selected_names = [feature_names[i] for i in selected_idx]
    dropped_names = [feature_names[i] for i in range(n_features) if i in dropped_set]

    X_filtered = X_arr[:, selected_idx]
    report = {
        'method': 'correlation_filter',
        'threshold': threshold,
        'n_before': n_features,
        'n_after': len(selected_names),
        'dropped': dropped_names,
        'mutual_info': mi_dict,
    }
    return X_filtered, selected_names, report


def lgbm_importance_select(X, y, feature_names, top_k=None, cumulative_ratio=0.95):
    """Step3: 用 LightGBM 的 gain 重要性排序，取 Top-K。

    使用 config.LGBM_PARAMS 训练一个快速模型（n_estimators=50），
    按 gain 重要性归一化后累计贡献超过 cumulative_ratio 的特征保留。
    若指定 top_k，则取前 top_k 个特征。

    参数:
        X: np.ndarray 或 pd.DataFrame, 形状 (n_samples, n_features)
        y: np.ndarray, 标签数组 (整数编码)
        feature_names: list of str, 与 X 列对应的特征名
        top_k: int 或 None, 最多保留的特征数。若 None 则按累计比例决定
        cumulative_ratio: float, gain 累计占比阈值，默认 0.95

    返回:
        X_filtered: np.ndarray, 过滤后的特征矩阵
        selected_names: list of str, 保留的特征名（按重要性降序）
        importance_df: pd.DataFrame, 包含列 ['feature', 'gain', 'gain_ratio', 'cumulative_ratio']
                       按 gain 降序排列
    """
    X_arr = np.asarray(X, dtype=float)

    # 构建快速训练参数：复用 LGBM_PARAMS，覆盖 n_estimators
    params = dict(LGBM_PARAMS)
    params['n_estimators'] = 50

    model = lgb.LGBMClassifier(**params)
    model.fit(X_arr, y)

    # 获取 gain 重要性
    gains = model.booster_.feature_importance(importance_type='gain')
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'gain': gains,
    })
    # 按 gain 降序排列
    importance_df = importance_df.sort_values('gain', ascending=False).reset_index(drop=True)
    # 计算归一化比例和累计比例
    total_gain = importance_df['gain'].sum()
    if total_gain > 0:
        importance_df['gain_ratio'] = importance_df['gain'] / total_gain
    else:
        importance_df['gain_ratio'] = 0.0
    importance_df['cumulative_ratio'] = importance_df['gain_ratio'].cumsum()

    # 确定保留特征数
    if top_k is not None:
        n_keep = min(top_k, len(feature_names))
    else:
        # 累计比例达到 cumulative_ratio 的特征
        cum = importance_df['cumulative_ratio'].values
        n_keep = int(np.searchsorted(cum, cumulative_ratio) + 1)
        n_keep = max(1, min(n_keep, len(feature_names)))

    selected_names = importance_df['feature'].iloc[:n_keep].tolist()
    X_filtered = X_arr[:, [feature_names.index(name) for name in selected_names]]

    return X_filtered, selected_names, importance_df


def run_feature_selection(features_df, y, output_dir=None):
    """完整 3 步特征筛选流程。

    依次执行方差过滤、相关性过滤、LGBM 重要性排序，
    输出 CSV 报告和 PNG 可视化图表。

    参数:
        features_df: pd.DataFrame, 每行一个样本, 列为特征名
        y: 标签数组 (整数编码)
        output_dir: 报告输出目录。若 None 则不保存文件

    返回:
        selected_features: list of str, 最终保留的特征名（按 LGBM 重要性降序）
        report: dict, 各步骤的筛选报告，包含键:
            - 'step1_variance': 方差过滤报告
            - 'step2_correlation': 相关性过滤报告
            - 'step3_lgbm': LGBM 重要性 DataFrame (dict 形式)
            - 'n_before': 初始特征数
            - 'n_after': 最终保留特征数
    """
    feature_names = list(features_df.columns)
    X = features_df.values
    y = np.asarray(y)
    n_before = len(feature_names)

    report = {'n_before': n_before}

    # ── Step1: 方差过滤 ──
    X1, names1, report1 = variance_filter(X, feature_names, threshold=1e-6)
    report['step1_variance'] = report1

    # ── Step2: 相关性过滤（需要 y 来计算互信息）──
    X2, names2, report2 = correlation_filter(X1, y, names1, threshold=0.95)
    report['step2_correlation'] = report2

    # ── Step3: LGBM 重要性排序 ──
    X3, names3, importance_df = lgbm_importance_select(
        X2, y, names2, top_k=None, cumulative_ratio=0.95
    )
    report['step3_lgbm'] = importance_df.to_dict(orient='list')
    report['n_after'] = len(names3)

    # ── 汇总报告 ──
    # 构建完整的特征报告表：每个特征的方差、互信息、LGBM gain 排名
    variances = report1.get('variances', {})
    mutual_info = report2.get('mutual_info', {})

    summary_rows = []
    for rank, row in importance_df.iterrows():
        fname = row['feature']
        summary_rows.append({
            'rank': rank + 1,
            'feature': fname,
            'variance': variances.get(fname, np.nan),
            'mutual_info': mutual_info.get(fname, np.nan),
            'gain': row['gain'],
            'gain_ratio': row['gain_ratio'],
            'cumulative_ratio': row['cumulative_ratio'],
            'selected': fname in names3,
        })
    summary_df = pd.DataFrame(summary_rows)

    # ── 输出文件 ──
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

        # 1) 特征汇总报告 CSV
        summary_df.to_csv(os.path.join(output_dir, 'feature_summary.csv'),
                          index=False, encoding='utf-8-sig')

        # 2) 最终保留特征列表 CSV
        pd.DataFrame({'selected_feature': names3}).to_csv(
            os.path.join(output_dir, 'selected_features.csv'),
            index=False, encoding='utf-8-sig')

        # 3) 各步骤筛选报告 CSV
        steps_report = pd.DataFrame([
            {'step': '1_variance', 'n_before': report1['n_before'],
             'n_after': report1['n_after'],
             'dropped': ', '.join(report1['dropped'])},
            {'step': '2_correlation', 'n_before': report2['n_before'],
             'n_after': report2['n_after'],
             'dropped': ', '.join(report2['dropped'])},
            {'step': '3_lgbm', 'n_before': report2['n_after'],
             'n_after': len(names3), 'dropped': ''},
        ])
        steps_report.to_csv(os.path.join(output_dir, 'filter_steps_report.csv'),
                            index=False, encoding='utf-8-sig')

        # 4) 重要性条形图 (Top-30)
        _plot_importance_bar(importance_df, output_dir, top_n=30)

        # 5) 最终保留特征间相关性热力图
        _plot_correlation_heatmap(X3, names3, output_dir)

    return names3, report


def _plot_importance_bar(importance_df, output_dir, top_n=30):
    """绘制 Top-N 特征重要性条形图并保存。"""
    top_df = importance_df.head(top_n).iloc[::-1]  # 倒序使最大者在最上方
    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.35)))
    ax.barh(range(len(top_df)), top_df['gain'].values, color='steelblue')
    ax.set_yticks(range(len(top_df)))
    ax.set_yticklabels(top_df['feature'].values, fontsize=9)
    ax.set_xlabel('LightGBM Gain')
    ax.set_title(f'Top-{len(top_df)} 特征重要性 (Gain)')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'feature_importance_top30.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)


def _plot_correlation_heatmap(X, feature_names, output_dir):
    """绘制最终保留特征间的 Pearson 相关性热力图并保存。"""
    n = len(feature_names)
    if n == 0:
        return
    corr = np.corrcoef(X, rowvar=False)
    fig_size = max(8, n * 0.6)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    sns.heatmap(
        corr,
        xticklabels=feature_names,
        yticklabels=feature_names,
        cmap='RdBu_r',
        center=0,
        vmin=-1, vmax=1,
        annot=n <= 25,  # 特征数较少时显示数值
        fmt='.2f',
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title('最终保留特征相关性热力图')
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'correlation_heatmap.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
