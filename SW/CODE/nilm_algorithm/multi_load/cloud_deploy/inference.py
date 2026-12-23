"""NILM 负荷识别推理引擎。

接收 30 维特征向量（前 20 维为有效特征，后 10 维预留），
输出负荷识别结果 + 功率信息。

特征向量布局（30 维）：
  索引 0~19：LGBM 模型使用的 20 维差分特征（见 FEATURE_NAMES）
  索引 20~29：预留位（当前填 0，未来扩展用）

输出：
  device       : 识别出的负载名称
  label_id     : 负载类别 ID
  confidence   : 识别置信度（0~1）
  device_power : 负载功率 (W) = |delta_p|
  pre_power    : 事件前通道总功率 (W)
  post_power   : 事件后通道总功率 (W)
  probabilities: 各类别的概率分布
"""
from __future__ import annotations

import os
import json
import numpy as np

# ── 特征定义 ──────────────────────────────────────────
# 与 selected_features.txt 一致，共 20 维
FEATURE_NAMES = [
    'post_p',           # 索引 0  事件后稳态有功功率 (W)
    'post_q',           # 索引 1  事件后稳态无功功率 (var)
    'pre_q',            # 索引 2  事件前稳态无功功率 (var)
    'pre_p',            # 索引 3  事件前稳态有功功率 (W)
    'delta_i5_ratio',   # 索引 4  5次谐波含有率变化
    'delta_i3',         # 索引 5  3次谐波电流变化 (A)
    'delta_p',          # 索引 6  有功功率变化量 (W)
    'delta_q',          # 索引 7  无功功率变化量 (var)
    'delta_i3_ratio',   # 索引 8  3次谐波含有率变化
    'delta_y_imag',     # 索引 9  基波导纳虚部变化
    'delta_s',          # 索引 10 视在功率变化量 (VA)
    'p_ratio',          # 索引 11 功率变化比
    'delta_i7',         # 索引 12 7次谐波电流变化 (A)
    'delta_i7_ratio',   # 索引 13 7次谐波含有率变化
    'delta_y_angle',    # 索引 14 基波导纳角度变化 (度)
    'delta_y_mag',      # 索引 15 基波导纳幅值变化
    'delta_rms',        # 索引 16 电流RMS变化 (A)
    'delta_i5',         # 索引 17 5次谐波电流变化 (A)
    'delta_y_real',     # 索引 18 基波导纳实部变化
    'delta_pf',         # 索引 19 功率因数变化
]

INPUT_DIM = 30          # 输入向量总维度
EFFECTIVE_DIM = 20      # 有效特征维度
RESERVED_DIM = INPUT_DIM - EFFECTIVE_DIM  # 预留维度


class LoadInferenceEngine:
    """负荷识别推理引擎。

    Parameters
    ----------
    model_dir : str
        模型文件目录，包含 lgbm.txt, config.json, selected_features.txt
    """

    def __init__(self, model_dir: str = None):
        if model_dir is None:
            model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')

        self.model_dir = model_dir
        self.lgbm_model = None
        self.labels = []
        self.num_classes = 0
        self.selected_features = []

        self._load_config()
        self._load_model()

    def _load_config(self):
        """加载配置和标签。"""
        cfg_path = os.path.join(self.model_dir, 'config.json')
        with open(cfg_path, 'r', encoding='utf-8') as f:
            cfg = json.load(f)
        self.labels = cfg['labels']
        self.num_classes = cfg['num_classes']

        sf_path = os.path.join(self.model_dir, 'selected_features.txt')
        with open(sf_path, 'r', encoding='utf-8') as f:
            self.selected_features = [line.strip() for line in f if line.strip()]

    def _load_model(self):
        """加载 LGBM 模型。"""
        import lightgbm as lgb

        lgbm_path = os.path.join(self.model_dir, 'lgbm.txt')
        with open(lgbm_path, 'r', encoding='utf-8') as f:
            model_str = f.read()
        self.lgbm_model = lgb.Booster(model_str=model_str)

    def predict(self, feature_vector: np.ndarray | list) -> dict:
        """对单个特征向量进行推理。

        Parameters
        ----------
        feature_vector : 30 维向量（list 或 np.ndarray）
            索引 0~19：有效差分特征
            索引 20~29：预留（忽略）

        Returns
        -------
        dict:
            device       : 负载名称
            label_id     : 类别 ID
            confidence   : 置信度
            device_power : 负载功率 (W)
            pre_power    : 事件前功率 (W)
            post_power   : 事件后功率 (W)
            probabilities: 概率分布 {label: prob}
        """
        vec = np.asarray(feature_vector, dtype=np.float64).flatten()

        if len(vec) < EFFECTIVE_DIM:
            vec = np.pad(vec, (0, INPUT_DIM - len(vec)), constant_values=0.0)
        elif len(vec) > INPUT_DIM:
            vec = vec[:INPUT_DIM]

        # 取前 20 维作为 LGBM 输入
        features = vec[:EFFECTIVE_DIM]
        features = np.nan_to_num(features, nan=0.0)

        # 模型推理
        proba = self.lgbm_model.predict(features.reshape(1, -1))
        proba = np.asarray(proba).flatten()

        label_id = int(np.argmax(proba))
        confidence = float(proba[label_id])
        device = self.labels[label_id] if label_id < len(self.labels) else '未知'

        # 功率信息从特征中提取
        feat_dict = {name: float(val) for name, val in zip(FEATURE_NAMES, features)}
        device_power = abs(feat_dict['delta_p'])
        pre_power = feat_dict['pre_p']
        post_power = feat_dict['post_p']

        # 概率分布
        probabilities = {
            self.labels[i]: round(float(proba[i]), 6)
            for i in range(self.num_classes)
        }

        return {
            'device': device,
            'label_id': label_id,
            'confidence': round(confidence, 6),
            'device_power': round(device_power, 2),
            'pre_power': round(pre_power, 2),
            'post_power': round(post_power, 2),
            'probabilities': probabilities,
        }

    def predict_batch(self, feature_vectors: np.ndarray | list) -> list:
        """批量推理。

        Parameters
        ----------
        feature_vectors : (N, 30) 的数组或 list of 30维向量

        Returns
        -------
        list of dict
        """
        arr = np.asarray(feature_vectors, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        results = []
        for i in range(arr.shape[0]):
            results.append(self.predict(arr[i]))
        return results
