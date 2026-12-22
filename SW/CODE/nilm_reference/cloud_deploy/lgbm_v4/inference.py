"""11 维 LGBM 云端推理引擎（与 nilm_c_v4 LGBM-only 模型一致）。

模型输入:
    11 维事件差分特征 (顺序见 model/feature_names.txt)

模型输出:
    18 类设备级标签 + 概率分布
    可选 unknown 标记 (confidence < unknown_threshold)

不输出物理功率；功率需由上游事件检测/标定链路提供。
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Sequence

import numpy as np

try:
    from .features import FEATURE_NAMES, extract_event_features, feature_vector
except ImportError:  # 以脚本/单目录方式运行时
    from features import FEATURE_NAMES, extract_event_features, feature_vector

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 'model')


class LoadInferenceEngine:
    """负载分类推理引擎。"""

    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR):
        self.model_dir = model_dir
        with open(os.path.join(model_dir, 'config.json'), encoding='utf-8') as fh:
            self.config = json.load(fh)
        with open(os.path.join(model_dir, 'feature_names.txt'),
                  encoding='utf-8') as fh:
            self.feature_names = [ln.strip() for ln in fh if ln.strip()]
        with open(os.path.join(model_dir, 'labels.txt'), encoding='utf-8') as fh:
            self.labels = [ln.rstrip('\n').split('\t', 1)[1]
                           for ln in fh if ln.strip()]
        self.num_classes = len(self.labels)
        self.input_dim = len(self.feature_names)
        self.unknown_threshold = float(self.config.get('unknown_threshold', 0.0))
        self.model_version = self.config.get('model_version', 'unknown')
        self._load_model()

    def _load_model(self):
        import lightgbm as lgb
        model_path = os.path.join(self.model_dir, 'lgbm.txt')
        # 用 model_str 读取，规避 Windows 中文路径问题
        with open(model_path, encoding='utf-8') as fh:
            model_str = fh.read()
        self.booster = lgb.Booster(model_str=model_str)

    def model_info(self) -> dict:
        return {
            'model_name': self.config.get('model_name'),
            'model_version': self.model_version,
            'model_type': self.config.get('model_type'),
            'input_dim': self.input_dim,
            'num_classes': self.num_classes,
            'feature_names': self.feature_names,
            'labels': self.labels,
            'unknown_threshold': self.unknown_threshold,
            'feature_definition': self.config.get('feature_definition', {}),
            'input_window': self.config.get('input_window', {}),
            'training_data': self.config.get('training_data', ''),
            'notes': self.config.get('notes', []),
        }

    def _to_vector(self, features) -> np.ndarray:
        if isinstance(features, dict):
            vec = feature_vector(features, self.feature_names)
        else:
            vec = list(features)
        if len(vec) != self.input_dim:
            raise ValueError(
                f'特征维度必须为 {self.input_dim}，当前为 {len(vec)}')
        arr = np.asarray(vec, dtype=np.float64).reshape(1, -1)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def predict(self, features, topk: int = 3) -> dict:
        """单条推理。

        Parameters
        ----------
        features : list[float] 或 dict[str, float]
            11 维特征；dict 时按 model/feature_names.txt 顺序重排。
        topk : 返回前 k 个候选。

        Returns
        -------
        dict:
            device, label_id, confidence, unknown, probabilities, topk,
            model_version
        """
        X = self._to_vector(features)
        proba = np.asarray(self.booster.predict(X)).flatten()
        if len(proba) != self.num_classes:
            raise RuntimeError(f'模型输出维度 {len(proba)} 与标签数 '
                               f'{self.num_classes} 不一致')
        label_id = int(np.argmax(proba))
        confidence = float(proba[label_id])
        probabilities = {
            self.labels[i]: round(float(proba[i]), 6)
            for i in range(self.num_classes)
        }
        order = np.argsort(-proba)[:max(1, int(topk))]
        top = [{'label_id': int(i), 'device': self.labels[int(i)],
                'probability': round(float(proba[int(i)]), 6)}
               for i in order]
        return {
            'device': self.labels[label_id],
            'label_id': label_id,
            'confidence': round(confidence, 6),
            'unknown': bool(confidence < self.unknown_threshold),
            'probabilities': probabilities,
            'topk': top,
            'model_version': self.model_version,
        }

    def predict_batch(self, features_list: Sequence, topk: int = 3) -> List[dict]:
        results = []
        if not features_list:
            return results
        # 先校验维度，再批量预测
        vecs = [self._to_vector(f) for f in features_list]
        X = np.vstack(vecs)
        proba = np.asarray(self.booster.predict(X))
        for i in range(len(vecs)):
            p = proba[i]
            label_id = int(np.argmax(p))
            confidence = float(p[label_id])
            order = np.argsort(-p)[:max(1, int(topk))]
            results.append({
                'device': self.labels[label_id],
                'label_id': label_id,
                'confidence': round(confidence, 6),
                'unknown': bool(confidence < self.unknown_threshold),
                'probabilities': {
                    self.labels[j]: round(float(p[j]), 6)
                    for j in range(self.num_classes)
                },
                'topk': [{'label_id': int(j), 'device': self.labels[int(j)],
                          'probability': round(float(p[int(j)]), 6)}
                         for j in order],
                'model_version': self.model_version,
            })
        return results

    def predict_event(self, v_pre, i_pre, v_post, i_post, event_type: str,
                      fs: float = 7200, f0: float = 50.0,
                      topk: int = 3) -> dict:
        """从原始 pre/post V/I 窗提取特征并推理。"""
        feats = extract_event_features(v_pre, i_pre, v_post, i_post,
                                       event_type, fs=fs, f0=f0)
        out = self.predict(feats, topk=topk)
        out['features'] = {k: float(feats.get(k, 0.0))
                           for k in self.feature_names}
        return out