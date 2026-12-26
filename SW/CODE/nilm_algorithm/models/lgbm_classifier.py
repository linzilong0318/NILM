"""LightGBM 分类器（传统特征分支）。"""
import os
import sys

import numpy as np
import lightgbm as lgb

# 将 nilm_algorithm 目录加入 sys.path，以便导入 config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class LGBMClassifier:
    def __init__(self, params=None, num_classes=config.NUM_CLASSES):
        """初始化 LightGBM 分类器。

        Parameters
        ----------
        params : dict, optional
            LightGBM 参数，为 None 时使用 config.LGBM_PARAMS。
        num_classes : int
            类别数。
        """
        self.params = dict(params) if params is not None else dict(config.LGBM_PARAMS)
        self.num_classes = num_classes
        self.model = None
        self._n_features = None

    def fit(self, X, y, X_val=None, y_val=None):
        """训练模型，支持验证集早停和类别权重平衡。

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
        y : np.ndarray, shape (n_samples,)
        X_val, y_val : np.ndarray, optional
            验证集。提供时启用早停（early_stopping_rounds=20）。
        """
        from sklearn.utils.class_weight import compute_sample_weight
        self._n_features = X.shape[1]

        # 计算类别权重（balanced 模式）
        sample_weight = compute_sample_weight('balanced', y)

        train_set = lgb.Dataset(X, label=y, weight=sample_weight)

        callbacks = [lgb.log_evaluation(period=0)]

        if X_val is not None and y_val is not None:
            val_set = lgb.Dataset(X_val, label=y_val, reference=train_set)
            callbacks.append(
                lgb.early_stopping(stopping_rounds=20, verbose=False)
            )
            self.model = lgb.train(
                self.params,
                train_set,
                valid_sets=[val_set],
                callbacks=callbacks,
            )
        else:
            self.model = lgb.train(
                self.params,
                train_set,
                callbacks=callbacks,
            )
        return self

    def predict_proba(self, X):
        """返回概率矩阵 (n_samples, num_classes)。"""
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用 fit()。")
        proba = self.model.predict(X)
        # 保证返回二维 numpy 数组
        proba = np.asarray(proba)
        if proba.ndim == 1:
            # 二分类时可能返回一维，做兼容处理
            proba = np.column_stack([1 - proba, proba])
        return proba

    def predict(self, X):
        """返回预测标签。"""
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)

    def save(self, path):
        """保存模型到 path (txt)。兼容中文路径。"""
        if self.model is None:
            raise RuntimeError("模型尚未训练，无法保存。")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        # LightGBM 不支持中文路径，先存临时文件再复制
        import tempfile, shutil
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
            tmp_path = f.name
        try:
            self.model.save_model(tmp_path)
            shutil.copy2(tmp_path, path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def load(self, path):
        """加载模型。兼容中文路径。"""
        # LightGBM 不支持中文路径，先复制到临时文件再加载
        import tempfile, shutil
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
            tmp_path = f.name
        try:
            shutil.copy2(path, tmp_path)
            self.model = lgb.Booster(model_file=tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        return self

    def feature_importance(self):
        """返回特征重要性 (gain)。"""
        if self.model is None:
            raise RuntimeError("模型尚未训练，无法获取特征重要性。")
        return self.model.feature_importance(importance_type='gain')
