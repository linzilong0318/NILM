"""1D CNN 分类器（稳态周期波形分支）。
输入: (batch, 144, 1) 稳态电流周期波形

小样本场景下简化模型，使用更强的正则化。
"""
import os
import sys

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# 将 nilm_algorithm 目录加入 sys.path，以便导入 config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 保证可复现
tf.random.set_seed(42)


def build_cnn1d(input_len=config.CNN1D_INPUT_LEN, num_classes=config.NUM_CLASSES):
    """构建简化版 1D CNN 模型（适配144点输入）。

    Conv1D(16,8,relu)->BN->MaxPool(2)
    Conv1D(32,4,relu)->BN->MaxPool(2)
    Conv1D(64,3,relu)->BN->GlobalAvgPool
    Dense(64,relu)->Dropout(0.5)
    Dense(num_classes, softmax)
    """
    inp = keras.Input(shape=(input_len, 1))

    x = layers.Conv1D(16, 8, activation='relu', padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool1D(2)(x)

    x = layers.Conv1D(32, 4, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool1D(2)(x)

    x = layers.Conv1D(64, 3, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.5)(x)

    out = layers.Dense(num_classes, activation='softmax')(x)

    model = keras.Model(inp, out)
    return model


class CNN1DClassifier:
    def __init__(self, input_len=config.CNN1D_INPUT_LEN,
                 num_classes=config.NUM_CLASSES,
                 batch=config.CNN1D_BATCH,
                 epochs=config.CNN1D_EPOCHS,
                 lr=config.CNN1D_LR):
        self.input_len = input_len
        self.num_classes = num_classes
        self.batch = batch
        self.epochs = epochs
        self.lr = lr
        self.model = None
        self._build()

    def _build(self):
        """构建并编译模型。"""
        tf.random.set_seed(42)
        self.model = build_cnn1d(self.input_len, self.num_classes)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.lr),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy'],
        )

    @staticmethod
    def _expand_dim(X, input_len):
        """将 (n, input_len) 扩展为 (n, input_len, 1)。"""
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim == 2:
            X = X[..., np.newaxis]
        return X

    def fit(self, X, y, X_val=None, y_val=None):
        """训练模型。

        X shape: (n, input_len)，会自动扩展维度。
        小样本场景下不用 EarlyStopping，固定训练 epochs 轮。
        使用类别权重平衡样本不平衡。
        """
        from sklearn.utils.class_weight import compute_sample_weight
        tf.random.set_seed(42)
        X = self._expand_dim(X, self.input_len)
        y = np.asarray(y, dtype=np.int32)

        # 计算类别权重
        sample_weight = compute_sample_weight('balanced', y)

        callbacks = [
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', patience=3, factor=0.5,
                min_lr=1e-6, verbose=1
            ),
            keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=5, restore_best_weights=True,
                verbose=1
            ),
        ]

        if X_val is not None and y_val is not None:
            X_val = self._expand_dim(X_val, self.input_len)
            y_val = np.asarray(y_val, dtype=np.int32)
            self.model.fit(
                X, y,
                validation_data=(X_val, y_val),
                sample_weight=sample_weight,
                batch_size=self.batch,
                epochs=self.epochs,
                callbacks=callbacks,
                verbose=2,
            )
        else:
            self.model.fit(
                X, y,
                validation_split=0.2,
                sample_weight=sample_weight,
                batch_size=self.batch,
                epochs=self.epochs,
                callbacks=callbacks,
                verbose=2,
            )
        return self

    def predict_proba(self, X):
        """返回概率矩阵 (n_samples, num_classes)。"""
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用 fit()。")
        X = self._expand_dim(X, self.input_len)
        proba = self.model.predict(X, verbose=0)
        return np.asarray(proba)

    def predict(self, X):
        """返回预测标签。"""
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)

    def save(self, path):
        """保存模型 (.keras)。"""
        if self.model is None:
            raise RuntimeError("模型尚未训练，无法保存。")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.model.save(path)

    def load(self, path):
        """加载模型。"""
        self.model = keras.models.load_model(path)
        return self
