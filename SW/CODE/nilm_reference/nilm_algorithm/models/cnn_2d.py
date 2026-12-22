"""2D CNN 分类器（V-I 轨迹图分支）。
输入: (batch, 128, 128, 1) V-I 轨迹灰度图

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


def build_cnn2d(img_size=config.CNN2D_INPUT_SIZE, num_classes=config.NUM_CLASSES):
    """构建简化版 2D CNN 模型。

    小样本场景下减少层数和参数量：
    Conv2D(16,3,relu)->BN->MaxPool(2)
    Conv2D(32,3,relu)->BN->MaxPool(2)
    Conv2D(64,3,relu)->BN->MaxPool(2)
    GlobalAvgPool->Dense(64,relu)->Dropout(0.5)
    Dense(num_classes, softmax)
    """
    inp = keras.Input(shape=(img_size, img_size, 1))

    x = layers.Conv2D(16, 3, activation='relu', padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D(2)(x)

    x = layers.Conv2D(32, 3, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D(2)(x)

    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D(2)(x)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.5)(x)

    out = layers.Dense(num_classes, activation='softmax')(x)

    model = keras.Model(inp, out)
    return model


class CNN2DClassifier:
    def __init__(self, img_size=config.CNN2D_INPUT_SIZE,
                 num_classes=config.NUM_CLASSES,
                 batch=config.CNN2D_BATCH,
                 epochs=config.CNN2D_EPOCHS,
                 lr=config.CNN2D_LR):
        self.img_size = img_size
        self.num_classes = num_classes
        self.batch = batch
        self.epochs = epochs
        self.lr = lr
        self.model = None
        self._build()

    def _build(self):
        """构建并编译模型。"""
        tf.random.set_seed(42)
        self.model = build_cnn2d(self.img_size, self.num_classes)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.lr),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy'],
        )

    @staticmethod
    def _expand_dim(X, img_size):
        """将 (n, img_size, img_size) 扩展为 (n, img_size, img_size, 1)。"""
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 2:
            X = X[np.newaxis, ...]
        if X.ndim == 3:
            X = X[..., np.newaxis]
        return X

    def fit(self, X, y, X_val=None, y_val=None):
        """训练模型。

        X shape: (n, img_size, img_size)，自动扩展通道维。
        小样本场景下不用 EarlyStopping（验证集不可靠），
        固定训练 epochs 轮，用 ReduceLROnPlateau 监控训练 loss。
        使用类别权重平衡样本不平衡。
        """
        from sklearn.utils.class_weight import compute_sample_weight
        tf.random.set_seed(42)
        X = self._expand_dim(X, self.img_size)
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
            X_val = self._expand_dim(X_val, self.img_size)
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
        X = self._expand_dim(X, self.img_size)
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
