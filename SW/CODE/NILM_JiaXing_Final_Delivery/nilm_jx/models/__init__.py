# -*- coding: utf-8 -*-
"""模型库（纯 numpy/torch）：统一 fit/predict/predict_proba/save/load 接口。

分类器（BaseClassifier 子类，见 base.py 的接口约定）
--------------------------------------------------
knn       KNNClassifier          kNN（标准化 + 欧氏距离，距离加权）
gnb       GaussianNBClassifier   高斯朴素贝叶斯
mlp       MLPClassifier          MLP（torch，早停）
cnn1d     CNN1DClassifier        1D-CNN（torch，输入周期平均 I/V 波形 n×2×128）
tree      DecisionTreeClassifier CART 决策树（numpy 自实现）
rf        RandomForestClassifier 随机森林（bagging + 特征子采样，numpy 自实现）

维度约简
--------
pca.PCA      SVD-PCA + 解释方差
lda.LDA      多类 LDA（S_w/S_b 广义特征分解）

无监督（供后续无监督/半监督/开放集方向复用）
--------------------------------------------
kmeans.KMeans             k-means++ 聚类
gmm.GaussianMixture       GMM（EM，full/diag）
base.StandardScaler       z-score 标准化（可单独 save/load）

用法
----
from nilm_jx.models import MLPClassifier, RandomForestClassifier, load_model
m = MLPClassifier(hidden=(128, 64)).fit(X, y)      # y 为类名字符串
p = m.predict_proba(X)                            # 列顺序 == m.classes_
m.save("m.npz"); m2 = load_model("m.npz")
"""
from .base import (BaseClassifier, StandardScaler, MODEL_REGISTRY, load_model,
                   as_2d, encode_labels, normalize_proba, accuracy_score)
from .pca import PCA
from .lda import LDA
from .knn import KNNClassifier
from .naive_bayes import GaussianNBClassifier
from .mlp import MLPClassifier
from .cnn1d import CNN1DClassifier
from .tree import DecisionTreeClassifier, RandomForestClassifier
from .kmeans import KMeans
from .gmm import GaussianMixture

__all__ = [
    "BaseClassifier", "StandardScaler", "MODEL_REGISTRY", "load_model",
    "as_2d", "encode_labels", "normalize_proba", "accuracy_score",
    "PCA", "LDA", "KNNClassifier", "GaussianNBClassifier", "MLPClassifier",
    "CNN1DClassifier", "DecisionTreeClassifier", "RandomForestClassifier",
    "KMeans", "GaussianMixture",
]
