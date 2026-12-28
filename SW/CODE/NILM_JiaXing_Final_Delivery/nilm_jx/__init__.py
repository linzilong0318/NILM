# -*- coding: utf-8 -*-
"""nilm_jx · 嘉兴 NB2LE-80ZT 非侵入式负荷监测（NILM）算法库

模块划分
--------
io         数据集索引、npz 读取、总线合成、事件真值解析
preprocess 清洗、整周期重采样、稳态/暂态分段、事件检测
features   稳态特征、暂态特征、V-I 轨迹特征、时频特征、选择与降维
models     统一分类器接口（纯 numpy / torch 实现，不依赖 sklearn）
disaggregate 电量/功率分解（功率分配、NMF、稀疏编码、波形合成近似）
evaluate   指标、报告、绘图
"""
__version__ = "1.0.0"
