"""NILM 负荷识别云端 API 服务。

基于 FastAPI，提供 RESTful 接口接收特征向量，返回识别结果 + 功率。

接口：
  POST /predict      单条推理
  POST /predict/batch 批量推理
  GET  /health       健康检查
  GET  /labels       获取支持的负载类别列表
  GET  /features     获取特征向量定义

启动：
  uvicorn app:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import os
import sys
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# 确保能找到 inference 模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference import LoadInferenceEngine, FEATURE_NAMES, INPUT_DIM

# ── 初始化 ──────────────────────────────────────────────
app = FastAPI(
    title='NILM 负荷识别服务',
    description='接收 30 维特征向量，返回负荷识别结果 + 功率信息',
    version='1.0.0',
)

engine = LoadInferenceEngine()


# ── 请求/响应模型 ────────────────────────────────────────
class PredictRequest(BaseModel):
    """单条推理请求。"""
    features: List[float] = Field(
        ...,
        description='30 维特征向量（前 20 维有效，后 10 维预留填 0）',
        min_length=INPUT_DIM,
        max_length=INPUT_DIM,
    )


class PredictResponse(BaseModel):
    """单条推理响应。"""
    device: str = Field(..., description='识别出的负载名称')
    label_id: int = Field(..., description='类别 ID')
    confidence: float = Field(..., description='置信度 (0~1)')
    device_power: float = Field(..., description='负载功率 (W)')
    pre_power: float = Field(..., description='事件前通道功率 (W)')
    post_power: float = Field(..., description='事件后通道功率 (W)')
    probabilities: dict = Field(..., description='各类别概率分布')


class BatchPredictRequest(BaseModel):
    """批量推理请求。"""
    features_list: List[List[float]] = Field(
        ...,
        description='多个 30 维特征向量',
    )


class BatchPredictResponse(BaseModel):
    """批量推理响应。"""
    results: List[PredictResponse]
    count: int


# ── 接口 ────────────────────────────────────────────────
@app.get('/health')
async def health():
    """健康检查。"""
    return {'status': 'ok', 'model_loaded': engine.lgbm_model is not None}


@app.get('/labels')
async def get_labels():
    """获取支持的负载类别列表。"""
    return {
        'labels': engine.labels,
        'num_classes': engine.num_classes,
    }


@app.get('/features')
async def get_features():
    """获取特征向量定义。"""
    return {
        'input_dim': INPUT_DIM,
        'effective_dim': 20,
        'reserved_dim': 10,
        'feature_names': FEATURE_NAMES,
        'description': '索引 0~19 为有效特征，20~29 为预留位（填 0）',
    }


@app.post('/predict', response_model=PredictResponse)
async def predict(req: PredictRequest):
    """单条推理：接收 30 维特征向量，返回识别结果 + 功率。"""
    if len(req.features) != INPUT_DIM:
        raise HTTPException(
            status_code=400,
            detail='特征向量长度必须为 {}，当前为 {}'.format(INPUT_DIM, len(req.features)),
        )
    result = engine.predict(req.features)
    return result


@app.post('/predict/batch', response_model=BatchPredictResponse)
async def predict_batch(req: BatchPredictRequest):
    """批量推理。"""
    results = []
    for i, feats in enumerate(req.features_list):
        if len(feats) != INPUT_DIM:
            raise HTTPException(
                status_code=400,
                detail='第 {} 条特征向量长度必须为 {}，当前为 {}'.format(
                    i, INPUT_DIM, len(feats)),
            )
        results.append(engine.predict(feats))
    return BatchPredictResponse(results=results, count=len(results))


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000)
