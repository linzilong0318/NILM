"""NILM 11 维 LGBM 云端 API 服务。

启动:
    cd cloud_deploy/lgbm_v4
    uvicorn app:app --host 0.0.0.0 --port 8000

接口:
    GET  /health
    GET  /model/info
    GET  /labels
    GET  /features
    POST /predict/features
    POST /predict/features/batch
    POST /predict/event

说明:
    - /predict/features 接收已计算好的 11 维特征，适合生产链路；
    - /predict/event 接收事件前/后原始 V/I 窗，服务端现场提特征，
      适合联调/离线验证；请求体较大。
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from .inference import LoadInferenceEngine
except ImportError:
    from inference import LoadInferenceEngine  # noqa: E402

app = FastAPI(
    title='NILM 11维 LGBM 负荷识别服务',
    description='输入 11 维事件差分特征，输出 18 类设备级标签与概率。',
    version='1.0.0',
)
engine = LoadInferenceEngine()


class FeatureRequest(BaseModel):
    features: List[float] = Field(
        ..., description='11 维事件差分特征，顺序见 /features',
        min_length=11, max_length=11)
    topk: int = Field(3, ge=1, le=18, description='返回前 k 个候选')


class FeatureBatchRequest(BaseModel):
    features_list: List[List[float]] = Field(
        ..., description='多条 11 维特征')
    topk: int = Field(3, ge=1, le=18)


class EventRequest(BaseModel):
    event_type: Literal['on', 'off'] = Field(
        ..., description='投切方向: on=接入, off=切除')
    fs: float = Field(7200.0, description='采样率 Hz')
    f0: float = Field(50.0, description='工频 Hz')
    v_pre: List[float] = Field(..., description='事件前电压窗原始采样')
    i_pre: List[float] = Field(..., description='事件前电流窗原始采样')
    v_post: List[float] = Field(..., description='事件后电压窗原始采样')
    i_post: List[float] = Field(..., description='事件后电流窗原始采样')
    topk: int = Field(3, ge=1, le=18)


class PredictResponse(BaseModel):
    device: str
    label_id: int
    confidence: float
    unknown: bool
    probabilities: Dict[str, float]
    topk: List[dict]
    model_version: str
    features: Optional[Dict[str, float]] = None


class BatchResponse(BaseModel):
    results: List[PredictResponse]
    count: int


@app.get('/health')
async def health():
    return {'status': 'ok', 'model_loaded': engine.booster is not None,
            'model_version': engine.model_version}


@app.get('/model/info')
async def model_info():
    return engine.model_info()


@app.get('/labels')
async def labels():
    return {'labels': engine.labels, 'num_classes': engine.num_classes}


@app.get('/features')
async def features():
    return {
        'input_dim': engine.input_dim,
        'feature_names': engine.feature_names,
        'feature_definition': engine.config.get('feature_definition', {}),
        'input_window': engine.config.get('input_window', {}),
        'notes': engine.config.get('notes', []),
    }


@app.post('/predict/features', response_model=PredictResponse)
async def predict_features(req: FeatureRequest):
    try:
        return engine.predict(req.features, topk=req.topk)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post('/predict/features/batch', response_model=BatchResponse)
async def predict_features_batch(req: FeatureBatchRequest):
    if not req.features_list:
        raise HTTPException(status_code=400, detail='features_list 不能为空')
    try:
        results = engine.predict_batch(req.features_list, topk=req.topk)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return BatchResponse(results=results, count=len(results))


@app.post('/predict/event', response_model=PredictResponse)
async def predict_event(req: EventRequest):
    try:
        return engine.predict_event(
            req.v_pre, req.i_pre, req.v_post, req.i_post,
            req.event_type, fs=req.fs, f0=req.f0, topk=req.topk)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000)