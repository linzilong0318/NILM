# NILM 11 维 LGBM 云端部署包

本包对应 `nilm_c_v4` 当前 LGBM-only 版本：**11 维事件差分特征 + 18 类设备级 LightGBM**。
模型文件、特征顺序、标签顺序与 C 端 `lgbm_data.c` 保持一致。

## 1. 包内容

```
cloud_deploy/lgbm_v4/
├── model/
│   ├── lgbm.txt              # LightGBM 文本模型（5400 棵树，18 类）
│   ├── feature_names.txt     # 11 维特征顺序
│   ├── labels.txt            # 18 类标签顺序
│   ├── config.json           # 特征/窗口/单位/限制说明
│   └── metrics.json          # 真实单负载事件级/录制级指标
├── features.py               # 从 pre/post 原始 V/I 提 11 维特征
├── inference.py              # 推理引擎
├── app.py                    # FastAPI 服务
├── selftest.py               # 部署冒烟测试
├── examples/
│   ├── request_features.json
│   └── request_batch.json
├── requirements.txt
└── README.md
```

## 2. 环境与启动

```bash
cd cloud_deploy/lgbm_v4
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux:   source .venv/bin/activate
pip install -r requirements.txt

# 冒烟测试（应输出 苏泊尔电热水壶）
python selftest.py

# 启动 API
uvicorn app:app --host 0.0.0.0 --port 8000
```

Docker 方式：

```bash
docker build -t nilm-lgbm-v4 .
docker run -p 8000:8000 nilm-lgbm-v4
```

## 3. 模型输入

### 3.1 输入窗口

| 项目 | 定义 |
|---|---|
| 采样率 | 7200 Hz |
| 工频 | 50 Hz |
| 每周期 | 144 点 |
| 事件前窗 | `[event-1.2s, event-1.0s)` |
| 事件后窗 | `[event+1.0s, event+1.2s)` |
| 对齐方式 | pre/post 分别按**电压上升过零点**对齐 |
| 差分电流 | `i_diff = sign × (i_post - i_pre)`；接入 `sign=+1`，切除 `sign=-1` |
| 参考电压 | 对齐后的 `v_post` |

模型吃的是**事件差分特征**，不是稳态绝对特征，也不是原始波形。若上游没有事件窗，需要先做事件检测。

### 3.2 11 维特征

| 索引 | 名称 | 单位 | 含义 | 注意事项 |
|---:|---|---|---|---|
| 0 | `h3_abs` | ADC counts | 差分电流 3 次谐波绝对幅值 | 依赖 ADC 增益 |
| 1 | `phase3` | rad | 差分电流 3 次谐波相位 | 必须电压过零对齐 |
| 2 | `vi_major_axis_angle` | rad | V-I 轨迹主轴角 | V/I 各自归一化后 PCA |
| 3 | `phase5` | rad | 差分电流 5 次谐波相位 | 必须电压过零对齐 |
| 4 | `h5_abs` | ADC counts | 差分电流 5 次谐波绝对幅值 | 依赖 ADC 增益 |
| 5 | `y1_imag_norm` | 无量纲 | 基波导纳虚部 / 导纳幅值 | 尺度不敏感 |
| 6 | `p_active` | counts² | 基波有功特征 `0.5·Re(V1·conj(I1))` | **不是物理 W** |
| 7 | `v_rms` | ADC counts | 事件后电压段 RMS | 依赖 ADC 增益 |
| 8 | `h8_abs` | ADC counts | 差分电流 8 次谐波绝对幅值 | 依赖 ADC 增益 |
| 9 | `hr3` | 无量纲 | `h3_abs / h1_abs` | 尺度不敏感 |
| 10 | `hr10` | 无量纲 | `h10_abs / h1_abs` | 尺度不敏感 |

**重要**：`h3_abs/h5_abs/h8_abs/v_rms/p_active` 依赖输入 ADC counts 尺度。云端前端如果与训练数据增益不同，必须先做同样标定，否则需要重训模型。

### 3.3 特征提取方式

- 生产链路推荐：上游事件检测模块直接产出上述 11 维特征，调用 `/predict/features`。
- 联调/离线：调用 `/predict/event`，服务端用 `features.extract_event_features()` 从原始 pre/post 窗提特征。
- 该函数已与训练代码逐特征校验，11 维结果误差为 0。

## 4. API

### 4.1 单条特征推理

```bash
curl -X POST http://127.0.0.1:8000/predict/features \
  -H "Content-Type: application/json" \
  -d @examples/request_features.json
```

请求：

```json
{
  "features": [1855.26, -2.085, 0.787, -0.330, 131.07,
               0.0302, 37358877750.9, 699820.2, 12.75,
               0.0257, 0.0000806],
  "topk": 3
}
```

响应：

```json
{
  "device": "苏泊尔电热水壶",
  "label_id": 15,
  "confidence": 0.928939,
  "unknown": false,
  "probabilities": {"LED吸顶灯": 0.000001, "...": 0.0},
  "topk": [
    {"label_id": 15, "device": "苏泊尔电热水壶", "probability": 0.928939},
    {"label_id": 17, "device": "飞科吹风机", "probability": 0.012979}
  ],
  "model_version": "2026-12-21"
}
```

### 4.2 批量特征推理

```bash
curl -X POST http://127.0.0.1:8000/predict/features/batch \
  -H "Content-Type: application/json" \
  -d @examples/request_batch.json
```

### 4.3 原始事件窗推理

```bash
curl -X POST http://127.0.0.1:8000/predict/event \
  -H "Content-Type: application/json" \
  -d '{
    "event_type": "on",
    "fs": 7200,
    "f0": 50,
    "v_pre": [ ... ],
    "i_pre": [ ... ],
    "v_post": [ ... ],
    "i_post": [ ... ],
    "topk": 3
  }'
```

该接口请求体较大，建议仅用于联调/离线验证；生产环境优先使用 `/predict/features`。

### 4.4 其他接口

| 接口 | 说明 |
|---|---|
| `GET /health` | 健康检查 |
| `GET /model/info` | 模型版本、特征、标签、窗口、限制 |
| `GET /labels` | 18 类标签 |
| `GET /features` | 11 维特征定义 |

## 5. 输出含义

| 字段 | 类型 | 含义 |
|---|---|---|
| `device` | string | 概率最高的设备名 |
| `label_id` | int | 设备类别 ID（0~17） |
| `confidence` | float | 最高类概率（0~1） |
| `unknown` | bool | `confidence < unknown_threshold` 时为 true；默认阈值 0，即不拒识 |
| `probabilities` | dict | 18 类的完整概率分布 |
| `topk` | list | 前 k 个候选 |
| `model_version` | string | 模型版本 |
| `features` | dict | 仅 `/predict/event` 返回，服务端提取的 11 维特征 |

**模型不输出物理功率/电量**。若需要功率或电量，需由上游事件检测、标定和状态流统计提供；本包只负责设备类别。

## 6. 18 类标签

| ID | 设备 | ID | 设备 |
|---:|---|---:|---|
| 0 | LED吸顶灯 | 9 | 电饭煲 |
| 1 | LED灯 | 10 | 白炽灯 |
| 2 | LED灯泡 | 11 | 笔记本充电器 |
| 3 | LED筒灯 | 12 | 美的咖啡机 |
| 4 | TCL电风扇 | 13 | 美的电磁炉 |
| 5 | 卤素灯 | 14 | 美的空气炸锅 |
| 6 | 小熊养生壶 | 15 | 苏泊尔电热水壶 |
| 7 | 微蒸烤一体机 | 16 | 荧光灯带镇流器 |
| 8 | 志高电煮锅 | 17 | 飞科吹风机 |

## 7. 与 C v4 的一致性

- 同一份 `lgbm.txt`、同一 11 维特征顺序、同一 18 类标签。
- C 端特征提取为 float32，云端为 float64；LightGBM 推理差异可忽略。
- C 端 `nilm_result_t` 还包含每负载功率、残余功率和活跃列表；云端模型只做分类，若云端也要功率/电量，需同时接入 C 端状态流或上游事件流。

## 8. 性能与局限

1. **真实单负载识别自评**：事件级 acc≈0.750，录制级 acc≈0.771（见 `model/metrics.json`）。部分小功率 LED 类置信度较低，属于正常现象。
2. **闭集模型**：未知负载会被归入某一已知类。建议将 `unknown_threshold` 调到 0.3~0.5，并在业务侧标记“未知”，不要直接当作确定结果。
3. **合成多负载基准不代表真实多负载泛化**：合成数据验证了检测/状态/电量链路，但真实多负载识别仍需补采数据后重训。
4. **输入尺度强依赖**：若云端前端 ADC 增益与训练数据不同，`h3_abs/h5_abs/h8_abs/v_rms/p_active` 会偏移，必须重标定或重训。
5. **相位依赖对齐**：`phase3/phase5` 必须基于电压上升过零对齐；未对齐时模型输出不可信。
6. **不是安全关键模型**：输出仅用于负荷监测/统计，不应直接用于断电、保护等安全控制。

## 9. 已验证

| 项目 | 结果 |
|---|---|
| `selftest.py` | 单条示例 -> 苏泊尔电热水壶（0.9289）；批量示例 -> 苏泊尔电热水壶（0.929）、TCL电风扇（0.755） |
| `/health`、`/model/info` | 200，模型加载成功，11 维 / 18 类 |
| `/predict/features`、`/predict/features/batch` | 200，输出与本地推理一致 |
| `/predict/event` | 200，真实电热水壶 pre/post 窗 -> 苏泊尔电热水壶（0.9289） |
| 特征一致性 | `features.py` 与训练代码 `extract_event_sample` 的 11 维特征逐项误差为 0 |

## 10. 版本

- `model_version`: 2026-12-21
- 训练数据：95 个单支线单负载录制，0.2 s 差分窗，设备级 18 类
- 对应 C 版本：`nilm_c_v4` LGBM-only