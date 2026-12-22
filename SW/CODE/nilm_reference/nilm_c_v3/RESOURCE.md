# nilm_c_v3 硬件资源需求表

> 方案：差分事件识别 + 活跃负载列表 + 初始稳态探测 + 连续状态输出（每 1 s 一条）
> 模型：最新差分 LGBM（60 维，18 类）+ 单周期 144 点 1DCNN（NNoM int8）

## 1. 资源汇总

| 资源项 | 估算/实测值 | 说明 |
|---|---|---|
| Flash（代码+只读数据） | **约 217 KiB（222 KB）** | 模型数组 186.8 KB + 业务/NNoM 代码 35.2 KB；不含 ARM libc/启动代码/printf；建议预留 ≥256 KB |
| RAM（静态分配） | **约 284 KiB（291 KB）** | `nilm_ctx_t` 约 270 KiB + NNoM 静态区 14 KiB；全部编译期静态分配、无 malloc |
| RAM（含推荐栈） | **约 300 KB** | 建议栈 ≥8 KB（特征提取局部数组约 4 KB） |
| 推荐 MCU | **Cortex-M4F + FPU，≥168 MHz；建议 200 MHz** | 100 MHz 下单事件处理约 0.25~0.45 s，裕量偏小；建议 168~200 MHz 或 M7 |
| 事件处理耗时（估算） | 特征提取为主：约 25~40 M cycles/event；CNN ≈0.87 M int8 MAC；LGBM 5400 棵树 | 168 MHz 下约 150~260 ms/event |
| 检测耗时（估算） | 每个 0.5 s 检测 tick 约 2~5 M cycles | 168 MHz 下约 10~30 ms/tick |

## 2. Flash 明细（MinGW gcc -Os 目标文件节区统计，ARM 代码体积作近似）

| 模块 | text (B) | rodata (B) | 小计 |
|---|---:|---:|---:|
| LGBM 模型数据 `lgbm_data.c` | 0 | 151,184 | **151,184** |
| CNN 权重/常量 + NNoM 模型头 `nilm_cnn.c` | 720 | 34,512 | **35,232** |
| 信号处理/检测 `nilm_signal.c` | 9,456 | 176 | 9,632 |
| 特征提取 `nilm_features.c` | 7,952 | 128 | 8,080 |
| 流程编排/活跃列表 `nilm.c` | 3,472 | 96 | 3,568 |
| NNoM 运行时（裁剪后） | 10,912 | 16 | 10,928 |
| LGBM 推理 `nilm_lgbm.c` | 432 | 160 | 592 |
| 工具 `nilm_util.c` | 704 | 48 | 752 |
| 示例主程序 `app/main.c`（非部署必需） | 1,552 | 464 | 2,016 |
| **合计（不含 libc/启动）** | **35,200** | **186,784** | **221,984 ≈ 217 KiB** |

> 说明：模型数组大小与架构无关；代码体积用主机 x86-64 gcc `-Os` 目标文件节区作为近似（环境无 arm-none-eabi-gcc）。实际 Cortex-M4F 代码体积通常相近，建议 Flash ≥256 KB 以预留启动代码、日志/串口及升级空间。

## 3. RAM 明细（`sizeof(nilm_ctx_t)` 主机 276,920 B，按 32 位 MCU 指针折算约 276,280 B）

| 组成部分 | MCU RAM (B) | 占比 | 说明 |
|---|---:|---:|---|
| 原始采样环 `raw_ring` | 196,928 | 71.3% | 68 bin × 720 点 × V/I × int16（6.8 s，覆盖前/后稳态窗与前瞻确认） |
| 特征工作区 `feat_ws`（与检测工作区 union 复用） | 33,408 | 12.1% | V-I 直方图 128×128 uint16 = 32 KB + 前后 bin 视图；与检测 scratch 复用同一块内存 |
| bin 特征缓冲 | 33,600 | 12.2% | 1050 bin × (ts_ms 8 B + 6 个 float 24 B) |
| 采样累积 `acc_v/acc_i` | 5,760 | 2.1% | 2 × 720 × float |
| 事件数组 `det` | 3,584 | 1.3% | 最多 64 条候选/事件 |
| 事件去重 `em_bin/em_type` | 2,304 | 0.8% | 256 条 |
| 活跃负载列表 | 576 | 0.2% | 最多 8 条 |
| 其他状态字段/对齐 | 约 120 | <0.1% | 计数、时间戳、控制状态 |
| **nilm_ctx_t 小计** | **约 276,280** | 100% | |
| NNoM 静态缓冲区 | 14,336 | — | 实测模型占用 12,624 B（已由 20 KB 降至 14 KB） |
| NNoM 模型/IO 静态结构 | 约 512 | — | `model`、输入/输出缓冲等 |
| **静态 RAM 合计** | **约 291,128（284.3 KiB）** | | |
| 推荐栈 | ≥8,192 | — | 特征提取局部数组约 4 KB + 调用栈 |
| **RAM 总计（含栈）** | **约 299,320（292.3 KiB）** | | 建议 MCU RAM ≥320 KB，或外部 RAM |

## 4. 内存复用与优化措施

- 全部静态分配，无 `malloc/free`；原始采样按 bin 量化 int16 存储。
- `union scratch`：检测工作区 `det_ws` 与特征工作区 `feat_ws` 互斥复用同一块内存（节省约 24 KB）。
- 移除未使用字段（`bharm`、事件重复窗口范围）后，`nilm_ctx_t` 由 283,680 B 降至 276,920 B（主机口径）。
- NNoM 静态区由 20 KB 下调为 14 KB（实测占用 12,624 B）。
- 原始采样环是 RAM 主要占用（约 193 KB），由“事件前 3 s + 事件后 3 s + 前瞻确认”算法窗口决定；若目标 MCU RAM 更小，需改用外部 RAM 或调整算法（缩短窗/降低采样存储精度/仅保留特征级摘要）。

## 5. NNoM 内核裁剪与验证

- 仅保留本模型所需层算子：input、output、conv2d、activation(ReLU)、maxpool、avgpool、flatten、dense、softmax、baselayer，以及 q7 本地后端 6 个函数；删除 17 个未使用 layer/backend 源文件。
- 函数级删除：merge/shortcut/callback/delete 系列、未使用激活与封装函数、CHW 转换函数、nnom_utils 等；保留 NNoM 命名与接口风格。
- 裁剪后 NNoM text 10,912 B + rodata 16 B；模型静态区实测 12,624 B（分配 14 KB）。
- 模型一致性验证：
  - LGBM 导出后 Python 扁平前向复算与 LightGBM 对比：max|diff|=2.61e-4，8 个校验样本 argmax 全部一致。
  - CNN NNoM int8 与 Keras float 在 218 个差分事件样本上 argmax 一致率 80.7%（176/218），事件集 top-1 准确率 int8 52.3% vs float 47.7%。
- C 端样例回放：苏泊尔电热水壶（正常投切/初始在线/稳态）、志高电煮锅、美的咖啡机、5W LED、戴尔笔记本充电器、飞科吹风机、40W 白炽灯等均输出正确设备标签；初始在线录制在第 5 s 完成上电探测并正确建立活跃列表。

## 6. MCU 主频估算依据

主机 x86-64 gcc -O2 实测（47 s 文件，2 事件）：特征提取约 13.5 ms/event，LGBM 约 0.5 ms/event，CNN 约 0.5 ms/event，检测约 0.3 ms/tick。按 Cortex-M4F + FPU 估算：特征提取每事件约 25~40 M cycles（热点为 75 个候选频点的 14400 点直接 DFT），CNN int8 约 0.87 M MAC ≈ 2~4 M cycles，检测每 0.5 s tick 约 2~5 M cycles。因此推荐 ≥168 MHz（建议 200 MHz）Cortex-M4F；若需更低主频，优先优化特征提取中的工频估计 DFT 与视图访问开销。
