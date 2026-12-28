# 03. 从 PyTorch / LightGBM 走向 Cortex-M4 MCU（端侧工程化桥接精讲）

本文是给**主技术栈为 Python / PyTorch / 云端算法**的同学准备的端侧工程化速通手册：不需要写复杂单片机驱动，只需顺着 `src/nilm/deployment/` 和 `edge_mcu/` 的代码，就能把你在云端训练好的 **PyTorch `NILMCNN1D`** 和 **LightGBM** 完整映射到一颗 **512 KB Flash / 144 KB SRAM** 的 ARM Cortex-M4F 芯片（N32G455 @ 144 MHz）上。

---

## 1. 云端模型上 MCU 必须跨越的 4 个硬约束

| 维度 | 云端 Python / PyTorch | 目标芯片 N32G455 (Cortex-M4F) | 本工程解法 |
|---|---|---|---|
| **运行内存 (RAM)** | 数 GB~数十 GB | 仅 **144 KB SRAM**（且需留给 OS/协议栈） | 砍掉需 459 KB SRAM 的 `CNN2D`；V-I 图改 **2 KB 位图**；NNoM 开 **15 KB 静态内存池**；总 RAM 仅 **~22 KB** |
| **堆内存管理** | GC / `malloc` 自由分配 | 严禁动态分配（碎片导致长期运行死机） | **0 字节 `malloc`**，所有张量、三角表、位图全部编译期静态分配 |
| **存储 (Flash)** | 磁盘 GB 级加载 `.pt` | **512 KB Flash**（含代码与权重） | 模型导出为 `const` C 数组直接烧入 Flash：LGBM 58 KB + CNN1D INT8 13.6 KB + 运行时 ~53 KB ≈ **125 KB** |
| **算力与精度** | GPU float32/fp16 | 144 MHz 单核（有 SP-FPU + INT8 DSP SIMD） | 特征/LGBM 用硬件 float32；CNN1D 全链路 **INT8 Q7 定点** + CMSIS-NN `__SMLAD` 加速，单帧 **~3.5 ms** |

---

## 2. 桥接环节一：LightGBM → 60 行纯 C 扁平只读数组

对应源码：`src/nilm/deployment/export_lgbm_c.py` ↔ `edge_mcu/model/lgbm.c`。

1. **训练期控树大小**：`n_estimators = 50`（×20 类 = 1000 棵树），`num_leaves = 15`。因为每棵树最多 14 个内部节点 + 15 个叶子 = 29 个节点（`< 128`），子节点索引只需 **`int8_t`（1 字节）**，15 维特征索引只需 **`uint8_t`（1 字节）**。
2. **零指针扁平表（SoA）**：把 1000 棵树前序展平为 5 个只读 `const` 数组（阈值、叶子、子索引、特征索引、10 字节树元信息），总大小仅 **~58 KB Flash**。
3. **无递归遍历**：`edge_mcu/model/lgbm.c` 核心循环仅 11 行 C，栈深度 $O(1)$，与 Python LightGBM 引擎最大概率误差仅 **`~1e-16`**。

---

## 3. 桥接环节二：PyTorch `NILMCNN1D` → NNoM INT8 C 头文件

对应源码：`src/nilm/deployment/quantize_nnom.py` ↔ `edge_mcu/model/cnn1d.c` & `edge_mcu/nnom/`。

很多算法同学觉得模型量化工具（NNoM / TFLM / TensorRT）是黑盒；在本分支中，我们用清晰透明的 Python 代码直接完成了从 PyTorch `nn.Module` 到 C 头文件的全部 4 步变换：

### Step A：BatchNorm 代数融合（BN Folding）
- 推理期不会单独跑 `BatchNorm1d`，而是把均值、方差、缩放与平移吸收到前一层 `Conv1d`：
  $$W' = W \cdot \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}}, \qquad b' = (b - \mu)\frac{\gamma}{\sqrt{\sigma^2 + \epsilon}} + \beta$$
- **重要前提**：模型必须严格按 **`Conv -> BN -> ReLU`** 定义（见 `src/nilm/models/cnn1d.py` 的 `ConvBNReLU1d`）。如果写成 `Conv -> ReLU -> BN`，中间隔了非线性激活就无法代数融合（原作者在 `docs/legacy_reports/nnom_conversion_report.html` 踩过的头号大坑）。
- `export_pytorch_cnn1d_to_nnom()` 会自动校验融合后浮点输出与 PyTorch `model.eval()` 误差 `< 1e-4`。

### Step B：PyTorch NCL → MCU HWC 维度转换（最常见部署 Bug！）
- PyTorch `nn.Conv1d` 的权重布局是通道优先 **`(C_out, C_in, K)`**；
- MCU 端 NNoM / CMSIS-NN 采用通道在后 **`(C_out, K, C_in)`**（HWC）。
- 导出时只需一步 `w_folded_ncl.transpose(0, 2, 1)`，同时 `ConvBNReLU1d` 显式使用 `pad_left = (K - 1) // 2` 对齐 NNoM 的 `PADDING_SAME`。

### Step C：Per-Tensor INT8（Qm.n 定点数）静态量化与移位推导
NNoM / CMSIS-NN 用 2 的幂次缩放（`int8` 整数 $q$ 配合小数位数 $d = \text{q\_dec}$ 表示实数 $q / 2^d$）：
- 校准集上算出每层权重、偏置和激活的绝对值上界 $M$，得 $d = 7 - \lceil \log_2(M) \rceil$。
- 卷积/全连接中，`int8 × int8` 累加到 `int32` 后小数位为 $d_{\text{in}} + d_w$，因此：
  $$\text{bias\_lshift} = (d_{\text{in}} + d_w) - d_b, \qquad \text{output\_rshift} = (d_{\text{in}} + d_w) - d_{\text{out}}$$
- MCU 运行时全程只有整数乘加、移位与 8 位饱和截断 `__NNOM_SSAT(..., 8)`，**零浮点运算**！

### Step D：CMSIS-NN 4×4 权重交织重排（`DENSE_WEIGHT_OPT = 1`）
- ARM Cortex-M4 的 SIMD 指令 `__SMLAD` 可单周期完成 2 组 `int16 × int16` 乘累加，`__SXTB16` 解包 4 字节时会交叉拆出 `(byte0, byte2)` 与 `(byte1, byte3)`。
- 我们在 Python 导出阶段（`reorder_dense_weights_cmsis_opt()`）把 `nn.Linear` 权重按 $4\times 4$ 子块离线重排，MCU 推理时顺序读 Flash 即可吃满 SIMD 3~5× 加速，**零运行时开销**（已在 `tests/test_mcu_export.py` 单元测试中逐元素验证等价）。

### 补充细节：`local_softmax_q7` 的 2 幂次近似与温度约束
`edge_mcu/nnom/src/backends/nnom_local.c` 中 Softmax 用位移 `1 << (x - base)` 近似 $e^x$ 以省去 20 次 `expf()`，且它**不读取 `DENSE_1_OUTPUT_DEC`**。由于 $q_i = \text{logit}_i \cdot 2^d$，其等效指数底数为 $2^{2^d \cdot \text{logit}} = e^{\ln(2)\cdot 2^d \cdot \text{logit}}$：
- 当 `out_dec = 1` 时等效温度系数为 $1.386$（接近真实 `exp`）；
- 当 `out_dec = 2` 时会暴涨到 $2.773$（近 3 倍过度尖锐化，放大微小量化抖动）。
因此在 `quantize_nnom.py` 中显式约束 `dense_1` 的 `out_dec <= 1`，配合验证集 1-bit 贪心校准，将 PyTorch `NILMCNN1D` 导出到 NNoM INT8 后的实测精度稳定在 **96.73%**（相比浮点 97.74% 仅掉 1.0%，比原工程基线 82.62% 高出 +14.1%）。

---

## 4. 跨语言金标验证体系（无需开发板也能测真固件！）

MCU C 工程最怕“Python 跑得准，C 代码写歪了”。本工程通过宏开关实现**双后端**：
- 上板编译：定义 `-DNNOM_USING_CMSIS_NN`，调用 ARM SIMD 汇编库；
- 本机验证：定义 `-DNNOM_PC_TEST`，直接用 macOS/Linux 的 `cc` 编译完全相同的业务 C 代码 + 参考后端 `nnom_local.c`。

运行以下 3 条命令即可完成全闭环学习：
```bash
make mcu-export  # 导出 PyTorch+LGBM -> 生成 43 帧边界金标与 1000 帧大金标 -> 编译运行真实 C 引擎
make mcu-trace   # 单帧解剖：打印 ADC -> DFT -> 2KB V-I 位图 -> 15 维特征 -> LGBM -> INT8 CNN 全过程
make mcu-size    # 查看每个 .o 模块的代码段与静态内存字节数
```

更详细的硬件 ADC+DMA 乒乓缓冲与 FreeRTOS 集成代码，可直接用浏览器打开原工程留存手册：`docs/legacy_reports/deployment_guide.html`。
