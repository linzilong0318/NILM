# 03. MCU 嵌入式 AI 工程化精讲（写给 Python/云端工程师）

如果你习惯了在云端写 PyTorch / LightGBM / FastAPI，第一次打开 `SW/CODE/nilm_mcu/` 可能会觉得每个 `.c/.h` 文件都在“斤斤计较”。本文把原作者在 **N32G455（Cortex-M4F, 144MHz, 512KB Flash, 144KB SRAM）** 上的整套嵌入式工程化方法论拆解为 **7 个核心思维转变**，且每一条都能在本分支用 `make` 亲自编译验证。

---

## 1. 云端 AI vs MCU AI：思维方式总对照

| 维度 | 云端 Python 算法栈 | 本工程 MCU 固件 (`nilm_mcu/`) |
|---|---|---|
| 算力与存储 | 几十 GB 内存 + GPU/多核 CPU | **512 KB Flash（只读代码+权重）+ 144 KB SRAM（读写运行内存）** |
| 内存分配 | `malloc` / Python GC 随便建对象 | **绝对禁止堆分配（0 B `malloc`）**！全部静态数组 + 内存池复用，防止碎片与 OOM 死机 |
| 模型格式 | `.txt` / `.keras` / `.onnx` 磁盘加载 | 编译期转成 `const` C 数组直接烧进 Flash，上电零加载 |
| 数值精度 | `float32` / `float64` | 特征 & LGBM 用 Cortex-M4F 硬件单精度 `float32`；CNN1D 全链路 **INT8 Qm.n 定点数** |
| 推理框架 | TensorFlow / PyTorch / LightGBM C++ | LGBM：60 行手写 C 树遍历；CNN1D：裁剪版 **NNoM + CMSIS-NN SIMD** |
| 验证方式 | pytest / notebook | **Python/C 单一真相源 + 金标向量（Golden Vectors）跨语言 bit 级回归** |

---

## 2. 架构取舍：为什么砍掉 CNN2D？

离线三模型融合为 `0.4 LGBM + 0.3 CNN1D + 0.3 CNN2D`。但看 N32G455 的硬件资源评估（`n32g455_deployment_eval.html`）：
- **CNN2D** 输入是 `128×128` 灰度图，第一层 `Conv2D(16, 3×3)` 的输出激活张量就需要 $128 \times 128 \times 16 = 256\text{ KB}$，加上双缓冲和后续层，总峰值 SRAM 高达 **459 KB**——直接超过整颗芯片 **144 KB SRAM** 的 3 倍！
- 于是果断砍掉 CNN2D，只留 **LGBM + CNN1D**，融合权重按比例重归一化：
  $$w_{\text{LGBM}} = \frac{0.4}{0.4+0.3} \approx 0.5714, \qquad w_{\text{CNN1D}} = \frac{0.3}{0.4+0.3} \approx 0.4286$$

---

## 3. 极致内存预算（Flash ~127 KB，RAM ~22 KB，0 字节堆）

运行 `make c-size` 可以直接看到本机编译出来的每个 `.o` 文件各段字节数，与芯片实际资源几乎一一对应：

| 模块 | 代码/只读权重 (Flash) | 静态读写内存 (SRAM) | 省内存关键技巧 |
|---|---:|---:|---|
| `lgbm_model.c` | **58.1 KB** | 0 B | 全部 `const` 驻留 Flash，运行零拷贝 |
| `weights_cnn1d.h` (`cnn1d.o`) | **13.6 KB** | **15.0 KB** | `s_nnom_buf[15*1024]` 静态内存池，层间乒乓复用（实测峰值 14,984 B） |
| `feature_extract.c` | ~3.0 KB | **4.6 KB** | 电流浮点复用缓冲 2.5 KB + **2 KB V-I 位图**（省了 30 KB！） |
| `signal_proc.c` | ~6.2 KB | **1.0 KB** | 128 点 cos/sin 查找表（`float32`） |
| 裁剪版 NNoM 内核 + 应用 | ~35~45 KB | ~0.2 KB + 1~2 KB 栈 | 从完整 NNoM 砍掉 20+ 种用不到的层和 CHW/Q15 后端 |
| **合计** | **~125 KB** (< 512 KB) | **~22 KB** (< 144 KB) | **动态堆 `malloc` = 0 B** |

---

## 4. 工程化精讲一：LightGBM 转 60 行纯 C 扁平树表

在云端调用 `booster.predict(X)` 背后是几万行 C++ 引擎；但在 MCU 上，**预测一棵决策树只需要 `while` 循环 + 数组查表**！

### 设计亮点（对照 `step03_train_export_lgbm.py` 与 `SW/CODE/nilm_mcu/model/lgbm.c`）：
1. **训练期就控制 Flash 预算**：
   - 树轮数设为 `50` 轮 × `20` 类 = `1000` 棵树（而不是云端的 300 轮 = 6000 棵树）。
   - `num_leaves = 15`：一棵树最多 15 个叶子 + 14 个内部节点 = **29 个节点**（`< 128`），因此子节点索引可以直接用 **`int8_t`（1 字节）** 而不是 `int32_t`（4 字节），索引体积立省 75%！
   - 特征数只有 15 维，特征索引直接用 **`uint8_t`（1 字节）**！
2. **扁平化数据结构（Flat Struct-of-Arrays，零指针！）**：
   不存指针树节点（32 位 MCU 上每个指针 4 字节，左右子树指针就占 8 字节），而是把 1000 棵树按前序遍历拼进 4 个连续 `const` 数组 + 1 个 10 字节元数据表：
   ```c
   typedef struct {
       uint16_t thr_off;    // 本树在 s_lgbm_threshold[] 的起始偏移
       uint16_t leaf_off;   // 本树在 s_lgbm_leaf[] 的起始偏移
       uint16_t child_off;  // 本树在 s_lgbm_children[] 的起始偏移
       uint16_t feat_off;   // 本树在 s_lgbm_feature[] 的起始偏移
       uint8_t  n_internal; // 内部节点数；child < n_internal 为内部节点，否则为叶子 (child - n_internal)
   } lgbm_tree_t;
   ```
3. **推理核心只有 11 行 C（无递归、栈深度恒定 O(1)）**：
   ```c
   static float lgbm_tree_eval(uint32_t tree_index, const float *feat) {
       const lgbm_tree_t *t = &s_lgbm_trees[tree_index];
       int node = 0;
       while (node < (int)t->n_internal) {
           uint8_t f = s_lgbm_feature[t->feat_off + (uint32_t)node];
           int8_t child = (feat[f] <= s_lgbm_threshold[t->thr_off + (uint32_t)node])
                              ? s_lgbm_children[t->child_off + 2u * (uint32_t)node]
                              : s_lgbm_children[t->child_off + 2u * (uint32_t)node + 1u];
           node = (int)child;
       }
       return s_lgbm_leaf[t->leaf_off + (uint32_t)(node - (int)t->n_internal)];
   }
   ```
   Step 3 实测验证：这套 58.08 KB 的扁平表与 LightGBM 官方引擎的最大概率偏差仅 **`6.66e-16`**（双精度机器精度级别完全一致），平均每棵树只需 ~4 次浮点比较！

---

## 5. 工程化精讲二：CNN1D 的 BN 融合、INT8 定点量化与 CMSIS-NN

这是很多算法工程师觉得最“黑盒”的部分。在 `nilm_lab/steps/step04_train_quantize_cnn1d.py` 里，我们**不用任何第三方黑盒工具**，用不到 150 行纯 NumPy 完整实现了从浮点训练到 `weights_cnn1d.h` 的全流程：

### 5.1 为什么必须写成 `Conv -> BN -> ReLU` 而不是 `Conv -> ReLU -> BN`？
推理时，MCU 不会单独跑 BatchNorm 层（那需要做除法、开方和额外缓存），而是把 BN 的仿射变换代数融合进前一层卷积权重：
$$y = \gamma \frac{(W x + b) - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta = \underbrace{\left(W \cdot \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}}\right)}_{W'} x + \underbrace{\left((b - \mu)\frac{\gamma}{\sqrt{\sigma^2 + \epsilon}} + \beta\right)}_{b'}$$
- 如果顺序是 `Conv -> BN -> ReLU`：两者相邻且均为线性，可 **100% 精确融合**（Step 4 实测融合前后 logits 最大误差仅 `1.40e-5`）。
- 如果顺序是 `Conv -> ReLU -> BN`：中间隔了一个非线性 ReLU，无法融合！作者当年在 `nnom_conversion_report.html` 踩过这个大坑，强行调换顺序迁移权重导致准确率掉到 5.6%。

### 5.2 NNoM 的 Qm.n 定点格式与移位公式（无浮点乘加！）
与 TFLite 的任意浮点 scale 不同，NNoM / CMSIS-NN v1 采用 **2 的幂次对称定点数（Q-format）**：
- 一个 `int8_t` 整数 $q \in [-128, 127]$ 配合小数位数 $d = \text{q\_dec}$，代表实数 $x \approx q / 2^d$。
- 校准时，根据校准集张量绝对值最大值 $M$ 决定小数位：
  $$\text{int\_bits} = \lceil \log_2(M) \rceil, \qquad d = 7 - \text{int\_bits}$$
  例如 CNN 输入波形归一化到 $[-1, 1]$，$\text{int\_bits} = 0 \Rightarrow d_{\text{in}} = 7$（即 Q0.7，缩放因子 $2^7 = 128$）。
- 一层卷积/全连接 $y = \sum W_i x_i + b$ 的定点推演极其优雅：
  - $W_q \cdot x_q$ 在 `int32` 累加器里的小数位是 $d_{\text{in}} + d_w$；
  - 偏置 $b_q$ 的小数位是 $d_b$，因此要**左移**对齐到累加器：
    $$\text{bias\_lshift} = (d_{\text{in}} + d_w) - d_b$$
  - 累加完成后，要变回目标输出小数位 $d_{\text{out}}$，因此加四舍五入偏置后**算术右移**再饱和截断到 `[-128, 127]`：
    $$\text{output\_rshift} = (d_{\text{in}} + d_w) - d_{\text{out}}$$
    ```c
    // 真实源码见 SW/CODE/nilm_mcu/nnom/src/backends/nnom_local.c
    conv_out = ((q31_t)(bias[i]) << bias_shift) + NNOM_ROUND(out_shift);
    for (...) conv_out += Im_in[...] * wt[...];
    Im_out[...] = (q7_t)__NNOM_SSAT((conv_out >> out_shift), 8);
    ```
  **整个卷积和全连接全程只有 `int8 × int8 -> int32` 整数乘加和位移，一条浮点指令都不用！**

### 5.3 CMSIS-NN 为什么把 Dense 权重做 4×4 交织重排？
打开 `SW/CODE/nilm_mcu/nnom/port/nnom_port.h`，会看到 `#define DENSE_WEIGHT_OPT (1)`。
这是因为 ARM Cortex-M4 有一条杀手级 DSP SIMD 指令 **`__SMLAD`**（单周期同时完成 2 组 `int16 × int16` 乘累加），配合 `__SXTB16` 把 4 个连续 `int8` 字节拆成 `(byte0, byte2)` 和 `(byte1, byte3)` 两个半字对。
因此，我们在离线 Python 导出时（见 `step04_train_quantize_cnn1d.py` 中的 `reorder_dense_weights_cmsis_opt()`），提前把 `Dense` 矩阵的每个 $4\times 4$ 子块按 `(r0,r1)×(c0,c2) -> (r2,r3)×(c0,c2) -> (r0,r1)×(c1,c3) -> (r2,r3)×(c1,c3)` 顺序排好存进 Flash。MCU 推理时顺序取指即可让硬件 SIMD 满载，加速 **3~5 倍**，且**运行时零重排开销**！

### 5.4 一个常被忽略的细节：`local_softmax_q7` 的 2 幂次近似
查看 `nnom_local.c` 的 `local_softmax_q7()` 会发现，NNoM 为了不在 MCU 上跑 20 次昂贵的 `expf()`，直接用整数左移 **`1 << (vec_in[i] - (max - 8))`** 来近似 $e^x$！
- 优点：几十个时钟周期搞定 Softmax，且严格单调保序（不改变 `argmax`）。
- 副作用：输出的概率尖锐度与浮点 $e^x$ 不同（这也是 `test_large.c` 中 `CNN 概率最大偏差` 为 0.45~0.58，但 `argmax` 精度却达到 **97.07%** 与浮点完全持平的原因！）。做多模型概率融合时，理解这一底层差异非常重要。

---

## 6. 工程化精讲三：双后端 + 金标回归测试体系

如何确保你写的 C 代码没有索引越界、符号错误、截断偏差？原作者用了一套标准的工业级验证范式：

1. **同一份固件代码，宏开关切换两个后端（`nnom_port.h`）**：
   - 烧录到 MCU 时：定义 `-DNNOM_USING_CMSIS_NN`，`conv2d_run` / `dense_run` / `maxpool_run` 自动调用 ARM 汇编优化的 `arm_convolve_HWC_q7_*` / `arm_fully_connected_q7_opt`。
   - 在 PC/Mac 上调试测试时：定义 `-DNNOM_PC_TEST`，自动切到纯 C 参考后端 `nnom_local.c`，**不需要买开发板就能用本机 `gcc/clang` 逐帧单步调试、做大规模精度验收！**
2. **金标向量闭环（Golden Vector Testing）**：
   - 小金标 `golden_vectors.h`（43 帧 = 20 类 × 2 帧 + 无电压/无负载/投切暂态 3 个异常边界）：专门测逻辑健壮性与每层数值误差上限。
   - 大金标 `golden_large.bin`（1000 帧自定义二进制 `NLGB` 格式）：专门测 INT8 量化在真实大样本下的端到端精度掉点。
   - 运行 `make step5` 即可看到本分支从头训练导出的模型与原版模型的完整对比；运行 `make c-trace` 可以单帧看到每一层的输入输出和微秒级耗时。

---

## 7. 真实 MCU 硬件集成怎么接？（ADC + DMA 乒乓缓冲）

最后，把 `nilm_process_frame()` 放进真实嵌入式固件只需要两步（详见 `SW/CODE/nilm_mcu/deployment_guide.html` 第 8 章）：
1. **硬件采样层（零 CPU 干预）**：配置定时器以 6400 Hz 触发两路同步 ADC（电压 + 电流），用 **DMA 双缓冲（Ping-Pong Buffer）** 搬运：DMA 往 Buffer A 写第 $t+1$ 帧的 640 个点时，触发半满/全满中断通知主循环（或 FreeRTOS 任务）处理已经采满的 Buffer B。
2. **算法推理层（100 ms 窗口内只需 3~4 ms）**：
   ```c
   nilm_init(); // 上电执行一次：建三角表 + 编译 NNoM 静态计算图
   while (1) {
       if (dma_frame_ready) {
           nilm_result_t res;
           int ret = nilm_process_frame(buf_v, buf_i, NILM_FRAME_LEN, &res);
           if (ret == NILM_RET_OK) {
               uart_report(res.label_id, res.confidence, res.power_w);
           }
           dma_frame_ready = 0;
       }
   }
   ```
   100 ms 的帧间隔里算法只花 ~3.5 ms（CPU 占用 3.5%），剩余 96.5% 的算力完全够通信上报、计量计费和低功耗休眠！
