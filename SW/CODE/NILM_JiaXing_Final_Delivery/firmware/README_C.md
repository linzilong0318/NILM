# 工程化静态边端 C 实现（N32G455CEQ7 目标工具链实测，无动态内存）

本目录为 NILM 方案的**资源受限 C99 边端固件算法**（纯 C99 + libm，无第三方库，零 malloc/free）。
在 21 维紧凑特征 / Fisher Top-16 主分类器基础上，新增 6 个低资源谐波相位/V-I 几何特征
（h2_cos、h3_cos、h3_sin、h5_sin、vi_minor、vi_aspect），最终采用：

- 特征：**27 维**（compact21 + phase6），复用已有 128 点整周期平均 DFT 复相位与 2×2 协方差，
  不依赖 6400 点 FFT / STFT / 小波 / Hilbert；
- 模型：**float32 三模型**——`nilm_model_multiload`（765×16，主分类）、`nilm_model_all21`（1493×16，主分类）、
  `nilm_model_guard_multiload`（765×20，multiload 20 维含谐波相位守门/备选）；原型合计 205,712 B（旧 double 30 维 541,440 B，-62.0%）；
- 决策：multiload `ACCEPT = base_accept AND guard_accept`（守门只拒绝、不改 top1，闭集准确率不降）；
  all21 仅 compact16，不启用守门；`--model phase20` 可直接用 20 维模型单独推理（备选方案对比）；
- 内存：全部工作缓冲集中到单例静态 `g_nilm_ctx`（**82,736 B**，I/O 与稳态/事件 workspace 分时复用），
  源码、主机目标文件与 ARM ELF 均无 malloc/calloc/realloc/free；
- 事件：优化参数不变（s42 `OPT_PARAMS`），功率 int16 0.5 W/LSB 静态缓冲 + 固定容量 float32 算法；
- **目标 MCU 实测（arm-none-eabi-gcc 12.3.1，Cortex-M4F hard-float，-Os）**：
  - Flash **236,640 B = 231.09 kB**（400 kB 预算占 57.77%，余 168.91 kB；512 kB 物理占 45.14%）；
  - RAM（含 8,196 B 栈预留）**91,032 B = 88.90 kB**（100 kB 预算占 88.90%，余 11.10 kB；144 kB 物理占 61.74%）；
  - 最大单函数栈帧 4,360 B（特征提取），次大 3,448 B（事件后处理）。

详细报告：
- `docs/C_SIL测试报告.md/.docx`（完整 SIL、目标 MCU 资源、测试样本、过程日志）
- `docs/工程化前后性能对比报告.md/.docx`（104/动态 → 27 维/16+20 维/静态，16 vs 20 vs 混合方案对比）

## 1. 目录结构

```text
firmware/
├─ include/
│  ├─ nilm_config.h      采样/量化/容量常量（27 特征、主模型 16 维、守门 20 维、N1≤2048、N5≤10240 等）
│  ├─ nilm_context.h     单例静态上下文 g_nilm_ctx 布局 + 输入缓冲/占用查询 API
│  ├─ nilm_features.h    27 维紧凑+相位特征 API
│  ├─ nilm_knn.h         kNN + 20 维守门/开放集 API（nilm_knn_predict_guarded）
│  ├─ nilm_events.h      三路检测/鲁棒融合/后处理 API
│  └─ nilm_model.h       自动生成的 float32 三模型声明（s48 --export-c）
├─ src/
│  ├─ nilm_context.c     静态上下文定义、输入缓冲访问、编译期 sizeof 断言、占用查询
│  ├─ nilm_features.c    27 维特征（整周期平均 + 2..15 次谐波复 DFT + V-I 协方差）
│  ├─ nilm_knn.c         float32 原型 kNN(k=5) + compact16/phase20 守门联合决策
│  ├─ nilm_events.c      静态内存事件检测/融合/后处理（固定容量，无 malloc）
│  ├─ nilm_model_data.c  自动生成的 float32 模型数据（765×16 + 1493×16 + 765×20）
│  └─ nilm_cli.c         宿主机 CLI（features/analyze/predict-features/events/bench-*/footprint）
├─ tests/
│  ├─ test_nilm.c        24 项单元测试（含 sizeof 静态内存断言与守门决策断言）
│  ├─ footprint_main.c   最小固件链接入口（主机 footprint 与目标 MCU 共用）
│  ├─ generate_vectors.py 生成 SIL 样本（27 维参考）与边端口径 Python 参考
│  ├─ run_sil.py         SIL 宿主：编译/单元/特征/识别/事件/边界/资源/目标MCU/性能/前后对比
│  └─ build_report.py    生成 C_SIL 报告与工程化前后性能对比报告（md/docx）
├─ target/
│  ├─ startup_n32g455.S  Cortex-M4F 最小启动：向量表、FPU CP10/CP11、.data/.bss 初始化、调用 main
│  ├─ n32g455_budget_400k100k.ld  客户预算链接脚本（Flash 400K / RAM 100K，8K 栈预留计入 RAM）
│  ├─ n32g455_512k144k.ld         N32G455CEQ7 物理资源链接脚本（Flash 512K / RAM 144K）
│  ├─ build_target.py            调用 arm-none-eabi-gcc 编译/链接/解析 size/readelf/su/nm
│  └─ build/obj/ build/out/      目标对象、ELF、map
├─ sil/logs/             过程记录（sil_process.log、target_mcu_build.log 及各阶段日志）
├─ sil/results/          结果（sil_summary.json、resources.json、engineering_compare.json、
│                        benchmark_results.json、target_mcu_build.json、*.csv）
├─ Makefile / build.ps1
└─ README_C.md
```

## 2. 27 维特征（与 Python `nilm_jx/features/compact.py::phase_features` 同口径）

前 21 维（compact21）：
`logQ, pf, abs_pf, q_over_s, form_i, h3_ratio, h5_ratio, h7_ratio, h9_ratio, h11_ratio,
h13_ratio, h15_ratio, thd_i, zero_frac, halfwave, conduction_angle, vi_major, vi_q1, vi_q2, vi_q3, vi_q4`

后 6 维（phase6）：
`h2_cos, h3_cos, h3_sin, h5_sin, vi_minor, vi_aspect`

- 输入：int16 原始 V/I（默认满量程 ±1024 V / ±64 A；`NILM_V_SCALE=1024/32767`、`NILM_I_SCALE=64/32767`），
  CLI/宿主按 half-away 舍入量化；
- 计算：功率/电流标量一次遍历；去均值后 V-I 二阶协方差（同时给出 `vi_major/vi_minor/vi_aspect`）与四象限计数；
  电压上升沿过零整周期平均（128 点/周期，流式累积，不存周期矩阵）；对平均电流用递推 cos/sin 做 2..15 次谐波 DFT，
  由复系数 `re_k/im_k` 计算时移不变谐波相位 `dphi_k = angle(X_k) - k*angle(X_1)`，得到 h2_cos、h3_cos、h3_sin、h5_sin；
- 精度：全链路 double 累加、float32 输出；SIL 对 58 片段 ×27 维 = 1566 点与 Python 参考最大绝对误差 **1.18e-7**；
- 栈开销约 4.4 kB；27 维输出 108 B/样本，主模型取 Fisher Top-16、守门/备选模型取 Fisher Top-20。

模型输入特征（列索引保存在 `nilm_model.h` 的 `selected_indices`）：
- `nilm_model_multiload`（16 维）：`pf, abs_pf, h3..h13_ratio, thd_i, halfwave, conduction_angle, vi_major, vi_q1..q4`；
- `nilm_model_all21`（16 维）：`logQ, q_over_s, form_i, h3..h15_ratio, thd_i, zero_frac, halfwave, conduction_angle, vi_q1, vi_q2`；
- `nilm_model_guard_multiload`（20 维）：`pf, abs_pf, form_i, h3..h13_ratio, thd_i, zero_frac, halfwave, conduction_angle,
  vi_major, vi_q1..q4, h5_sin, vi_aspect`；门限 -0.342119。

## 3. 静态内存架构

- 唯一静态实例 `g_nilm_ctx`（BSS，82,736 B）：
  - `io` 联合体 25,600 B：稳态 `v/i[6400]` int16 与事件 `p1[2048]+p5[10240]` int16 分时复用；
  - `ws` 联合体 49,920 B：ms 四数组+候选/seen、cusum step+raw、transient scratch+峰值/keep、融合 used/fused_raw 分时复用；
  - 三路事件列表 7,168 B（ms 256 + cusum 256 + transient 384 条 (t_rel,dp)）；
  - 编译期断言 `sizeof(nilm_ctx_t) <= 92 kB`；目标 ELF 符号确认 `g_nilm_ctx = 82,736 B`。
- 全程无 `malloc/calloc/realloc/free`；SIL 同时检查源码令牌、主机目标文件与 ARM ELF 未定义符号。
- 容量上限：`NILM_MAX_N1HZ=2048`、`NILM_MAX_N5HZ=10240`（约 34 分钟 1Hz，5Hz 同步 5×）；
  `NILM_MS_MAX_CAND=512`、`NILM_MS_MAX_EVENTS=256`、`NILM_CU_MAX_RAW=512`、`NILM_CU_MAX_EVENTS=256`、
  `NILM_TR_MAX_PEAKS=4096`、`NILM_TR_MAX_EVENTS=384`、`NILM_FUSED_MAX_EVENTS=256`；超限置 `g_nilm_ctx.overflow_flags` 并截断。
- 事件输入功率 int16 量化 0.5 W/LSB、时间线性栅格 dt1=1.0 s/dt5=0.2 s（PM_1127_B 两处非均匀间隔被线性化，事件时标误差 <0.1 s，真值指标不变）。

## 4. API 概览

```c
/* 输入缓冲：由应用/DMA 填写到 g_nilm_ctx 或 ctx 接口 */
int16_t *nilm_ctx_raw_v(void);  int16_t *nilm_ctx_raw_i(void);
int nilm_ctx_load_raw_i16(const int16_t *v, const int16_t *i, int n);
int16_t *nilm_ctx_power_p1(void); int16_t *nilm_ctx_power_p5(void);

/* 特征/推理 */
int nilm_compact_extract_i16(const int16_t *v, const int16_t *i, int n,
                             double v_scale, double i_scale, float out[27]);
int nilm_knn_predict(const nilm_model_t *model, const float features[27], nilm_knn_result_t *out);
int nilm_knn_predict_guarded(const nilm_model_t *model, const float features[27], nilm_knn_result_t *out);
int nilm_analyze_steady_ctx(const nilm_model_t *model, int n, double v_scale, double i_scale,
                            nilm_knn_result_t *out);
const nilm_model_t *nilm_model_by_name(const char *name); /* multiload|all21|phase20 */

/* 事件：mode = MS/CUSUM/TRANSIENT/VOTE2/VOTE3 */
int nilm_events_detect(int mode, double t0, double t5_0, int n1, int n5,
                       const int16_t *p1, float p1_scale, float dt1,
                       const int16_t *p5, float p5_scale, float dt5,
                       nilm_event_out_t *out, int cap);
unsigned int nilm_ctx_overflow(void);
void nilm_context_footprint(nilm_footprint_t *fp);
```

`nilm_knn_result_t` 同时返回：基础分类 top1/top2/confidence/score/threshold/base_accepted，
守门启用标志/guard_score/guard_threshold/guard_accepted/guard_top1，以及最终 `accepted` 与 `decision`。

## 5. 构建、CLI、目标 MCU 编译与资源测量

主机（严格 C99）：

```powershell
cd firmware
mingw32-make clean all footprint   # -std=c99 -Os -Wall -Wextra -Werror -pedantic；0 warning
mingw32-make test                  # 24 项单元测试
.\build\nilm_cli.exe version       # nilm_c_embedded 2.1 static (features=27, model_dim=16, guard_dim=20, ...)
.\build\nilm_cli.exe footprint
.\build\nilm_cli.exe bench-steady --vbin v.bin --ibin i.bin --model multiload --iters 2000
.\build\nilm_cli.exe bench-events --series1hz a.csv --series5hz b.csv --mode vote3 --iters 10
```

目标 MCU（N32G455CEQ7，Cortex-M4F，hard-float）：

```powershell
$py = "C:\Users\dychint\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
& $py -X utf8 firmware\target\build_target.py
# 自动定位 arm-none-eabi-gcc（环境变量 ARM_NONE_EABI_BIN / PATH / STM32CubeIDE 内置工具链），
# 编译 src/*.c + tests/footprint_main.c + target/startup_n32g455.S，
# 分别用 400k/100k 预算脚本与 512k/144k 物理脚本链接，输出 target_mcu_build.json。
```

目标实测（`sil/results/target_mcu_build.json`）：`arm-none-eabi-gcc 12.3.1`，
`-mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -Os --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections`：

| 资源 | 字节 | 预算/物理占比 |
|---|---|---|
| Flash `.isr_vector 64 + .text 26,032 + .rodata 210,448 + .data 初值 96` | **236,640 B (231.09 kB)** | 400 kB 占 57.77%；512 kB 占 45.14% |
| SRAM `.data 96 + .bss 82,740` | 82,836 B (80.89 kB) | — |
| 栈预留 `.stack_reserve` | 8,196 B | — |
| SRAM 合计（含栈） | **91,032 B (88.90 kB)** | 100 kB 占 88.90%；144 kB 占 61.74% |
| 模型原型（三模型 float32） | 205,712 B | 位于 Flash `.rodata` |
| 最大单函数栈帧（`-fstack-usage`） | 4,360 B @ `nilm_compact_extract_i16` | 8,196 B 预留覆盖最坏顺序调用链约 5.0 kB |

主机对照（x86_64 MinGW GCC 8.1.0，含 PE/CRT 保守上界）：最小固件 `footprint.exe` size text 241,716 B / data 2,252 B / bss 85,160 B，
静态 RAM 87,412 B + 8 kB 栈 = 95,604 B ≤100 kB；Flash 上界 243,968 B (238.25 kB) ≤400 kB；objdump 可加载段 239,624 B。

## 6. SIL 测试与前后对比

```powershell
$py = "C:\Users\dychint\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
& $py -X utf8 firmware\tests\run_sil.py        # 10/10 判定准则 PASS（含目标 MCU 交叉编译）
& $py -X utf8 firmware\tests\build_report.py   # 更新两份报告 md/docx
```

当前结果（`sil/results/sil_summary.json`，2026-12-28 复核复测）：单元 **32/32**；特征 58×27=1566/1566 点通过（最大误差 1.18e-7，最差特征 form_i）；
原始片段 116/116 决策与 Python 一致（all21 test 100%、multiload test 100%、范围外 20 片段拒识 100%）；
结构化测试 508/508 一致（C 准确率 all21 **99.69%** / multiload 100%，multiload 最终接受率 95.21%、已接受准确率 100%）；
事件 10 组标准指标与 Python/event_opt 完全一致（vote2 R .9690/FDR .0458，vote3 R .9535/FDR .0315 达标）；
边界/负向 25/25；主机 C 稳态中位 **799.25 µs/样本**（旧动态 14 ms，约 17.5×；受主机后台负载影响，多次复测中位 0.50–0.80 ms）；
事件 vote3 处理两场 30 min 会话平均 **37.05 ms/场**（多次复测 20–40 ms，随主机负载波动）。

方案对比（原始 58 片段，float64 离线口径）：
- compact16 单独：多负载 top1 0.5690、接受率 0.7414、已接受准确率 0.6977、范围外拒识 0.4000（8/20）；
- phase20 单独（`--model phase20`）：top1 0.5690、接受率 0.4655、已接受准确率 1.0000、范围内接受并正确 0.7105（27/38）、范围外拒识 1.0000；
  但闭集 multiload val 0.9947 / 5 折 CV 0.9523，all21 val/test 0.9688/0.9781，略低于 compact16；
- **compact16 + phase20 守门（默认）**：top1 0.5690（不降）、接受率 0.4483（26/58）、已接受准确率 1.0000、
  范围内接受并正确 0.6842（26/38）、范围外拒识 1.0000。C SIL int16 口径下因 1 个电视边界片段被拒，接受数 25，top1/已接受准确率不变（量化边界：base score -0.256→-0.311 越过 -0.2913 门限）。

## 7. 限制与移植建议

1. 目标编译已验证 arm-none-eabi-gcc 真实链接与静态栈帧，但**未做板上硬件在环（HIL）运行**：上板后建议用 DWT/GPIO 实测特征/推理/事件周期，
   并用栈填充法确认 8 kB 栈余量（当前静态估算最坏链约 5.0 kB）。
2. Cortex-M4F 为单精度 FPU（FPv4-SP），当前特征累加使用 double 会引入 libm/libgcc 软件辅助代码（约 20 kB Flash）；
   若需进一步压缩 Flash，可将特征累加改为 float 并重新跑 27 维精度/SIL 验证。
3. 开放集门限来自训练集 group-LOO 95% 已知接受率；现场批次漂移需重新标定或按每类 2 窗重训（Python s45 流程）；
   新数据重训流程：`s47_prepare_datasets.py` → `s48_train_test.py --feature-set compact --export-c` → 重新编译主机与目标固件。
4. 事件容量 N1=2048/N5=10240，适合 ~34 分钟以内会话；更长在线监测需改为滑动分段/流式调用；
   快速循环双沿扩增真值召回偏低为已知参数/真值限制，与旧版一致。
5. 若更看重未知类稳健性且可接受闭集 val/CV 的小幅下降，可直接用 `--model phase20` 走 20 维单独模型；
   当前默认混合方案在 top1 不降的前提下达到范围外拒识 100% / 已接受准确率 100%。
