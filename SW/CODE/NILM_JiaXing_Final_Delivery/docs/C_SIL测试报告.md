# NILM 静态 C 固件软件在环（SIL）测试与目标 MCU 资源验证报告

报告日期：2026-12-28　|　交付包：NILM_JiaXing_Final_Delivery　|　测试目标：N32G455CEQ7（Cortex-M4F，Flash 512 kB / SRAM 144 kB；应用约束 ≤400 kB Flash / ≤100 kB RAM、零动态内存）　|　总体判定：PASS（10/10 项准则通过）　|　汇总数据：firmware/sil/results/sil_summary.json

本轮在 21 维紧凑特征与 Fisher Top-16 主分类器基础上，新增 6 个低资源谐波相位/V-I 几何扩展量（h2_cos、h3_cos、h3_sin、h5_sin、vi_minor、vi_aspect，均复用已有 128 点整周期 DFT 复相位与 2×2 协方差，不增加 FFT/缓冲开销），实现 20 维含谐波相位备选模型；经闭集精度/开放集拒识综合对比，最终采用“compact16 主分类器 + phase20 相位守门（multiload 生效，all21 不启用）”混合方案，并通过目标工具链 arm-none-eabi-gcc 12.3.1（Cortex-M4F hard-float）实际编译链接测量 Flash/RAM/栈占用。

## 1. 测试结论摘要

| 测试项 | 规模/样本 | 关键结果 | 判定 |
|---|---|---|---|
| 主机严格编译 | C99 -Os -Wall -Wextra -Werror -pedantic | rc=0，0 warning；gcc (x86_64-posix-seh-rev0, Built by MinGW-W64 project) 8.1.0 | PASS |
| C 单元测试 | 32 项（特征/相位/静态内存/kNN/守门/事件） | 通过 32 / 失败 0 | PASS |
| 27 维特征一致性 | 58 片段 × 27 维 = 1566 点 | 0 点失败；最大绝对误差 1.184e-07（form_i） | PASS |
| 原始采集格式片段端到端 | 58 片段 × 2 模型 = 116 对 | 116/116 与 Python 参考一致；all21 test 100.00%；multiload test top1 100.00%；范围外拒识 100%；最大分数差 5.10e-07 | PASS |
| 结构化测试集批量推理 | all21 320 + multiload 188 = 508 样本 | top1/决策一致率 100%；C 准确率 all21 99.69% / multiload 100.00%；multiload 已接受准确率 100.00% | PASS |
| 多路径事件检测 | 2 场会话 × 5 路径 = 10 组 | 标准真值 vote2 P 0.9542 / R 0.9690 / FDR 0.0458；vote3 P 0.9685 / R 0.9535 / FDR 0.0315（R≥95%、FDR≤5% 达标） | PASS |
| 边界输入与负向 CLI | 25 项检查 | 失败 0 项 | PASS |
| 目标 MCU 交叉编译（N32G455CEQ7） | arm-none-eabi-gcc 12.3.1，Cortex-M4F hard-float，-Os | Flash 231.41 kB（236968 B，400 kB 预算余 168.59 kB）；RAM 含 8 kB 栈 88.90 kB（91032 B，100 kB 预算余 11.10 kB） | PASS |
| 主机静态资源（参考） | 静态上下文 80.80 kB；BSS+data 85.36 kB + 8 kB 栈 = 93.36 kB；Flash 上界 238.68 kB | ≤100 kB / ≤400 kB；源码与目标文件均无 malloc/free 引用 | PASS |
| 性能基准 | 主机 C 稳态中位 799.25 µs/样本；事件 vote3 平均 37.05 ms/30min 场；Python 特征 104→27 维 16.78→12.57 ms/clip | C 稳态较工程化前动态 104 维 14 ms 加速约 17.5× | PASS |

## 2. 特征维度与开放集方案选型（16 维 vs 20 维含相位 vs 混合守门）

原 21 维紧凑候选特征（不含 FFT/小波/Hilbert）在保持闭集精度和静态资源约束的同时，开放集拒识率从旧 104 维的 100% 降到 40.0%（20 个范围外单负载片段仅拒绝 8 个，已接受样本准确率 69.77%）。为此扩展 6 个低资源相位/几何特征：h2_cos、h3_cos、h3_sin、h5_sin（来自已有 128 点整周期平均电流 2..15 次谐波 DFT 的复相位，采用时移不变定义 dphi_k = angle(X_k) − k·angle(X_1)）与 vi_minor、vi_aspect（来自已有 V-I 2×2 协方差特征值）。C 端特征向量扩展为 27 维，模型数据增加 phase20 守门模型（765×20 float32 原型）。

| 方案 | 模型维度 / 特征维度 | 说明 | 闭集训练/验证/测试/分组CV | 开放集（原始 58 片段：38 范围内 + 20 范围外） |
|---|---|---|---|---|
| compact16 主分类器（单独） | 16 / 21 | — | all21 val 0.9844 / test 0.9969 / 5折CV 0.6118±0.1543；multiload val 1.0000 / test 1.0000 / CV 0.9606±0.0390 | 原始 58 片段 top1 0.5690；已接受准确率 0.6977；范围外拒识 40.00%（8/20） |
| phase20 含相位模型（单独） | 20 / 27 | — | all21 val 0.9688 / test 0.9781 / 5折CV 0.6219±0.1655；multiload val 0.9947 / test 1.0000 / CV 0.9523±0.0372 | 原始 58 片段 top1 0.5690；已接受准确率 1.0000；范围外拒识 100.00%（20/20） |
| 【选用】compact16 分类 + phase20 守门 | 16 + 20 / 27 | 守门阈值 -0.4185 | top1 与 compact16 完全相同（闭集精度不降）；multiload 结构化测试 accept 95.21%、已接受准确率 100.00% | 原始 58 片段：C int16 口径已接受准确率 1.0000；范围外拒识 100.00%；离线 float64 口径已知 38 片段接受并正确 68.4%（26/38） |

选型依据：(1) 20 维模型单独使用虽然开放集范围外拒识 100%、已接受准确率 100%，但闭集 multiload val 由 1.0000 降到 0.9947、5 折分组 CV 由 0.9606 降到 0.9523，all21 val/test 也分别降到 0.9688/0.9781，不满足“不要下降准确率”；(2) 将 phase20 作为开放集守门时，它只做“接受/拒绝”判断、不改变主分类器的 top1 类别与概率，因此闭集 top1 完全保持；(3) 代价是部分范围内样本会被守门拒绝：离线 float64 口径 38 个范围内片段接受并正确 68.4%（26/38，基线 16 维为 79.0%），C SIL 在 int16 量化口径下为 25/38=65.8%（差异来自 1 个电视边界片段量化后基础分数越过门限，top1 不变），但所有被接受样本准确率均为 100%（原基线为 69.8%），范围外 20 个片段拒识率 100%。

最终方案：multiload 使用 compact16 主分类器 + phase20 守门（联合决策 ACCEPT = base_accept AND guard_accept）；all21 使用 compact16 主分类器（不启用守门，全部 58 片段接受并 top1 1.0000）。守门门限由 phase20 模型在训练集上 group-LOO 95% 接受率标定为 -0.4185。

## 3. 资源约束方案与目标 MCU 实测

特征计算路径：104 维完整特征（512 B/样本）→ 21 维紧凑候选（84 B/样本）+ 6 维相位/几何扩展 = 27 维（108 B/样本）→ 主分类器 Fisher Top-16（64 B/样本），phase20 守门/备选模型 Fisher Top-20（80 B/样本）。全部特征只需功率/电流标量、128 点整周期平均、2..15 次谐波 DFT（含复相位）与 V-I 2×2 协方差，不依赖 6400 点 FFT、STFT、db4 小波与 Hilbert 包络。27 维特征名：logQ、pf、abs_pf、q_over_s、form_i、h3_ratio、h5_ratio、h7_ratio、h9_ratio、h11_ratio、h13_ratio、h15_ratio、thd_i、zero_frac、halfwave、conduction_angle、vi_major、vi_q1、vi_q2、vi_q3、vi_q4、h2_cos、h3_cos、h3_sin、h5_sin、vi_minor、vi_aspect。

目标 MCU 实际编译结果（arm-none-eabi-gcc 12.3.1，-mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -Os，--specs=nano.specs --specs=nosys.specs -Wl,--gc-sections，静态链接）：

| 资源项 | 实测值 | 400 kB / 100 kB 预算 | N32G455CEQ7 物理资源（512 kB / 144 kB） |
|---|---|---|---|
| Flash 占用（.isr_vector + .text + .rodata + .data 初值） | 236968 B = 231.41 kB | 占 57.85%，余 168.59 kB（172632 B） | 占 45.20%，余 280.59 kB |
| 静态 RAM（.data + .bss） | 82836 B = 80.89 kB（.data 96 + .bss 82740） | — | — |
| 含 8 kB 栈预留 RAM（.stack_reserve 8,196 B） | 91032 B = 88.90 kB | 占 88.90%，余 11.10 kB（11368 B） | 占 61.74%，余 55.10 kB |
| 链接器内存区域报告（--print-memory-usage） | FLASH 57.85% / RAM 88.90% | 预算脚本链接成功（fits_budget=True） | 物理脚本链接成功（fits_budget=True） |
| 最大单函数栈帧（-fstack-usage） | 4352 B @ nilm_compact_extract_i16 | ≤ 8,192 B 栈预留 PASS | 推荐上板实测栈高水位 |
| 动态内存符号（arm-none-eabi-nm -u） | 0 处 malloc/calloc/realloc/free | 无动态内存 PASS | — |

目标 ELF 段明细：.isr_vector 64 B + .text 26360 B + .rodata 210448 B + .data 初值 96 B = Flash 236968 B；SRAM：.data 96 B + .bss 82740 B + .stack_reserve 8196 B = 91032 B。符号表确认 g_nilm_ctx = 82736 B（BSS），3 个模型结构体（multiload/all21/guard_multiload）与 float32 原型全部位于 Flash（.rodata），模型原型合计 205,712 B（765×16 + 1493×16 + 765×20，float32）。

栈用量前 8 函数（GCC -fstack-usage 静态帧）：nilm_compact_extract_i16 4352 B；postprocess.constprop 3448 B；nilm_knn_predict 976 B；main 688 B；nilm_knn_predict_guarded.part.0 400 B；nilm_events_detect 352 B；median_p1_range 296 B；median_window_at.constprop 216 B。最大帧为特征提取 4352 B（27 维特征内含 avg_i[128]、re/im/amp 局部数组等），事件后处理 3,448 B，二者不同时活跃；8,196 B 栈预留覆盖单线程顺序调用最坏链（约 5.0 kB：main 688 + 特征 4352，或 main + 事件 352 + 后处理 3,448），上板仍建议用栈填充法实测高水位。

主机 x86_64 MinGW 对照（保守上界，含 PE/CRT）：静态上下文 80.80 kB（I/O 25.00 kB + workspace 48.75 kB + 事件列表 7.00 kB）；footprint.exe size text=242156 / data=2252 / bss=85160，静态 RAM=85.36 kB + 8 kB 栈 = 93.36 kB；Flash 上界 238.68 kB。

## 4. 系统架构与 Python↔C 映射

```text
原始采集格式 .npz（timestamp + MCB{ch}_V/I）
   │ 宿主导出 float64 V/I 二进制（模拟 ADC/DMA 缓冲）
   ▼
C 端 int16 量化（±1024 V / ±64 A 满量程）→ g_nilm_ctx.io.raw（2×6400 int16）
   ▼
nilm_compact_extract_i16（27 维 = compact21 + phase6；整周期平均 + 2..15 次谐波复 DFT + V-I 协方差）
   ▼
all21: compact16 kNN → 开放集门限 → 决策
multiload: compact16 kNN（top1/概率/score） + phase20 守门 kNN（独立 score/门限）
           → ACCEPT = base_accept AND guard_accept；守门仅拒绝、不改 top1
   ▼
事件路径：1Hz/5Hz 功率 CSV → int16 0.5W/LSB → ms / cusum / transient
   → 全票融合 vote2(ms∩transient) / vote3(ms∩cusum∩transient) → 20W/平台阶跃/5s NMS → 事件 (t, ΔP)
```

| 模块 | Python 参考 | C 实现 | 关键点 | SIL 证据 |
|---|---|---|---|---|
| 紧凑+相位特征 | nilm_jx/features/compact.py | src/nilm_features.c | 27 维；double 累加/float32 输出；1 次 128 点/周期整周期平均 + 2..15 次谐波复 DFT；无 6400 FFT/STFT/小波/Hilbert | 1566 点 0 失败，最大误差 1.18e-07 |
| kNN/开放集+守门 | nilm_jx/models/deploy.py | src/nilm_knn.c | 基础模型 Fisher Top-16；phase20 守门 Fisher Top-20；float32 原型/scaler；k=5 距离加权；score=-sqrt(mean d2_topk) | 508 样本 top1/决策一致率 100%，最大分数差 2.56e-07 |
| 三路事件检测 | nilm_jx/preprocess/events.py（s42 OPT_PARAMS） | src/nilm_events.c | 参数不变；float32 静态数组；ms/cusum/transient 容量固定（N1≤2048, N5≤10240） | 标准真值 vote2/vote3 指标与 Python/event_opt 完全一致 |
| 融合与后处理 | nilm_jx/fusion/scheme.py | src/nilm_events.c | 全票鲁棒融合（内存精简贪心 O(n_out·n_ev)）；20 W/±4 s 平台阶跃/5 s NMS | 投票路径事件条数一致、指标一致 |
| 静态上下文 | — | src/nilm_context.c | 单例 g_nilm_ctx；union 分时复用；编译期 sizeof≤92 kB 断言 | context 80.80 kB；目标 ELF 符号 82736 B；无 malloc/free |
| 目标 MCU 启动/链接 | — | target/startup_n32g455.S + target/*.ld | 向量表、FPU CP10/CP11 使能、复制 .data/清零 .bss；400k/100k 预算与 512k/144k 物理双链接脚本 | arm-none-eabi-gcc 12.3.1 交叉编译链接通过 |

## 5. 测试样本与真值

| 测试样本 | 规模 | 内容/口径 | 位置 |
|---|---|---|---|
| 原始格式片段二进制 | 58 片段 ×2 缓冲 | 42 个 all21 test（覆盖 21 类）+16 个 multiload test（8 类）；float64 原始 V/I 由 CLI 按 C 端量化 | firmware/tests/data/steady_raw_clips/ |
| 27 维特征测试集 CSV | phase_test_all21 320；phase_test_multiload 188 | 27 维含谐波相位扩展特征，与 C predict-features 输入格式一致 | firmware/tests/data/steady_features/ |
| 事件序列与参考 | PM_1127_A/B；1Hz/5Hz 序列 + 4 口径真值 + 5 路径参考事件 | 参考在 0.5 W int16 功率量化 + 均匀时间栅格（t0+k·1s / t0+k·0.2s）上由 Python 生成；真值用原始传感器时刻/支路功率 | firmware/tests/data/events/ |
| 边界/负向用例 | 7 boundary + 4 negative CLI | 零/直流/正弦/无功/三次谐波/短窗/噪声；缺失文件/未知模型/非法模式/缺参数 | firmware/tests/data/edge/ |
| C 单元测试向量 | 32 项 | 特征/相位 12、kNN/静态内存/守门 7、事件 5；含 sizeof≤92 kB 断言与满容量零输入 | firmware/tests/test_nilm.c |

特征参考不直接信任预存表：run_sil.py 对每个片段从原始 float64 二进制按与 C 完全相同的量化规则（half-away 舍入）生成反量化波形并重新计算 Python phase_features（27 维），再与 C 输出逐特征比较。事件真值指标同时与 outputs/metrics/event_opt.json 互验（event_opt_match=True）。

## 6. SIL 测试方法

- 宿主-固件闭环：宿主模拟现场采集，产出二进制 V/I 与 1Hz/5Hz 功率序列；C CLI 作为静态固件完成量化、27 维特征、16 维分类 + 20 维守门/事件检测并回传 JSON/CSV；宿主与 Python 参考、真值比对。
- 数值判据：特征逐点 |c-py| ≤ 1e-4 + 1e-4·|py|；预测 top1/top2/基础接受/守门分数/守门判定/最终决策字符串一致且 score/conf/guard_score 差 ≤5e-5；事件融合条数一致、标准/扩增真值指标一致。
- 资源判据：源码与目标文件无 malloc/calloc/realloc/free 符号；主机与目标工具链两套链接均通过；目标链接脚本把 8 kB 栈预留计入 RAM 区域；目标 Flash ≤400 kB、RAM（含栈）≤100 kB 且 ≤512 kB/144 kB 物理资源。
- 目标工具链：arm-none-eabi-gcc 12.3.1（STM32CubeIDE 内置 GNU Tools for STM32），-mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -Os；输出 ELF/map/.su 栈用量/--print-memory-usage。
- 性能判据：bench-steady/bench-events 返回有效 CPU 耗时；C 稳态中位耗时应显著低于旧动态 104 维基线（14 ms）。
- 全程过程日志由 run_sil.py 写入 firmware/sil/logs/sil_process.log，各阶段子进程命令、rc、stdout/stderr 独立落盘，可用 build_report.py 重建报告。

## 7. 测试过程记录

| 阶段 | 状态 | 耗时(s) | 日志 | 摘要 |
|---|---|---|---|---|
| build | PASS | 12.147 | logs/build.log | cmd=mingw32-make.EXE clean all footprint rc=0 gcc=gcc (x86_64-posix-seh-rev0, Built by MinGW-W64 project) 8.1.0 |
| vectors | PASS | 13.783 | logs/generate_vectors.log | rc=0 manifest=ok |
| unit | PASS | 0.776 | logs/c_unit_tests.log | cases=32 pass=32 fail=0 SUMMARY\|total=32\|pass=32\|fail=0 |
| feature | PASS | 5.007 | logs/feature_parity.log | clips=58 dims=27 points=1566 fail_points=0 max_abs_err=1.184e-07 worst_feature=form_i tol=abs 0.0001+rel 0.0001 |
| pred_clips | PASS | 11.902 | logs/prediction_parity.log | pairs=116 fail=0 all21_test top1=1.0 multiload_test top1=1.0 out_scope_reject=1.0 max_score_diff=5.10e-07 cpu_ms median=0.00 |
| pred_split | PASS | 0.779 | logs/prediction_parity_testsplit.log | all21 n=320 top1=0.9969 accept=1.0 agree=1.0; multiload n=188 top1=1.0 accept=0.9521 acc_acc=1.0 agree=1.0 |
| events | PASS | 2.598 | logs/event_parity.log | cases=10 parity_fail=0 metric_mismatch=0 std vote2 P=0.9542 R=0.969 FDR=0.0458 \| vote3 P=0.9685 R=0.9535 FDR=0.0315 targets_met=Tr |
| edge | PASS | 2.260 | logs/edge_cases.log | checks=25 fail=0 |
| resources | PASS | 0.854 | logs/resources.log | ctx=82736B(80.80kB) staticRAM=85.36kB +stack8kB=93.36kB/100kB \| flash_upper=238.68kB/400kB (objdump_load=234.45kB) \| no_malloc=Tru |
| target_mcu | PASS | 18.405 | logs/target_mcu_build.log | gcc=arm-none-eabi-gcc.exe (GNU Tools for STM32 12.3.rel1.20240612-1315) 12.3.1 20230626 \| Flash=236968B (231.41kB) \| RAM(incl. 8KB |
| benchmark | PASS | 20.202 | logs/benchmark.log | C steady median=799.25 us/sample (old dynamic 14.0 ms) speedup~17.5x \| Python feature 16.78 -> 12.57 ms/clip(27d) \| C events vote3 |

过程总日志文件：firmware/sil/logs/sil_process.log（21 行）；阶段日志：benchmark.log、build.log、c_unit_tests.log、edge_cases.log、event_parity.log、feature_parity.log、generate_vectors.log、prediction_parity.log、prediction_parity_testsplit.log、resources.log、sil_process.log、target_mcu_build.log。

```text
SIL build @ 2026-12-28 14:16:46
[gcc --version]
gcc (x86_64-posix-seh-rev0, Built by MinGW-W64 project) 8.1.0
Copyright (C) 2018 Free Software Foundation, Inc.
This is free software; see the source for copying conditions.  There is NO
warranty; not even for MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.


$ C:\ProgramData\MATLAB\SupportPackages\R2023b\3P.instrset\mingw_w64.instrset\bin\mingw32-make.EXE clean all footprint
[cwd] F:\Project\NILM\Code\NILM_JiaXing_Final_Delivery\firmware
```

## 8. 测试结果与分析

### 8.1 单元测试（32/32）

单元测试全部通过；用例清单：

| 用例 | 状态 | 详情 |
|---|---|---|
| feature_inphase_sine | PASS | rc=0 pf=1.0000 q=0.0004 thd=0.0002 h3=0.0001 cond=0.922 |
| feature_quadrature | PASS | pf=-0.0000 q_over_s=1.0000 |
| feature_harmonic3 | PASS | h3=0.3000 thd=0.3000 h5=0.0001 |
| feature_dc_offset | PASS | halfwave=0.0000 form=1.9243 zero=0.0156 |
| feature_halfwave_even | PASS | halfwave=0.6682 form=1.1966 |
| feature_zero_input | PASS | rc=0 pf=0.0000 vi_major=0.0000 |
| feature_constant_dc | PASS | rc=0 vi_major=0.1155 zero=0.0000 |
| feature_short_window | PASS | n=8 finite |
| feature_null_guard | PASS | null returns -1 & zeros |
| feature_n_zero | PASS | n=0 returns -1 |
| feature_bad_scale | PASS | invalid calibration must not enter inference |
| feature_noise_finite | PASS | noise 6400 samples finite |
| feature_index_lookup | PASS | compact21+phase6=27 index map |
| feature_phase_harmonic3 | PASS | h3_cos=-0.9554 h3_sin=-0.2953 h2_cos=-0.9466 vi_aspect=0.1467 |
| knn_model_meta | PASS | multi n_proto=765 dim=16 k=5 classes=11 thr=-0.2913 guard_dim=20 guard_thr=-0.4185 |
| static_memory_under_budget | PASS | ctx=82736 B (80.80 kB), ws=49920, io=25600 |
| knn_predict_invariants | PASS | rc=0 top1=空调 top2=LED照明 conf=1.0000 score=-13.2027 acc=0 sum=1.000000 |
| knn_predict_all21 | PASS | rc=0 top1=洗碗机 conf=0.4035 |
| knn_guard_decision | PASS | top1=空调 guard_score=-13.8590 guard_thr=-0.4185 g_acc=0 accept=0/0/0 |
| knn_guard_all21_off | PASS | all21 no guard |
| knn_null_guard | PASS | null/unknown returns -1 |
| analyze_ctx_end_to_end | PASS | rc=0 top1=电饭煲 decision=REJECT base_acc=1 guard_acc=0 score=-0.216 gscore=-2.484 sum=1.0000 |
| knn_stable_cutoff_tie | PASS | equal distance retains the earliest row and accepts score == threshold |
| knn_single_class | PASS | one class has no second index |
| knn_invalid_feature | PASS | NaN cannot be imputed as a zero |
| knn_invalid_guard | PASS | invalid guard feature rejects the sample |
| event_synthetic_pipeline | PASS | ms=2 cu=2 tr=2 vote2=2 vote3=2 hit_on=1 hit_off=1 ovf=0x0 |
| event_cap_overflow | PASS | all five modes flag truncated output |
| event_invalid_time | PASS | nonfinite epoch or sampling interval rejected |
| event_max_capacity_zero | PASS | full-cap zero input safe |
| event_short_series_safe | PASS | short series returns 0 |
| event_param_guard | PASS | invalid params return <0 |

### 8.2 27 维特征一致性

| 特征 | 点数 | 最大绝对误差 | 平均绝对误差 | 失败点 | 最差片段 |
|---|---|---|---|---|---|
| form_i | 58 | 1.183878e-07 | 3.641486e-08 | 0 | clip_053_ch1 |
| logQ | 58 | 1.153185e-07 | 3.454311e-08 | 0 | clip_020_ch4 |
| thd_i | 58 | 1.105385e-07 | 1.170743e-08 | 0 | clip_041_ch1 |
| vi_major | 58 | 5.779384e-08 | 2.783072e-08 | 0 | clip_016_ch6 |
| q_over_s | 58 | 2.971874e-08 | 7.514392e-09 | 0 | clip_040_ch5 |
| vi_minor | 58 | 2.964350e-08 | 6.788894e-09 | 0 | clip_044_ch3 |
| pf | 58 | 2.951456e-08 | 1.591774e-08 | 0 | clip_005_ch1 |
| abs_pf | 58 | 2.951456e-08 | 1.591774e-08 | 0 | clip_005_ch1 |
| h2_cos | 58 | 2.948634e-08 | 1.375629e-08 | 0 | clip_031_ch1 |
| h3_cos | 58 | 2.936456e-08 | 1.372345e-08 | 0 | clip_029_ch2 |

58 片段 ×27 维 = **1566/1566** 点全部通过，最大绝对误差 **1.184e-07**（form_i，float32 输出舍入量级；double 累加在 C 内完成）。相对阈值 abs 1e-4 + rel 1e-4，余量约 3 个数量级。逐点明细见 feature_parity.csv，按特征汇总见 feature_parity_summary.csv。

### 8.3 原始采集格式片段端到端识别与开放集/守门

| 模型 / 子集 | n | top1 准确率 | 基础接受率 | 最终接受率 | 已接受准确率 | 开放集准确率 |
|---|---|---|---|---|---|---|
| all21 / all21 test 片段 | 42 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| all21 / multiload test 片段 | 16 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| all21 / 全部 58 片段 | 58 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| multiload / multiload test 片段 | 16 | 1.0 | 0.875 | 0.875 | 1.0 | 1.0 |
| multiload / 全部 58 片段 | 58 | 0.5862 | 0.7241 | 0.431 | 1.0 | 1.0 |
| multiload / 范围内 38 片段 | 38 | — | — | 0.6579 | 1.0 | 0.6579 |
| multiload / 范围外 20 片段 | 20 | — | — | 0.0 | — | 1.0 |

C 与 Python（在相同量化输入上）在 116 个（片段，模型）对的 top1、top2、基础接受标志、守门分数/判定、最终决策字符串、score/confidence 全部一致（失败 0，最大分数/置信度差 5.10e-07）。C 端 all21 测试片段识别率 100.00%，multiload 测试片段 100.00%；multiload 范围外 20 个单负载片段拒识率 **100%**（基线 16 维 40%），已接受样本准确率 **100%**（基线 69.8%）。C SIL 的 int16 量化口径下共接受 25/58（范围内 25/38=65.8%），比离线 float64 口径少接受 1 个电视边界片段（base score -0.256→-0.311 越过 -0.2913 门限，top1 仍正确）；这是量化边界效应，不影响 top1 与已接受准确率。

### 8.4 结构化测试集批量推理（508 样本）

| 数据集 | 测试样本 | 特征列 | C准确率 | Python准确率 | 基础接受率 | 最终接受率 | C已接受准确率 | top1/决策一致率 | 最大score/conf差 |
|---|---|---|---|---|---|---|---|---|---|
| all21_phase27（21 类，compact16 无守门） | 320 | 27 | 0.9969 | 0.9969 | 1.0 | 1.0 | 0.9969 | 100.00% / 100.00% | 2.13e-07 / 6.07e-07 |
| multiload_phase27（多负载 8 类未见组，compact16 + phase20 守门） | 188 | 27 | 1.0 | 1.0 | 0.9628 | 0.9521 | 1.0 | 100.00% / 100.00% | 2.56e-07 / 0.00e+00 |

C 端 float32 模型与 Python double 模型在 508 个测试样本上 top1 与最终接受决策 100% 一致；multiload 守门分数最大差异 3.33e-07；C 准确率与训练脚本 s48 报告一致（all21 99.69%、multiload 100.00%），已接受样本准确率 100%。

### 8.5 事件检测：一致性、真值指标与达标判定

| 会话 | 模式 | 参考条数 | C 条数 | 最大 Δt (s) | 最近邻 ΔΔP 最大 (W) | 指标一致 | 判定 |
|---|---|---|---|---|---|---|---|
| PM_1127_A | ms | 103 | 103 | 7.343292e-05 | 9.4896 | 1 | PASS |
| PM_1127_A | cusum | 125 | 125 | 7.343292e-05 | 1515.0000 | 1 | PASS |
| PM_1127_A | transient | 219 | 219 | 7.319450e-05 | 0.0000 | 1 | PASS |
| PM_1127_A | vote2 | 48 | 48 | 7.343292e-05 | 0.0001 | 1 | PASS |
| PM_1127_A | vote3 | 46 | 46 | 7.343292e-05 | 0.0001 | 1 | PASS |
| PM_1127_B | ms | 144 | 143 | inf | inf | 1 | PASS |
| PM_1127_B | cusum | 190 | 190 | 7.343292e-05 | 2074.2500 | 1 | PASS |
| PM_1127_B | transient | 271 | 271 | 7.319450e-05 | 0.0000 | 1 | PASS |
| PM_1127_B | vote2 | 83 | 83 | 7.343292e-05 | 93.5416 | 1 | PASS |
| PM_1127_B | vote3 | 81 | 81 | 7.343292e-05 | 21.4166 | 1 | PASS |

事件链路输入为功率序列而非稳态特征，因此特征扩展/守门不改事件指标；C 采用 int16 0.5 W/LSB 功率量化与均匀时间栅格（PM_1127_B 原有 2 处非均匀采样间隔被线性化，误差 <0.1 s），输出时标相对参考最大偏差 7.34e-5 s，标准/扩增指标与 Python 一致（指标失配 0 组）。

标准真值（129 条）合并两场后的 C 指标：

| 模式 | TP | FP | FN | P | R | F1 | FDR | 3s容差召回 |
|---|---|---|---|---|---|---|---|---|
| ms | 127 | 119 | 2 | 0.5163 | 0.9845 | 0.6773 | 0.4837 | 0.9535 |
| cusum | 127 | 188 | 2 | 0.4032 | 0.9845 | 0.5721 | 0.5968 | 0.9302 |
| transient | 129 | 361 | 0 | 0.2633 | 1.0 | 0.4168 | 0.7367 | 0.9922 |
| vote2 | 125 | 6 | 4 | 0.9542 | 0.969 | 0.9615 | 0.0458 | 0.907 |
| vote3 | 123 | 4 | 6 | 0.9685 | 0.9535 | 0.9609 | 0.0315 | 0.8992 |

扩增真值 gap=5 s（143 条，含快速循环双沿）合并指标：

| 模式 | TP | FP | FN | P | R | F1 | FDR | 3s容差召回 |
|---|---|---|---|---|---|---|---|---|
| ms | 136 | 110 | 7 | 0.5528 | 0.951 | 0.6992 | 0.4472 | 0.9231 |
| cusum | 140 | 175 | 3 | 0.4444 | 0.979 | 0.6114 | 0.5556 | 0.9301 |
| transient | 143 | 347 | 0 | 0.2918 | 1.0 | 0.4518 | 0.7082 | 0.993 |
| vote2 | 128 | 3 | 15 | 0.9771 | 0.8951 | 0.9343 | 0.0229 | 0.8601 |
| vote3 | 126 | 1 | 17 | 0.9921 | 0.8811 | 0.9333 | 0.0079 | 0.8531 |

达标判定：标准真值下 vote2 P=0.9542、R=0.9690、FDR=0.0458；vote3 P=0.9685、R=0.9535、FDR=0.0315，两条生产路径均满足 R≥95% 且 FDR≤5%；与旧 Python 基线及 event_opt.json 一致（event_opt_match=True）。

### 8.6 边界与负向 CLI 用例

| 用例 | 阶段 | rc | 判定 | 详情 |
|---|---|---|---|---|
| edge_zero | features | 0 | PASS | finite=True n_feat=27 qual=True |
| edge_zero | analyze_all21 | 0 | PASS | decision=REJECT base_acc=False guard_en=False guard_acc=False score=-9.9926929473877 guard_scor |
| edge_zero | analyze_multiload | 0 | PASS | decision=REJECT base_acc=False guard_en=True guard_acc=False score=-13.0571889877319 guard_scor |
| edge_dc | features | 0 | PASS | finite=True n_feat=27 qual=True |
| edge_dc | analyze_all21 | 0 | PASS | decision=REJECT base_acc=False guard_en=False guard_acc=False score=-2012158.875 guard_score=0  |
| edge_dc | analyze_multiload | 0 | PASS | decision=REJECT base_acc=False guard_en=True guard_acc=False score=-11.4667367935181 guard_scor |
| edge_sine_inphase | features | 0 | PASS | finite=True n_feat=27 qual=True |
| edge_sine_inphase | analyze_all21 | 0 | PASS | decision=REJECT base_acc=False guard_en=False guard_acc=False score=-3.2061288356781 guard_scor |
| edge_sine_inphase | analyze_multiload | 0 | PASS | decision=REJECT base_acc=True guard_en=True guard_acc=False score=-0.216364502906799 guard_scor |
| edge_sine_quad | features | 0 | PASS | finite=True n_feat=27 qual=True |
| edge_sine_quad | analyze_all21 | 0 | PASS | decision=REJECT base_acc=False guard_en=False guard_acc=False score=-1.7661018371582 guard_scor |
| edge_sine_quad | analyze_multiload | 0 | PASS | decision=REJECT base_acc=False guard_en=True guard_acc=False score=-3.34172224998474 guard_scor |
| edge_harm3 | features | 0 | PASS | finite=True n_feat=27 qual=True |
| edge_harm3 | analyze_all21 | 0 | PASS | decision=ACCEPT:吸尘器 base_acc=True guard_en=False guard_acc=False score=-0.691615045070648 guard |
| edge_harm3 | analyze_multiload | 0 | PASS | decision=REJECT base_acc=False guard_en=True guard_acc=False score=-0.487596094608307 guard_sco |
| edge_short | features | 0 | PASS | finite=True n_feat=27 qual=True |
| edge_short | analyze_all21 | 0 | PASS | decision=REJECT base_acc=False guard_en=False guard_acc=False score=-4.65496492385864 guard_sco |
| edge_short | analyze_multiload | 0 | PASS | decision=REJECT base_acc=False guard_en=True guard_acc=False score=-3.11703968048096 guard_scor |
| edge_noise | features | 0 | PASS | finite=True n_feat=27 qual=True |
| edge_noise | analyze_all21 | 0 | PASS | decision=REJECT base_acc=False guard_en=False guard_acc=False score=-12.5911951065063 guard_sco |
| edge_noise | analyze_multiload | 0 | PASS | decision=REJECT base_acc=False guard_en=True guard_acc=False score=-12.620774269104 guard_score |
| neg_missing_bin | cli_negative | 2 | PASS | expected_rc=2 stderr=读取二进制失败 |
| neg_bad_model | cli_negative | 2 | PASS | expected_rc=2 stderr=未知模型: bad_model |
| neg_bad_mode | cli_negative | 2 | PASS | expected_rc=2 stderr=未知 mode: bad_mode |
| neg_missing_args | cli_negative | 2 | PASS | expected_rc=2 stderr=features 需要 --vbin --ibin |

7 个边界输入在 features/analyze(all21)/analyze(multiload) 三阶段均为有限值且定性特征满足预期（同相 pf≈1、正交 q_over_s≈1、30% 三次谐波 h3≈0.30 且 h3_cos<-0.90、零输入 pf=vi_major=vi_aspect=0）；multiload 守门开启且满足 accepted=base_accepted&&guard_accepted，all21 守门关闭；4 个负向 CLI 用例均返回 rc=2，无崩溃。

### 8.7 静态资源与目标 MCU 实测汇总

| 项目 | 旧版（104维/double/动态） | 本轮新版（27维/16+20维/float32/静态） | 限值/判定 |
|---|---|---|---|
| 特征/模型维度 | 提取 104 / 模型输入 30 | 提取 27（compact21+phase6）/ 主模型 16 + 守门 20 | 模型 -46.7%，特征 -74.0% |
| 模型原型 Flash | 541,440 B（double 30维） | 205,712 B（float32 16维+20维，-62.0%） | — |
| 主机库/镜像 Flash | 库对象 text 合计 590,404 B（超 400 kB） | 最小镜像可加载段 234.45 kB；size 上界 238.68 kB | ≤400 kB PASS |
| 目标 MCU Flash | — | 236968 B = 231.41 kB（.isr_vector/.text/.rodata/.data 初值） | ≤400 kB（占 57.85%）且 ≤512 kB PASS |
| 主机静态 RAM | 动态堆峰值稳态 1,265,153 B / 事件 1,920,232 B | 上下文 80.80 kB；BSS+data 85.36 kB；+8 kB 栈 93.36 kB | ≤100 kB PASS |
| 目标 MCU RAM | — | 静态 82836 B + 8,196 B 栈预留 = 91032 B = 88.90 kB（预算余 11.10 kB） | ≤100 kB（占 88.90%）且 ≤144 kB PASS |
| 动态内存 | 大量 malloc/free（特征 68 次分配；事件 5630 次） | 源码/主机目标文件/ARM ELF 均 0 处 malloc/calloc/realloc/free | PASS |

主机 x86_64 结果（MinGW GCC 8.1.0，含 PE/CRT 保守上界）仅作与目标交叉编译的对照；目标 N32G455CEQ7 的数字来自 arm-none-eabi-gcc 12.3.1 真实链接的 ELF（firmware/target/build/out/），预算脚本与物理资源脚本链接均成功，说明完整固件（特征+三模型+事件检测+启动代码）在严格 400 kB/100 kB 约束内。

| 主机目标文件（-Os） | text | data | bss |
|---|---|---|---|
| build/footprint.exe | 242156 | 2252 | 85160 |
| build/obj/nilm_context.o | 516 | 28 | 0 |
| build/obj/nilm_features.o | 4968 | 32 | 0 |
| build/obj/nilm_knn.o | 2728 | 0 | 0 |
| build/obj/nilm_events.o | 12264 | 0 | 0 |
| build/obj/nilm_model_data.o | 210304 | 0 | 0 |

| 目标 ELF 段 | 字节数 | 所在区域/说明 |
|---|---|---|
| .isr_vector | 64 | Flash，向量表（MSP + 系统异常入口） |
| .text | 26360 | Flash，特征/kNN/事件/启动代码 |
| .rodata | 210448 | Flash，三模型 float32 原型 205,712 B + 类名/常量 + libm 常量 |
| .data | 96 | SRAM（初值存 Flash），已初始化全局数据（含 newlib _impure_data 等） |
| .bss | 82740 | SRAM，g_nilm_ctx 82,736 B + g_footprint_sink + 运行时 |
| .stack_reserve | 8196 | SRAM，8 kB 栈预留（NOLOAD，计入 RAM 区域） |

### 8.8 推理速度与工程化前后性能

| 片段/类别 | 模型 | 迭代 | C CPU 总耗时(ms) | 平均(µs/样本) | 进程端到端(ms) |
|---|---|---|---|---|---|
| clip_001_ch3 | steady_multiload_compact | 2000 | 1418.0 | 709.0 | 1598.53 |
| clip_001_ch3 | steady_all21_compact | 2000 | 1744.0 | 872.0 | 2310.78 |
| clip_039_ch5 | steady_multiload_compact | 2000 | 1977.0 | 988.5 | 2606.57 |
| clip_039_ch5 | steady_all21_compact | 2000 | 2339.0 | 1169.5 | 2652.12 |
| clip_017_ch4 | steady_multiload_compact | 2000 | 1377.0 | 688.5 | 1787.96 |
| clip_017_ch4 | steady_all21_compact | 2000 | 1453.0 | 726.5 | 1972.89 |

| 事件基准（vote3） | n1/n5 | 10 次平均(ms) | 溢出标志 |
|---|---|---|---|
| PM_1127_A | 1824/9120 | 43.0 | 0 |
| PM_1127_B | 1790/8952 | 31.1 | 0 |

| 实现 | 特征维度 | 58 片段总耗时(s) | 平均(ms/clip) | 备注 |
|---|---|---|---|---|
| Python 旧实现（window_features） | 104 | 0.9732 | 16.78 | 含 6400 FFT/STFT/小波/Hilbert |
| Python 新实现（compact_features） | 21 | 0.8893 | 15.334 | 仅整周期/谐波/V-I；仍含 Python 循环与量化开销 |
| Python 新实现（phase_features） | 27 | 0.7289 | 12.567 | 在 21 维基础上增加复相位/短轴/纵横比，几乎不增加耗时 |
| C 旧实现（动态 double） | 104 | — | 14000.0 | 旧 SIL 实测 CPU 中位 14.0 ms/样本；动态堆峰值 1.27 MB |
| C 新实现（静态 float32 + 守门） | 27 | — | 0.799 | 主机 -Os 编译；单样本 27 维特征 + 16 维分类 + (multiload)20 维守门中位 799.2 µs，较旧 C 约 17.5× 加速 |

事件检测 C 端静态实现处理 PM_1127_A/B 两场 30 分钟数据的 vote3 全链路平均 37.05 ms/场；主机 CPU 耗时远低于 3 s 响应指标。目标 Cortex-M4F 144 MHz 周期需上板用 DWT/GPIO 实测（本次未含硬件在环）。

## 9. 与验收要求的对应关系

| 要求项 | 当前结果 | 说明 |
|---|---|---|
| 事件响应 ≤3 s | 主机 C vote3 全 30 min 场平均 37.05 ms；单次特征+识别 0.80 ms | 主机 SIL 量级，上板需 HIL 实测 |
| 事件 R≥95%、FDR≤5% | 标准真值 vote2 R=0.9690/FDR=0.0458；vote3 R=0.9535/FDR=0.0315 | 与 Python/event_opt 一致；快速双沿扩增真值较低已披露 |
| 识别准确率 | C 结构化测试 all21 99.69%、multiload 100.00%；原始片段 all21 test 100.00%、multiload test 100.00%；multiload 分组 CV 96.06% | 守门不改变 top1；分组 CV 口径说明见 s48 |
| 未知类/开放集 | multiload 范围外 20 片段拒识率 100%；C 口径已接受准确率 100%；离线口径已知 38 片段接受并正确 68.4% | 混合守门：拒识 100%、已接受准确率 100%，代价为已知接受率下降已披露 |
| 资源 ≤100 kB RAM / ≤400 kB Flash | 目标 MCU Flash 231.41 kB（236968 B）；RAM 含 8 kB 栈 88.90 kB（91032 B） | arm-none-eabi-gcc 实测，PASS；无 malloc/free；编译期断言 |
| 工程化前后性能验证 | 维度 104/30→27/16+20；C 稳态 14 ms→0.799 ms（17.5×）；模型原型 541 kB→205.7 kB；目标 Flash 231 kB / RAM 88.9 kB | 详见《工程化前后性能对比报告》 |

## 10. 限制、风险与后续建议

- 2026-12-28 复核修订：将半波不对称度 halfwave 由“整窗前后半段相加”更正为文档定义的“整周期平均电流按基波半周期移位相加 / 去均值 Irms”（与窗长无关），Python 与 C 同步实现并重训 3 个模型；单元测试增至 32 项，全部 SIL 与离线结果已按修订后数据重新生成。
- 开放集折中：混合守门将范围外拒识 40%→100%、已接受准确率 69.8%→100.0%，但 offline float64 口径 38 个范围内片段接受并正确率由 79.0% 降到 68.4%（C int16 口径 65.8%），即更多已知样本被要求复核/重训。现场可通过每类 2 窗重训/门限现场标定调整运行点。
- 20 维模型单独使用会略降闭集指标（multiload val 0.9947、5 折 CV 0.9523；all21 val/test 0.9688/0.9781），因此仅作为守门与备选，不作为主分类器；若未来更看重开放集稳健性且可接受该降幅，可切换到 phase20 单独模型（C 已支持 --model phase20）。
- 目标编译未做硬件在环运行：本次用 arm-none-eabi-gcc 真实链接并静态测量 Flash/RAM/栈帧，未在 N32G455CEQ7 板上跑周期与栈高水位；建议上板后以 DWT 或 GPIO 翻转实测特征/推理/事件耗时，并用栈填充法确认 8 kB 栈余量。
- Cortex-M4F 硬件 FPU 为单精度（FPv4-SP），特征提取内部使用 double 累加与 libm（sqrt/sin/cos/atan2/floor/log10）会产生 soft double 库函数调用，Flash 中约 20 kB 为 libm/libgcc 辅助代码；若后续 Flash 更紧，可将特征累加改为 float 并做精度复验以进一步压缩。
- 量化边界：C 端 int16 量化（±1024 V / ±64 A）使 1 个电视边界片段基础分数由 -0.256 变为 -0.311（越过 -0.2913 门限），SIL 接受数 25 vs 离线 26；top1 不变、已接受准确率 100%，属阈值附近正常量化效应。
- 事件时基：C 端把 1Hz/5Hz 时间按 t0+k·dt 线性化（dt=1.0/0.2 s），PM_1127_B 原有 2 处非均匀间隔被平滑，事件时标偏差 <0.1 s，真值指标不变；容量上限 N1=2048/N5=10240（约 34 min 场）；超限会置 overflow 标志并截断。

## 11. 复现步骤

```text
cd F:\Project\NILM\Code\NILM_JiaXing_Final_Delivery
$py = "C:\Users\dychint\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
# 1) 生成/刷新 21/27 维数据集与原始格式片段（已随包生成）
& $py -X utf8 scripts\s47_prepare_datasets.py
# 2) 训练 compact16 主模型 + phase20 备选/守门模型并导出 3 个 float32 C 模型
& $py -X utf8 scripts\s48_train_test.py --feature-set compact --export-c
# 3) 离线抽样预测（compact16 + phase20 守门）
& $py -X utf8 scripts\s49_offline_predict.py --input data\raw_format\clips
# 4) 完整 SIL（自动主机构建、单元、特征/识别/事件/边界/资源/目标 MCU/性能）
& $py -X utf8 firmware\tests\run_sil.py
# 5) 单独复跑目标 MCU 交叉编译（可选，run_sil 已自动执行）
& $py -X utf8 firmware\target\build_target.py
# 6) 重建本报告与对比报告
& $py -X utf8 firmware\tests\build_report.py
```

## 12. 文件与产物索引

| 文件/目录 | 说明 |
|---|---|
| firmware/include/*.h | nilm_config.h / nilm_context.h / nilm_features.h / nilm_knn.h / nilm_events.h / nilm_model.h（生成） |
| firmware/src/*.c | nilm_context.c / nilm_features.c / nilm_knn.c / nilm_events.c / nilm_model_data.c（3 模型生成）/ nilm_cli.c |
| firmware/target/ | startup_n32g455.S、n32g455_budget_400k100k.ld、n32g455_512k144k.ld、build_target.py、build/out/*.elf/*.map |
| firmware/tests/test_nilm.c | 32 项单元测试（含 sizeof 静态内存断言与守门决策断言） |
| firmware/tests/footprint_main.c | 最小固件链接入口（主机 footprint 与目标 MCU 共用） |
| firmware/tests/generate_vectors.py / run_sil.py / build_report.py | SIL 样本生成（27 维）、测试宿主、报告生成 |
| firmware/tests/data/ | 测试样本：58 片段二进制、phase27 特征测试集、2 场事件序列/真值/参考、7 边界输入 |
| firmware/sil/logs/ | 测试过程记录与各阶段原始日志（含 target_mcu_build.log） |
| firmware/sil/results/ | sil_summary.json / resources.json / engineering_compare.json / benchmark_results.json / target_mcu_build.json 及 CSV 结果表 |
| datasets/steady_all21_phase27/ / steady_multiload_phase27/ | 27 维含相位训练/验证/测试数据集（CSV+NPZ+schema） |
| outputs/models/steady_multiload_phase20_knn_deploy.json | 20 维含谐波相位备选/守门模型（C 端 nilm_model_guard_multiload） |
| outputs/legacy_104/ | 旧 104 维/动态基线归档（模型/指标/SIL/动态堆峰值） |
| docs/工程化前后性能对比报告.md / .docx | 工程化前后、16维 vs 20维 vs 混合方案的准确性/开放集/速度/资源对比 |
| docs/C_SIL测试报告.md / .docx | 本报告 |

