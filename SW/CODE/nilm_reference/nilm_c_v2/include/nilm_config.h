#ifndef NILM_CONFIG_H
#define NILM_CONFIG_H

/* ── 采样与分箱（与 Python 最新方案一致）───────────────── */
#define NILM_FS               7200
#define NILM_F0               50.0
#define NILM_BIN              720          /* 0.1 s = 5 个工频周期 */
#define NILM_PERIOD           144
#define NILM_BINS_PER_S       (NILM_FS / NILM_BIN)   /* 10 */

/* 经验标定：counts^2 -> 等效瓦（未标定，仅内部阈值/相对比较） */
#define NILM_SU               3214.0
#define NILM_SI               7730.0
#define NILM_POWER_SCALE      (1.0 / (NILM_SU * NILM_SI))

/* ── 事件检测（v5，与 Python 训练/回放一致）───────────── */
#define NILM_MIN_POWER_W      4.0
#define NILM_HARM_GATE_W      30.0
#define NILM_ZERO_POWER_W     2.0
#define NILM_REFINE_RADIUS_S  2.0
#define NILM_MIN_REL_CHANGE   0.10
#define NILM_MAX_GRADUAL_S    60.0
#define NILM_SETTLE_S         1.0
#define NILM_STEADY_S         2.0
#define NILM_MIN_HOLD_S       1.0
#define NILM_SIGMA_MIN        0.5
#define NILM_SHORT_WINDOW     5
#define NILM_DIFF_REFRACTORY  3
#define NILM_CUSUM_K          0.3
#define NILM_CUSUM_H          8.0
#define NILM_CUSUM_STRIDE     10
#define NILM_BASELINE_S       30.0
#define NILM_MERGE_BINS       20

#define NILM_SETTLE_BINS      10
#define NILM_STEADY_BINS      20
#define NILM_HOLD_BINS        10
#define NILM_REFINE_BINS      20
#define NILM_MAX_GRADUAL_BINS 600
#define NILM_BASELINE_BINS    300

/* ── 流式识别窗口（与训练 v2 数据集一致）────────────────── */
#define NILM_WIN_BINS           20      /* 2 s 稳态窗 */
#define NILM_STEP_BINS          5       /* 0.5 s 步进 */
#define NILM_TRIM_WIN_BINS      10      /* 区间首尾各裁 1 s */
#define NILM_WAVE_CYCLES        3       /* 波形对齐取 3 个工频周期 */
#define NILM_WAVE_LEN           (NILM_WAVE_CYCLES * NILM_PERIOD)  /* 432 */
#define NILM_MAX_WIN_PER_INTERVAL 16
#define NILM_MIN_INTERVAL_BINS  20      /* 区间长度 >= 2 s 才输出 */
#define NILM_INIT_PROBE_BINS    20      /* 无事件稳态负载的初始功率探测窗 */
#define NILM_MAX_INT_WIN        256     /* 单区间保存的窗口结果上限 */

/* ── 流式缓冲与节奏 ───────────────────────────────────── */
#define NILM_MAX_BINS         1800      /* 180 s 检测 bin 缓冲 */
#define NILM_TRIM_BINS        100
#define NILM_UPDATE_INTERVAL  5         /* 每 0.5 s 跑一次检测(与窗口步进一致) */
#define NILM_LOOKAHEAD_BINS   60        /* 6 s 前瞻确认（与旧版 C 一致） */
#define NILM_DEDUPE_GAP       15
#define NILM_MAX_CANDIDATES   256
#define NILM_MAX_DET          64
#define NILM_MAX_EVENTS       32      /* 仅保留最近 32 条事件供调试, 不参与判定 */
#define NILM_MAX_EMITTED      256
#define NILM_RAW_RING_BINS    88        /* 原始采样环: 覆盖 lookahead+窗口+步进对齐 */
#define NILM_LABEL_MAX_LEN    40

/* ── 模型识别 ─────────────────────────────────────────── */
#define NILM_NUM_CLASSES      18
#define NILM_NUM_FEATURES     59
#define NILM_FUSION_W         0.7f      /* LGBM 权重，CNN = 1 - 0.7 */

#endif /* NILM_CONFIG_H */
