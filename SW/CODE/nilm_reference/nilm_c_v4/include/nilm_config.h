#ifndef NILM_CONFIG_H
#define NILM_CONFIG_H

/* ── 采样与分箱 ─────────────────────────────────────────── */
#define NILM_FS               7200
#define NILM_F0               50.0
#define NILM_BIN              720          /* 0.1 s = 5 个工频周期 */
#define NILM_PERIOD           144
#define NILM_BINS_PER_S       (NILM_FS / NILM_BIN)   /* 10 */

/* 经验标定：counts^2 -> 等效瓦（未标定，仅内部阈值/相对比较） */
#define NILM_SU               3214.0
#define NILM_SI               7730.0
#define NILM_POWER_SCALE      (1.0 / (NILM_SU * NILM_SI))

/* ── 事件检测（v5 + RMS 辅助通道） ──────────────────────── */
#define NILM_MIN_POWER_W      4.0
#define NILM_SMALL_BG_W       50.0  /* 背景 <= 50eqW 时按绝对 4W 门限, 保证 4W 小负载 */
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

/* 识别差分窗：0.2 s = 2 bin（事件检测仍使用上面的 1 s/2 s 口径） */
#define NILM_REC_SETTLE_BINS  10
#define NILM_REC_STEADY_BINS  2
#define NILM_MAX_WIN_BINS     20    /* 初始稳态探测仍为 2 s */
#define NILM_WAVE_LEN         144   /* 单周期对齐波形长度 */

/* ── 流式缓冲与输出节奏 ─────────────────────────────────── */
#define NILM_MAX_BINS         1050  /* 105 s 分箱特征缓冲（覆盖全部测试录制） */
#define NILM_TRIM_BINS        100
#define NILM_UPDATE_INTERVAL  2     /* 每 0.2 s 跑一次检测 */
#define NILM_LOOKAHEAD_BINS   32    /* 3.2 s 前瞻确认（后稳态窗 3 s + 余量） */
#define NILM_RAW_RING_BINS    50    /* 5.0 s 原始采样环：覆盖初始探测首 bin + 0.2 s 前窗 */
#define NILM_OUTPUT_PERIOD_BINS 2   /* 每 0.2 s 输出一条连续状态汇总 */
#define NILM_DEDUPE_GAP       15
#define NILM_MAX_CANDIDATES   256
#define NILM_MAX_DET          64
#define NILM_MAX_EMITTED      256
#define NILM_LABEL_MAX_LEN    40

/* ── 初始稳态探测 ───────────────────────────────────────── */
#define NILM_INIT_PROBE_BINS  20    /* 前 2 s 稳态探测窗 */
#define NILM_INIT_MIN_FRAC    0.7   /* 探测窗内功率达标的 bin 占比下限 */

/* ── 活跃负载列表 ───────────────────────────────────────── */
#define NILM_MAX_ACTIVE_LOADS 8

/* ── 模型识别 ───────────────────────────────────────────── */
#define NILM_NUM_CLASSES      18
#define NILM_NUM_FEATURES     11    /* 0.2 s 折内筛选共识特征 */
#define NILM_FUSION_W         0.7f  /* LGBM 权重，CNN = 1 - 0.7 */

#endif /* NILM_CONFIG_H */
