#ifndef NILM_CONFIG_H
#define NILM_CONFIG_H

/* ── 采样与分箱（与 Python 最新方案一致）───────────────── */
#define NILM_FS               7200
#define NILM_F0               50.0f
#define NILM_BIN              720          /* 0.1 s = 5 个工频周期 */
#define NILM_PERIOD           144
#define NILM_BINS_PER_S       (NILM_FS / NILM_BIN)   /* 10 */

/* 经验标定：counts^2 -> 等效瓦（未标定，仅内部阈值/相对比较） */
#define NILM_SU               3214.0f
#define NILM_SI               7730.0f
#define NILM_POWER_SCALE      (1.0f / (NILM_SU * NILM_SI))

/* ── 事件检测（v5）────────────────────────────────────── */
#define NILM_MIN_POWER_W      4.0f
#define NILM_HARM_GATE_W      30.0f
#define NILM_ZERO_POWER_W     2.0f
#define NILM_REFINE_RADIUS_S  2.0f
#define NILM_MIN_REL_CHANGE   0.10f
#define NILM_MAX_GRADUAL_S    60.0f
#define NILM_SETTLE_S         1.0f
#define NILM_STEADY_S         2.0f
#define NILM_MIN_HOLD_S       1.0f
#define NILM_SIGMA_MIN        0.5f
#define NILM_SHORT_WINDOW     5
#define NILM_DIFF_REFRACTORY  3
#define NILM_CUSUM_K          0.3f
#define NILM_CUSUM_H          8.0f
#define NILM_CUSUM_STRIDE     10
#define NILM_BASELINE_S       30.0f
#define NILM_MERGE_BINS       20

/* 由秒换算的 bin 数 */
#define NILM_SETTLE_BINS      10
#define NILM_STEADY_BINS      20
#define NILM_HOLD_BINS        10
#define NILM_REFINE_BINS      20
#define NILM_MAX_GRADUAL_BINS 600
#define NILM_BASELINE_BINS    300

/* ── 识别（P 尺度地板 5 / Q 30；RMS/HARM 取 max(pre,post)）── */
#define NILM_REC_SETTLE_BINS  10
#define NILM_REC_STEADY_BINS  30
#define NILM_REJECT_DIST      0.85f
#define NILM_P_SCALE_RATIO    0.35f
#define NILM_P_SCALE_FLOOR    5.0f
#define NILM_Q_SCALE_RATIO    0.5f
#define NILM_Q_SCALE_FLOOR    30.0f
#define NILM_RMS_SCALE_RATIO  0.35f
#define NILM_RMS_SCALE_FLOOR  0.3f
#define NILM_HARM_SCALE_RATIO 0.5f
#define NILM_HARM_SCALE_FLOOR 0.05f

/* ── 流式缓冲与节奏 ───────────────────────────────────── */
#define NILM_MAX_BINS         1800    /* 180 s 有界缓冲 */
#define NILM_TRIM_BINS        100     /* 满后一次丢弃的老 bin 数 */
#define NILM_UPDATE_INTERVAL  10      /* 每 1 s 跑一次检测 */
#define NILM_LOOKAHEAD_BINS   60      /* 6 s 前瞻确认（含后稳态窗） */
#define NILM_DEDUPE_GAP       15      /* 同类事件跨窗口重检去重 1.5 s */
#define NILM_MAX_CANDIDATES   256
#define NILM_MAX_DET          64
#define NILM_MAX_EMITTED      256
#define NILM_LABEL_MAX_LEN    40

#endif /* NILM_CONFIG_H */
