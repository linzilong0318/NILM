#ifndef NILM_H
#define NILM_H

#include <stdint.h>
#include "nilm_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 一条识别结果 + 当前运行区间功率（等效瓦，未标定估算） */
typedef struct {
    uint64_t ts_ms;                 /* 当前滑窗末 bin 的时间戳（epoch 毫秒） */
    int16_t  label_id;              /* 设备类别索引 0..17，-1 表示未知 */
    char     label[NILM_LABEL_MAX_LEN];
    float    confidence;            /* LGBM+CNN 融合置信度 */
    float    power;                 /* 当前运行区间平均等效功率（未标定估算） */
    uint32_t n_windows;             /* 已累积参与聚合的窗口数 */
} nilm_result_t;

/* ── 内部类型（由信号处理/检测模块填写，接口不外露语义） ── */
typedef struct {
    int64_t ts_ms;
    int32_t bin;                    /* 相对 bin 缓冲起点 */
    uint8_t type;                   /* 0=on, 1=off */
    float   delta_p, delta_q, delta_rms;
    float   pre_p, post_p, pre_q, post_q, pre_rms, post_rms;
    float   score;
} nilm_det_t;

typedef struct {
    int32_t bin;
    float   score;
    uint8_t method;                 /* 0=diff, 1=long, 2=cusum */
} nilm_cand_t;

/* 已确认事件（全局 bin 索引） */
typedef struct {
    int64_t gbin;
    uint8_t type;                   /* 0=on, 1=off */
    uint8_t pad[7];
    uint64_t ts_ms;
    float   delta_p;
} nilm_ev_t;

/* 单窗口识别结果缓存（用于区间最终对齐聚合）
 * 窗口起点可由 int_start + TRIM + i*STEP 推出，故不单独存储 */
typedef struct {
    float   probs[NILM_NUM_CLASSES];    /* 融合概率 */
    float   power_eqw;                  /* 窗口等效功率（未标定估算） */
} nilm_winres_t;

/* 原始采样环（每个 bin 720 点）
 * int16 分块量化存储: 真值 = q * sv/si，量化步长为该 bin 峰值的 1/32760，
 * 相对误差 < 1.6e-5，远低于特征/阈值敏感度；RAM 减半。 */
typedef struct {
    int16_t v[NILM_RAW_RING_BINS][NILM_BIN];
    int16_t i[NILM_RAW_RING_BINS][NILM_BIN];
    float   sv[NILM_RAW_RING_BINS];     /* v 还原系数 */
    float   si[NILM_RAW_RING_BINS];     /* i 还原系数 */
    int64_t ts_ms[NILM_RAW_RING_BINS];
} nilm_raw_ring_t;

/* 单通道单 bin 的只读视图 */
typedef struct {
    const int16_t *p;
    float          s;
} nilm_chan_t;

/* 特征提取工作区（V-I 轨迹直方图） */
typedef struct {
    uint16_t hist[128 * 128];
} nilm_feat_ws_t;

/* 流式上下文：全部静态分配，无 malloc，可直接定义为全局/静态变量 */
typedef struct {
    /* 分箱特征缓冲（SoA，检测用） */
    int64_t ts_ms[NILM_MAX_BINS];
    float   bp[NILM_MAX_BINS], bq[NILM_MAX_BINS], brms[NILM_MAX_BINS];
    float   bharm[NILM_MAX_BINS], bi3[NILM_MAX_BINS];
    float   bi5[NILM_MAX_BINS], bi7[NILM_MAX_BINS];
    int32_t n_bins;
    int64_t bin_start;              /* 缓冲首 bin 的全局索引 */
    int64_t total_bins;             /* 已接收 bin 总数 */

    /* 采样累积（攒满 720 点成一个 bin） */
    float   acc_v[NILM_BIN], acc_i[NILM_BIN];
    int32_t acc_n;
    int64_t acc_ts0;

    /* 原始采样环 */
    nilm_raw_ring_t raw;
    float   bin_f0_est;             /* 由首 bin 电压谱峰估计的工频 */

    /* 检测 / 特征 scratch：两者在同一 tick 内先后执行，生命周期不重叠，
     * 共用同一块内存；det[] 在 tick 内还会被后续窗口处理间接触发使用，故单独放置 */
    union {
        struct {
            float sp[NILM_MAX_BINS], sq[NILM_MAX_BINS], srms[NILM_MAX_BINS];
            float med[NILM_MAX_BINS];
            float scratch2[NILM_MAX_BINS];
            nilm_cand_t cand[NILM_MAX_CANDIDATES];
        } det_ws;
        nilm_feat_ws_t feat_ws;
    } scratch;
    int32_t n_cand;
    nilm_det_t det[NILM_MAX_DET];
    int32_t n_det;

    /* 已确认事件历史 + 去重 */
    nilm_ev_t events[NILM_MAX_EVENTS];
    int32_t n_events;
    int64_t last_event_gbin;
    int64_t em_bin[NILM_MAX_EMITTED];
    uint8_t em_type[NILM_MAX_EMITTED];
    int32_t n_emitted;
    int32_t since_detect;

    /* 运行区间状态机 + 窗口结果缓存 */
    int32_t init_checked;
    int32_t interval_on;
    int64_t int_start;
    int64_t next_win_start;
    int32_t n_int_win;
    int32_t int_n_win;
    nilm_winres_t int_win[NILM_MAX_INT_WIN];
    float   int_prob_sum[NILM_NUM_CLASSES];
    float   int_power_sum;
} nilm_ctx_t;

/* 初始化/复位 */
void nilm_init(nilm_ctx_t *ctx);
void nilm_reset(nilm_ctx_t *ctx);

/*
 * 流式输入一帧信号。
 *   v, i      : 电压/电流 ADC counts（float），长度 n_samples，可任意长度
 *   n_samples : 本帧采样点数；内部攒满 720 点（0.1 s）后产出一个 bin
 *   ts_ms     : 本帧首样本时间戳（epoch 毫秒）
 *   results   : 输出结果数组（每完成一个稳态滑窗或区间结束输出一条）
 *   max_results: 输出数组容量
 * 返回本次新增结果个数（0 ~ max_results）。
 */
int nilm_push(nilm_ctx_t *ctx, const float *v, const float *i,
              uint32_t n_samples, uint64_t ts_ms,
              nilm_result_t *results, uint32_t max_results);

/* 结束输入：输出尾部未完成的区间结果。用法同 nilm_push 的返回/输出。 */
int nilm_flush(nilm_ctx_t *ctx, nilm_result_t *results, uint32_t max_results);

#ifdef __cplusplus
}
#endif

#endif /* NILM_H */
