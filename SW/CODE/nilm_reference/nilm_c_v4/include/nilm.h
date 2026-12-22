#ifndef NILM_H
#define NILM_H

#include <stdint.h>
#include "nilm_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 单个活跃负载输出（label_id 对应 nilm_label_names） */
typedef struct {
    int16_t  label_id;              /* 0..17，-1 表示未识别 */
    uint8_t  uncertain;             /* 识别置信度低/匹配不确定 */
    float    power;                 /* 该负载稳态功率（等效瓦，未标定估算） */
    float    confidence;            /* 最近一次识别置信度 */
    uint64_t on_time_ms;            /* 该负载接入时刻（epoch 毫秒） */
} nilm_load_result_t;

/* 连续状态汇总输出（每 0.2 s 一条） */
typedef struct {
    uint64_t ts_ms;                 /* 输出时刻（当前 bin 时间戳） */
    int16_t  label_id;              /* 主导活跃设备索引 0..17，-1 表示当前无活跃负载 */
    char     label[NILM_LABEL_MAX_LEN];
    float    confidence;            /* 主导活跃设备置信度 */
    float    power;                 /* 当前实测总有功功率（等效瓦，未标定估算） */
    float    active_power;          /* 活跃负载列表功率之和（等效瓦，未标定估算） */
    float    residual_power;        /* 实测总功率 - 活跃负载和（等效瓦，未标定估算） */
    uint32_t active_count;          /* 活跃负载数量 */
    uint32_t load_count;            /* loads[] 中有效条目数 */
    nilm_load_result_t loads[NILM_MAX_ACTIVE_LOADS];
} nilm_result_t;

/* ── 内部类型（由信号处理/特征/模型模块填写） ── */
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
    uint8_t method;                 /* 0=diff, 1=long, 2=cusum, 3=rms */
} nilm_cand_t;

typedef struct {
    const int16_t *p;
    float          s;
} nilm_chan_t;

/* 原始采样环（int16 分块量化存储） */
typedef struct {
    int16_t v[NILM_RAW_RING_BINS][NILM_BIN];
    int16_t i[NILM_RAW_RING_BINS][NILM_BIN];
    float   sv[NILM_RAW_RING_BINS];
    float   si[NILM_RAW_RING_BINS];
    int64_t ts_ms[NILM_RAW_RING_BINS];
} nilm_raw_ring_t;

/* 特征提取工作区（差分前/后 bin 视图） */
typedef struct {
    nilm_chan_t vpre[NILM_MAX_WIN_BINS];
    nilm_chan_t ipre[NILM_MAX_WIN_BINS];
    nilm_chan_t vpost[NILM_MAX_WIN_BINS];
    nilm_chan_t ipost[NILM_MAX_WIN_BINS];
} nilm_feat_ws_t;

typedef struct {
    float sp[NILM_MAX_BINS], sq[NILM_MAX_BINS], srms[NILM_MAX_BINS];
    float med[NILM_MAX_BINS];
    float scratch2[NILM_MAX_BINS];
    nilm_cand_t cand[NILM_MAX_CANDIDATES];
} nilm_det_ws_t;

typedef struct {
    int16_t  label_id;
    char     label[NILM_LABEL_MAX_LEN];
    uint64_t on_time_ms;
    float    power;
    float    confidence;
    uint8_t  uncertain;
} nilm_active_load_t;

/* 流式上下文：全部静态分配，无 malloc */
typedef struct {
    /* 分箱特征缓冲（SoA，检测用） */
    int64_t ts_ms[NILM_MAX_BINS];
    float   bp[NILM_MAX_BINS], bq[NILM_MAX_BINS], brms[NILM_MAX_BINS];
    float   bi3[NILM_MAX_BINS], bi5[NILM_MAX_BINS], bi7[NILM_MAX_BINS];
    int32_t n_bins;
    int64_t bin_start;
    int64_t total_bins;

    /* 采样累积（攒满 720 点成一个 bin） */
    float   acc_v[NILM_BIN], acc_i[NILM_BIN];
    int32_t acc_n;
    int64_t acc_ts0;

    /* 原始采样环 */
    nilm_raw_ring_t raw;
    float   bin_f0_est;

    /* 检测 / 特征 scratch：同一 tick 内先后执行，共用同一块内存 */
    union {
        nilm_det_ws_t  det_ws;
        nilm_feat_ws_t feat_ws;
    } scratch;
    int32_t n_cand;
    nilm_det_t det[NILM_MAX_DET];
    int32_t n_det;

    /* 已确认事件去重 */
    int64_t last_event_gbin;
    int64_t em_bin[NILM_MAX_EMITTED];
    uint8_t em_type[NILM_MAX_EMITTED];
    int32_t n_emitted;
    int32_t since_detect;

    /* 初始上电探测 / 连续输出 */
    int32_t init_checked;
    int64_t start_ts_ms;
    int32_t have_last_out;
    int64_t last_out_gbin;

    /* 活跃负载列表 */
    nilm_active_load_t active[NILM_MAX_ACTIVE_LOADS];
    int32_t n_active;
    uint32_t event_seq;
} nilm_ctx_t;

/* 初始化/复位 */
void nilm_init(nilm_ctx_t *ctx);
void nilm_reset(nilm_ctx_t *ctx);

/*
 * 流式输入一帧信号。
 *   v, i      : 电压/电流 ADC counts（float），长度 n_samples，可任意长度
 *   n_samples : 本帧采样点数；内部攒满 720 点（0.1 s）后产出一个 bin
 *   ts_ms     : 本帧首样本时间戳（epoch 毫秒）
 *   results   : 输出结果数组（每 1 s 输出一条连续状态汇总）
 *   max_results: 输出数组容量
 * 返回本次新增结果个数（0 ~ max_results）。
 */
int nilm_push(nilm_ctx_t *ctx, const float *v, const float *i,
              uint32_t n_samples, uint64_t ts_ms,
              nilm_result_t *results, uint32_t max_results);

/* 结束输入：确认尾部事件并输出最后一条状态汇总。 */
int nilm_flush(nilm_ctx_t *ctx, nilm_result_t *results, uint32_t max_results);

#ifdef __cplusplus
}
#endif

#endif /* NILM_H */
