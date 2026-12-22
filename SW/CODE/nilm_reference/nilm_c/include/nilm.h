#ifndef NILM_H
#define NILM_H

#include <stdint.h>
#include "nilm_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 事件类型 */
typedef enum {
    NILM_EVENT_ON  = 0,
    NILM_EVENT_OFF = 1
} nilm_event_type_t;

/* 对外输出：一条识别结果 + 对应功率（等效瓦，未标定） */
typedef struct {
    uint64_t ts_ms;                 /* 事件时刻（epoch 毫秒） */
    uint8_t  event_type;            /* NILM_EVENT_ON / NILM_EVENT_OFF */
    int16_t  label_id;              /* 模板标签索引，-1 表示未知 */
    char     label[NILM_LABEL_MAX_LEN];
    float    delta_p;               /* 事件功率变化（等效瓦） */
    float    pre_p;                 /* 事件前稳态功率（等效瓦） */
    float    post_p;                /* 事件后稳态功率（等效瓦） */
    float    distance;              /* 归一化模板距离，>0.85 判未知 */
} nilm_event_t;

/* 内部检测事件（由检测模块填写，接口不外露其语义） */
typedef struct {
    int64_t ts_ms;
    int32_t bin;
    uint8_t type;                   /* 0=on, 1=off */
    float   delta_p, delta_q, delta_rms;
    float   pre_p, post_p, pre_q, post_q, pre_rms, post_rms;
    float   score;
} nilm_det_t;

/* 内部候选事件 */
typedef struct {
    int32_t bin;
    float   score;
    uint8_t method;                 /* 0=diff, 1=long, 2=cusum */
} nilm_cand_t;

/* 流式上下文：全部静态分配，无 malloc，可直接定义为全局/静态变量 */
typedef struct {
    /* 分箱特征缓冲（SoA） */
    int64_t ts_ms[NILM_MAX_BINS];
    float   bp[NILM_MAX_BINS], bq[NILM_MAX_BINS], brms[NILM_MAX_BINS];
    float   bharm[NILM_MAX_BINS], bi3[NILM_MAX_BINS];
    float   bi5[NILM_MAX_BINS], bi7[NILM_MAX_BINS];
    int32_t n_bins;
    int64_t bin_start;              /* 缓冲首 bin 的全局索引 */
    int64_t total_bins;             /* 已接收 bin 总数 */
    int64_t last_emit_bin;          /* 已输出事件的全局 bin 索引 */
    int32_t since_detect;

    /* 采样累积（攒满 720 点成一个 bin） */
    float   acc_v[NILM_BIN], acc_i[NILM_BIN];
    int32_t acc_n;
    int64_t acc_ts0;

    /* 去重表（同类事件跨窗口重检） */
    int64_t em_bin[NILM_MAX_EMITTED];
    uint8_t em_type[NILM_MAX_EMITTED];
    int32_t n_emitted;

    /* 检测 scratch */
    float sp[NILM_MAX_BINS], sq[NILM_MAX_BINS], srms[NILM_MAX_BINS];
    float med[NILM_MAX_BINS];
    float scratch2[NILM_MAX_BINS];
    nilm_cand_t cand[NILM_MAX_CANDIDATES];
    int32_t n_cand;
    nilm_det_t det[NILM_MAX_DET];
    int32_t n_det;
} nilm_ctx_t;

/* 初始化/复位 */
void nilm_init(nilm_ctx_t *ctx);
void nilm_reset(nilm_ctx_t *ctx);

/*
 * 流式输入一帧信号。
 *   v, i      : 电压/电流 ADC counts（float），长度 n_samples，可任意长度
 *   n_samples : 本帧采样点数；内部攒满 720 点（0.1 s）后产出一个 bin
 *   ts_ms     : 本帧首样本时间戳（epoch 毫秒）
 *   events    : 输出事件数组
 *   max_events: 输出数组容量
 * 返回本次确认并新增的事件个数（0 ~ max_events）。
 */
int nilm_push(nilm_ctx_t *ctx, const float *v, const float *i,
              uint32_t n_samples, uint64_t ts_ms,
              nilm_event_t *events, uint32_t max_events);

/* 结束输入：用剩余缓冲补输出尾部事件。用法同 nilm_push 的返回/输出。 */
int nilm_flush(nilm_ctx_t *ctx, nilm_event_t *events, uint32_t max_events);

#ifdef __cplusplus
}
#endif

#endif /* NILM_H */
