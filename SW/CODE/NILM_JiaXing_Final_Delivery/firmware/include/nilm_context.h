/* nilm_context.h —— 唯一静态工作上下文（BSS，零动态内存；稳态/事件模式分时复用） */
#ifndef NILM_CONTEXT_H
#define NILM_CONTEXT_H

#include "nilm_config.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { float t; float dp; } nilm_ev_pair_t;
typedef struct { float t; float stat; float ratio; } nilm_ms_cand_t;
typedef struct { float t; float dp; float stat; } nilm_cu_raw_t;

typedef struct {
    float pm[NILM_MAX_N1HZ];
    float s[NILM_MAX_N1HZ];
    float bufA[NILM_MAX_N1HZ];
    float bufB[NILM_MAX_N1HZ];
    uint8_t seen[NILM_MAX_N1HZ];
    nilm_ms_cand_t cand[NILM_MS_MAX_CAND];
} nilm_ws_ms_t;

typedef struct {
    float step[NILM_MAX_N1HZ];
    nilm_cu_raw_t raw[NILM_CU_MAX_RAW];
} nilm_ws_cu_t;

typedef struct {
    float scratch[NILM_MAX_N5HZ];
    uint16_t peaks[NILM_TR_MAX_PEAKS];
    int16_t keep[NILM_TR_MAX_EVENTS];
} nilm_ws_tr_t;

typedef struct {
    uint8_t used[NILM_MAX_TOTAL_EVENTS];
    nilm_ev_pair_t fused_raw[NILM_FUSED_MAX_EVENTS];
} nilm_ws_fusion_t;

typedef union {
    nilm_ws_ms_t ms;
    nilm_ws_cu_t cu;
    nilm_ws_tr_t tr;
    nilm_ws_fusion_t fusion;
} nilm_workspace_t;

typedef struct {
    /* 输入缓冲：稳态原始 V/I（2×6400 int16）与事件功率（2048+10240 int16）分时复用 */
    union {
        struct { int16_t v[NILM_RAW_N]; int16_t i[NILM_RAW_N]; } raw;
        struct { int16_t p1[NILM_MAX_N1HZ]; int16_t p5[NILM_MAX_N5HZ]; } pwr;
    } io;
    nilm_workspace_t ws;
    /* 三路事件中间列表（相对时间 float） */
    nilm_ev_pair_t ms_ev[NILM_MS_MAX_EVENTS];
    nilm_ev_pair_t cu_ev[NILM_CU_MAX_EVENTS];
    nilm_ev_pair_t tr_ev[NILM_TR_MAX_EVENTS];
    int ms_n, cu_n, tr_n;
    int n1, n5;
    double t0;
    double t5_0;
    unsigned int overflow_flags; /* bit0 ms_cand, bit1 ms_ev, bit2 cu_raw, bit3 cu_ev, bit4 tr_peak, bit5 tr_ev, bit6 fused */
} nilm_ctx_t;

/* 唯一定义于 nilm_context.c 的静态（BSS）上下文 */
extern nilm_ctx_t g_nilm_ctx;

/* 输入缓冲访问（无拷贝填数；用于 CLI/SIL 与目标采集 DMA） */
int16_t *nilm_ctx_raw_v(void);
int16_t *nilm_ctx_raw_i(void);
int16_t *nilm_ctx_power_p1(void);
int16_t *nilm_ctx_power_p5(void);
int nilm_ctx_load_raw_i16(const int16_t *v, const int16_t *i, int n);
int nilm_ctx_set_power(int n1, int n5, double t0, double t5_0);
void nilm_ctx_reset_overflow(void);
unsigned int nilm_ctx_overflow(void);

/* 静态内存组成字节数（供资源约束验证脚本/报告读取） */
typedef struct {
    unsigned long ctx_bytes;
    unsigned long io_bytes;
    unsigned long workspace_bytes;
    unsigned long ws_ms_bytes;
    unsigned long ws_cu_bytes;
    unsigned long ws_tr_bytes;
    unsigned long ws_fusion_bytes;
    unsigned long event_lists_bytes;
} nilm_footprint_t;

void nilm_context_footprint(nilm_footprint_t *fp);

#ifdef __cplusplus
}
#endif

#endif /* NILM_CONTEXT_H */
