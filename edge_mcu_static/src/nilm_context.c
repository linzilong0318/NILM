/* nilm_context.c —— 全局静态工作上下文（无动态内存） */
#include "nilm_context.h"

#include <string.h>

nilm_ctx_t g_nilm_ctx;

/* 编译期资源约束：静态上下文 ≤ 92 kB（剩余 ≥8 kB 给栈/其他全局），目标 RAM 100 kB */
typedef char nilm_ctx_ram_budget_check[(sizeof(nilm_ctx_t) <= 92u * 1024u) ? 1 : -1];

int16_t *nilm_ctx_raw_v(void) { return g_nilm_ctx.io.raw.v; }
int16_t *nilm_ctx_raw_i(void) { return g_nilm_ctx.io.raw.i; }
int16_t *nilm_ctx_power_p1(void) { return g_nilm_ctx.io.pwr.p1; }
int16_t *nilm_ctx_power_p5(void) { return g_nilm_ctx.io.pwr.p5; }

int nilm_ctx_load_raw_i16(const int16_t *v, const int16_t *i, int n) {
    if (!v || !i || n <= 0 || n > NILM_RAW_N) return -1;
    memcpy(g_nilm_ctx.io.raw.v, v, (size_t)n * sizeof(int16_t));
    memcpy(g_nilm_ctx.io.raw.i, i, (size_t)n * sizeof(int16_t));
    return 0;
}

int nilm_ctx_set_power(int n1, int n5, double t0, double t5_0) {
    if (n1 < 0 || n1 > NILM_MAX_N1HZ || n5 < 0 || n5 > NILM_MAX_N5HZ) return -1;
    g_nilm_ctx.n1 = n1;
    g_nilm_ctx.n5 = n5;
    g_nilm_ctx.t0 = t0;
    g_nilm_ctx.t5_0 = t5_0;
    return 0;
}

void nilm_ctx_reset_overflow(void) { g_nilm_ctx.overflow_flags = 0u; }
unsigned int nilm_ctx_overflow(void) { return g_nilm_ctx.overflow_flags; }

void nilm_context_footprint(nilm_footprint_t *fp) {
    if (!fp) return;
    memset(fp, 0, sizeof(*fp));
    fp->ctx_bytes = (unsigned long)sizeof(nilm_ctx_t);
    fp->io_bytes = (unsigned long)sizeof(g_nilm_ctx.io);
    fp->workspace_bytes = (unsigned long)sizeof(nilm_workspace_t);
    fp->ws_ms_bytes = (unsigned long)sizeof(nilm_ws_ms_t);
    fp->ws_cu_bytes = (unsigned long)sizeof(nilm_ws_cu_t);
    fp->ws_tr_bytes = (unsigned long)sizeof(nilm_ws_tr_t);
    fp->ws_fusion_bytes = (unsigned long)sizeof(nilm_ws_fusion_t);
    fp->event_lists_bytes = (unsigned long)sizeof(g_nilm_ctx.ms_ev)
                          + (unsigned long)sizeof(g_nilm_ctx.cu_ev)
                          + (unsigned long)sizeof(g_nilm_ctx.tr_ev);
}
