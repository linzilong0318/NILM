#include "nilm_internal.h"

#include <string.h>

void nilm_init(nilm_ctx_t *ctx)
{
    memset(ctx, 0, sizeof(*ctx));
    ctx->last_emit_bin = -1;
}

void nilm_reset(nilm_ctx_t *ctx)
{
    nilm_init(ctx);
}

/* 同类事件跨刷新窗口重检去重 */
static int emitted_is_dup(const nilm_ctx_t *ctx, int64_t gbin, uint8_t type)
{
    int i;
    for (i = 0; i < ctx->n_emitted; ++i) {
        if (ctx->em_type[i] == type) {
            int64_t d = ctx->em_bin[i] - gbin;
            if (d < 0) d = -d;
            if (d <= NILM_DEDUPE_GAP) {
                return 1;
            }
        }
    }
    return 0;
}

static void emitted_add(nilm_ctx_t *ctx, int64_t gbin, uint8_t type)
{
    if (ctx->n_emitted >= NILM_MAX_EMITTED) {
        /* 丢弃最老的一半，保持有界 */
        int half = NILM_MAX_EMITTED / 2;
        memmove(ctx->em_bin, ctx->em_bin + half,
                (size_t)(NILM_MAX_EMITTED - half) * sizeof(int64_t));
        memmove(ctx->em_type, ctx->em_type + half,
                (size_t)(NILM_MAX_EMITTED - half) * sizeof(uint8_t));
        ctx->n_emitted -= half;
    }
    ctx->em_bin[ctx->n_emitted] = gbin;
    ctx->em_type[ctx->n_emitted] = type;
    ctx->n_emitted++;
}

/* 运行检测 -> 过滤未确认/已输出 -> 特征提取 + 识别 -> 输出 */
static int emit_confirmed(nilm_ctx_t *ctx, nilm_event_t *events,
                          uint32_t max_events, int final)
{
    int n, i, out_n = 0;
    int64_t confirmed_end;

    n = nilm_detect_run(ctx);
    confirmed_end = final ? (ctx->total_bins - 1)
                          : (ctx->total_bins - NILM_LOOKAHEAD_BINS);

    for (i = 0; i < n; ++i) {
        int64_t gbin = ctx->bin_start + ctx->det[i].bin;
        if (gbin <= ctx->last_emit_bin || gbin > confirmed_end) {
            continue;
        }
        if (emitted_is_dup(ctx, gbin, ctx->det[i].type)) {
            continue;
        }
        if (out_n >= (int)max_events || events == NULL) {
            break;
        }
        nilm_recognize_event(ctx, &ctx->det[i], &events[out_n]);
        out_n++;
        ctx->last_emit_bin = gbin;
        emitted_add(ctx, gbin, ctx->det[i].type);
    }

    ctx->since_detect = 0;
    return out_n;
}

int nilm_push(nilm_ctx_t *ctx, const float *v, const float *i,
              uint32_t n_samples, uint64_t ts_ms,
              nilm_event_t *events, uint32_t max_events)
{
    int64_t before;

    if (ctx == NULL || v == NULL || i == NULL || n_samples == 0) {
        return 0;
    }

    before = ctx->total_bins;
    nilm_pre_push(ctx, v, i, n_samples, ts_ms);
    ctx->since_detect += (int32_t)(ctx->total_bins - before);

    if (ctx->since_detect < NILM_UPDATE_INTERVAL) {
        return 0;
    }
    return emit_confirmed(ctx, events, max_events, 0);
}

int nilm_flush(nilm_ctx_t *ctx, nilm_event_t *events, uint32_t max_events)
{
    if (ctx == NULL) {
        return 0;
    }
    return emit_confirmed(ctx, events, max_events, 1);
}
