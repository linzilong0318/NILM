/* nilm_events.h —— 静态内存边端事件检测（无动态内存，固定容量；优化参数不变）
 *
 * 输入：1 Hz / 5 Hz 总线功率 int16（0.5 W/LSB）与起始时刻/采样间隔；输出事件 t(epoch s), dp(W)。
 * 模式：NILM_EVT_MS / CUSUM / TRANSIENT / VOTE2(ms∩transient) / VOTE3(ms∩cusum∩transient)。
 * 所有工作缓冲位于 g_nilm_ctx 静态 BSS（不调用 malloc/free），容量上限见 nilm_config.h。
 */
#ifndef NILM_EVENTS_H
#define NILM_EVENTS_H

#include "nilm_config.h"
#include "nilm_context.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    NILM_EVT_MS = 0,
    NILM_EVT_CUSUM = 1,
    NILM_EVT_TRANSIENT = 2,
    NILM_EVT_VOTE2 = 3,
    NILM_EVT_VOTE3 = 4
} nilm_event_mode_t;

typedef struct { double t; float dp; } nilm_event_out_t;

/*
 * 运行事件检测/融合。返回写入 out 的事件数（>=0）；参数非法返回负值。
 * 输入 p1/p5 为 int16 功率数组（scale=0.5 W/LSB）；t1_rel(k)=k*dt1，t5_rel(k)=t5_off+k*dt5，
 * 其中 t5_off = t5_0 - t0；输出 epoch 时刻 = t0 + t_rel。
 */
int nilm_events_detect(int mode,
                       double t0, double t5_0,
                       int n1, int n5,
                       const int16_t *p1, float p1_scale, float dt1,
                       const int16_t *p5, float p5_scale, float dt5,
                       nilm_event_out_t *out, int cap);

#ifdef __cplusplus
}
#endif

#endif /* NILM_EVENTS_H */
