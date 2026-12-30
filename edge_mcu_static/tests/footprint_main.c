/* footprint_main.c —— 最小固件链接入口：用于测量静态库 text/rodata/data/bss 与 RAM/Flash 占用
 * 不用于实际运行（仅把特征/推理/事件模块全部链入，触发 --gc-sections 后得到真实最小占用）。
 * 同时用于宿主机 footprint 与 N32G455CEQ7 目标 MCU 固件链接。
 */
#include "nilm_config.h"
#include "nilm_context.h"
#include "nilm_features.h"
#include "nilm_knn.h"
#include "nilm_events.h"

volatile unsigned long g_footprint_sink;

int main(void) {
    volatile int n = 0; /* 运行期不执行长耗时计算，仅保留调用关系供链接器统计各模块占用 */
    float feat[NILM_FEATURES];
    nilm_knn_result_t res;
    nilm_event_out_t ev[8];
    nilm_footprint_t fp;
    nilm_compact_extract_i16(g_nilm_ctx.io.raw.v, g_nilm_ctx.io.raw.i, n,
                             NILM_V_SCALE, NILM_I_SCALE, feat);
    nilm_knn_predict_guarded(&nilm_model_multiload, feat, &res);
    nilm_knn_predict(&nilm_model_all21, feat, &res);
    nilm_events_detect(NILM_EVT_VOTE3, 0.0, 0.0, 1, 1,
                       g_nilm_ctx.io.pwr.p1, NILM_P_SCALE, NILM_DT1,
                       g_nilm_ctx.io.pwr.p5, NILM_P_SCALE, NILM_DT5, ev, 8);
    nilm_context_footprint(&fp);
    g_footprint_sink = fp.ctx_bytes + (unsigned long)res.top1_index;
    return 0;
}
