#include "nilm_internal.h"

#include <math.h>
#include <string.h>

#include "nnom.h"
/* 编译期内联的 int8 模型: nnom_input_data / nnom_output_data /
 * nnom_model_create() / 权重常量 */
#include "nnom_cnn_model.h"

/* NNoM 运行时工作区（激活 + 层结构），静态分配；当前模型实测 12624 字节 */
#define NNOM_STATIC_BUF_SIZE  (14 * 1024)
static uint8_t nnom_static_buf[NNOM_STATIC_BUF_SIZE]
    __attribute__((aligned(8)));

static int g_cnn_ready = 0;
static nnom_model_t *g_model = NULL;

static int cnn_init_once(void)
{
    if (g_cnn_ready) {
        return 1;
    }
    nnom_set_static_buf(nnom_static_buf, sizeof(nnom_static_buf));
    g_model = nnom_model_create();
    if (g_model == NULL) {
        return 0;
    }
    /* 首次推理完成各层工作区绑定，结果丢弃 */
    model_run(g_model);
    g_cnn_ready = 1;
    return 1;
}

void nilm_cnn_predict(const float *wave144, float *probs)
{
    const float in_scale = (float)(1 << INPUT_LAYER_OUTPUT_DEC);   /* Q7 = 128 */
    const float out_scale = 1.0f / (float)(1 << SOFTMAX_OUTPUT_DEC);
    int i;

    if (!cnn_init_once()) {
        /* 初始化失败时输出均匀分布，不干扰 LGBM 融合 */
        const float u = 1.0f / (float)NILM_NUM_CLASSES;
        for (i = 0; i < NILM_NUM_CLASSES; ++i) {
            probs[i] = u;
        }
        return;
    }

    /* float 波形 [-1,1] -> int8 Q7，饱和裁剪 */
    for (i = 0; i < NILM_PERIOD; ++i) {
        float q = wave144[i] * in_scale;
        int v;
        if (q >= 127.0f) {
            v = 127;
        } else if (q <= -128.0f) {
            v = -128;
        } else {
            v = (int)lroundf(q);
        }
        nnom_input_data[i] = (int8_t)v;
    }

    model_run(g_model);

    /* int8 softmax (Q7) -> float 概率 */
    for (i = 0; i < NILM_NUM_CLASSES; ++i) {
        float p = (float)nnom_output_data[i] * out_scale;
        if (p < 0.0f) p = 0.0f;
        if (p > 1.0f) p = 1.0f;
        probs[i] = p;
    }
}