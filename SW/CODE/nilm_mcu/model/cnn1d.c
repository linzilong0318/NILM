/**
 * @file    cnn1d.c
 * @brief   CNN1D 推理封装（NNoM 静态内存 + per-tensor 权重）
 *
 * 权重与网络结构由 tools/export_cnn1d_nnom.py 生成到 weights_cnn1d.h。
 */
#include "cnn1d.h"
#include "nnom.h"
#include "weights_cnn1d.h"

#include <string.h>

/* NNoM 运行时内存池，创建模型前设置，避免动态分配 */
static uint8_t s_nnom_buf[NILM_NNOM_BUF_SIZE] __attribute__((aligned(8)));
static nnom_model_t *s_model = 0;

int cnn1d_init(void)
{
    nnom_set_static_buf(s_nnom_buf, sizeof(s_nnom_buf));
    s_model = nnom_model_create();
    if (s_model == 0) {
        return -1;
    }
    return 0;
}

int cnn1d_predict(const int8_t input[NILM_CNN_INPUT_LEN],
                  float proba[NILM_NUM_CLASSES])
{
    int i;

    if (s_model == 0) {
        return -1;
    }

    memcpy(nnom_input_data, input, NILM_CNN_INPUT_LEN);
    model_run(s_model);

    for (i = 0; i < NILM_NUM_CLASSES; i++) {
        int v = (int)nnom_output_data[i];
        proba[i] = (v > 0) ? ((float)v / NILM_CNN_QSCALE) : 0.0f;
    }
    return 0;
}
