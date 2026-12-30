/* 自动生成：scripts/s48_train_test.py（请勿手改）—— 边端静态模型（float32 原型，flash 常量） */
#ifndef NILM_MODEL_H
#define NILM_MODEL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *dataset;
    int n_proto;
    int dim;
    int k;
    int n_classes;
    const uint8_t *selected_indices;  /* 紧凑 21 维中的列索引 */
    const float *scaler_mean;
    const float *scaler_scale;
    const char *const *classes;
    const float *proto_scaled;        /* n_proto * dim float32，行优先 */
    const uint8_t *proto_labels;      /* n_proto，类别索引 */
    float open_threshold;
} nilm_model_t;

extern const nilm_model_t nilm_model_multiload;
extern const nilm_model_t nilm_model_all21;
extern const nilm_model_t nilm_model_guard_multiload;

#ifdef __cplusplus
}
#endif

#endif /* NILM_MODEL_H */
