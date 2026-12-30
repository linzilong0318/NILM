/* nilm_knn.h —— 边端静态 kNN + 20 维相位守门开放集推理（float32 原型/参数，无动态内存） */
#ifndef NILM_KNN_H
#define NILM_KNN_H

#include "nilm_config.h"
#include "nilm_features.h"
#include "nilm_model.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char top1[NILM_NAME_LEN];
    char top2[NILM_NAME_LEN];
    int top1_index;
    int top2_index;
    float confidence;     /* 基础分类器 top1 概率 */
    float score;          /* 基础分类器 -sqrt(mean(前 k 近邻 d2)) */
    float threshold;
    int base_accepted;    /* 基础分类器自身开放集结果 */
    int accepted;         /* 最终决策：基础接受 且（若启用守门）20 维相位守门接受 */
    int guard_enabled;
    float guard_score;    /* 20 维含谐波相位守门 -sqrt(mean d2_topk) */
    float guard_threshold;
    int guard_accepted;
    char guard_top1[NILM_NAME_LEN];
    int guard_top1_index;
    float d2_min;
    float d2_topk_mean;
    float probs[NILM_MAX_CLASSES];
    int n_classes;
} nilm_knn_result_t;

/* 单模型推理（21/27 维特征向量；模型 selected_indices 为 0..26 索引）。 */
int nilm_knn_predict(const nilm_model_t *model,
                     const float features[NILM_FEATURES],
                     nilm_knn_result_t *out);

/* 生产决策：multiload 基础 16 维模型 + guard_multiload 20 维含相位守门；all21 仅基础模型。 */
int nilm_knn_predict_guarded(const nilm_model_t *model,
                             const float features[NILM_FEATURES],
                             nilm_knn_result_t *out);

/* 从全局静态上下文 g_nilm_ctx.io.raw 的 int16 V/I 提取 27 维特征并完成（含守门）推理。 */
int nilm_analyze_steady_ctx(const nilm_model_t *model,
                            int n, double v_scale, double i_scale,
                            nilm_knn_result_t *out);

const nilm_model_t *nilm_model_by_name(const char *name);

#ifdef __cplusplus
}
#endif

#endif /* NILM_KNN_H */
