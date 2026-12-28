/**
 * @file    lgbm.c
 * @brief   LightGBM 树遍历 + softmax（数据表见 lgbm_model.c）
 */
#include "lgbm.h"
#include "lgbm_model.h"

#include <math.h>

static float lgbm_tree_eval(uint32_t tree_index, const float *feat)
{
    const lgbm_tree_t *t = &s_lgbm_trees[tree_index];
    int node = 0;

    while (node < (int)t->n_internal) {
        uint8_t f = s_lgbm_feature[t->feat_off + (uint32_t)node];
        int8_t child = (feat[f] <= s_lgbm_threshold[t->thr_off + (uint32_t)node])
                           ? s_lgbm_children[t->child_off + 2u * (uint32_t)node]
                           : s_lgbm_children[t->child_off + 2u * (uint32_t)node + 1u];
        node = (int)child;
    }
    return s_lgbm_leaf[t->leaf_off + (uint32_t)(node - (int)t->n_internal)];
}

void lgbm_predict_proba(const float feat[NILM_N_FEATURES],
                        float proba[NILM_NUM_CLASSES])
{
    float score[NILM_NUM_CLASSES];
    float max_score = -1e30f;
    float sum = 0.0f;
    int c;
    int it;

    for (c = 0; c < NILM_NUM_CLASSES; c++) {
        score[c] = 0.0f;
    }

    /* 树按“迭代优先、类别其次”排列：tree = it * n_class + c */
    for (it = 0; it < LGBM_N_ITER; it++) {
        for (c = 0; c < NILM_NUM_CLASSES; c++) {
            score[c] += lgbm_tree_eval((uint32_t)(it * NILM_NUM_CLASSES + c), feat);
        }
    }

    for (c = 0; c < NILM_NUM_CLASSES; c++) {
        if (score[c] > max_score) {
            max_score = score[c];
        }
    }
    for (c = 0; c < NILM_NUM_CLASSES; c++) {
        float e = expf(score[c] - max_score);
        score[c] = e;
        sum += e;
    }
    if (sum < 1e-30f) {
        sum = 1.0f;
    }
    for (c = 0; c < NILM_NUM_CLASSES; c++) {
        proba[c] = score[c] / sum;
    }
}
