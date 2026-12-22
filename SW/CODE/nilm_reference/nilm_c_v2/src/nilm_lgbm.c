#include "nilm_internal.h"
#include "lgbm_data.h"

#include <math.h>
#include <string.h>

/* 单棵树前向: LightGBM 数值分裂 (x[f] <= thr 走左子树)
 * 叶值为 int16 定点 (每类一个 scale), 返回反量化后的 float 贡献. */
static float eval_tree(int tree_idx, const float *x, int cls)
{
    uint32_t io = nilm_lgbm_tree_in_off[tree_idx];
    uint32_t lo = nilm_lgbm_tree_leaf_off[tree_idx];
    int node = 0;
    for (;;) {
        uint32_t ni = io + (uint32_t)node;
        int f = (int)nilm_lgbm_feat[ni];
        float th = nilm_lgbm_thr[ni];
        int child = (x[f] <= th) ? (int)nilm_lgbm_left[ni]
                                 : (int)nilm_lgbm_right[ni];
        if (child >= 0) {
            node = child;
        } else {
            return (float)nilm_lgbm_leaf[lo + (uint32_t)(-child - 1)] *
                   nilm_lgbm_leaf_scale[cls];
        }
    }
}

void nilm_lgbm_predict(const float *feats59, float *probs)
{
    float raw[NILM_LGBM_NUM_CLASS];
    float mx = -1e30f;
    float sum = 0.0f;
    int it, c;

    for (c = 0; c < NILM_LGBM_NUM_CLASS; ++c) {
        raw[c] = 0.0f;
    }
    for (it = 0; it < NILM_LGBM_NUM_ITER; ++it) {
        for (c = 0; c < NILM_LGBM_NUM_CLASS; ++c) {
            raw[c] += eval_tree(it * NILM_LGBM_NUM_CLASS + c, feats59, c);
        }
    }
    for (c = 0; c < NILM_LGBM_NUM_CLASS; ++c) {
        if (raw[c] > mx) mx = raw[c];
    }
    for (c = 0; c < NILM_LGBM_NUM_CLASS; ++c) {
        raw[c] = expf(raw[c] - mx);
        sum += raw[c];
    }
    if (sum < 1e-30f) sum = 1.0f;
    for (c = 0; c < NILM_NUM_CLASSES; ++c) {
        probs[c] = (c < NILM_LGBM_NUM_CLASS) ? (raw[c] / sum) : 0.0f;
    }
}

const char *nilm_label_name(int id)
{
    if (id < 0 || id >= NILM_NUM_LABELS) {
        return "";
    }
    return nilm_label_names[id];
}