/* 自动生成：LightGBM 精简模型（5 周期 / 15 维特征） */
#ifndef __LGBM_MODEL_H__
#define __LGBM_MODEL_H__

#include <stdint.h>

#define LGBM_N_CLASSES   20
#define LGBM_N_TREES     1000
#define LGBM_N_ITER      50
#define LGBM_N_FEATURES  15

typedef struct {
    uint16_t thr_off;
    uint16_t leaf_off;
    uint16_t child_off;
    uint16_t feat_off;
    uint8_t  n_internal;
} lgbm_tree_t;

extern const float s_lgbm_threshold[];
extern const float s_lgbm_leaf[];
extern const int8_t s_lgbm_children[];
extern const uint8_t s_lgbm_feature[];
extern const lgbm_tree_t s_lgbm_trees[LGBM_N_TREES];

#endif /* __LGBM_MODEL_H__ */
