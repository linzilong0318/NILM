/**
 * @file    lgbm.h
 * @brief   精简 LightGBM 推理接口
 */
#ifndef __LGBM_H__
#define __LGBM_H__

#include "nilm_config.h"

/** 输入 15 维特征，输出 20 类概率（已 softmax）。 */
void lgbm_predict_proba(const float feat[NILM_N_FEATURES],
                        float proba[NILM_NUM_CLASSES]);

#endif /* __LGBM_H__ */
