/**
 * @file    feature_extract.h
 * @brief   15 维融合特征提取（功率/谐波/V-I 轨迹）
 */
#ifndef __FEATURE_EXTRACT_H__
#define __FEATURE_EXTRACT_H__

#include <stdint.h>
#include "nilm_config.h"
#include "signal_proc.h"

int feature_extract_init(void);

/** 提取 15 维特征，顺序见 nilm_feature_index_t。 */
void feature_extract(const int16_t *v, const int16_t *i,
                     const nilm_power_t *pw,
                     float out[NILM_N_FEATURES]);

#endif /* __FEATURE_EXTRACT_H__ */
