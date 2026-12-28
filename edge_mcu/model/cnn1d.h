/**
 * @file    cnn1d.h
 * @brief   CNN1D（NNoM per-tensor + CMSIS-NN）推理接口
 */
#ifndef __CNN1D_H__
#define __CNN1D_H__

#include <stdint.h>
#include "nilm_config.h"

/** 初始化 NNoM 静态内存并编译模型。 */
int cnn1d_init(void);

/** 输入 Q7 格式（×128）的 128 点波形，输出 20 类概率（0~1）。 */
int cnn1d_predict(const int8_t input[NILM_CNN_INPUT_LEN],
                  float proba[NILM_NUM_CLASSES]);

#endif /* __CNN1D_H__ */
