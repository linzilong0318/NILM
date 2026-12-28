/**
 * @file    signal_proc.h
 * @brief   信号处理：功率/基波相量、帧内有效性检测、CNN 输入提取
 */
#ifndef __SIGNAL_PROC_H__
#define __SIGNAL_PROC_H__

#include <stdint.h>
#include "nilm_config.h"

typedef enum {
    NILM_FRAME_OK = 0,        /* 稳态、有负载 */
    NILM_FRAME_NO_LOAD = 1,   /* 稳态、无负载 */
    NILM_FRAME_INVALID = 2    /* 无电压或帧内含投切暂态 */
} nilm_frame_status_t;

typedef struct {
    float v_rms;
    float i_rms;
    float p_active;      /* 有功功率 W（基波相量法） */
    float q_reactive;    /* 无功功率 var */
    float s_apparent;    /* 视在功率 VA */
    float pf;            /* 功率因数 */
    float v1_r, v1_i;    /* 基波电压相量 */
    float i1_r, i1_i;    /* 基波电流相量 */
} nilm_power_t;

/** 初始化三角函数表，必须在其它接口前调用一次。 */
int signal_proc_init(void);

/** 帧内检测：无电压/周期间突变/无负载。 */
nilm_frame_status_t signal_proc_frame_check(const int16_t *v, const int16_t *i);

/** 计算 5 周期整帧的功率与基波相量。 */
void signal_proc_power(const int16_t *v, const int16_t *i, nilm_power_t *out);

/** 取中间 1 个周期并归一化，输出 Q7 格式给 CNN。 */
void signal_proc_cnn_input(const int16_t *i, int8_t out[NILM_CNN_INPUT_LEN]);

/** 单频点 DFT（供特征提取复用）：sum_k x[k] * exp(-j*2*pi*h*k/128)。 */
void signal_dft_i16(const int16_t *x, uint32_t n, uint32_t h, float *re, float *im);
void signal_dft_f32(const float *x, uint32_t n, uint32_t h, float *re, float *im);

#endif /* __SIGNAL_PROC_H__ */
