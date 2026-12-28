/**
 * @file    nilm.h
 * @brief   对外接口：输入一帧（5 个工频周期）信号，输出识别结果与有功功率
 */
#ifndef __NILM_H__
#define __NILM_H__

#include <stdint.h>
#include "nilm_config.h"

typedef enum {
    NILM_RET_OK = 0,          /* 识别成功，结果有效 */
    NILM_RET_NO_LOAD = 1,     /* 稳态但无负载，label_id = -1 */
    NILM_RET_INVALID = 2,     /* 无电压或帧内投切，label_id = -2 */
    NILM_RET_PARAM = -1,      /* 参数错误 */
    NILM_RET_INIT = -2,       /* 未初始化 */
    NILM_RET_MODEL = -3       /* 模型推理失败 */
} nilm_ret_t;

typedef struct {
    int         label_id;       /* 0~19；-1 无负载；-2 无效帧 */
    const char *label_name;     /* 中文负载名称 */
    float       confidence;     /* 融合后的置信度 0~1 */
    float       power_w;        /* 有功功率 W（基波相量法） */
    int         frame_status;   /* nilm_frame_status_t */
    float       probs[NILM_NUM_CLASSES];  /* 融合概率 */
} nilm_result_t;

/** 初始化信号处理、特征提取与 CNN 模型，返回 0 表示成功。 */
int nilm_init(void);

/**
 * 处理一帧信号。
 * @param v     电压码值（k=1，即码值等于真实物理量），长度必须为 NILM_FRAME_LEN
 * @param i     电流码值，长度必须为 NILM_FRAME_LEN
 * @param n     采样点数，必须等于 NILM_FRAME_LEN（640）
 * @param result 输出结果
 * @return nilm_ret_t
 */
int nilm_process_frame(const int16_t *v, const int16_t *i,
                       uint32_t n, nilm_result_t *result);

#endif /* __NILM_H__ */
