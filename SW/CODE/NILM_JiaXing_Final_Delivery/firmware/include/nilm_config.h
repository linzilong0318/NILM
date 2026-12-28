/* nilm_config.h —— 资源受限边端 C 算法公共配置（静态内存、无 malloc、目标 100kB RAM / 400kB Flash） */
#ifndef NILM_CONFIG_H
#define NILM_CONFIG_H

#include <stdint.h>

/* 采样与特征 */
#define NILM_FS                  6400
#define NILM_F_MAINS             50.0f
#define NILM_SPC                 128
#define NILM_RAW_N               6400      /* 稳态 1 s 窗采样点数 */
#define NILM_COMPACT_FEATURES    21        /* 紧凑基础候选特征维度（原 104 维压缩而来） */
#define NILM_PHASE_FEATURES      27        /* 含谐波相位/vi_minor/aspect 扩展特征（compact21 + 6） */
#define NILM_EXTRA_FEATURES      6
#define NILM_FEATURES            NILM_PHASE_FEATURES  /* C 端统一特征向量长度 27 */
#define NILM_MODEL_DIM           16        /* 主分类器 Fisher Top-16 输入维度 */
#define NILM_GUARD_DIM           20        /* 含相位开放集守门/备选模型维度（Fisher Top-20） */

/* 原始波形 int16 量化满量程（与 CLI/SIL 约定一致） */
#define NILM_V_FS                1024.0f   /* ±1024 V */
#define NILM_I_FS                64.0f     /* ±64 A */
#define NILM_V_SCALE             (1024.0 / 32767.0)
#define NILM_I_SCALE             (64.0 / 32767.0)

/* 事件检测静态容量与量化（1 Hz/5 Hz 功率 int16，0.5 W/LSB） */
#define NILM_MAX_N1HZ            2048
#define NILM_MAX_N5HZ            10240
#define NILM_P_SCALE             0.5f
#define NILM_RAW_IO_LEN          12800     /* 2*6400，同时可容纳 2048+10240=12288 */
#define NILM_DT1                 1.0f
#define NILM_DT5                 0.2f
#define NILM_MS_MAX_CAND         512
#define NILM_MS_MAX_EVENTS       256
#define NILM_CU_MAX_RAW          512
#define NILM_CU_MAX_EVENTS       256
#define NILM_TR_MAX_PEAKS        4096
#define NILM_TR_MAX_EVENTS       384
#define NILM_FUSED_MAX_EVENTS    256
#define NILM_MAX_TOTAL_EVENTS    (NILM_MS_MAX_EVENTS + NILM_CU_MAX_EVENTS + NILM_TR_MAX_EVENTS)

#define NILM_MAX_CLASSES         32
#define NILM_NAME_LEN            64

#endif /* NILM_CONFIG_H */
