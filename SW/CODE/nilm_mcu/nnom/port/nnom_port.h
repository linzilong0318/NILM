/*
 * Copyright (c) 2018-2020
 * Jianjia Ma
 * majianjia@live.com
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Change Logs:
 * Date           Author       Notes
 * 2019-02-05     Jianjia Ma   The first version
 */

#ifndef __NNOM_PORT_H__
#define __NNOM_PORT_H__

#include <stdlib.h>
#include <stdio.h>
#include <string.h>

/* === MCU 部署配置：启用静态内存 + CMSIS-NN 加速 === */
#define NNOM_USING_STATIC_MEMORY    // MCU 裸机/RTOS 推荐，避免 malloc 碎片
                                    // 创建模型前需调用 nnom_set_static_buf() 设置静态缓冲区

/* 动态内存接口（启用静态内存后不会使用，保留供 PC 端测试） */
#ifndef NNOM_USING_STATIC_MEMORY
    #define nnom_malloc(n)      malloc(n)
    #define nnom_free(p)        free(p)
#endif

/* memory interface */
/* when libc is not available, you shall implement your equivalent functions here */
#define nnom_memset(p,v,s)        memset(p,v,s)        
#define nnom_memcpy(dst,src,len)  memcpy(dst,src,len)  

/* runtime & debug — 按实际平台修改为 MCU 定时器接口 */
#define nnom_us_get()       0       // TODO: 改为 SysTick/Timer 微秒时间戳，用于逐层耗时分析
#define nnom_ms_get()       0       // TODO: 改为 HAL_GetTick() 等，用于模型评估
#define NNOM_LOG(...)       printf(__VA_ARGS__)  // TODO: 无 printf 时改为 UART 发送或注释掉

/* NNoM configuration */
#define NNOM_BLOCK_NUM  	(8)		// maximum number of memory blocks, increase it when log request.   
#define DENSE_WEIGHT_OPT 	(1)		// if used fully connected layer optimized weights. 

//#define NNOM_TRUNCATE             // disable: backend ops use round to the nearest int (default). enable: floor 

/* Backend format configuration */
//#define NNOM_USING_CHW            // uncomment if using CHW format. otherwise using default HWC format.
                                    // Notes, CHW is incompatible with CMSIS-NN. 
                                    // CHW must be used when using hardware accelerator such as KPU in K210 chip

/* Backend selection — 启用 CMSIS-NN 硬件加速 (Cortex-M4 SIMD + 单周期 MAC) */
#ifndef NNOM_PC_TEST
#define NNOM_USING_CMSIS_NN       // 启用后 Conv/Dense/Pooling 调用 arm_nnfunctions，预期 3-5x 加速
                                   // 编译时需链接 CMSIS-NN + CMSIS-DSP 库，定义 ARM_MATH_CM4
#endif


#endif



