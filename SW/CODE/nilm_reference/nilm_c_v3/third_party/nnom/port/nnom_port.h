#ifndef __NNOM_PORT_H__
#define __NNOM_PORT_H__

/*
 * NNoM 移植配置（NILM 嵌入式部署）
 *  - 静态内存分配（编译期确定，无 malloc 碎片）
 *  - 默认 HWC 数据格式
 *  - 不使用 CMSIS-NN，纯 C 后端（可移植到任意 MCU）
 *  - 关闭日志（调试时可定义 NNOM_DEBUG_LOG）
 */

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define NNOM_USING_STATIC_MEMORY

#ifndef NNOM_USING_STATIC_MEMORY
    #define nnom_malloc(n)      malloc(n)
    #define nnom_free(p)        free(p)
#endif

#define nnom_memset(p,v,s)        memset(p,v,s)
#define nnom_memcpy(dst,src,len)  memcpy(dst,src,len)

/* 需要逐层耗时统计时接到定时器/串口 */
#define nnom_us_get()       0
#define nnom_ms_get()       0

#ifdef NNOM_DEBUG_LOG
    #define NNOM_LOG(...)   printf(__VA_ARGS__)
#else
    #define NNOM_LOG(...)
#endif

#define NNOM_BLOCK_NUM      (8)
#define DENSE_WEIGHT_OPT    (1)

/* 默认 NNOM_TRUNCATE 关闭：后端四舍五入 */
/* 不使用 NNOM_USING_CHW / NNOM_USING_CMSIS_NN */

#endif /* __NNOM_PORT_H__ */