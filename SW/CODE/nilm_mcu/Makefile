# =============================================================================
#  NILM MCU 工程 (LGBM + CNN1D/NNoM) — ARM Cortex-M4F / M7
# -----------------------------------------------------------------------------
#  用法（Linux/macOS/msys2）：
#      make CMSIS_NN_DIR=/path/to/CMSIS-NN/Include \
#           CMSIS_DSP_DIR=/path/to/CMSIS-DSP/Include
#
#  产物：build/libnilm_mcu.a
#  说明：CMSIS-NN 的 .c 源码（arm_convolve_HWC_q7_*.c / arm_maxpool_q7_HWC.c /
#        arm_relu_q7.c 等）由芯片 SDK 提供，需在最终工程中一并编译；
#        本 Makefile 负责编译算法部分并给出正确宏定义。
#        若使用 Keil/IAR，请把 src 列表与宏定义照搬到 IDE 工程即可。
# =============================================================================

TARGET      := libnilm_mcu.a

CROSS       ?= arm-none-eabi-
CC          := $(CROSS)gcc
AR          := $(CROSS)ar

# 目标 MCU：N32G455 (Cortex-M4F, FPv4-SP)
CPU         := -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard

CMSIS_NN_DIR  ?=
CMSIS_DSP_DIR ?=

DEFS        := -DARM_MATH_CM4 -D__FPU_PRESENT=1 -D__FPU_USED=1
DEFS        += -DNNOM_USING_CMSIS_NN

INCS        := -Iconfig -Isignal -Ifeature -Imodel -Iapp \
               -Innom/inc -Innom/inc/layers -Innom/port
ifneq ($(CMSIS_NN_DIR),)
INCS        += -I$(CMSIS_NN_DIR)
endif
ifneq ($(CMSIS_DSP_DIR),)
INCS        += -I$(CMSIS_DSP_DIR)
endif

CFLAGS      := $(CPU) -O2 -std=c99 -Wall -Wextra -ffunction-sections -fdata-sections
CFLAGS      += $(DEFS) $(INCS)
CFLAGS      += -fno-common -fstack-usage

SRC         := \
    app/nilm.c \
    signal/signal_proc.c \
    feature/feature_extract.c \
    model/lgbm.c \
    model/lgbm_model.c \
    model/cnn1d.c \
    nnom/src/nnom.c \
    nnom/src/nnom_layers.c \
    nnom/src/nnom_tensor.c \
    nnom/src/layers/nnom_activation.c \
    nnom/src/layers/nnom_baselayer.c \
    nnom/src/layers/nnom_conv2d.c \
    nnom/src/layers/nnom_dense.c \
    nnom/src/layers/nnom_global_pool.c \
    nnom/src/layers/nnom_input.c \
    nnom/src/layers/nnom_maxpool.c \
    nnom/src/layers/nnom_output.c \
    nnom/src/layers/nnom_softmax.c \
    nnom/src/backends/nnom_local.c

OBJ         := $(patsubst %.c,build/%.o,$(SRC))

.PHONY: all clean size

all: $(TARGET)

$(TARGET): $(OBJ)
	$(AR) rcs $@ $^
	@echo "== 生成 $@ =="

build/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

size: $(TARGET)
	$(CROSS)size build/app/*.o build/signal/*.o build/feature/*.o \
	    build/model/*.o build/nnom/src/*.o build/nnom/src/layers/*.o \
	    build/nnom/src/backends/*.o

clean:
	rm -rf build $(TARGET)
