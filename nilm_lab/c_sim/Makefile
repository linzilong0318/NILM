# =============================================================================
#  NILM MCU C 引擎 PC 端仿真与回归测试 Makefile（macOS / Linux 通用）
# -----------------------------------------------------------------------------
#  支持两种模型来源无缝切换（不修改 SW/CODE/nilm_mcu 原始文件）：
#    make MODEL=original   test   -> 编译运行原作者权重与金标（基线验证）
#    make MODEL=reproduced test   -> 编译运行 nilm_lab Step 3~5 生成的权重与金标
#    make MODEL=reproduced trace  -> 运行单帧全流程逐层解剖 Demo
#    make MODEL=reproduced size   -> 统计各 C 模块目标文件代码/只读数据/静态内存占用
# =============================================================================

MODEL   ?= reproduced
CC      ?= cc
CFLAGS  := -O2 -std=c99 -Wall -Wno-unused-function -DNNOM_PC_TEST
LDLIBS  := -lm

MCU_DIR   := ../../SW/CODE/nilm_mcu
GEN_C_DIR := ../outputs/generated_c
BUILD_DIR := build/$(MODEL)
STAGE_DIR := $(BUILD_DIR)/staged

# 关键细节：C 语言的 #include "foo.h" 会优先在「当前 .c 文件所在目录」查找，
# 然后才查找 -I 路径。因此 MODEL=reproduced 时必须把包含权重/金标的 3 个 .c 文件
# 暂存到 $(STAGE_DIR)（不含旧头文件），从而保证 -I$(GEN_C_DIR) 严格优先生效！
ifeq ($(MODEL),reproduced)
    MODEL_INC    := -I$(GEN_C_DIR)
    LGBM_TBL_C   := $(GEN_C_DIR)/lgbm_model.c
    CNN1D_C      := $(STAGE_DIR)/cnn1d.c
    LGBM_C       := $(STAGE_DIR)/lgbm.c
    TEST_PIPE_C  := $(STAGE_DIR)/test_pipeline.c
    GOLDEN_DIR   := $(GEN_C_DIR)
else
    MODEL_INC    := -I$(MCU_DIR)/test
    LGBM_TBL_C   := $(MCU_DIR)/model/lgbm_model.c
    CNN1D_C      := $(MCU_DIR)/model/cnn1d.c
    LGBM_C       := $(MCU_DIR)/model/lgbm.c
    TEST_PIPE_C  := $(MCU_DIR)/test/test_pipeline.c
    GOLDEN_DIR   := $(MCU_DIR)/test
endif

INCS := $(MODEL_INC) \
        -I$(MCU_DIR)/config \
        -I$(MCU_DIR)/signal \
        -I$(MCU_DIR)/feature \
        -I$(MCU_DIR)/model \
        -I$(MCU_DIR)/app \
        -I$(MCU_DIR)/nnom/inc \
        -I$(MCU_DIR)/nnom/inc/layers \
        -I$(MCU_DIR)/nnom/port

CORE_SRCS := \
    $(MCU_DIR)/app/nilm.c \
    $(MCU_DIR)/signal/signal_proc.c \
    $(MCU_DIR)/feature/feature_extract.c \
    $(LGBM_C) \
    $(LGBM_TBL_C) \
    $(CNN1D_C) \
    $(MCU_DIR)/nnom/src/nnom.c \
    $(MCU_DIR)/nnom/src/nnom_layers.c \
    $(MCU_DIR)/nnom/src/nnom_tensor.c \
    $(MCU_DIR)/nnom/src/layers/nnom_activation.c \
    $(MCU_DIR)/nnom/src/layers/nnom_baselayer.c \
    $(MCU_DIR)/nnom/src/layers/nnom_conv2d.c \
    $(MCU_DIR)/nnom/src/layers/nnom_dense.c \
    $(MCU_DIR)/nnom/src/layers/nnom_global_pool.c \
    $(MCU_DIR)/nnom/src/layers/nnom_input.c \
    $(MCU_DIR)/nnom/src/layers/nnom_maxpool.c \
    $(MCU_DIR)/nnom/src/layers/nnom_output.c \
    $(MCU_DIR)/nnom/src/layers/nnom_softmax.c \
    $(MCU_DIR)/nnom/src/backends/nnom_local.c

.PHONY: all test test-small test-large trace size clean

all: $(BUILD_DIR)/nilm_test $(BUILD_DIR)/nilm_large $(BUILD_DIR)/nilm_trace

$(BUILD_DIR) $(STAGE_DIR):
	@mkdir -p $@

$(STAGE_DIR)/cnn1d.c: $(MCU_DIR)/model/cnn1d.c | $(STAGE_DIR)
	@cp $< $@

$(STAGE_DIR)/lgbm.c: $(MCU_DIR)/model/lgbm.c | $(STAGE_DIR)
	@cp $< $@

$(STAGE_DIR)/test_pipeline.c: $(MCU_DIR)/test/test_pipeline.c | $(STAGE_DIR)
	@cp $< $@

# 当生成的权重/金标头文件变动时强制重编
ifeq ($(MODEL),reproduced)
EXTRA_DEPS := $(GEN_C_DIR)/weights_cnn1d.h $(GEN_C_DIR)/lgbm_model.h $(GEN_C_DIR)/golden_vectors.h
else
EXTRA_DEPS :=
endif

$(BUILD_DIR)/nilm_test: $(TEST_PIPE_C) $(CORE_SRCS) $(EXTRA_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(INCS) -o $@ $(TEST_PIPE_C) $(CORE_SRCS) $(LDLIBS)

$(BUILD_DIR)/nilm_large: $(MCU_DIR)/test/test_large.c $(CORE_SRCS) $(EXTRA_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(INCS) -o $@ $(MCU_DIR)/test/test_large.c $(CORE_SRCS) $(LDLIBS)

$(BUILD_DIR)/nilm_trace: demo_trace.c $(CORE_SRCS) $(EXTRA_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(INCS) -o $@ demo_trace.c $(CORE_SRCS) $(LDLIBS)

test-small: $(BUILD_DIR)/nilm_test
	@echo "=== [MODEL=$(MODEL)] 43 帧全链路+边界用例金标回归 (test_pipeline.c) ==="
	./$(BUILD_DIR)/nilm_test

test-large: $(BUILD_DIR)/nilm_large
	@echo "=== [MODEL=$(MODEL)] 1000 帧大规模 INT8 端到端精度评估 (test_large.c) ==="
	@(cd $(GOLDEN_DIR) && $(CURDIR)/$(BUILD_DIR)/nilm_large)

test: test-small test-large

trace: $(BUILD_DIR)/nilm_trace
	@echo "=== [MODEL=$(MODEL)] 单帧全流程逐环节解剖 (demo_trace.c) ==="
	./$(BUILD_DIR)/nilm_trace

size: $(CNN1D_C) $(LGBM_C) | $(BUILD_DIR)
	@echo "=== [MODEL=$(MODEL)] 各模块目标文件段大小（macOS/Linux size 估算，供与 Cortex-M4 Flash/RAM 对照） ==="
	@mkdir -p $(BUILD_DIR)/objs
	@for f in $(MCU_DIR)/app/nilm.c $(MCU_DIR)/signal/signal_proc.c $(MCU_DIR)/feature/feature_extract.c \
	          $(LGBM_C) $(LGBM_TBL_C) $(CNN1D_C) \
	          $(MCU_DIR)/nnom/src/nnom.c $(MCU_DIR)/nnom/src/backends/nnom_local.c; do \
	    base=$$(basename $$f .c); \
	    $(CC) $(CFLAGS) $(INCS) -c $$f -o $(BUILD_DIR)/objs/$${base}.o; \
	done
	@size $(BUILD_DIR)/objs/*.o

clean:
	rm -rf build
