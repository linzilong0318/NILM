# =============================================================================
#  NILM Edge MCU C Firmware — PC Simulation & ARM Cross-Compile Makefile
# -----------------------------------------------------------------------------
#  PC Simulation (macOS / Linux):
#    make MODEL=reproduced test   # Compile & verify PyTorch/LGBM exported C headers
#    make MODEL=original   test   # Compile & verify original author's baseline weights
#    make MODEL=reproduced trace  # Single-frame step-by-step MCU pipeline trace
#    make MODEL=reproduced size   # Object file Flash/SRAM footprint breakdown
# =============================================================================

MODEL     ?= reproduced
CC        ?= cc
CFLAGS    := -O2 -std=c99 -Wall -Wno-unused-function -DNNOM_PC_TEST
LDLIBS    := -lm

GEN_C_DIR := ../artifacts/mcu_export
BUILD_DIR := build/$(MODEL)
STAGE_DIR := $(BUILD_DIR)/staged

# C preprocessor searches the .c file's own directory before -I for #include "...".
# Staging cnn1d.c / lgbm.c / test_pipeline.c guarantees -I$(GEN_C_DIR) takes precedence.
ifeq ($(MODEL),reproduced)
    MODEL_INC    := -I$(GEN_C_DIR)
    LGBM_TBL_C   := $(GEN_C_DIR)/lgbm_model.c
    CNN1D_C      := $(STAGE_DIR)/cnn1d.c
    LGBM_C       := $(STAGE_DIR)/lgbm.c
    TEST_PIPE_C  := $(STAGE_DIR)/test_pipeline.c
    GOLDEN_DIR   := $(GEN_C_DIR)
    EXTRA_DEPS   := $(GEN_C_DIR)/weights_cnn1d.h $(GEN_C_DIR)/lgbm_model.h $(GEN_C_DIR)/golden_vectors.h
else
    MODEL_INC    := -Imodel -Itest
    LGBM_TBL_C   := model/lgbm_model.c
    CNN1D_C      := model/cnn1d.c
    LGBM_C       := model/lgbm.c
    TEST_PIPE_C  := test/test_pipeline.c
    GOLDEN_DIR   := test
    EXTRA_DEPS   :=
endif

INCS := $(MODEL_INC) \
        -Iconfig -Isignal -Ifeature -Imodel -Iapp \
        -Innom/inc -Innom/inc/layers -Innom/port

CORE_SRCS := \
    app/nilm.c \
    signal/signal_proc.c \
    feature/feature_extract.c \
    $(LGBM_C) \
    $(LGBM_TBL_C) \
    $(CNN1D_C) \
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

.PHONY: all test test-small test-large trace size clean

all: $(BUILD_DIR)/nilm_test $(BUILD_DIR)/nilm_large $(BUILD_DIR)/nilm_trace

$(BUILD_DIR) $(STAGE_DIR):
	@mkdir -p $@

$(STAGE_DIR)/cnn1d.c: model/cnn1d.c | $(STAGE_DIR)
	@cp $< $@

$(STAGE_DIR)/lgbm.c: model/lgbm.c | $(STAGE_DIR)
	@cp $< $@

$(STAGE_DIR)/test_pipeline.c: test/test_pipeline.c | $(STAGE_DIR)
	@cp $< $@

$(BUILD_DIR)/nilm_test: $(TEST_PIPE_C) $(CORE_SRCS) $(EXTRA_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(INCS) -o $@ $(TEST_PIPE_C) $(CORE_SRCS) $(LDLIBS)

$(BUILD_DIR)/nilm_large: test/test_large.c $(CORE_SRCS) $(EXTRA_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(INCS) -o $@ test/test_large.c $(CORE_SRCS) $(LDLIBS)

$(BUILD_DIR)/nilm_trace: test/demo_trace.c $(CORE_SRCS) $(EXTRA_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(INCS) -o $@ test/demo_trace.c $(CORE_SRCS) $(LDLIBS)

test-small: $(BUILD_DIR)/nilm_test
	@echo "=== [edge_mcu MODEL=$(MODEL)] 43-frame edge-case golden check ==="
	./$(BUILD_DIR)/nilm_test

test-large: $(BUILD_DIR)/nilm_large
	@echo "=== [edge_mcu MODEL=$(MODEL)] 1000-frame INT8 end-to-end accuracy ==="
	@(cd $(GOLDEN_DIR) && $(CURDIR)/$(BUILD_DIR)/nilm_large)

test: test-small test-large

trace: $(BUILD_DIR)/nilm_trace
	@echo "=== [edge_mcu MODEL=$(MODEL)] Single-frame trace ==="
	./$(BUILD_DIR)/nilm_trace

size: $(CNN1D_C) $(LGBM_C) | $(BUILD_DIR)
	@mkdir -p $(BUILD_DIR)/objs
	@for f in app/nilm.c signal/signal_proc.c feature/feature_extract.c \
	          $(LGBM_C) $(LGBM_TBL_C) $(CNN1D_C) \
	          nnom/src/nnom.c nnom/src/backends/nnom_local.c; do \
	    base=$$(basename $$f .c); \
	    $(CC) $(CFLAGS) $(INCS) -c $$f -o $(BUILD_DIR)/objs/$${base}.o; \
	done
	@size $(BUILD_DIR)/objs/*.o

clean:
	rm -rf build
