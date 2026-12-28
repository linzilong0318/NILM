# 工程化边端 C 算法库 / CLI / 单元测试 / 静态资源占用 构建
# 用法（在 firmware 目录）：
#   mingw32-make all         # 构建 build/nilm_cli.exe、build/test_nilm.exe、build/libnilm.a
#   mingw32-make test        # 运行单元测试
#   mingw32-make footprint   # 构建最小固件镜像并测量 text/rodata/data/bss（RAM 100kB / Flash 400kB 约束）
#   mingw32-make sil         # 运行完整 SIL 测试（PYTHON 可覆盖）
#   mingw32-make clean

CC      := gcc
# 资源受限边端默认 -Os（体积优先）；严格告警为错误
CFLAGS  ?= -std=c99 -Os -Wall -Wextra -Werror -pedantic -ffunction-sections -fdata-sections -Iinclude
LDLIBS  ?= -lm
LDFLAGS ?= -Wl,--gc-sections
PYTHON  ?= python

ifeq ($(OS),Windows_NT)
EXE := .exe
MKDIR_OBJ = @if not exist "$(subst /,\,$(OBJ_DIR))" mkdir "$(subst /,\,$(OBJ_DIR))"
MKDIR_BLD = @if not exist "$(subst /,\,$(BUILD_DIR))" mkdir "$(subst /,\,$(BUILD_DIR))"
CLEAN_CMD = @if exist "$(BUILD_DIR)" rmdir /s /q "$(BUILD_DIR)"
RUN_TEST = $(subst /,\,$(TEST_BIN))
else
EXE :=
MKDIR_OBJ := @mkdir -p "$(OBJ_DIR)"
MKDIR_BLD := @mkdir -p "$(BUILD_DIR)"
CLEAN_CMD := @rm -rf "$(BUILD_DIR)"
RUN_TEST := ./$(TEST_BIN)
endif

BUILD_DIR := build
OBJ_DIR := $(BUILD_DIR)/obj
LIB_SRCS := src/nilm_context.c src/nilm_features.c src/nilm_knn.c src/nilm_events.c src/nilm_model_data.c
CLI_SRC  := src/nilm_cli.c
TEST_SRC := tests/test_nilm.c
FP_SRC   := tests/footprint_main.c

LIB_OBJS  := $(patsubst src/%.c,$(OBJ_DIR)/%.o,$(LIB_SRCS))
CLI_OBJS  := $(OBJ_DIR)/nilm_cli.o
TEST_OBJS := $(OBJ_DIR)/test_nilm.o
FP_OBJS   := $(OBJ_DIR)/footprint_main.o
CLI_BIN   := $(BUILD_DIR)/nilm_cli$(EXE)
TEST_BIN  := $(BUILD_DIR)/test_nilm$(EXE)
FP_BIN    := $(BUILD_DIR)/footprint$(EXE)
LIB_BIN   := $(BUILD_DIR)/libnilm.a

.PHONY: all cli test run-test footprint sil clean

all: $(CLI_BIN) $(TEST_BIN) $(LIB_BIN)

$(OBJ_DIR)/%.o: src/%.c
	$(MKDIR_OBJ)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/test_nilm.o: tests/test_nilm.c
	$(MKDIR_OBJ)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/footprint_main.o: tests/footprint_main.c
	$(MKDIR_OBJ)
	$(CC) $(CFLAGS) -c $< -o $@

$(LIB_BIN): $(LIB_OBJS)
	$(MKDIR_BLD)
	ar rcs $@ $(LIB_OBJS)

$(CLI_BIN): $(LIB_OBJS) $(CLI_OBJS)
	$(MKDIR_BLD)
	$(CC) $(CFLAGS) $(LDFLAGS) $(LIB_OBJS) $(CLI_OBJS) -o $@ $(LDLIBS)

$(TEST_BIN): $(LIB_OBJS) $(TEST_OBJS)
	$(MKDIR_BLD)
	$(CC) $(CFLAGS) $(LDFLAGS) $(LIB_OBJS) $(TEST_OBJS) -o $@ $(LDLIBS)

$(FP_BIN): $(LIB_OBJS) $(FP_OBJS)
	$(MKDIR_BLD)
	$(CC) $(CFLAGS) $(LDFLAGS) $(LIB_OBJS) $(FP_OBJS) -o $@ $(LDLIBS)

cli: $(CLI_BIN)

test: $(TEST_BIN)
	$(RUN_TEST)

run-test: test

footprint: $(FP_BIN)

sil: all
	$(PYTHON) tests/run_sil.py

clean:
	$(CLEAN_CMD)
