# =============================================================================
#  Route B Edge MCU Firmware — Zero-malloc Static-Union C99 (N32G455CEQ7)
#  Integrated from liuzhuo_feature/nilm_algo for cross-platform host build & SIL
# =============================================================================
#  Usage:
#    make all        Build build/nilm_cli, build/test_nilm, build/libnilm.a
#    make test       Run all 32 C99 unit tests (including sizeof static RAM asserts)
#    make footprint  Build minimal firmware binary & inspect Flash/RAM footprint
#    make clean      Remove build/

CC      ?= cc
CFLAGS  ?= -std=c99 -Os -Wall -Wextra -Werror -pedantic -ffunction-sections -fdata-sections -Iinclude
LDLIBS  ?= -lm

BUILD_DIR := build
OBJ_DIR   := $(BUILD_DIR)/obj

UNAME_S := $(shell uname -s 2>/dev/null || echo Unknown)
ifeq ($(OS),Windows_NT)
EXE := .exe
LDFLAGS ?= -Wl,--gc-sections
MKDIR_OBJ = @if not exist "$(subst /,\,$(OBJ_DIR))" mkdir "$(subst /,\,$(OBJ_DIR))"
MKDIR_BLD = @if not exist "$(subst /,\,$(BUILD_DIR))" mkdir "$(subst /,\,$(BUILD_DIR))"
CLEAN_CMD = @if exist "$(BUILD_DIR)" rmdir /s /q "$(BUILD_DIR)"
RUN_TEST = $(subst /,\,$(TEST_BIN))
else ifeq ($(UNAME_S),Darwin)
EXE :=
LDFLAGS ?= -Wl,-dead_strip
MKDIR_OBJ = @mkdir -p "$(OBJ_DIR)"
MKDIR_BLD = @mkdir -p "$(BUILD_DIR)"
CLEAN_CMD = @rm -rf "$(BUILD_DIR)"
RUN_TEST = ./$(TEST_BIN)
else
EXE :=
LDFLAGS ?= -Wl,--gc-sections
MKDIR_OBJ = @mkdir -p "$(OBJ_DIR)"
MKDIR_BLD = @mkdir -p "$(BUILD_DIR)"
CLEAN_CMD = @rm -rf "$(BUILD_DIR)"
RUN_TEST = ./$(TEST_BIN)
endif
LIB_SRCS  := src/nilm_context.c src/nilm_features.c src/nilm_knn.c src/nilm_events.c src/nilm_model_data.c
CLI_SRC   := src/nilm_cli.c
TEST_SRC  := tests/test_nilm.c
FP_SRC    := tests/footprint_main.c

LIB_OBJS  := $(patsubst src/%.c,$(OBJ_DIR)/%.o,$(LIB_SRCS))
CLI_OBJS  := $(OBJ_DIR)/nilm_cli.o
TEST_OBJS := $(OBJ_DIR)/test_nilm.o
FP_OBJS   := $(OBJ_DIR)/footprint_main.o
CLI_BIN   := $(BUILD_DIR)/nilm_cli$(EXE)
TEST_BIN  := $(BUILD_DIR)/test_nilm$(EXE)
FP_BIN    := $(BUILD_DIR)/footprint$(EXE)
LIB_BIN   := $(BUILD_DIR)/libnilm.a

.PHONY: all cli test footprint size clean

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

footprint: $(FP_BIN)

size: $(FP_BIN) $(CLI_BIN)
	@echo "=== Minimal Firmware Binary Size ==="
	size $(FP_BIN)
	@echo "=== Static Context Footprint Report ==="
	./$(CLI_BIN) footprint

clean:
	$(CLEAN_CMD)
