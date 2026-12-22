# 本地验证用 Makefile（Windows + MinGW gcc）
CC ?= gcc
CFLAGS ?= -std=c99 -O2 -Wall -Wextra -finput-charset=UTF-8 -fexec-charset=UTF-8
INC = -Iinclude -Isrc -Ithird_party/nnom/inc -Ithird_party/nnom/port

# NNoM int8 推理核（函数级裁剪：仅编译本模型用到的层与 q7 后端函数）
NNOM_SRC = third_party/nnom/src/nnom.c \
           third_party/nnom/src/nnom_layers.c \
           third_party/nnom/src/nnom_tensor.c \
           third_party/nnom/src/backends/nnom_local.c \
           third_party/nnom/src/layers/nnom_baselayer.c \
           third_party/nnom/src/layers/nnom_input.c \
           third_party/nnom/src/layers/nnom_output.c \
           third_party/nnom/src/layers/nnom_conv2d.c \
           third_party/nnom/src/layers/nnom_activation.c \
           third_party/nnom/src/layers/nnom_maxpool.c \
           third_party/nnom/src/layers/nnom_avgpool.c \
           third_party/nnom/src/layers/nnom_dense.c \
           third_party/nnom/src/layers/nnom_softmax.c \
           third_party/nnom/src/layers/nnom_flatten.c

SRC = src/nilm.c src/nilm_signal.c src/nilm_features.c \
      src/nilm_lgbm.c src/nilm_cnn.c src/nilm_util.c \
      src/lgbm_data.c $(NNOM_SRC)

APP ?= nilm_app_v3.exe

all: $(APP)

$(APP): $(SRC) app/main.c
	$(CC) $(CFLAGS) $(INC) $(SRC) app/main.c -lm -o $(APP)

clean:
	-del /Q $(APP) 2>NUL
