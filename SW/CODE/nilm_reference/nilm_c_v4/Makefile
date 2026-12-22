# 本地验证用 Makefile（Windows + MinGW gcc）
CC ?= gcc
CFLAGS ?= -std=c99 -Os -Wall -Wextra -finput-charset=UTF-8 -fexec-charset=UTF-8
INC = -Iinclude -Isrc -Ithird_party/nnom/inc -Ithird_party/nnom/port

# NNoM int8 推理核（LGBM-only 版本不再链接 CNN/NNoM；如需 CNN 融合可恢复）
NNOM_SRC =

SRC = src/nilm.c src/nilm_signal.c src/nilm_features.c \
      src/nilm_lgbm.c src/nilm_util.c \
      src/lgbm_data.c $(NNOM_SRC)

APP ?= nilm_app_v4.exe

all: $(APP)

$(APP): $(SRC) app/main.c
	$(CC) $(CFLAGS) $(INC) $(SRC) app/main.c -lm -o $(APP)

clean:
	-del /Q $(APP) 2>NUL
