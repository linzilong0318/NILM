# 本地验证用 Makefile（Windows + MinGW gcc）
# Linux 下可用: make APP=nilm_app
CC ?= gcc
CFLAGS ?= -std=c99 -O2 -Wall -Wextra -finput-charset=UTF-8 -fexec-charset=UTF-8
INC = -Iinclude -Isrc
SRC = src/nilm.c src/nilm_preprocess.c src/nilm_detect.c \
      src/nilm_recognize.c src/nilm_templates.c src/nilm_util.c

APP ?= nilm_app.exe

all: $(APP)

$(APP): $(SRC) app/main.c
	$(CC) $(CFLAGS) $(INC) $(SRC) app/main.c -lm -o $(APP)

clean:
	-del /Q $(APP) 2>NUL
