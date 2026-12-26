@echo off
rem ============================================================
rem  Large scale golden evaluation (1000 frames, int8 quantized).
rem  Requires golden_large.bin produced by:
rem    conda run -n ml_env python nilm_mcu/tools/gen_golden_large_base.py
rem    conda run -n tf2   python nilm_mcu/tools/gen_golden_large_bin.py
rem ============================================================
setlocal
cd /d "%~dp0"

set CFLAGS=-O2 -std=c99 -Wall -DNNOM_PC_TEST
set INC=-I../config -I../signal -I../feature -I../model -I../app -I../nnom/inc -I../nnom/inc/layers -I../nnom/port -I.

gcc %CFLAGS% %INC% -o nilm_large.exe test_large.c ^
    ../app/nilm.c ^
    ../signal/signal_proc.c ^
    ../feature/feature_extract.c ^
    ../model/lgbm.c ../model/lgbm_model.c ../model/cnn1d.c ^
    ../nnom/src/nnom.c ../nnom/src/nnom_layers.c ../nnom/src/nnom_tensor.c ^
    ../nnom/src/layers/nnom_activation.c ../nnom/src/layers/nnom_baselayer.c ^
    ../nnom/src/layers/nnom_conv2d.c ../nnom/src/layers/nnom_dense.c ^
    ../nnom/src/layers/nnom_global_pool.c ../nnom/src/layers/nnom_input.c ^
    ../nnom/src/layers/nnom_maxpool.c ../nnom/src/layers/nnom_output.c ^
    ../nnom/src/layers/nnom_softmax.c ../nnom/src/backends/nnom_local.c ^
    -lm

if errorlevel 1 (
    echo [FAIL] build failed
    exit /b 1
)

nilm_large.exe
