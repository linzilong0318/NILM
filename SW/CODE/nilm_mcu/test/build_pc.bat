@echo off
rem ============================================================
rem  PC golden-vector self test (MinGW gcc).
rem  Only for cross-checking against the Python reference.
rem  Usage: double click or run from cmd (gcc must be in PATH).
rem ============================================================
setlocal
cd /d "%~dp0"

set CFLAGS=-O2 -std=c99 -Wall -DNNOM_PC_TEST
set INC=-I../config -I../signal -I../feature -I../model -I../app -I../nnom/inc -I../nnom/inc/layers -I../nnom/port -I.

gcc %CFLAGS% %INC% -o nilm_test.exe test_pipeline.c ^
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

nilm_test.exe
