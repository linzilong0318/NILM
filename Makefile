# =============================================================================
#  NILM (PyTorch + LightGBM + FastAPI) — Standard ML Development Makefile
# =============================================================================

VENV   := .venv
PYTHON := OMP_NUM_THREADS=1 $(VENV)/bin/python
PYTEST := OMP_NUM_THREADS=1 $(VENV)/bin/pytest
UV     ?= uv

.PHONY: help setup test eda select train-lgbm train-cnn1d eval multiload cloud-all serve mcu-export mcu-trace mcu-orig mcu-size jiaxing-openset jiaxing-events jiaxing-disagg jiaxing-all mcu-static-test mcu-static-size mcu-static-sil all clean

help:
	@echo "NILM — PyTorch & LightGBM Cloud ML Pipeline (+ Cortex-M4 MCU Export Bridge)"
	@echo ""
	@echo "Setup & Tests:"
	@echo "  make setup       Create .venv with uv and install package in editable mode"
	@echo "  make test        Run pytest unit test suite (features, PyTorch models, FastAPI, MCU export)"
	@echo ""
	@echo "Cloud ML Mainline (Python + PyTorch + LightGBM + FastAPI):"
	@echo "  make eda         1. Dataset EDA & int16 truncation / formula parity audit"
	@echo "  make select      2. 52 -> 15 three-stage feature selection experiment"
	@echo "  make train-lgbm  3. Train LightGBM (temporal block split vs random split)"
	@echo "  make train-cnn1d 4. Train PyTorch NILMCNN1D (temporal + random splits)"
	@echo "  make eval        5. Evaluate LightGBM vs PyTorch CNN1D vs Fusion Ensemble"
	@echo "  make multiload   6. Multi-load differential LGBM + PyTorch CNN2D CV & cloud benchmark"
	@echo "  make cloud-all   Run steps 1-6 end-to-end (pure Python/PyTorch cloud workflow)"
	@echo "  make serve       Start FastAPI inference server at http://127.0.0.1:8000"
	@echo ""
	@echo "Edge / MCU Deployment Bridge (Route A: NNoM INT8 CNN + LightGBM):"
	@echo "  make mcu-export  Export PyTorch CNN1D & LightGBM -> C headers & verify in edge_mcu/"
	@echo "  make mcu-trace   Run single-frame step-by-step MCU C trace demo"
	@echo "  make mcu-orig    Run original author's baseline C weights for comparison"
	@echo "  make mcu-size    Inspect compiled C object Flash/RAM footprint"
	@echo ""
	@echo "JiaXing Integrated Track (Route B: Open-Set Guard, 3-Path Events, FISTA Disagg, Static C99):"
	@echo "  make jiaxing-openset  Compare Group-CV, 58-clip Dual-Domain Open-Set Guard & 2-Shot Enrollment"
	@echo "  make jiaxing-events   Benchmark 3-path Vote2/Vote3 event fusion on PM_1127_A/B"
	@echo "  make jiaxing-disagg   Event-driven energy accounting + 4-method FISTA disaggregation"
	@echo "  make jiaxing-all      Run all 3 JiaXing algorithm experiments"
	@echo "  make mcu-static-test  Compile & run 32 C99 unit tests in edge_mcu_static/"
	@echo "  make mcu-static-size  Inspect static-union g_nilm_ctx RAM/Flash footprint"
	@echo "  make mcu-static-sil   Run Python <-> C99 SIL parity check on 58 real float64 clips"
	@echo ""
	@echo "  make all         Run pytest + cloud-all + jiaxing-all + mcu-export + mcu-static-sil"
	@echo "  make clean       Remove artifacts/, edge_mcu/build/, and edge_mcu_static/build/"

setup:
	$(UV) venv --python 3.12 $(VENV)
	$(UV) pip install --python $(PYTHON) -e ".[dev]"

test:
	$(PYTEST)

eda:
	$(PYTHON) scripts/eda.py

select:
	$(PYTHON) scripts/select_features.py

train-lgbm:
	$(PYTHON) scripts/train_lgbm.py

train-cnn1d:
	$(PYTHON) scripts/train_cnn1d.py

eval:
	$(PYTHON) scripts/evaluate_ensemble.py

multiload:
	$(PYTHON) scripts/train_multiload.py

cloud-all: eda select train-lgbm train-cnn1d eval multiload

serve:
	$(VENV)/bin/uvicorn nilm.serving.api:app --host 0.0.0.0 --port 8000 --reload

mcu-export:
	$(PYTHON) scripts/export_mcu.py

mcu-trace:
	$(MAKE) -C edge_mcu MODEL=reproduced trace

mcu-orig:
	$(MAKE) -C edge_mcu MODEL=original test

mcu-size:
	$(MAKE) -C edge_mcu MODEL=reproduced size

jiaxing-openset:
	$(PYTHON) scripts/exp_jiaxing_openset.py

jiaxing-events:
	$(PYTHON) scripts/exp_jiaxing_events.py

jiaxing-disagg:
	$(PYTHON) scripts/exp_jiaxing_disagg.py

jiaxing-all: jiaxing-openset jiaxing-events jiaxing-disagg

mcu-static-test:
	$(MAKE) -C edge_mcu_static test

mcu-static-size:
	$(MAKE) -C edge_mcu_static size

mcu-static-sil:
	$(PYTHON) scripts/verify_c_static_sil.py

all: test cloud-all jiaxing-all mcu-export mcu-static-sil

clean:
	rm -rf artifacts
	$(MAKE) -C edge_mcu clean
	$(MAKE) -C edge_mcu_static clean
