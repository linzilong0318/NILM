# =============================================================================
#  NILM (PyTorch + LightGBM + FastAPI) — Standard ML Development Makefile
# =============================================================================

VENV   := .venv
PYTHON := OMP_NUM_THREADS=1 $(VENV)/bin/python
PYTEST := OMP_NUM_THREADS=1 $(VENV)/bin/pytest
UV     ?= uv

.PHONY: help setup test eda select train-lgbm train-cnn1d eval multiload cloud-all serve mcu-export mcu-trace mcu-orig mcu-size all clean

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
	@echo "Edge / MCU Deployment Bridge (Optional Learning Track):"
	@echo "  make mcu-export  Export PyTorch CNN1D & LightGBM -> C headers & verify in edge_mcu/"
	@echo "  make mcu-trace   Run single-frame step-by-step MCU C trace demo"
	@echo "  make mcu-orig    Run original author's baseline C weights for comparison"
	@echo "  make mcu-size    Inspect compiled C object Flash/RAM footprint"
	@echo ""
	@echo "  make all         Run pytest + cloud-all + mcu-export + mcu-trace"
	@echo "  make clean       Remove artifacts/ and edge_mcu/build/"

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

all: test cloud-all mcu-export mcu-trace

clean:
	rm -rf artifacts
	$(MAKE) -C edge_mcu clean
