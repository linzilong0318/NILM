"""NILM — PyTorch & LightGBM Non-Intrusive Load Monitoring Package."""
from __future__ import annotations

import os
import sys

# On macOS, PyTorch and scikit-learn/LightGBM bundle separate copies of libomp.dylib.
# Defaulting OMP_NUM_THREADS=1 prevents duplicate OpenMP thread-pool crashes when both
# libraries execute inside the same Python process (e.g. ensemble eval, FastAPI, pytest).
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

__version__ = "0.1.0"
