"""Pytest session bootstrap (prevents macOS dual-libomp thread-pool crash)."""
from __future__ import annotations

import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
