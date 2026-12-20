"""
Root conftest.py — ensures the repo root is on sys.path for all tests.
"""

import sys
from pathlib import Path

# Ensure imports like `ml.src.data.soh_rul` work from any test directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
