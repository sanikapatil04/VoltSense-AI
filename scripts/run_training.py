"""
Run the full VoltSense AI training pipeline.
Equivalent to: python -m ml.src.models.cli train --no-mlflow --no-shap --no-onnx
But run as a script to avoid module-runner sys.path issues.
"""

import sys
import logging
from pathlib import Path

# Ensure repo root is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

import yaml
from ml.src.models.train import run_full_training

config_path = Path("ml/configs/model.yaml")
with open(config_path) as f:
    config = yaml.safe_load(f)

print("\n" + "=" * 60)
print("VoltSense AI — Training Pipeline")
print("=" * 60)
print("Dataset       : NASA PCoE B0005, B0006, B0007, B0018")
print("Validation    : Leave-One-Cell-Out (LOCO)")
print("Models        : Persistence, Linear Extrapolation, GradientBoosting")
print("Targets       : SOH (all cells), RUL (cells reaching EOL only)")
print("=" * 60 + "\n")

results = run_full_training(
    config=config,
    enable_mlflow=False,
    enable_shap=False,
    enable_onnx=False,
)

print("\n✓ Training complete.")
print("Model artifacts saved to: ml/models/saved/")
