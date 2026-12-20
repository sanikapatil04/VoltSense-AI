"""
Inject training-time feature medians into already-trained model artifacts.

Why this exists
---------------
``train_gb_soh`` / ``train_gb_rul`` now persist ``FeaturePreprocessor`` medians
on the ``BatteryGBRegressor`` (``model.feature_medians``) so inference imputes
exactly the values seen at training time.  Artifacts trained *before* that
change lack the attribute.

This script recomputes those medians deterministically from
``data/processed/cycle_features.parquet`` — the same DataFrame and row
selection the training pipeline used — and attaches them to the pickled
model.  No model is refit; only metadata is added.

Row selection (must mirror ``ml/src/models/train.py``):
  - gb_soh : ``df.dropna(subset=["soh_pct"])``
  - gb_rul : ``df[~df["is_censored"].astype(bool)]``  (labelled cells only)

Usage:
    python scripts/inject_model_medians.py
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

MODEL_DIR = REPO_ROOT / "ml" / "models" / "saved"
FEATURES_PATH = REPO_ROOT / "data" / "processed" / "cycle_features.parquet"


def _medians_for(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, float]:
    """Replicate FeaturePreprocessor.fit() median computation exactly."""
    medians: dict[str, float] = {}
    for col in feature_cols:
        if col in df.columns:
            med = float(df[col].median())
            medians[col] = med if not np.isnan(med) else 0.0
        else:
            medians[col] = 0.0
    return medians


def main() -> None:
    if not FEATURES_PATH.exists():
        raise SystemExit(f"Processed features not found: {FEATURES_PATH}")

    df = pd.read_parquet(FEATURES_PATH)
    soh_df = df.dropna(subset=["soh_pct"]).copy()
    rul_df = df[~df["is_censored"].astype(bool)].copy()
    print(f"cycle_features rows: {len(df)} | soh-fit rows: {len(soh_df)} | rul-fit rows: {len(rul_df)}")

    for name, fit_df in [("gb_soh.pkl", soh_df), ("gb_rul.pkl", rul_df)]:
        path = MODEL_DIR / name
        if not path.exists():
            print(f"SKIP {name}: not found")
            continue
        with open(path, "rb") as f:
            model = pickle.load(f)
        feature_cols = list(getattr(model, "feature_cols", []) or [])
        if not feature_cols:
            print(f"SKIP {name}: model has no feature_cols")
            continue
        model.feature_medians = _medians_for(fit_df, feature_cols)
        with open(path, "wb") as f:
            pickle.dump(model, f)
        print(f"OK   {name}: persisted {len(model.feature_medians)} training medians "
              f"(cells: {sorted(fit_df['cell_id'].unique())})")


if __name__ == "__main__":
    main()
