"""
Feature preparation shared by all models.

Responsibilities:
- Resolve which feature columns are present in the data.
- Impute missing values (median per column across training data).
- Scale features for models that require it (LSTM).
- Build sequence windows for LSTM.

No target leakage: targets (soh_pct, rul_cycles) are never included in X.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

_CONFIG_PATH = Path("ml/configs/model.yaml")


def load_model_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load model configuration YAML."""
    path = Path(config_path or _CONFIG_PATH)
    if not path.exists():
        logger.warning("Model config not found at %s — using defaults", path)
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def resolve_feature_columns(df: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Return the list of feature columns present in *df*.

    Parameters
    ----------
    df:
        Feature DataFrame.
    config:
        Model config dict (from ``model.yaml``).

    Returns
    -------
    list[str]
        Columns in ``feature_columns`` + any present ``optional_feature_columns``.
    """
    required = config.get("feature_columns", [])
    optional = config.get("optional_feature_columns", [])
    present_required = [c for c in required if c in df.columns]
    present_optional = [c for c in optional if c in df.columns]
    all_cols = present_required + present_optional

    missing_required = [c for c in required if c not in df.columns]
    if missing_required:
        logger.debug("Required feature columns missing from data: %s", missing_required)

    logger.info(
        "Feature columns: %d required + %d optional = %d total",
        len(present_required),
        len(present_optional),
        len(all_cols),
    )
    return all_cols


@dataclass
class FeaturePreprocessor:
    """Fit-transform feature imputation and optional scaling.

    Parameters
    ----------
    feature_cols:
        Columns used as model inputs.
    scale:
        If True, apply StandardScaler (needed for LSTM; not for tree models).
    """

    feature_cols: list[str]
    scale: bool = False
    _medians: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _scaler: StandardScaler | None = field(default=None, init=False, repr=False)

    def fit(self, df: pd.DataFrame) -> "FeaturePreprocessor":
        """Compute median values on the training DataFrame.

        Parameters
        ----------
        df:
            Training data. Must contain ``feature_cols``.
        """
        for col in self.feature_cols:
            if col in df.columns:
                median = float(df[col].median())
                self._medians[col] = median if not np.isnan(median) else 0.0
            else:
                self._medians[col] = 0.0
                logger.warning("Column %s missing during fit — imputing 0.0", col)

        X = self._extract(df)
        if self.scale:
            self._scaler = StandardScaler()
            self._scaler.fit(X)

        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Impute and optionally scale features.

        Parameters
        ----------
        df:
            DataFrame to transform.

        Returns
        -------
        np.ndarray
            Shape (n_samples, n_features).
        """
        X = self._extract(df)
        if self.scale and self._scaler is not None:
            X = self._scaler.transform(X)
        return X

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit then transform."""
        self.fit(df)
        return self.transform(df)

    def inverse_scale(self, X: np.ndarray) -> np.ndarray:
        """Reverse StandardScaler on feature array (used for LSTM debugging)."""
        if self._scaler is not None:
            return self._scaler.inverse_transform(X)
        return X

    def _extract(self, df: pd.DataFrame) -> np.ndarray:
        rows = []
        for col in self.feature_cols:
            if col in df.columns:
                vals = df[col].fillna(self._medians.get(col, 0.0)).to_numpy(dtype=np.float64)
            else:
                vals = np.full(len(df), self._medians.get(col, 0.0), dtype=np.float64)
            rows.append(vals)
        return np.column_stack(rows) if rows else np.empty((len(df), 0))

    @property
    def n_features(self) -> int:
        return len(self.feature_cols)


# ── Sequence builder for LSTM ─────────────────────────────────────────────────


def build_sequences(
    X: np.ndarray,
    y: np.ndarray,
    cell_ids: np.ndarray,
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sliding-window sequences per cell for LSTM.

    Windows never cross cell boundaries. Each sequence predicts the
    SOH/RUL at the **last cycle** in the window.

    Parameters
    ----------
    X:
        Feature matrix, shape (n_cycles, n_features).
    y:
        Target array, shape (n_cycles,).
    cell_ids:
        Array of cell identifiers, shape (n_cycles,).
    sequence_length:
        Number of consecutive cycles per sequence (window size).

    Returns
    -------
    X_seq : np.ndarray, shape (n_sequences, sequence_length, n_features)
    y_seq : np.ndarray, shape (n_sequences,)
    seq_cell_ids : np.ndarray, shape (n_sequences,) — cell of the last cycle
    """
    X_seqs, y_seqs, id_seqs = [], [], []

    unique_cells = np.unique(cell_ids)
    for cell in unique_cells:
        mask = cell_ids == cell
        X_cell = X[mask]
        y_cell = y[mask]
        n = len(X_cell)
        if n < sequence_length:
            logger.debug(
                "Cell %s has %d cycles < sequence_length %d — skipping",
                cell, n, sequence_length,
            )
            continue
        for start in range(n - sequence_length + 1):
            end = start + sequence_length
            if np.isnan(y_cell[end - 1]):
                continue  # skip censored targets
            X_seqs.append(X_cell[start:end])
            y_seqs.append(y_cell[end - 1])
            id_seqs.append(cell)

    if not X_seqs:
        return (
            np.empty((0, sequence_length, X.shape[1]), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=object),
        )

    return (
        np.array(X_seqs, dtype=np.float32),
        np.array(y_seqs, dtype=np.float32),
        np.array(id_seqs),
    )
