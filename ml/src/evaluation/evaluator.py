"""
Leave-One-Cell-Out evaluation engine.

Orchestrates:
1. LOCO split generation (from existing validation_splits.py).
2. Per-fold model training + prediction.
3. Metric computation.
4. Plot generation.
5. MLflow logging (optional).

Each model type provides a train_fn and predict_fn so the evaluator
stays model-agnostic.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ml.src.evaluation.metrics import (
    FoldResult,
    ModelEvalResult,
    aggregate_results,
    compute_fold_result,
)
from ml.src.evaluation.validation_splits import (
    check_no_cell_leakage,
    leave_one_cell_out,
)
from ml.src.models.feature_prep import FeaturePreprocessor, resolve_feature_columns

logger = logging.getLogger(__name__)


# ── Type aliases ──────────────────────────────────────────────────────────────

TrainFn = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Any]
PredictFn = Callable[[Any, np.ndarray], np.ndarray]


# ── LOCO evaluator ────────────────────────────────────────────────────────────


def run_loco_evaluation(
    df: pd.DataFrame,
    model_name: str,
    target: str,
    train_fn: TrainFn,
    predict_fn: PredictFn,
    config: dict[str, Any],
    mlflow_run=None,
) -> ModelEvalResult:
    """Run Leave-One-Cell-Out evaluation for one model.

    Parameters
    ----------
    df:
        Processed feature DataFrame with SOH/RUL labels.
    model_name:
        Human-readable identifier (e.g. "xgboost_soh").
    target:
        ``"soh_pct"`` or ``"rul_cycles"``.
    train_fn:
        Callable ``(X_train, y_train, X_val, y_val) -> model``.
        Must accept val arrays (may be ignored internally).
    predict_fn:
        Callable ``(model, X_test) -> np.ndarray``.
    config:
        Model config dict.
    mlflow_run:
        Active MLflow run (or None).

    Returns
    -------
    ModelEvalResult
        Aggregated metrics across all LOCO folds.
    """
    target_col = target  # e.g. "soh_pct"
    target_label = "soh" if "soh" in target else "rul"

    # Resolve feature columns
    feature_cols = resolve_feature_columns(df, config)
    if not feature_cols:
        raise ValueError("No feature columns found in DataFrame matching config.")

    # Drop rows where target is NaN (censored for RUL)
    valid_df = df.dropna(subset=[target_col]).copy()
    if len(valid_df) == 0:
        raise ValueError(f"No valid rows with non-NaN target '{target_col}'.")

    logger.info(
        "LOCO evaluation: model=%s, target=%s, rows=%d, cells=%s",
        model_name, target_col, len(valid_df),
        sorted(valid_df["cell_id"].unique()),
    )

    splits = leave_one_cell_out(valid_df, cell_col="cell_id")
    fold_results: list[FoldResult] = []

    for split in splits:
        # Leakage check — raises AssertionError if violated
        check_no_cell_leakage(valid_df, split, cell_col="cell_id")

        train_df = valid_df.iloc[split.train_indices].copy()
        test_df = valid_df.iloc[split.test_indices].copy()

        # Fit preprocessor on training data only
        preprocessor = FeaturePreprocessor(feature_cols=feature_cols, scale=False)
        X_train = preprocessor.fit_transform(train_df)
        y_train = train_df[target_col].to_numpy(dtype=np.float64)

        X_test = preprocessor.transform(test_df)
        y_test = test_df[target_col].to_numpy(dtype=np.float64)

        # Use a small internal validation split (10% of training cycles, by cell)
        # to allow early stopping — still cell-wise (all cycles from same val cell)
        X_val, y_val = _make_internal_val(train_df, preprocessor, target_col, feature_cols)

        # Train
        model = train_fn(X_train, y_train, X_val, y_val)

        # Predict
        y_pred = predict_fn(model, X_test)

        # Metrics
        cycle_indices = test_df["cycle_index"].to_numpy()
        fold_res = compute_fold_result(
            model_name=model_name,
            target=target_label,
            fold=split.fold,
            test_cell_id=split.test_cell_id,
            y_true=y_test,
            y_pred=y_pred,
            cycle_indices=cycle_indices,
            min_denominator=config.get("evaluation", {}).get("mape_min_denominator", 1.0),
        )
        fold_results.append(fold_res)
        logger.info(
            "  Fold %d  test_cell=%s  MAE=%.4f  RMSE=%.4f  MAPE=%.2f%%",
            split.fold, split.test_cell_id,
            fold_res.mae_val, fold_res.rmse_val, fold_res.mape_val,
        )

    result = aggregate_results(fold_results)
    logger.info(
        "LOCO summary: %s  mean_MAE=%.4f±%.4f  mean_RMSE=%.4f±%.4f",
        model_name, result.mean_mae, result.std_mae,
        result.mean_rmse, result.std_rmse,
    )
    return result


def _make_internal_val(
    train_df: pd.DataFrame,
    preprocessor: FeaturePreprocessor,
    target_col: str,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Pick one training cell as a held-out validation set for early stopping.

    Uses the last cell alphabetically (arbitrary but deterministic).
    Returns empty arrays if only one training cell is available.
    """
    cells = sorted(train_df["cell_id"].unique())
    if len(cells) < 2:
        X_empty = np.empty((0, len(feature_cols)))
        y_empty = np.empty(0)
        return X_empty, y_empty

    val_cell = cells[-1]  # deterministic
    val_df = train_df[train_df["cell_id"] == val_cell]
    X_val = preprocessor.transform(val_df)
    y_val = val_df[target_col].to_numpy(dtype=np.float64)
    return X_val, y_val


# ── LSTM LOCO evaluation ──────────────────────────────────────────────────────


def run_lstm_loco_evaluation(
    df: pd.DataFrame,
    model_name: str,
    target: str,
    config: dict[str, Any],
    mlflow_run=None,
) -> ModelEvalResult:
    """LOCO evaluation for the LSTM model using sequence data.

    Handles the sequence building inside each fold so sequences never
    cross cell boundaries.
    """
    from ml.src.models.feature_prep import build_sequences  # noqa: PLC0415
    from ml.src.models.lstm_model import BatteryLSTMRegressor  # noqa: PLC0415

    target_col = target
    target_label = "soh" if "soh" in target else "rul"
    lstm_cfg = config.get("lstm", {})
    seq_len = lstm_cfg.get("sequence_length", 30)

    feature_cols = resolve_feature_columns(df, config)
    if not feature_cols:
        raise ValueError("No feature columns found.")

    valid_df = df.dropna(subset=[target_col]).copy()
    splits = leave_one_cell_out(valid_df, cell_col="cell_id")
    fold_results: list[FoldResult] = []

    for split in splits:
        check_no_cell_leakage(valid_df, split, cell_col="cell_id")

        train_df = valid_df.iloc[split.train_indices].copy()
        test_df = valid_df.iloc[split.test_indices].copy()

        # Fit preprocessor (with scaling for LSTM)
        preprocessor = FeaturePreprocessor(feature_cols=feature_cols, scale=True)
        X_train_flat = preprocessor.fit_transform(train_df)
        y_train_flat = train_df[target_col].to_numpy(dtype=np.float32)
        cell_train = train_df["cell_id"].to_numpy()

        X_test_flat = preprocessor.transform(test_df)
        y_test_flat = test_df[target_col].to_numpy(dtype=np.float32)
        cell_test = test_df["cell_id"].to_numpy()

        # Build sequences — per cell, no cross-boundary windows
        X_train_seq, y_train_seq, _ = build_sequences(
            X_train_flat, y_train_flat, cell_train, seq_len
        )
        X_test_seq, y_test_seq, _ = build_sequences(
            X_test_flat, y_test_flat, cell_test, seq_len
        )

        if len(X_train_seq) == 0:
            logger.warning(
                "Fold %d: insufficient training sequences (seq_len=%d) — skipping",
                split.fold, seq_len,
            )
            continue
        if len(X_test_seq) == 0:
            logger.warning(
                "Fold %d: insufficient test sequences — skipping", split.fold
            )
            continue

        # Internal val from last training cell
        X_val_seq, y_val_seq = _lstm_internal_val(
            X_train_flat, y_train_flat, cell_train, seq_len
        )

        n_features = X_train_seq.shape[2]
        lstm = BatteryLSTMRegressor(
            target=target_label, config=config, n_features=n_features
        )
        lstm.feature_cols = feature_cols
        lstm.fit(X_train_seq, y_train_seq, X_val_seq, y_val_seq)

        y_pred = lstm.predict(X_test_seq)

        # Align predictions with cycles (prediction = last cycle in window)
        test_sorted = test_df.sort_values("cycle_index")
        cycle_indices = test_sorted["cycle_index"].to_numpy()
        # Sequences correspond to cycles [seq_len-1 : end]
        cycle_indices_seq = cycle_indices[seq_len - 1:]
        # Trim to match y_test_seq (NaN targets were skipped in build_sequences)
        min_len = min(len(y_pred), len(y_test_seq))
        y_pred_aligned = y_pred[:min_len]
        y_true_aligned = y_test_seq[:min_len].astype(np.float64)
        cycles_aligned = cycle_indices_seq[:min_len] if len(cycle_indices_seq) >= min_len else cycle_indices_seq

        fold_res = compute_fold_result(
            model_name=model_name,
            target=target_label,
            fold=split.fold,
            test_cell_id=split.test_cell_id,
            y_true=y_true_aligned,
            y_pred=y_pred_aligned,
            cycle_indices=cycles_aligned,
            min_denominator=config.get("evaluation", {}).get("mape_min_denominator", 1.0),
        )
        fold_results.append(fold_res)
        logger.info(
            "  LSTM Fold %d  test_cell=%s  MAE=%.4f  RMSE=%.4f",
            split.fold, split.test_cell_id, fold_res.mae_val, fold_res.rmse_val,
        )

    if not fold_results:
        raise RuntimeError(
            f"LSTM evaluation produced no fold results for target={target_col}. "
            f"Try reducing sequence_length in model.yaml (current={seq_len})."
        )

    result = aggregate_results(fold_results)
    logger.info("LSTM LOCO %s: mean_RMSE=%.4f±%.4f", model_name, result.mean_rmse, result.std_rmse)
    return result


def _lstm_internal_val(
    X_flat: np.ndarray,
    y_flat: np.ndarray,
    cell_ids: np.ndarray,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build validation sequences from the last cell in the training set."""
    from ml.src.models.feature_prep import build_sequences  # noqa: PLC0415

    unique = sorted(set(cell_ids))
    if len(unique) < 2:
        return np.empty((0, seq_len, X_flat.shape[1]), dtype=np.float32), np.empty(0)

    val_cell = unique[-1]
    mask = cell_ids == val_cell
    X_val_seq, y_val_seq, _ = build_sequences(
        X_flat[mask], y_flat[mask], cell_ids[mask], seq_len
    )
    return X_val_seq, y_val_seq
