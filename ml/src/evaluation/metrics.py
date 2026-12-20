"""
Evaluation metrics for SOH and RUL prediction.

All metrics are computed from actual model predictions and actual labels.
No metric values are hard-coded or estimated (PROJECT_RULE 1).

SOH metrics: MAE, RMSE, MAPE (with near-zero denominator guard).
RUL metrics: MAE, RMSE, Relative Accuracy.

Uncertainty: simple residual standard deviation is reported as a
calibration-free uncertainty proxy. Proper conformal coverage is
computed when a calibration set is provided.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Single-metric functions ───────────────────────────────────────────────────


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask])))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    if mask.sum() == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))


def mape(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_denominator: float = 1.0,
) -> float:
    """Mean Absolute Percentage Error.

    Near-zero denominators are excluded (|y_true| < min_denominator).
    This prevents inflated MAPE when SOH approaches zero.

    Parameters
    ----------
    y_true, y_pred:
        Actual and predicted values.
    min_denominator:
        Rows with |y_true| < this value are excluded from MAPE.
        Default 1.0 (% SOH units, so excludes SOH < 1%).

    Returns
    -------
    float
        MAPE in percent, or NaN if no valid rows remain.
    """
    mask = (
        ~np.isnan(y_true)
        & ~np.isnan(y_pred)
        & (np.abs(y_true) >= min_denominator)
    )
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def relative_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Relative accuracy for RUL: 1 - MAPE/100.

    A score of 1.0 is perfect; 0.0 means 100% error on average.
    Negative values indicate predictions worse than 100% error.

    Only computed on non-censored (non-NaN) samples.
    """
    m = mape(y_true, y_pred, min_denominator=1.0)
    if np.isnan(m):
        return float("nan")
    return float(1.0 - m / 100.0)


# ── Per-fold results ──────────────────────────────────────────────────────────


@dataclass
class FoldResult:
    """Evaluation results for one LOCO fold.

    Attributes
    ----------
    model_name:
        Human-readable model identifier.
    target:
        ``"soh"`` or ``"rul"``.
    fold:
        Zero-based fold index.
    test_cell_id:
        Cell held out for this fold.
    n_test:
        Number of evaluated test samples.
    mae_val:
        Mean Absolute Error.
    rmse_val:
        Root Mean Squared Error.
    mape_val:
        Mean Absolute Percentage Error (SOH only).
    relative_accuracy_val:
        Relative accuracy (RUL only).
    residual_std:
        Standard deviation of residuals (prediction error).
    y_true:
        Actual values (stored for plotting).
    y_pred:
        Predicted values (stored for plotting).
    cycle_indices:
        Cycle indices corresponding to y_true / y_pred.
    extra:
        Any additional metadata.
    """

    model_name: str
    target: str
    fold: int
    test_cell_id: str
    n_test: int
    mae_val: float
    rmse_val: float
    mape_val: float
    relative_accuracy_val: float
    residual_std: float
    y_true: np.ndarray = field(default_factory=lambda: np.array([]))
    y_pred: np.ndarray = field(default_factory=lambda: np.array([]))
    cycle_indices: np.ndarray = field(default_factory=lambda: np.array([]))
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "target": self.target,
            "fold": self.fold,
            "test_cell_id": self.test_cell_id,
            "n_test": self.n_test,
            "mae": self.mae_val,
            "rmse": self.rmse_val,
            "mape": self.mape_val,
            "relative_accuracy": self.relative_accuracy_val,
            "residual_std": self.residual_std,
        }


def compute_fold_result(
    model_name: str,
    target: str,
    fold: int,
    test_cell_id: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cycle_indices: np.ndarray | None = None,
    min_denominator: float = 1.0,
) -> FoldResult:
    """Compute all metrics and package them into a FoldResult.

    Parameters
    ----------
    model_name:
        Identifier string.
    target:
        ``"soh"`` or ``"rul"``.
    fold:
        Fold index.
    test_cell_id:
        Test cell identifier.
    y_true, y_pred:
        Actual and predicted values.
    cycle_indices:
        Corresponding cycle numbers (for plots).
    min_denominator:
        MAPE guard threshold.
    """
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    n = int(mask.sum())

    mae_v = mae(y_true, y_pred)
    rmse_v = rmse(y_true, y_pred)
    mape_v = mape(y_true, y_pred, min_denominator) if target == "soh" else float("nan")
    ra_v = relative_accuracy(y_true, y_pred) if target == "rul" else float("nan")
    residuals = (y_true[mask] - y_pred[mask]) if n > 0 else np.array([])
    res_std = float(np.std(residuals)) if len(residuals) > 0 else float("nan")

    return FoldResult(
        model_name=model_name,
        target=target,
        fold=fold,
        test_cell_id=test_cell_id,
        n_test=n,
        mae_val=mae_v,
        rmse_val=rmse_v,
        mape_val=mape_v,
        relative_accuracy_val=ra_v,
        residual_std=res_std,
        y_true=y_true,
        y_pred=y_pred,
        cycle_indices=cycle_indices if cycle_indices is not None else np.arange(len(y_true)),
    )


# ── Aggregate across folds ────────────────────────────────────────────────────


@dataclass
class ModelEvalResult:
    """Aggregated LOCO evaluation results for one model.

    All statistics are computed from the actual fold results —
    never hardcoded (PROJECT_RULE 1).
    """

    model_name: str
    target: str
    fold_results: list[FoldResult]
    mean_mae: float = field(init=False)
    std_mae: float = field(init=False)
    mean_rmse: float = field(init=False)
    std_rmse: float = field(init=False)
    mean_mape: float = field(init=False)
    std_mape: float = field(init=False)
    mean_relative_accuracy: float = field(init=False)
    std_relative_accuracy: float = field(init=False)

    def __post_init__(self) -> None:
        maes = [r.mae_val for r in self.fold_results if not np.isnan(r.mae_val)]
        rmses = [r.rmse_val for r in self.fold_results if not np.isnan(r.rmse_val)]
        mapes = [r.mape_val for r in self.fold_results if not np.isnan(r.mape_val)]
        ras = [r.relative_accuracy_val for r in self.fold_results
               if not np.isnan(r.relative_accuracy_val)]

        self.mean_mae = float(np.mean(maes)) if maes else float("nan")
        self.std_mae = float(np.std(maes)) if len(maes) > 1 else float("nan")
        self.mean_rmse = float(np.mean(rmses)) if rmses else float("nan")
        self.std_rmse = float(np.std(rmses)) if len(rmses) > 1 else float("nan")
        self.mean_mape = float(np.mean(mapes)) if mapes else float("nan")
        self.std_mape = float(np.std(mapes)) if len(mapes) > 1 else float("nan")
        self.mean_relative_accuracy = float(np.mean(ras)) if ras else float("nan")
        self.std_relative_accuracy = float(np.std(ras)) if len(ras) > 1 else float("nan")

    def summary_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "target": self.target,
            "n_folds": len(self.fold_results),
            "mean_mae": self.mean_mae,
            "std_mae": self.std_mae,
            "mean_rmse": self.mean_rmse,
            "std_rmse": self.std_rmse,
            "mean_mape": self.mean_mape,
            "std_mape": self.std_mape,
            "mean_relative_accuracy": self.mean_relative_accuracy,
            "std_relative_accuracy": self.std_relative_accuracy,
        }

    def __repr__(self) -> str:
        return (
            f"ModelEvalResult({self.model_name!r}, {self.target!r}, "
            f"MAE={self.mean_mae:.4f}±{self.std_mae:.4f}, "
            f"RMSE={self.mean_rmse:.4f}±{self.std_rmse:.4f})"
        )


def aggregate_results(fold_results: list[FoldResult]) -> ModelEvalResult:
    """Aggregate a list of FoldResults from the same model."""
    if not fold_results:
        raise ValueError("No fold results to aggregate.")
    model_name = fold_results[0].model_name
    target = fold_results[0].target
    return ModelEvalResult(
        model_name=model_name,
        target=target,
        fold_results=fold_results,
    )


def compare_models(eval_results: list[ModelEvalResult]) -> pd.DataFrame:
    """Return a comparison DataFrame sorted by mean RMSE.

    Parameters
    ----------
    eval_results:
        Aggregated results from multiple models.

    Returns
    -------
    pd.DataFrame
        One row per model, sorted best → worst RMSE.
    """
    rows = [r.summary_dict() for r in eval_results]
    df = pd.DataFrame(rows)
    if "mean_rmse" in df.columns:
        df = df.sort_values("mean_rmse").reset_index(drop=True)
    return df
