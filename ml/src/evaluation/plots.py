"""
Reproducible evaluation plots for battery health models.

All plots are generated from actual model outputs — no synthetic
or hardcoded values are used in the figures (PROJECT_RULE 1).

Plots generated:
1. Actual vs predicted SOH curves (per cell).
2. Residual plots (prediction error vs cycle index).
3. Prediction error vs cycle count.
4. Model comparison bar charts (MAE, RMSE).
5. Training loss curves (LSTM).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ml.src.evaluation.metrics import FoldResult, ModelEvalResult

matplotlib.use("Agg")  # non-interactive backend for scripts
logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", palette="tab10")
plt.rcParams.update({"figure.dpi": 120})


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


# ── 1. Actual vs Predicted ────────────────────────────────────────────────────


def plot_actual_vs_predicted(
    fold_results: list[FoldResult],
    target_label: str = "SOH (%)",
    plots_dir: str | Path = "docs/plots",
    filename_prefix: str = "actual_vs_pred",
) -> list[Path]:
    """Plot actual vs predicted curves for each fold.

    Parameters
    ----------
    fold_results:
        List of per-fold results (from LOCO evaluation).
    target_label:
        Y-axis label.
    plots_dir:
        Output directory.
    filename_prefix:
        Prefix for saved file names.

    Returns
    -------
    list[Path]
        Paths to saved figures.
    """
    plots_dir = _ensure_dir(Path(plots_dir))
    saved: list[Path] = []

    # Group by test cell for one plot per cell
    cell_results: dict[str, list[FoldResult]] = {}
    for r in fold_results:
        cell_results.setdefault(r.test_cell_id, []).append(r)

    for cell_id, results in cell_results.items():
        fig, ax = plt.subplots(figsize=(9, 5))
        for r in results:
            if len(r.y_true) == 0:
                continue
            sort_idx = np.argsort(r.cycle_indices)
            cycles = r.cycle_indices[sort_idx]
            ax.plot(cycles, r.y_true[sort_idx], label="Actual", color="steelblue",
                    linewidth=1.8)
            ax.plot(cycles, r.y_pred[sort_idx], label=f"Predicted ({r.model_name})",
                    linestyle="--", color="darkorange", linewidth=1.5)

        ax.set_xlabel("Discharge Cycle Index")
        ax.set_ylabel(target_label)
        ax.set_title(
            f"Actual vs Predicted {target_label}\n"
            f"Test Cell: {cell_id}  —  Experimental Data (LOCO)"
        )
        ax.legend()
        fig.tight_layout()
        path = plots_dir / f"{filename_prefix}_{cell_id}.png"
        fig.savefig(path)
        plt.close(fig)
        saved.append(path)
        logger.debug("Saved: %s", path)

    return saved


# ── 2. Residual plot ──────────────────────────────────────────────────────────


def plot_residuals(
    fold_results: list[FoldResult],
    target_label: str = "SOH (%)",
    plots_dir: str | Path = "docs/plots",
    filename_prefix: str = "residuals",
) -> list[Path]:
    """Plot prediction residuals (actual - predicted) vs cycle index."""
    plots_dir = _ensure_dir(Path(plots_dir))
    saved: list[Path] = []

    cell_results: dict[str, list[FoldResult]] = {}
    for r in fold_results:
        cell_results.setdefault(r.test_cell_id, []).append(r)

    for cell_id, results in cell_results.items():
        fig, ax = plt.subplots(figsize=(9, 4))
        for r in results:
            if len(r.y_true) == 0:
                continue
            residuals = r.y_true - r.y_pred
            sort_idx = np.argsort(r.cycle_indices)
            ax.scatter(r.cycle_indices[sort_idx], residuals[sort_idx],
                       s=10, alpha=0.6, label=r.model_name)

        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Discharge Cycle Index")
        ax.set_ylabel(f"Residual ({target_label})")
        ax.set_title(f"Prediction Residuals — Test Cell: {cell_id}")
        ax.legend()
        fig.tight_layout()
        path = plots_dir / f"{filename_prefix}_{cell_id}.png"
        fig.savefig(path)
        plt.close(fig)
        saved.append(path)

    return saved


# ── 3. Error vs cycle count ───────────────────────────────────────────────────


def plot_error_vs_cycle(
    fold_results: list[FoldResult],
    target_label: str = "SOH (%)",
    plots_dir: str | Path = "docs/plots",
    filename_prefix: str = "error_vs_cycle",
) -> list[Path]:
    """Plot absolute prediction error vs cycle count per fold."""
    plots_dir = _ensure_dir(Path(plots_dir))
    saved: list[Path] = []

    for r in fold_results:
        if len(r.y_true) == 0:
            continue
        abs_error = np.abs(r.y_true - r.y_pred)
        sort_idx = np.argsort(r.cycle_indices)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(r.cycle_indices[sort_idx], abs_error[sort_idx],
                linewidth=1.2, color="crimson")
        ax.set_xlabel("Discharge Cycle Index")
        ax.set_ylabel(f"|Prediction Error| ({target_label})")
        ax.set_title(
            f"Absolute Prediction Error vs Cycle\n"
            f"Model: {r.model_name}  Test Cell: {r.test_cell_id}"
        )
        fig.tight_layout()
        path = plots_dir / f"{filename_prefix}_{r.model_name}_{r.test_cell_id}.png"
        fig.savefig(path)
        plt.close(fig)
        saved.append(path)

    return saved


# ── 4. Model comparison ───────────────────────────────────────────────────────


def plot_model_comparison(
    eval_results: list[ModelEvalResult],
    metric: str = "mean_rmse",
    metric_label: str = "Mean RMSE (LOCO)",
    plots_dir: str | Path = "docs/plots",
    filename: str = "model_comparison.png",
) -> Path:
    """Bar chart comparing multiple models on a single metric.

    Parameters
    ----------
    eval_results:
        One ModelEvalResult per model.
    metric:
        Attribute name in ModelEvalResult to plot.
    metric_label:
        Y-axis label.
    plots_dir:
        Output directory.
    filename:
        Output filename.
    """
    plots_dir = _ensure_dir(Path(plots_dir))

    names = [r.model_name for r in eval_results]
    values = [getattr(r, metric) for r in eval_results]
    errors = []
    std_attr = metric.replace("mean_", "std_")
    for r in eval_results:
        v = getattr(r, std_attr, float("nan"))
        errors.append(v if not np.isnan(v) else 0.0)

    fig, ax = plt.subplots(figsize=(max(6, len(names) * 1.5), 5))
    x = np.arange(len(names))
    bars = ax.bar(x, values, yerr=errors, capsize=5,
                  color=sns.color_palette("tab10", len(names)), alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel(metric_label)
    ax.set_title(f"Model Comparison — {metric_label}\n(LOCO Evaluation, Experimental)")

    # Annotate bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(errors) * 0.1,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    path = plots_dir / filename
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved model comparison chart: %s", path)
    return path


# ── 5. LSTM loss curves ───────────────────────────────────────────────────────


def plot_lstm_loss_curves(
    train_losses: list[float],
    val_losses: list[float],
    model_name: str = "LSTM",
    plots_dir: str | Path = "docs/plots",
) -> Path:
    """Plot LSTM training and validation loss curves."""
    plots_dir = _ensure_dir(Path(plots_dir))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(train_losses, label="Train loss", linewidth=1.5)
    if val_losses:
        ax.plot(val_losses, label="Val loss", linewidth=1.5, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title(f"{model_name} — Training Loss Curves")
    ax.legend()
    fig.tight_layout()
    path = plots_dir / f"lstm_loss_{model_name.lower().replace(' ', '_')}.png"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved LSTM loss curve: %s", path)
    return path


# ── 6. Per-cell comparison heatmap ───────────────────────────────────────────


def plot_per_cell_heatmap(
    eval_results: list[ModelEvalResult],
    metric: str = "mae_val",
    metric_label: str = "MAE",
    plots_dir: str | Path = "docs/plots",
    filename: str = "per_cell_heatmap.png",
) -> Path:
    """Heatmap of per-fold metric: rows = models, columns = test cells."""
    plots_dir = _ensure_dir(Path(plots_dir))

    rows: list[dict] = []
    for er in eval_results:
        for fr in er.fold_results:
            rows.append({
                "model": er.model_name,
                "cell": fr.test_cell_id,
                "value": getattr(fr, metric, float("nan")),
            })
    if not rows:
        logger.warning("No data to plot for per-cell heatmap")
        return plots_dir / filename

    pivot = pd.DataFrame(rows).pivot(index="model", columns="cell", values="value")

    fig, ax = plt.subplots(figsize=(max(6, len(pivot.columns) * 1.5), max(3, len(pivot) * 0.8)))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax,
                linewidths=0.3, cbar_kws={"label": metric_label})
    ax.set_title(f"Per-Cell {metric_label} — LOCO Evaluation")
    fig.tight_layout()
    path = plots_dir / filename
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved per-cell heatmap: %s", path)
    return path
