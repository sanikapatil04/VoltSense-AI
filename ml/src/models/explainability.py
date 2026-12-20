"""
SHAP explainability for the gradient-boosting model.

All explanations are generated from actual trained model outputs.
No feature importance values are hardcoded (PROJECT_RULE 1).

Requires the ``shap`` package:
    pip install shap

If shap is not installed, functions return empty results with a clear
ImportError message rather than silently failing.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

try:
    import shap  # noqa: F401
    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False
    logger.info(
        "shap not installed — SHAP explanations unavailable. "
        "Install with: pip install shap"
    )


def _require_shap() -> None:
    if not _SHAP_AVAILABLE:
        raise ImportError(
            "shap is required for explainability features. "
            "Install it with: pip install shap"
        )


def compute_shap_values(
    model: Any,
    X: np.ndarray,
    feature_names: list[str],
    max_samples: int = 500,
) -> tuple[np.ndarray, Any]:
    """Compute SHAP values for a gradient-boosting model.

    Parameters
    ----------
    model:
        Trained XGBoost or sklearn GBR estimator (the raw estimator, not wrapper).
    X:
        Feature matrix, shape (n, n_features).
    feature_names:
        Feature column names.
    max_samples:
        Cap the number of samples for efficiency.

    Returns
    -------
    shap_values : np.ndarray, shape (n_samples, n_features)
    explainer : shap.Explainer
    """
    _require_shap()
    import shap as _shap  # noqa: PLC0415

    n = min(len(X), max_samples)
    X_sample = X[:n]

    try:
        # TreeExplainer is exact for tree models
        explainer = _shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
    except Exception:
        # Fallback to generic KernelExplainer
        logger.warning("TreeExplainer failed — using KernelExplainer (slower)")
        background = _shap.sample(X_sample, min(100, n))
        explainer = _shap.KernelExplainer(model.predict, background)
        shap_values = explainer.shap_values(X_sample)

    return np.array(shap_values), explainer


def plot_shap_summary(
    shap_values: np.ndarray,
    X: np.ndarray,
    feature_names: list[str],
    model_name: str = "GBModel",
    plots_dir: str | Path = "docs/plots",
    max_display: int = 15,
) -> Path:
    """Generate and save a SHAP beeswarm summary plot.

    Parameters
    ----------
    shap_values:
        SHAP value matrix, shape (n_samples, n_features).
    X:
        Feature matrix used for coloring.
    feature_names:
        Feature names.
    model_name:
        Used in the plot title and filename.
    plots_dir:
        Output directory.
    max_display:
        Maximum number of features to display.

    Returns
    -------
    Path
        Path to the saved figure.
    """
    _require_shap()
    import shap as _shap  # noqa: PLC0415

    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(
        figsize=(10, max(4, min(max_display, len(feature_names)) * 0.5 + 2))
    )
    _shap.summary_plot(
        shap_values,
        X,
        feature_names=feature_names,
        max_display=max_display,
        show=False,
        plot_size=None,
    )
    plt.title(f"SHAP Feature Importance — {model_name}\n(Experimental: from trained model)")
    plt.tight_layout()

    path = plots_dir / f"shap_summary_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close("all")
    logger.info("Saved SHAP summary plot: %s", path)
    return path


def plot_shap_bar(
    shap_values: np.ndarray,
    feature_names: list[str],
    model_name: str = "GBModel",
    plots_dir: str | Path = "docs/plots",
    max_display: int = 15,
) -> Path:
    """Bar chart of mean absolute SHAP values per feature."""
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:max_display]
    ordered_names = [feature_names[i] for i in order]
    ordered_vals = mean_abs[order]

    fig, ax = plt.subplots(figsize=(9, max(4, len(ordered_names) * 0.4 + 2)))
    ax.barh(ordered_names[::-1], ordered_vals[::-1], color="steelblue", alpha=0.8)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(
        f"SHAP Feature Importance (Mean |SHAP|)\n"
        f"Model: {model_name}  —  Experimental"
    )
    fig.tight_layout()
    path = plots_dir / f"shap_bar_{model_name.lower().replace(' ', '_')}.png"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved SHAP bar chart: %s", path)
    return path


def feature_contribution_analysis(
    shap_values: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Return a DataFrame summarising feature contributions from SHAP.

    Parameters
    ----------
    shap_values:
        SHAP value matrix, shape (n_samples, n_features).
    feature_names:
        Feature names matching columns of shap_values.

    Returns
    -------
    pd.DataFrame
        Columns: feature, mean_abs_shap, mean_shap, std_shap.
        Sorted by mean_abs_shap descending.
    """
    df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        "mean_shap": shap_values.mean(axis=0),
        "std_shap": shap_values.std(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return df


def generate_shap_report(
    gb_model_wrapper: Any,
    X_all: np.ndarray,
    feature_names: list[str],
    model_name: str,
    plots_dir: str | Path = "docs/plots",
) -> dict[str, Any]:
    """End-to-end SHAP report for a gradient-boosting model.

    Parameters
    ----------
    gb_model_wrapper:
        ``BatteryGBRegressor`` wrapper instance.
    X_all:
        All available feature data (across all training cells).
    feature_names:
        Feature column names.
    model_name:
        Human-readable identifier.
    plots_dir:
        Output directory.

    Returns
    -------
    dict
        ``shap_values``, ``contributions_df``, ``plot_paths``.
    """
    _require_shap()

    estimator = gb_model_wrapper.get_booster()
    shap_values, _ = compute_shap_values(estimator, X_all, feature_names)

    contribution_df = feature_contribution_analysis(shap_values, feature_names)

    plot_paths = []
    try:
        p1 = plot_shap_summary(shap_values, X_all, feature_names, model_name, plots_dir)
        plot_paths.append(p1)
    except Exception as exc:
        logger.warning("SHAP summary plot failed: %s", exc)

    p2 = plot_shap_bar(shap_values, feature_names, model_name, plots_dir)
    plot_paths.append(p2)

    logger.info(
        "Top 3 features by SHAP: %s",
        contribution_df["feature"].head(3).tolist(),
    )
    return {
        "shap_values": shap_values,
        "contributions_df": contribution_df,
        "plot_paths": plot_paths,
    }
