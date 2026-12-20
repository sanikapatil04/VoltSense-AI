"""
EDA: NASA Battery Degradation Analysis
=======================================
Run as a script or open as a Jupyter notebook via Jupytext.

Produces reproducible plots for:
  1. Capacity degradation per battery cell.
  2. SOH versus cycle count.
  3. Temperature versus capacity degradation.
  4. Feature correlations.
  5. Battery-cell comparisons.

Requirements: processed Parquet files must exist.
Run the ingestion pipeline first:
  python -m ml.src.data.cli ingest

NOTE: All plots use real experimental data from the NASA PCoE dataset
      (or are clearly labelled SYNTHETIC if the dataset is unavailable).
"""

# %% [markdown]
# # VoltSense AI — EDA: Battery Degradation

# %% Setup
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Allow running from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

PROCESSED_DIR = Path("data/processed")
PLOTS_DIR = Path("docs/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="tab10")
plt.rcParams.update({"figure.dpi": 120, "figure.figsize": (10, 5)})


# %% Load data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    discharge_path = PROCESSED_DIR / "discharge_cycles.parquet"
    features_path = PROCESSED_DIR / "cycle_features.parquet"

    if not discharge_path.exists():
        raise FileNotFoundError(
            f"{discharge_path} not found.\n"
            "Run: python -m ml.src.data.cli ingest"
        )

    discharge = pd.read_parquet(discharge_path)
    features = pd.read_parquet(features_path) if features_path.exists() else pd.DataFrame()
    print(f"Loaded {len(discharge)} discharge cycles for cells: "
          f"{sorted(discharge['cell_id'].unique())}")
    return discharge, features


# %% Plot 1: Capacity degradation per cell
def plot_capacity_degradation(discharge: pd.DataFrame) -> None:
    fig, ax = plt.subplots()
    for cell_id, group in discharge.groupby("cell_id"):
        g = group.sort_values("cycle_index")
        ax.plot(g["cycle_index"], g["capacity_ah"], label=cell_id, linewidth=1.5)

    ax.set_xlabel("Cycle Index")
    ax.set_ylabel("Discharge Capacity (Ah)")
    ax.set_title("Discharge Capacity Degradation — NASA PCoE Dataset\n"
                 "(Experimental Data)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "01_capacity_degradation.png")
    plt.show()
    print("Saved: 01_capacity_degradation.png")


# %% Plot 2: SOH versus cycle count
def plot_soh_vs_cycles(discharge: pd.DataFrame) -> None:
    if "soh_pct" not in discharge.columns:
        print("SOH column not found — run SOH calculation first")
        return

    fig, ax = plt.subplots()
    for cell_id, group in discharge.groupby("cell_id"):
        g = group.sort_values("cycle_index")
        ax.plot(g["cycle_index"], g["soh_pct"], label=cell_id, linewidth=1.5)

    eol_threshold = 70.0
    ax.axhline(y=eol_threshold, color="red", linestyle="--", linewidth=1,
               label=f"EOL threshold ({eol_threshold:.0f}%)")
    ax.set_xlabel("Cycle Index")
    ax.set_ylabel("State of Health (%)")
    ax.set_title("SOH vs Cycle Count — NASA PCoE Dataset\n"
                 "(Experimental: SOH = Q_current/Q_initial × 100)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "02_soh_vs_cycles.png")
    plt.show()
    print("Saved: 02_soh_vs_cycles.png")


# %% Plot 3: Temperature vs capacity degradation
def plot_temperature_vs_degradation(discharge: pd.DataFrame) -> None:
    if "mean_temperature_c" not in discharge.columns or "capacity_ah" not in discharge.columns:
        print("Temperature or capacity column missing")
        return

    fig, ax = plt.subplots()
    scatter = ax.scatter(
        discharge["mean_temperature_c"],
        discharge["capacity_ah"],
        c=discharge.groupby("cell_id").ngroup(),
        alpha=0.5,
        s=10,
        cmap="tab10",
    )
    ax.set_xlabel("Mean Cycle Temperature (°C)")
    ax.set_ylabel("Discharge Capacity (Ah)")
    ax.set_title("Temperature vs Capacity — NASA PCoE Dataset\n"
                 "(Experimental Data)")
    fig.colorbar(scatter, ax=ax, label="Cell index")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "03_temperature_vs_capacity.png")
    plt.show()
    print("Saved: 03_temperature_vs_capacity.png")


# %% Plot 4: Feature correlations
def plot_feature_correlations(features: pd.DataFrame) -> None:
    if features.empty:
        print("Features DataFrame empty — skipping correlation plot")
        return

    numeric_cols = features.select_dtypes(include="number").drop(
        columns=["cycle_index"], errors="ignore"
    )
    if len(numeric_cols.columns) < 2:
        print("Not enough numeric features for correlation matrix")
        return

    corr = numeric_cols.corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = corr.isna()
    sns.heatmap(corr, mask=mask, annot=False, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.3, ax=ax)
    ax.set_title("Feature Correlation Matrix — Engineered Cycle Features")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "04_feature_correlations.png")
    plt.show()
    print("Saved: 04_feature_correlations.png")


# %% Plot 5: Per-cell SOH comparison (box plot)
def plot_cell_comparison(discharge: pd.DataFrame) -> None:
    if "soh_pct" not in discharge.columns:
        print("SOH column not found")
        return

    fig, ax = plt.subplots()
    discharge.boxplot(column="soh_pct", by="cell_id", ax=ax,
                      grid=False, notch=False)
    ax.set_xlabel("Cell ID")
    ax.set_ylabel("SOH (%)")
    ax.set_title("SOH Distribution per Battery Cell — NASA PCoE Dataset")
    plt.suptitle("")  # Remove auto-title from boxplot
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "05_cell_soh_comparison.png")
    plt.show()
    print("Saved: 05_cell_soh_comparison.png")


# %% Main
if __name__ == "__main__":
    discharge, features = load_data()
    plot_capacity_degradation(discharge)
    plot_soh_vs_cycles(discharge)
    plot_temperature_vs_degradation(discharge)
    plot_feature_correlations(features)
    plot_cell_comparison(discharge)
    print("\nAll EDA plots saved to:", PLOTS_DIR.resolve())
