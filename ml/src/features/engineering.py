"""
Cycle-level feature engineering for battery health indicators.

All features are configurable via the dataset.yaml configuration file.
Features are computed per discharge cycle from both summary statistics
(available in the flat summary DataFrame) and time-series data (optional).

Incremental Capacity Analysis (ICA)
------------------------------------
ICA computes dQ/dV — the derivative of discharged capacity with respect
to voltage. Peaks in the dQ/dV curve correspond to phase transitions
in the electrode material and shift with aging.

This is technically feasible when time-series voltage and current data
are available at sufficient resolution (≥ 100 samples per cycle).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

logger = logging.getLogger(__name__)


# ── Voltage-threshold feature ─────────────────────────────────────────────────


def time_to_voltage_threshold(
    voltage: np.ndarray,
    time: np.ndarray,
    threshold: float,
    direction: str = "falling",
) -> float | None:
    """Find the time (s) at which voltage first crosses a threshold.

    Parameters
    ----------
    voltage:
        Measured voltage array (Volts).
    time:
        Corresponding time array (seconds).
    threshold:
        Target voltage (Volts).
    direction:
        ``"falling"`` for discharge, ``"rising"`` for charge.

    Returns
    -------
    float or None
        Time in seconds at threshold crossing, or None if not crossed.
    """
    if len(voltage) != len(time) or len(voltage) == 0:
        return None

    if direction == "falling":
        # Find first index where voltage drops below threshold
        indices = np.where(voltage <= threshold)[0]
    else:
        # Find first index where voltage rises above threshold
        indices = np.where(voltage >= threshold)[0]

    if len(indices) == 0:
        return None

    return float(time[indices[0]])


# ── Incremental capacity ──────────────────────────────────────────────────────


def incremental_capacity_features(
    voltage: np.ndarray,
    current: np.ndarray,
    time: np.ndarray,
    min_samples: int = 100,
    window_length: int = 11,
    polyorder: int = 3,
) -> dict[str, float]:
    """Compute ICA (dQ/dV) features from a discharge cycle.

    Integrates current over time to get capacity Q, then computes dQ/dV
    using a Savitzky-Golay filter for smoothing.

    Returns an empty dict if data are insufficient.

    Parameters
    ----------
    voltage:
        Voltage array (V), should be monotonically decreasing for discharge.
    current:
        Current array (A), should be negative for discharge.
    time:
        Time array (s).
    min_samples:
        Minimum samples required to compute ICA.
    window_length:
        Savitzky-Golay window length (must be odd).
    polyorder:
        Savitzky-Golay polynomial order.

    Returns
    -------
    dict[str, float]
        - ``ica_peak_dqdv``: Maximum dQ/dV.
        - ``ica_valley_dqdv``: Minimum dQ/dV.
        - ``ica_peak_voltage_v``: Voltage at which dQ/dV is maximum.
    """
    features: dict[str, float] = {}

    if len(voltage) < min_samples:
        logger.debug(
            "ICA skipped: only %d samples (need ≥ %d)", len(voltage), min_samples
        )
        return features

    if len(voltage) != len(current) or len(voltage) != len(time):
        logger.warning("ICA skipped: array length mismatch")
        return features

    try:
        # Compute cumulative discharged capacity (Ah) via trapezoidal integration
        dt = np.diff(time)
        # Current sign convention: negative = discharge in NASA dataset
        q_increments = np.abs(current[:-1]) * dt / 3600.0
        q_cumulative = np.concatenate([[0.0], np.cumsum(q_increments)])

        # Sort by voltage (increasing) for dQ/dV computation
        sort_idx = np.argsort(voltage)
        v_sorted = voltage[sort_idx]
        q_sorted = q_cumulative[sort_idx]

        # Remove duplicate voltage values
        _, unique_idx = np.unique(v_sorted, return_index=True)
        v_sorted = v_sorted[unique_idx]
        q_sorted = q_sorted[unique_idx]

        if len(v_sorted) < min_samples // 2:
            return features

        # Smooth and differentiate
        wl = min(window_length, len(v_sorted) if len(v_sorted) % 2 == 1 else len(v_sorted) - 1)
        wl = max(wl, 5)
        dqdv = savgol_filter(q_sorted, window_length=wl, polyorder=polyorder, deriv=1,
                             delta=np.mean(np.diff(v_sorted)))

        features["ica_peak_dqdv"] = float(np.max(dqdv))
        features["ica_valley_dqdv"] = float(np.min(dqdv))
        peak_idx = int(np.argmax(dqdv))
        features["ica_peak_voltage_v"] = float(v_sorted[peak_idx])

    except Exception as exc:
        logger.warning("ICA feature computation failed: %s", exc)

    return features


# ── Voltage drop slope ────────────────────────────────────────────────────────


def voltage_drop_slope(
    voltage: np.ndarray,
    time: np.ndarray,
) -> float:
    """Linear slope of voltage versus time during a discharge cycle (V/s).

    A more negative slope indicates faster voltage decay, which correlates
    with increased degradation.

    Parameters
    ----------
    voltage:
        Voltage measurements (V).
    time:
        Time measurements (s).

    Returns
    -------
    float
        Slope in V/s, or NaN if insufficient data.
    """
    if len(voltage) < 5 or len(voltage) != len(time):
        return float("nan")

    try:
        coeffs = np.polyfit(time, voltage, deg=1)
        return float(coeffs[0])
    except (np.linalg.LinAlgError, ValueError):
        return float("nan")


# ── Main feature engineering function ────────────────────────────────────────


def engineer_cycle_features(
    summary_df: pd.DataFrame,
    timeseries_df: pd.DataFrame | None = None,
    voltage_thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Create the full feature matrix from discharge cycles.

    Features computed from summary statistics (always):
    - cycle_index
    - discharge_duration_s
    - mean_temperature_c, min_temperature_c, max_temperature_c
    - mean_voltage_v, min_voltage_v, max_voltage_v, voltage_drop_v
    - mean_current_a
    - capacity_ah
    - impedance_re_ohm, impedance_rct_ohm (if available)

    Features computed from time-series data (when ``timeseries_df`` provided):
    - voltage_drop_slope_v_per_s
    - time_to_{threshold}v_s for each configured threshold
    - ICA features (ica_peak_dqdv, ica_valley_dqdv, ica_peak_voltage_v)

    Parameters
    ----------
    summary_df:
        Flat summary DataFrame. Must contain discharge cycles.
    timeseries_df:
        Optional long-format time-series DataFrame.
    voltage_thresholds:
        List of voltage thresholds (V) for time-to-voltage features.
        Default: [3.8, 3.5, 3.2, 3.0, 2.7].

    Returns
    -------
    pd.DataFrame
        Feature DataFrame, one row per discharge cycle.
    """
    if voltage_thresholds is None:
        voltage_thresholds = [3.8, 3.5, 3.2, 3.0, 2.7]

    # Work only with discharge cycles
    discharge = summary_df[summary_df["cycle_type"] == "discharge"].copy()
    if len(discharge) == 0:
        raise ValueError("No discharge cycles found in summary_df")

    # Base features already in summary_df
    feature_cols = [
        "cell_id",
        "cycle_index",
        "discharge_duration_s",
        "mean_temperature_c",
        "min_temperature_c",
        "max_temperature_c",
        "mean_voltage_v",
        "min_voltage_v",
        "max_voltage_v",
        "voltage_drop_v",
        "mean_current_a",
        "capacity_ah",
    ]
    if "impedance_re_ohm" in discharge.columns:
        feature_cols.append("impedance_re_ohm")
    if "impedance_rct_ohm" in discharge.columns:
        feature_cols.append("impedance_rct_ohm")
    if "soh_pct" in discharge.columns:
        feature_cols.append("soh_pct")
    if "rul_cycles" in discharge.columns:
        feature_cols.append("rul_cycles")
    if "is_censored" in discharge.columns:
        feature_cols.append("is_censored")

    features = discharge[feature_cols].copy()

    # Time-series features
    if timeseries_df is not None and len(timeseries_df) > 0:
        ts_features = _compute_timeseries_features(
            timeseries_df, voltage_thresholds
        )
        features = features.merge(ts_features, on=["cell_id", "cycle_index"], how="left")

    logger.info(
        "Engineered %d features for %d discharge cycles",
        len(features.columns),
        len(features),
    )
    return features.reset_index(drop=True)


def _compute_timeseries_features(
    ts_df: pd.DataFrame,
    voltage_thresholds: list[float],
) -> pd.DataFrame:
    """Compute per-cycle features from the long-format time-series DataFrame."""
    rows: list[dict[str, Any]] = []

    discharge_ts = ts_df[ts_df["cycle_type"] == "discharge"]

    for (cell_id, cycle_idx), group in discharge_ts.groupby(
        ["cell_id", "cycle_index"], sort=False
    ):
        g = group.sort_values("time_s")
        voltage = g["voltage_v"].to_numpy()
        current = g["current_a"].to_numpy()
        time = g["time_s"].to_numpy()

        row: dict[str, Any] = {
            "cell_id": cell_id,
            "cycle_index": int(cycle_idx),
        }

        # Voltage drop slope
        row["voltage_drop_slope_v_per_s"] = voltage_drop_slope(voltage, time)

        # Time to voltage thresholds
        for thresh in voltage_thresholds:
            col_name = f"time_to_{thresh:.1f}v_s".replace(".", "_")
            row[col_name] = time_to_voltage_threshold(
                voltage, time, threshold=thresh, direction="falling"
            )

        # ICA features
        ica_feats = incremental_capacity_features(voltage, current, time)
        row.update(ica_feats)

        rows.append(row)

    return pd.DataFrame(rows)
