"""
Data cleaning and preprocessing for NASA battery cycle records.

Converts raw per-cycle dictionaries (from loader.py) into clean
pandas DataFrames saved as Parquet files.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

# ── Schema columns kept in the flat summary table ────────────────────────────

SUMMARY_COLUMNS: list[str] = [
    "cell_id",
    "cycle_index",
    "cycle_type",
    "ambient_temperature_c",
    "capacity_ah",
    "impedance_re_ohm",
    "impedance_rct_ohm",
    "n_samples",
    # Derived during preprocessing
    "discharge_duration_s",
    "charge_duration_s",
    "mean_voltage_v",
    "min_voltage_v",
    "max_voltage_v",
    "mean_current_a",
    "mean_temperature_c",
    "min_temperature_c",
    "max_temperature_c",
    "voltage_drop_v",
]


def cycles_to_summary_df(
    records: list[dict[str, Any]],
    cell_id: str,
) -> pd.DataFrame:
    """Convert raw cycle records to a flat summary DataFrame.

    Each row represents one cycle. Time-series arrays are summarised
    into scalar statistics. The full time-series data is kept in a
    separate long-format DataFrame (see :func:`cycles_to_timeseries_df`).

    Parameters
    ----------
    records:
        Output of ``NASABatteryLoader.load_cell()``.
    cell_id:
        Battery cell identifier (used for validation).

    Returns
    -------
    pd.DataFrame
        One row per cycle with scalar summary features.
    """
    rows: list[dict[str, Any]] = []

    for rec in records:
        assert rec["cell_id"] == cell_id, (
            f"Cell ID mismatch: expected {cell_id}, got {rec['cell_id']}"
        )

        voltage: np.ndarray = rec.get("voltage", np.array([]))
        current: np.ndarray = rec.get("current", np.array([]))
        temperature: np.ndarray = rec.get("temperature", np.array([]))
        time: np.ndarray = rec.get("time", np.array([]))
        cycle_type: str = rec.get("cycle_type", "")

        # Duration
        duration_s = float(time[-1] - time[0]) if len(time) >= 2 else np.nan
        discharge_duration = duration_s if cycle_type == "discharge" else np.nan
        charge_duration = duration_s if cycle_type == "charge" else np.nan

        # Voltage stats
        mean_v = float(np.mean(voltage)) if len(voltage) > 0 else np.nan
        min_v = float(np.min(voltage)) if len(voltage) > 0 else np.nan
        max_v = float(np.max(voltage)) if len(voltage) > 0 else np.nan
        voltage_drop = (
            float(voltage[0] - voltage[-1])
            if len(voltage) >= 2
            else np.nan
        )

        # Current stats
        mean_i = float(np.mean(current)) if len(current) > 0 else np.nan

        # Temperature stats
        mean_t = float(np.mean(temperature)) if len(temperature) > 0 else np.nan
        min_t = float(np.min(temperature)) if len(temperature) > 0 else np.nan
        max_t = float(np.max(temperature)) if len(temperature) > 0 else np.nan

        rows.append(
            {
                "cell_id": rec["cell_id"],
                "cycle_index": rec["cycle_index"],
                "cycle_type": cycle_type,
                "ambient_temperature_c": rec.get("ambient_temperature_c"),
                "capacity_ah": rec.get("capacity_ah"),
                "impedance_re_ohm": rec.get("impedance_re_ohm"),
                "impedance_rct_ohm": rec.get("impedance_rct_ohm"),
                "n_samples": rec.get("n_samples", len(voltage)),
                "discharge_duration_s": discharge_duration,
                "charge_duration_s": charge_duration,
                "mean_voltage_v": mean_v,
                "min_voltage_v": min_v,
                "max_voltage_v": max_v,
                "mean_current_a": mean_i,
                "mean_temperature_c": mean_t,
                "min_temperature_c": min_t,
                "max_temperature_c": max_t,
                "voltage_drop_v": voltage_drop,
            }
        )

    df = pd.DataFrame(rows)
    df["cell_id"] = df["cell_id"].astype("category")
    df["cycle_type"] = df["cycle_type"].astype("category")
    df = df.sort_values(["cell_id", "cycle_index"]).reset_index(drop=True)
    return df


def cycles_to_timeseries_df(
    records: list[dict[str, Any]],
    cell_id: str,
) -> pd.DataFrame:
    """Convert raw cycle records to a long-format time-series DataFrame.

    Parameters
    ----------
    records:
        Output of ``NASABatteryLoader.load_cell()``.
    cell_id:
        Battery cell identifier.

    Returns
    -------
    pd.DataFrame
        One row per time sample. Columns: cell_id, cycle_index, cycle_type,
        time_s, voltage_v, current_a, temperature_c.
    """
    frames: list[pd.DataFrame] = []

    for rec in records:
        time = rec.get("time", np.array([]))
        if len(time) == 0:
            continue

        voltage = rec.get("voltage", np.array([]))
        current = rec.get("current", np.array([]))
        temperature = rec.get("temperature", np.array([]))

        n = len(time)
        frame = pd.DataFrame(
            {
                "cell_id": cell_id,
                "cycle_index": rec["cycle_index"],
                "cycle_type": rec.get("cycle_type", ""),
                "time_s": time[:n],
                "voltage_v": _align(voltage, n),
                "current_a": _align(current, n),
                "temperature_c": _align(temperature, n),
            }
        )
        frames.append(frame)

    if not frames:
        return pd.DataFrame(
            columns=["cell_id", "cycle_index", "cycle_type",
                     "time_s", "voltage_v", "current_a", "temperature_c"]
        )

    df = pd.concat(frames, ignore_index=True)
    df["cell_id"] = df["cell_id"].astype("category")
    df["cycle_type"] = df["cycle_type"].astype("category")
    return df


def _align(arr: np.ndarray, n: int) -> np.ndarray:
    """Pad or truncate *arr* to length *n* with NaN."""
    if len(arr) == n:
        return arr
    if len(arr) > n:
        return arr[:n]
    # Pad
    padded = np.full(n, np.nan, dtype=np.float64)
    padded[: len(arr)] = arr
    return padded


# ── Cleaning ─────────────────────────────────────────────────────────────────


def clean_summary_df(df: pd.DataFrame, min_cycles: int = 20) -> pd.DataFrame:
    """Remove anomalous rows and cells with insufficient data.

    Rules applied:
    - Drop rows with non-positive capacity (discharge cycles only).
    - Drop rows with capacity > 3.0 Ah (physically implausible for these cells).
    - Drop cells with fewer than *min_cycles* discharge cycles.

    Parameters
    ----------
    df:
        Summary DataFrame from :func:`cycles_to_summary_df`.
    min_cycles:
        Minimum number of discharge cycles required to keep a cell.

    Returns
    -------
    pd.DataFrame
        Cleaned copy.
    """
    df = df.copy()
    before = len(df)

    discharge_mask = df["cycle_type"] == "discharge"
    bad_capacity = discharge_mask & (
        (df["capacity_ah"] <= 0) | (df["capacity_ah"] > 3.0)
    )
    df = df[~bad_capacity].reset_index(drop=True)
    logger.info("Dropped %d rows with implausible capacity", bad_capacity.sum())

    # Drop cells with too few discharge cycles
    discharge_counts = (
        df[df["cycle_type"] == "discharge"]
        .groupby("cell_id", observed=True)
        .size()
    )
    valid_cells = discharge_counts[discharge_counts >= min_cycles].index.tolist()
    df = df[df["cell_id"].isin(valid_cells)].reset_index(drop=True)
    removed_cells = set(discharge_counts.index) - set(valid_cells)
    if removed_cells:
        logger.warning("Removed cells with < %d discharge cycles: %s", min_cycles, removed_cells)

    after = len(df)
    logger.info("Cleaned: %d → %d rows", before, after)
    return df


# ── Parquet I/O ──────────────────────────────────────────────────────────────


def save_parquet(df: pd.DataFrame, path: str | Path, compression: str = "snappy") -> None:
    """Save a DataFrame to Parquet with explicit schema enforcement.

    Parameters
    ----------
    df:
        DataFrame to save.
    path:
        Output file path.
    compression:
        Parquet compression codec.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Convert categories to strings for wider compatibility
    for col in df.select_dtypes(include="category").columns:
        df = df.copy()
        df[col] = df[col].astype(str)

    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, str(path), compression=compression)
    logger.info("Saved %d rows → %s", len(df), path)


def load_parquet(path: str | Path) -> pd.DataFrame:
    """Load a Parquet file into a DataFrame.

    Parameters
    ----------
    path:
        Path to the Parquet file.

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    FileNotFoundError
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    return pd.read_parquet(str(path))
