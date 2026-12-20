"""
End-to-end data ingestion and feature engineering pipeline.

Orchestrates:
  1. Load raw NASA .mat files.
  2. Build summary and time-series DataFrames.
  3. Clean summary data.
  4. Calculate SOH and RUL.
  5. Engineer cycle-level features.
  6. Save Parquet outputs.

Usage::

    from ml.src.data.pipeline import run_ingestion_pipeline
    run_ingestion_pipeline(raw_data_dir="data/raw/nasa",
                           processed_dir="data/processed")
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yaml

logger = logging.getLogger(__name__)


def run_ingestion_pipeline(
    raw_data_dir: str | Path = "data/raw/nasa",
    processed_dir: str | Path = "data/processed",
    interim_dir: str | Path = "data/interim",
    config_path: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Run the full ingestion and preprocessing pipeline.

    Parameters
    ----------
    raw_data_dir:
        Directory containing NASA .mat files.
    processed_dir:
        Output directory for final Parquet files.
    interim_dir:
        Output directory for intermediate Parquet files.
    config_path:
        Path to dataset YAML config. Defaults to ``ml/configs/dataset.yaml``.

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys: ``"summary"``, ``"timeseries"``, ``"features"``.
    """
    from ml.src.data.loader import NASABatteryLoader  # noqa: PLC0415
    from ml.src.data.preprocessing import (  # noqa: PLC0415
        clean_summary_df,
        cycles_to_summary_df,
        cycles_to_timeseries_df,
        save_parquet,
    )
    from ml.src.data.soh_rul import calculate_rul, calculate_soh  # noqa: PLC0415
    from ml.src.features.engineering import engineer_cycle_features  # noqa: PLC0415

    raw_data_dir = Path(raw_data_dir)
    processed_dir = Path(processed_dir)
    interim_dir = Path(interim_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)

    # Load config
    if config_path is None:
        config_path = Path("ml/configs/dataset.yaml")
    cfg = _load_config(config_path)
    nasa_cfg = cfg.get("nasa_battery", {})
    eol_threshold = float(nasa_cfg.get("eol_soh_threshold", 0.70)) * 100  # → pct
    warmup_cycles = int(nasa_cfg.get("capacity_normalisation_warmup_cycles", 3))
    min_cycles = int(nasa_cfg.get("min_cycles_per_cell", 20))
    compression = cfg.get("parquet", {}).get("compression", "snappy")

    # ── 1. Load raw data ──────────────────────────────────────────────────
    loader = NASABatteryLoader(raw_data_dir=raw_data_dir)
    available = loader.available_cells()
    if not available:
        raise FileNotFoundError(
            f"No NASA .mat files found in {raw_data_dir}. "
            "See docs/dataset_download.md."
        )
    logger.info("Found cells: %s", available)

    all_records = loader.load_all_available()

    # ── 2. Build DataFrames per cell, then concatenate ────────────────────
    summary_frames: list[pd.DataFrame] = []
    ts_frames: list[pd.DataFrame] = []

    for cell_id, records in all_records.items():
        s_df = cycles_to_summary_df(records, cell_id=cell_id)
        t_df = cycles_to_timeseries_df(records, cell_id=cell_id)
        summary_frames.append(s_df)
        ts_frames.append(t_df)

    summary_df = pd.concat(summary_frames, ignore_index=True)
    ts_df = pd.concat(ts_frames, ignore_index=True) if ts_frames else pd.DataFrame()

    # Save interim
    save_parquet(summary_df, interim_dir / "cycles_summary_raw.parquet", compression)
    logger.info("Saved interim summary: %d rows", len(summary_df))

    # ── 3. Clean ──────────────────────────────────────────────────────────
    discharge_df = summary_df[summary_df["cycle_type"] == "discharge"].copy()
    discharge_df = clean_summary_df(discharge_df, min_cycles=min_cycles)

    # ── 4. SOH + RUL ──────────────────────────────────────────────────────
    discharge_df = calculate_soh(discharge_df, eol_threshold=eol_threshold,
                                 warmup_cycles=warmup_cycles)
    discharge_df = calculate_rul(discharge_df)

    # ── 5. Feature engineering ────────────────────────────────────────────
    discharge_ts = ts_df[ts_df["cycle_type"] == "discharge"] if len(ts_df) > 0 else None
    features_df = engineer_cycle_features(
        summary_df=discharge_df,
        timeseries_df=discharge_ts,
    )

    # ── 6. Save processed outputs ─────────────────────────────────────────
    save_parquet(discharge_df, processed_dir / "discharge_cycles.parquet", compression)
    save_parquet(features_df, processed_dir / "cycle_features.parquet", compression)
    if len(ts_df) > 0:
        save_parquet(ts_df, processed_dir / "timeseries.parquet", compression)

    logger.info(
        "Pipeline complete. discharge_cycles=%d, features=%d",
        len(discharge_df),
        len(features_df),
    )

    return {
        "summary": discharge_df,
        "timeseries": ts_df,
        "features": features_df,
    }


def _load_config(config_path: Path) -> dict:
    config_path = Path(config_path)  # ensure it's a Path, not str
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f) or {}
    logger.warning("Config not found at %s — using defaults", config_path)
    return {}
