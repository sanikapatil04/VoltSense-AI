"""
Populate the ``cycles`` table from ``data/processed/discharge_cycles.parquet``.

Idempotent: rows are matched on the ``(cell_id, cycle_index)`` unique
constraint; existing rows are left untouched, missing rows are inserted.
Safe to run repeatedly — no duplicates, no deletes, no resets.

Requires the four battery cell records to exist first (``scripts/seed_db.py``).

Usage::

    python scripts/populate_cycles.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from backend.app.db.models import BatteryCell, Cycle, CycleTypeEnum  # noqa: E402
from backend.app.db.session import get_session  # noqa: E402

PARQUET_PATH = Path("data/processed/discharge_cycles.parquet")

# Parquet column -> Cycle column (only columns present on the ORM model)
COLUMN_MAP = {
    "cell_id": "cell_id",
    "cycle_index": "cycle_index",
    "cycle_type": "cycle_type",
    "ambient_temperature_c": "ambient_temperature_c",
    "capacity_ah": "capacity_ah",
    "impedance_re_ohm": "impedance_re_ohm",
    "impedance_rct_ohm": "impedance_rct_ohm",
    "discharge_duration_s": "discharge_duration_s",
    "charge_duration_s": "charge_duration_s",
    "mean_voltage_v": "mean_voltage_v",
    "min_voltage_v": "min_voltage_v",
    "max_voltage_v": "max_voltage_v",
    "mean_temperature_c": "mean_temperature_c",
    "soh_pct": "soh_pct",
    "rul_cycles": "rul_cycles",
    "is_censored": "is_censored",
}


def _clean(value):
    """Convert pandas/numpy scalars (incl. NaN) to Python values or None."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        value = value.item()
    return value


def populate() -> None:
    if not PARQUET_PATH.exists():
        raise SystemExit(f"Processed data not found: {PARQUET_PATH}")

    df = pd.read_parquet(PARQUET_PATH)
    session = get_session()
    try:
        known_cells = {c.cell_id for c in session.query(BatteryCell.cell_id).all()}
        existing = {
            (c.cell_id, c.cycle_index)
            for c in session.query(Cycle.cell_id, Cycle.cycle_index).all()
        }

        inserted = skipped = 0
        for _, row in df.iterrows():
            cell_id = str(row["cell_id"])
            cycle_index = int(row["cycle_index"])
            if cell_id not in known_cells:
                print(f"  SKIP {cell_id} cycle {cycle_index}: cell not in battery_cells")
                skipped += 1
                continue
            if (cell_id, cycle_index) in existing:
                skipped += 1
                continue

            kwargs = {}
            for src, dst in COLUMN_MAP.items():
                if src == "cycle_type":
                    kwargs[dst] = CycleTypeEnum(str(row[src]))
                else:
                    kwargs[dst] = _clean(row[src])
            session.add(Cycle(**kwargs))
            inserted += 1

        session.commit()
        print(
            f"Populate complete: {inserted} cycles inserted, "
            f"{skipped} already present/skipped. "
            f"Total in table: {session.query(Cycle).count()}"
        )
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


if __name__ == "__main__":
    populate()
