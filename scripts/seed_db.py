"""
Database seed script.

Inserts the four NASA battery cells into battery_cells if not present.
Run after applying Alembic migrations.

Usage::

    python scripts/seed_db.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

load_dotenv()

from backend.app.db.models import BatteryCell, DataSourceEnum
from backend.app.db.session import get_session

NASA_CELLS = [
    {"cell_id": "B0005", "nominal_capacity_ah": 2.0, "chemistry": "LiCoO2"},
    {"cell_id": "B0006", "nominal_capacity_ah": 2.0, "chemistry": "LiCoO2"},
    {"cell_id": "B0007", "nominal_capacity_ah": 2.0, "chemistry": "LiCoO2"},
    {"cell_id": "B0018", "nominal_capacity_ah": 2.0, "chemistry": "LiCoO2"},
]


def seed() -> None:
    session = get_session()
    try:
        inserted = 0
        for cell_data in NASA_CELLS:
            existing = (
                session.query(BatteryCell)
                .filter_by(cell_id=cell_data["cell_id"])
                .first()
            )
            if existing is None:
                cell = BatteryCell(
                    cell_id=cell_data["cell_id"],
                    data_source=DataSourceEnum.nasa,
                    nominal_capacity_ah=cell_data["nominal_capacity_ah"],
                    chemistry=cell_data["chemistry"],
                    notes="NASA PCoE Li-ion Battery Aging Dataset",
                    is_synthetic=False,
                )
                session.add(cell)
                inserted += 1
        session.commit()
        print(f"Seed complete: {inserted} cells inserted (duplicates skipped).")
    except Exception as exc:
        session.rollback()
        print(f"Seed failed: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        session.close()


if __name__ == "__main__":
    seed()
