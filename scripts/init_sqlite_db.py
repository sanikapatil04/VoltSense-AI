"""
Initialize SQLite database for local development (no PostgreSQL needed).

Creates all tables and seeds the NASA battery cells.
Run from the repo root:
    python scripts/init_sqlite_db.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Load .env
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

os.environ.setdefault("DATABASE_URL", "sqlite:///./voltsense_dev.db")

from backend.app.db.models import Base, BatteryCell, DataSourceEnum
from backend.app.db.session import get_engine, get_session_factory

print("Initialising SQLite database...")
engine = get_engine()
Base.metadata.create_all(engine)
print("  ✓ Tables created")

SessionLocal = get_session_factory()
db = SessionLocal()

NASA_CELLS = [
    {"cell_id": "B0005", "nominal_capacity_ah": 2.0, "chemistry": "LiCoO2"},
    {"cell_id": "B0006", "nominal_capacity_ah": 2.0, "chemistry": "LiCoO2"},
    {"cell_id": "B0007", "nominal_capacity_ah": 2.0, "chemistry": "LiCoO2"},
    {"cell_id": "B0018", "nominal_capacity_ah": 2.0, "chemistry": "LiCoO2"},
]

inserted = 0
for cell_data in NASA_CELLS:
    existing = db.query(BatteryCell).filter_by(cell_id=cell_data["cell_id"]).first()
    if existing is None:
        cell = BatteryCell(
            cell_id=cell_data["cell_id"],
            data_source=DataSourceEnum.nasa,
            nominal_capacity_ah=cell_data["nominal_capacity_ah"],
            chemistry=cell_data["chemistry"],
            notes="NASA PCoE Li-ion Battery Aging Dataset",
            is_synthetic=False,
        )
        db.add(cell)
        inserted += 1

db.commit()
db.close()
print(f"  ✓ Seeded {inserted} NASA cells (duplicates skipped)")
print("Database ready at: voltsense_dev.db")
