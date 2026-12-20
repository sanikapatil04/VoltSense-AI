"""Verify processed parquet files and SOH/RUL calculations."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import numpy as np

PROC = Path("data/processed")

print("=" * 60)
print("Processed Data Verification")
print("=" * 60)

# Load discharge cycles
cycles = pd.read_parquet(PROC / "discharge_cycles.parquet")
features = pd.read_parquet(PROC / "cycle_features.parquet")

print(f"\nDischarge cycles: {len(cycles)} rows")
print(f"Feature matrix  : {len(features)} rows, {len(features.columns)} columns")
print(f"Cells           : {sorted(cycles['cell_id'].unique().tolist())}")

print("\n--- Per-cell SOH/RUL summary ---")
for cell_id, g in cycles.groupby("cell_id"):
    g = g.sort_values("cycle_index")
    n = len(g)
    soh_first = g["soh_pct"].iloc[0] if "soh_pct" in g.columns else None
    soh_last  = g["soh_pct"].iloc[-1] if "soh_pct" in g.columns else None
    q_init    = g["q_initial_ah"].iloc[0] if "q_initial_ah" in g.columns else None
    censored  = g["is_censored"].iloc[0] if "is_censored" in g.columns else None
    eol_cycle = g["eol_cycle_index"].dropna().iloc[0] if ("eol_cycle_index" in g.columns and g["eol_cycle_index"].notna().any()) else None

    print(f"  {cell_id}: {n} cycles | "
          f"SOH {soh_first:.1f}%→{soh_last:.1f}% | "
          f"Q_init={q_init:.4f} Ah | "
          f"EOL={'cycle '+str(int(eol_cycle)) if eol_cycle else 'NOT REACHED'} | "
          f"RUL={'CENSORED' if censored else 'labelled'}")

print("\n--- SOH formula check (B0005, cycle 0) ---")
b5 = cycles[cycles["cell_id"] == "B0005"].sort_values("cycle_index").iloc[0]
expected_soh = 100.0  # first cycle should be ~100%
print(f"  SOH at cycle 0: {b5['soh_pct']:.4f}% (expected ~100%)")
assert abs(b5["soh_pct"] - 100.0) < 2.0, f"SOH at cycle 0 is {b5['soh_pct']:.2f}%, expected ~100%"
print("  ✓ SOH formula verified")

print("\n--- Feature columns ---")
feat_cols = [c for c in features.columns if c not in ("cell_id", "cycle_index", "soh_pct", "rul_cycles", "is_censored")]
print(f"  {feat_cols[:8]} ... ({len(feat_cols)} total)")

print("\n--- NaN check ---")
for col in ["soh_pct", "capacity_ah", "discharge_duration_s"]:
    if col in cycles.columns:
        n_nan = cycles[col].isna().sum()
        print(f"  {col}: {n_nan} NaN values out of {len(cycles)}")

print("\n✓ All checks passed.")
print("=" * 60)
