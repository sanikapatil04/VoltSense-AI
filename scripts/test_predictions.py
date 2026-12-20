"""
Test live SOH and RUL predictions against the trained model.
Run after training: python scripts/test_predictions.py
"""

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BASE = "http://127.0.0.1:8000"


def post(path, payload):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        BASE + path, data=body,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return r.status, json.loads(r.read())


print("=" * 65)
print("VoltSense AI — Live Prediction Tests (Real Model Output)")
print("=" * 65)

# Check health first
_, health = get("/health")
print(f"\nHealth  : {health['status']}")
print(f"SOH model loaded : {health['soh_model_loaded']}")
print(f"RUL model loaded : {health['rul_model_loaded']}")

if not health["soh_model_loaded"]:
    print("\n✗ SOH model not loaded. Run training first.")
    sys.exit(1)

# Load some real cycle features from processed data for realistic inputs
import pandas as pd
features_df = pd.read_parquet("data/processed/cycle_features.parquet")

print("\n--- SOH Predictions on Real Cycle Features ---")
test_cases = [
    ("B0005", 0),    # Very early cycle — expect ~100% SOH
    ("B0005", 100),  # Mid cycle
    ("B0005", 160),  # Late cycle — B0005 degrades heavily
    ("B0006", 0),
    ("B0006", 100),
    ("B0007", 100),
    ("B0018", 50),
]

soh_errors = []
for cell_id, cycle_idx in test_cases:
    row = features_df[
        (features_df["cell_id"] == cell_id) &
        (features_df["cycle_index"] == cycle_idx)
    ]
    if len(row) == 0:
        # Find closest available cycle
        cell_df = features_df[features_df["cell_id"] == cell_id].sort_values("cycle_index")
        if len(cell_df) == 0:
            print(f"  {cell_id} cycle {cycle_idx}: no data")
            continue
        row = cell_df.iloc[[0]] if cycle_idx == 0 else cell_df.iloc[[-1]]

    r = row.iloc[0]
    actual_soh = r.get("soh_pct", None)

    # Build feature payload from actual data
    feat = {
        "cell_id": cell_id,
        "cycle_index": int(r["cycle_index"]),
        "discharge_duration_s": float(r["discharge_duration_s"]) if "discharge_duration_s" in r and str(r["discharge_duration_s"]) != "nan" else None,
        "mean_temperature_c": float(r["mean_temperature_c"]) if "mean_temperature_c" in r and str(r["mean_temperature_c"]) != "nan" else None,
        "mean_voltage_v": float(r["mean_voltage_v"]) if "mean_voltage_v" in r and str(r["mean_voltage_v"]) != "nan" else None,
        "capacity_ah": float(r["capacity_ah"]) if "capacity_ah" in r and str(r["capacity_ah"]) != "nan" else None,
        "voltage_drop_v": float(r["voltage_drop_v"]) if "voltage_drop_v" in r and str(r["voltage_drop_v"]) != "nan" else None,
        "mean_current_a": float(r["mean_current_a"]) if "mean_current_a" in r and str(r["mean_current_a"]) != "nan" else None,
    }

    s, d = post("/predict/soh", {"features": feat})
    if s == 200:
        pred_soh = d["predicted_soh_pct"]
        err = abs(pred_soh - actual_soh) if actual_soh is not None else None
        soh_errors.append(err)
        err_str = f"error={err:.2f}%" if err is not None else ""
        print(f"  {cell_id} cycle {int(r['cycle_index']):3d}: "
              f"predicted={pred_soh:.2f}%  actual={actual_soh:.2f}%  {err_str}")
    else:
        print(f"  {cell_id} cycle {cycle_idx}: FAILED {s} — {d.get('detail','')[:60]}")

valid_errors = [e for e in soh_errors if e is not None]
if valid_errors:
    import numpy as np
    print(f"\n  Mean absolute error on these samples: {np.mean(valid_errors):.3f}%")
    print(f"  Max absolute error: {np.max(valid_errors):.3f}%")
    print("  NOTE: These are in-sample estimates (same cells used in training).")
    print("  True LOCO evaluation metrics are in docs/model_comparison.csv")

print("\n--- RUL Predictions on Real Cycle Features ---")
rul_cases = [
    ("B0005", 0),    # Early — expect high RUL
    ("B0005", 100),  # Mid
    ("B0005", 160),  # Late — expect low RUL
    ("B0006", 0),
    ("B0006", 100),
]

for cell_id, cycle_idx in rul_cases:
    row = features_df[
        (features_df["cell_id"] == cell_id) &
        (features_df["cycle_index"] == cycle_idx)
    ]
    if len(row) == 0:
        cell_df = features_df[features_df["cell_id"] == cell_id].sort_values("cycle_index")
        row = cell_df.iloc[[0]] if cycle_idx == 0 else cell_df.iloc[[-1]]

    r = row.iloc[0]
    actual_rul = r.get("rul_cycles", None)
    is_censored = r.get("is_censored", False)

    if is_censored:
        print(f"  {cell_id} cycle {int(r['cycle_index']):3d}: CENSORED (EOL not reached) — skipping RUL prediction")
        continue

    feat = {
        "cell_id": cell_id,
        "cycle_index": int(r["cycle_index"]),
        "discharge_duration_s": float(r["discharge_duration_s"]) if "discharge_duration_s" in r and str(r["discharge_duration_s"]) != "nan" else None,
        "mean_temperature_c": float(r["mean_temperature_c"]) if "mean_temperature_c" in r and str(r["mean_temperature_c"]) != "nan" else None,
        "capacity_ah": float(r["capacity_ah"]) if "capacity_ah" in r and str(r["capacity_ah"]) != "nan" else None,
        "mean_voltage_v": float(r["mean_voltage_v"]) if "mean_voltage_v" in r and str(r["mean_voltage_v"]) != "nan" else None,
    }

    s, d = post("/predict/rul", {"features": feat})
    if s == 200:
        pred_rul = d["predicted_rul_cycles"]
        err = abs(pred_rul - actual_rul) if actual_rul is not None else None
        err_str = f"error={err:.1f} cycles" if err is not None else ""
        print(f"  {cell_id} cycle {int(r['cycle_index']):3d}: "
              f"predicted={pred_rul:.1f} cycles  actual={actual_rul:.1f} cycles  {err_str}")
    else:
        print(f"  {cell_id} cycle {cycle_idx}: FAILED {s} — {d.get('detail','')[:60]}")

print("\n--- LOCO Evaluation Results (from docs/model_comparison.csv) ---")
try:
    comparison = pd.read_csv("docs/model_comparison.csv")
    print(comparison.to_string(index=False))
except Exception as e:
    print(f"  Could not load: {e}")

print("\n" + "=" * 65)
print("All prediction tests complete.")
print("=" * 65)
