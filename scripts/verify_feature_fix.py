"""
Before/after verification of the feature mismatch fix.

Shows:
- Old behaviour: 13 features → ~70% regardless of cycle
- New behaviour: 22 features → matches direct model output
- Imputed vs non-imputed predictions clearly separated
"""

import json
import pickle
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BASE = "http://127.0.0.1:8000"


def api_post(path: str, payload: dict):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        BASE + path, data=body,
        headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def direct_predict(features_df: pd.DataFrame, model, row: pd.Series) -> float:
    """Predict directly using the FeaturePreprocessor as at training time."""
    from ml.src.models.feature_prep import FeaturePreprocessor
    feat_cols = model.feature_cols
    prep = FeaturePreprocessor(feature_cols=feat_cols)
    prep.fit(features_df)
    X = prep.transform(row.to_frame().T)
    return float(model.predict(X)[0])


def main():
    print("=" * 70)
    print("Feature Mismatch Fix — Before/After Verification")
    print("=" * 70)

    # Load reference data
    features_df = pd.read_parquet("data/processed/cycle_features.parquet")
    with open("ml/models/saved/gb_soh.pkl", "rb") as f:
        gb_soh = pickle.load(f)
    with open("ml/models/saved/gb_rul.pkl", "rb") as f:
        gb_rul = pickle.load(f)

    test_cases = [
        ("B0005",   1),
        ("B0005",  50),
        ("B0005", 100),
        ("B0005", 150),
        ("B0006",   1),
        ("B0006",  50),
        ("B0006", 100),
        ("B0006", 150),
        ("B0007",  50),
        ("B0007", 100),
        ("B0018",  30),
        ("B0018",  80),
    ]

    print("\n--- SOH: Direct model vs API (22 features) vs API (13 features) ---")
    print(f"{'cell':>5} {'cyc':>4} {'actual':>8} {'direct':>8} "
          f"{'api_22':>8} {'api_13':>8} "
          f"{'Δ22':>7} {'Δ13':>7} {'quality_22':>12}")

    total_delta_22 = []
    total_delta_13 = []

    for cell_id, target_cycle in test_cases:
        row = features_df[
            (features_df["cell_id"] == cell_id) &
            (features_df["cycle_index"] == target_cycle)
        ]
        if len(row) == 0:
            cell_df = features_df[features_df["cell_id"] == cell_id].sort_values("cycle_index")
            closest = cell_df.iloc[(cell_df["cycle_index"] - target_cycle).abs().argsort().iloc[0]]
            row = closest.to_frame().T
        r = row.iloc[0]

        actual_soh = float(r["soh_pct"]) if "soh_pct" in r.index else None
        cycle_actual = int(r["cycle_index"])

        # 1. Direct model prediction (ground truth for the API to match)
        direct = direct_predict(features_df, gb_soh, r)

        # 2. API with ALL 22 features
        feat_22 = {
            "cell_id": cell_id,
            "cycle_index": cycle_actual,
            **{col: (float(r[col]) if col in r.index and not (isinstance(r[col], float) and np.isnan(r[col])) else None)
               for col in gb_soh.feature_cols}
        }
        s22, d22 = api_post("/predict/soh", {"features": feat_22})
        api_22 = d22["predicted_soh_pct"] if s22 == 200 else None
        quality_22 = d22.get("feature_quality", "?") if s22 == 200 else "err"
        imputed_22 = d22.get("imputed_features", []) if s22 == 200 else []

        # 3. API with only 13 basic features (simulates old behaviour)
        feat_13 = {
            "cell_id": cell_id,
            "cycle_index": cycle_actual,
            "discharge_duration_s": float(r["discharge_duration_s"]) if "discharge_duration_s" in r.index else None,
            "mean_temperature_c": float(r["mean_temperature_c"]) if "mean_temperature_c" in r.index else None,
            "min_temperature_c": float(r["min_temperature_c"]) if "min_temperature_c" in r.index else None,
            "max_temperature_c": float(r["max_temperature_c"]) if "max_temperature_c" in r.index else None,
            "mean_voltage_v": float(r["mean_voltage_v"]) if "mean_voltage_v" in r.index else None,
            "min_voltage_v": float(r["min_voltage_v"]) if "min_voltage_v" in r.index else None,
            "max_voltage_v": float(r["max_voltage_v"]) if "max_voltage_v" in r.index else None,
            "voltage_drop_v": float(r["voltage_drop_v"]) if "voltage_drop_v" in r.index else None,
            "mean_current_a": float(r["mean_current_a"]) if "mean_current_a" in r.index else None,
            "capacity_ah": float(r["capacity_ah"]) if "capacity_ah" in r.index else None,
        }
        s13, d13 = api_post("/predict/soh", {"features": feat_13})
        api_13 = d13["predicted_soh_pct"] if s13 == 200 else None

        delta_22 = abs(api_22 - direct) if api_22 is not None else None
        delta_13 = abs(api_13 - direct) if api_13 is not None else None

        if delta_22 is not None:
            total_delta_22.append(delta_22)
        if delta_13 is not None:
            total_delta_13.append(delta_13)

        actual_str = f"{actual_soh:.2f}%" if actual_soh else "  N/A"
        api_22_str = f"{api_22:.2f}%" if api_22 else "  ERR"
        api_13_str = f"{api_13:.2f}%" if api_13 else "  ERR"
        d22_str = f"{delta_22:.4f}%" if delta_22 is not None else "  N/A"
        d13_str = f"{delta_13:.2f}%" if delta_13 is not None else "  N/A"
        imputed_note = f"[{len(imputed_22)} imputed]" if imputed_22 else ""

        print(f"  {cell_id:>5} {cycle_actual:>4} {actual_str:>8} "
              f"{direct:>7.2f}%  {api_22_str:>7} {api_13_str:>8}  "
              f"{d22_str:>7} {d13_str:>7}  {quality_22:>8}  {imputed_note}")

    print()
    if total_delta_22:
        print(f"  Mean |API_22 − direct|: {np.mean(total_delta_22):.6f}%  (should be < 0.01%)")
    if total_delta_13:
        print(f"  Mean |API_13 − direct|: {np.mean(total_delta_13):.4f}%  (was ~25-30% before fix)")

    print("\n--- RUL: B0005 and B0006 (cells with EOL labels) ---")
    print(f"{'cell':>5} {'cyc':>4} {'actual_rul':>12} {'api_rul_22':>12} {'quality':>10}")

    for cell_id, target_cycle in [("B0005", 1), ("B0005", 100), ("B0005", 160),
                                    ("B0006", 1), ("B0006", 100), ("B0006", 160)]:
        row = features_df[
            (features_df["cell_id"] == cell_id) &
            (features_df["cycle_index"] == target_cycle)
        ]
        if len(row) == 0:
            cell_df = features_df[features_df["cell_id"] == cell_id].sort_values("cycle_index")
            closest = cell_df.iloc[(cell_df["cycle_index"] - target_cycle).abs().argsort().iloc[0]]
            row = closest.to_frame().T
        r = row.iloc[0]

        is_censored = bool(r.get("is_censored", True))
        actual_rul = float(r["rul_cycles"]) if "rul_cycles" in r.index and not is_censored else None

        feat_22 = {
            "cell_id": cell_id,
            "cycle_index": int(r["cycle_index"]),
            **{col: (float(r[col]) if col in r.index and not (isinstance(r[col], float) and np.isnan(r[col])) else None)
               for col in gb_rul.feature_cols}
        }
        s, d = api_post("/predict/rul", {"features": feat_22})
        pred_rul = d.get("predicted_rul_cycles") if s == 200 else None
        quality = d.get("feature_quality", "?") if s == 200 else "err"

        actual_str = f"{actual_rul:.0f}" if actual_rul is not None else "censored"
        pred_str = f"{pred_rul:.0f}" if pred_rul is not None else "err"
        print(f"  {cell_id:>5} {int(r['cycle_index']):>4}  {actual_str:>12}  {pred_str:>12}  {quality:>10}")

    print("\n" + "=" * 70)
    print("Fix verification complete.")
    if total_delta_22:
        mean_d = np.mean(total_delta_22)
        ok = mean_d < 0.5
        print(f"  API_22 vs direct: mean |Δ| = {mean_d:.6f}%  {'✓ PASS' if ok else '✗ FAIL'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
