"""
Live endpoint test script.
Run after starting the backend: uvicorn backend.app.main:app --port 8000
"""

import json
import urllib.request
import urllib.error

BASE = "http://127.0.0.1:8000"


def get(path):
    try:
        with urllib.request.urlopen(BASE + path, timeout=15) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())
    except Exception as e:
        return None, str(e)


def post(path, data):
    try:
        body = json.dumps(data).encode()
        req = urllib.request.Request(
            BASE + path, data=body,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())
    except Exception as e:
        return None, str(e)


def run_all():
    print("=" * 60)
    print("VoltSense AI — Live Endpoint Tests")
    print("=" * 60)

    # ── GET /health ───────────────────────────────────────────
    s, d = get("/health")
    print(f"\n✓ GET /health  -> {s}")
    for k in ["status", "db_connected", "soh_model_loaded", "simulation_ready"]:
        print(f"  {k}: {d.get(k)}")

    # ── GET /metrics ──────────────────────────────────────────
    s, d = get("/metrics")
    print(f"\n✓ GET /metrics  -> {s}")
    for k, v in d.items():
        print(f"  {k}: {v}")

    # ── GET /cells ─────────────────────────────────────────────
    s, d = get("/cells")
    print(f"\n✓ GET /cells  -> {s}  ({len(d) if isinstance(d, list) else '?'} cells)")
    if isinstance(d, list):
        for c in d:
            print(f"  {c['cell_id']} | {c['data_source']} | {c['chemistry']} | {c['nominal_capacity_ah']} Ah")

    # ── GET /cells/B0005/cycles ────────────────────────────────
    s, d = get("/cells/B0005/cycles?limit=5")
    print(f"\n✓ GET /cells/B0005/cycles  -> {s}")
    if isinstance(d, list):
        print(f"  Returned {len(d)} cycles (limit=5)")
    else:
        print(f"  Response: {str(d)[:100]}")

    # ── POST /predict/soh (no model — expect 503) ─────────────
    s, d = post("/predict/soh", {
        "features": {
            "cell_id": "B0005",
            "cycle_index": 100,
            "mean_temperature_c": 25.0,
            "capacity_ah": 1.9,
            "mean_voltage_v": 3.8,
            "discharge_duration_s": 3600.0
        }
    })
    expected = "✓" if s in (200, 503) else "✗"
    print(f"\n{expected} POST /predict/soh  -> {s}")
    if s == 200:
        print(f"  predicted_soh_pct: {d.get('predicted_soh_pct')}")
        print(f"  model_used: {d.get('model_used')}")
    elif s == 503:
        print(f"  (Expected — model not trained yet)")
        print(f"  detail: {str(d.get('detail',''))[:80]}")

    # ── POST /predict/rul (no model — expect 503) ─────────────
    s, d = post("/predict/rul", {
        "features": {"cell_id": "B0005", "cycle_index": 100, "capacity_ah": 1.9}
    })
    expected = "✓" if s in (200, 503) else "✗"
    print(f"\n{expected} POST /predict/rul  -> {s} (expected 503 — model not trained)")

    # ── POST /simulate (custom - NASA-like conditions) ─────────
    s, d = post("/simulate", {
        "scenario": "custom",
        "charge_c_rate": 0.5,
        "discharge_c_rate": 2.0,
        "temperature_c": 24.0,
        "dod": 1.0,
        "v_upper": 4.20,
        "v_lower": 2.70,
        "n_cycles": 600
    })
    print(f"\n{'✓' if s == 200 else '✗'} POST /simulate (custom)  -> {s}")
    if s == 200:
        label = d.get("scenario_label")
        eol = d.get("eol_cycle")
        final_soh = d.get("final_soh_pct")
        soh_arr = d.get("soh_pct", [])
        cap_arr = d.get("capacity_ah", [])
        print(f"  scenario_label: {label}")
        print(f"  eol_cycle: {eol}")
        print(f"  final_soh_pct: {final_soh:.2f}%")
        print(f"  soh[0]: {soh_arr[0]:.2f}% (should be ~100)")
        print(f"  capacity[0]: {cap_arr[0]:.4f} Ah")
        print(f"  capacity[-1]: {cap_arr[-1]:.4f} Ah")
        # Verify monotonically decreasing
        import numpy as np
        cap = np.array(cap_arr)
        mono = bool(np.all(np.diff(cap) <= 1e-9))
        print(f"  capacity monotonically non-increasing: {mono}")
    else:
        print(f"  Error: {str(d)[:200]}")

    # ── POST /simulate (preset: hot_climate) ──────────────────
    s, d = post("/simulate", {"scenario": "hot_climate"})
    print(f"\n{'✓' if s == 200 else '✗'} POST /simulate (hot_climate preset)  -> {s}")
    if s == 200:
        print(f"  scenario_label: {d.get('scenario_label')} (must be MODEL_EXTRAPOLATION)")
        print(f"  eol_cycle: {d.get('eol_cycle')}")
        print(f"  final_soh_pct: {d.get('final_soh_pct'):.2f}%")

    # ── POST /simulate (preset: cold_climate) ─────────────────
    s, d = post("/simulate", {"scenario": "cold_climate"})
    print(f"\n{'✓' if s == 200 else '✗'} POST /simulate (cold_climate preset)  -> {s}")
    if s == 200:
        print(f"  scenario_label: {d.get('scenario_label')}")
        print(f"  eol_cycle: {d.get('eol_cycle')}")

    # ── POST /simulate (preset: nasa_reference) ───────────────
    s, d = post("/simulate", {"scenario": "nasa_reference"})
    print(f"\n{'✓' if s == 200 else '✗'} POST /simulate (nasa_reference)  -> {s}")
    if s == 200:
        print(f"  scenario_label: {d.get('scenario_label')} (should be CALIBRATION_CONDITIONS)")
        print(f"  eol_cycle: {d.get('eol_cycle')}")

    # ── POST /recommend ────────────────────────────────────────
    s, d = post("/recommend", {
        "temperature_c": 25.0,
        "discharge_c_rate": 1.0,
        "dod": 0.8,
        "v_upper": 4.20,
        "v_lower": 2.75,
        "n_cycles_to_simulate": 1000,
        "max_charge_time_h": 2.0,
        "current_soh_pct": 88.5
    })
    print(f"\n{'✓' if s == 200 else '✗'} POST /recommend  -> {s}")
    if s == 200:
        rec = d.get("recommended_strategy", {})
        print(f"  recommended_strategy: {rec.get('name')}")
        print(f"  charge_c_rate: {rec.get('charge_c_rate')}C")
        print(f"  estimated_charge_time_h: {rec.get('estimated_charge_time_h'):.2f} h")
        print(f"  estimated_eol_cycle: {rec.get('estimated_eol_cycle')}")
        print(f"  rank: {rec.get('rank')}")
        print(f"  constraint_applied: {d.get('constraint_applied')}")
        print(f"  n_strategies_evaluated: {len(d.get('all_strategies', []))}")
        expl = d.get("explanation", "")
        print(f"  explanation snippet: {expl[:120]}...")
    else:
        print(f"  Error: {str(d)[:200]}")

    # ── GET /runs ──────────────────────────────────────────────
    s, d = get("/runs")
    print(f"\n{'✓' if s == 200 else '✗'} GET /runs  -> {s}  ({len(d) if isinstance(d, list) else '?'} runs)")

    # ── Input validation test ──────────────────────────────────
    s, d = post("/recommend", {
        "temperature_c": 99.0,  # > 60 max — should be 422
        "discharge_c_rate": 1.0,
        "dod": 0.8,
        "v_upper": 4.20,
        "v_lower": 2.75
    })
    print(f"\n{'✓' if s == 422 else '✗'} Input validation (temp=99°C)  -> {s} (expected 422)")

    # ── v_upper < v_lower validation ───────────────────────────
    s, d = post("/simulate", {
        "scenario": "custom", "v_upper": 2.0, "v_lower": 3.0, "n_cycles": 100
    })
    print(f"{'✓' if s == 422 else '✗'} Input validation (v_upper < v_lower)  -> {s} (expected 422)")

    print("\n" + "=" * 60)
    print("Endpoint test complete.")
    print("=" * 60)


if __name__ == "__main__":
    run_all()
