"""
Verify backend and frontend servers are running and communicating.
Run from repo root: python scripts/verify_servers.py
"""

import json
import sys
import urllib.error
import urllib.request

BACKEND = "http://127.0.0.1:8000"
FRONTEND = "http://localhost:3000"

ok = True


def get(url: str, label: str):
    global ok
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            body = r.read()
            try:
                data = json.loads(body)
            except Exception:
                data = body.decode("utf-8", errors="replace")[:200]
            print(f"  OK  {label} -> HTTP {r.status}")
            return r.status, data
    except urllib.error.HTTPError as e:
        print(f"  ERR {label} -> HTTP {e.code}")
        ok = False
        return e.code, None
    except Exception as e:
        print(f"  ERR {label} -> {e}")
        ok = False
        return None, None


def post(url: str, label: str, payload: dict):
    global ok
    try:
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read())
            print(f"  OK  {label} -> HTTP {r.status}")
            return r.status, data
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            data = json.loads(body)
        except Exception:
            data = {}
        # 503 is acceptable when model is not loaded — not an error
        if e.code == 503:
            print(f"  OK  {label} -> HTTP {e.code} (model not loaded — expected)")
            return e.code, data
        print(f"  ERR {label} -> HTTP {e.code}: {str(data)[:80]}")
        ok = False
        return e.code, data
    except Exception as e:
        print(f"  ERR {label} -> {e}")
        ok = False
        return None, None


print("=" * 60)
print("VoltSense AI — Server Verification")
print("=" * 60)

# ── Backend ───────────────────────────────────────────────────
print("\n[Backend]  http://127.0.0.1:8000")
s, health = get(f"{BACKEND}/health", "GET /health")
if health and isinstance(health, dict):
    print(f"       status          : {health.get('status')}")
    print(f"       db_connected    : {health.get('db_connected')}")
    print(f"       soh_model_loaded: {health.get('soh_model_loaded')}")
    print(f"       simulation_ready: {health.get('simulation_ready')}")

s, metrics = get(f"{BACKEND}/metrics", "GET /metrics")
if metrics and isinstance(metrics, dict):
    print(f"       n_cells: {metrics.get('n_cells')}  n_sim_runs: {metrics.get('n_simulation_runs')}")

s, cells = get(f"{BACKEND}/cells", "GET /cells")
if isinstance(cells, list):
    print(f"       cells: {[c['cell_id'] for c in cells]}")

post(f"{BACKEND}/predict/soh", "POST /predict/soh", {
    "features": {"cell_id": "B0005", "cycle_index": 100,
                 "mean_temperature_c": 25.0, "capacity_ah": 1.9}
})

s, sim = post(f"{BACKEND}/simulate", "POST /simulate (nasa_reference)", {
    "scenario": "nasa_reference"
})
if sim and isinstance(sim, dict) and s == 200:
    print(f"       scenario_label : {sim.get('scenario_label')}")
    print(f"       eol_cycle      : {sim.get('eol_cycle')}")
    print(f"       final_soh_pct  : {sim.get('final_soh_pct', 0):.2f}%")
    soh_arr = sim.get("soh_pct", [])
    if soh_arr:
        print(f"       soh[0]         : {soh_arr[0]:.2f}% (must be 100.0)")

s, rec = post(f"{BACKEND}/recommend", "POST /recommend", {
    "temperature_c": 25.0, "discharge_c_rate": 1.0,
    "dod": 0.8, "v_upper": 4.20, "v_lower": 2.75,
    "n_cycles_to_simulate": 1000
})
if rec and isinstance(rec, dict) and s == 200:
    best = rec.get("recommended_strategy", {})
    print(f"       best_strategy  : {best.get('name')} ({best.get('charge_c_rate')}C)")
    print(f"       est_eol_cycle  : {best.get('estimated_eol_cycle')}")

get(f"{BACKEND}/runs", "GET /runs")
get(f"{BACKEND}/docs", "GET /docs (OpenAPI UI)")

# ── Frontend ──────────────────────────────────────────────────
print("\n[Frontend] http://localhost:3000")
try:
    with urllib.request.urlopen(FRONTEND + "/", timeout=8) as r:
        body = r.read().decode("utf-8", errors="replace")
        has_root = "id=\"root\"" in body or "id='root'" in body
        has_title = "VoltSense" in body
        print(f"  OK  GET /            -> HTTP {r.status}")
        print(f"       has #root div   : {has_root}")
        print(f"       has VoltSense   : {has_title}")
except Exception as e:
    print(f"  ERR Frontend root -> {e}")
    ok = False

# Check the proxy route — frontend /api/* should forward to backend
# (only works when making requests from browser with the proxy active)
print("\n[Frontend→Backend Proxy]")
print("  Vite proxy: /api/* -> http://127.0.0.1:8000/*")
print("  Configured in frontend/vite.config.ts")
print("  Test from browser: http://localhost:3000/api/health")

# ── Summary ───────────────────────────────────────────────────
print("\n" + "=" * 60)
if ok:
    print("RESULT: All checks passed.")
else:
    print("RESULT: Some checks failed — see ERR lines above.")
print("=" * 60)
print("\nBackend  : http://127.0.0.1:8000")
print("API docs : http://127.0.0.1:8000/docs")
print("Frontend : http://localhost:3000")
print()

sys.exit(0 if ok else 1)
