# VoltSense AI — API Reference

**Base URL (local):** `http://localhost:8000`  
**OpenAPI docs:** `http://localhost:8000/docs`  
**ReDoc:** `http://localhost:8000/redoc`

---

## Endpoints

### GET /health

Service health check.

**Response 200:**
```json
{
  "status": "ok",
  "version": "0.1.0",
  "db_connected": true,
  "soh_model_loaded": true,
  "rul_model_loaded": true,
  "simulation_ready": true
}
```

---

### GET /metrics

Dataset and prediction statistics.

**Response 200:**
```json
{
  "n_cells": 4,
  "n_cycles_total": 636,
  "n_predictions_total": 0,
  "n_simulation_runs": 0,
  "n_recommendations": 0
}
```

---

### GET /cells

List all registered battery cells.

**Response 200:** Array of `BatteryCellResponse`.

---

### GET /cells/{cell_id}/cycles

Discharge cycle summaries for one cell.

**Path params:** `cell_id` (e.g. `B0005`)  
**Query params:** `limit` (default 500)  
**Response 200:** Array of `CycleSummaryResponse`.  
**Response 404:** Cell not found.

---

### POST /predict/soh

Predict State of Health.

**Request body:**
```json
{
  "features": {
    "cell_id": "B0005",
    "cycle_index": 100,
    "discharge_duration_s": 3600.0,
    "mean_temperature_c": 25.0,
    "mean_voltage_v": 3.8,
    "capacity_ah": 1.9
  }
}
```

**Response 200:**
```json
{
  "request_id": "uuid",
  "cell_id": "B0005",
  "cycle_index": 100,
  "predicted_soh_pct": 92.4,
  "model_used": "gb_soh",
  "result_type": "experimental_model_output",
  "scope": "individual_battery_cell_laboratory_conditions",
  "imputed_features": ["time_to_3_5v_s", "ica_peak_dqdv"],
  "feature_quality": "partial",
  "warning": null
}
```

**Response fields:**

| Field | Type | Meaning |
|---|---|---|
| `predicted_soh_pct` | float | Predicted state of health, percent of nominal capacity |
| `model_used` | string | Model identifier (`gb_soh`) |
| `imputed_features` | string[] | Features absent from the request that were filled with training-data medians |
| `feature_quality` | string | `full` = all 22 features supplied; `partial` = only basic features imputed; `basic` = time-series features imputed (degraded accuracy) |
| `warning` | string \| null | Present only when prediction quality is reduced |

**Response 503:** Model not loaded (never returns fabricated values).

---

### POST /predict/rul

Predict Remaining Useful Life (cycles until SOH < `eol_threshold_pct`).

Same request body structure as `/predict/soh` (all 22 features accepted;
missing values are median-imputed and reported in `imputed_features`).

**Response 200 — labelled cell (e.g. B0005, B0006):**
```json
{
  "request_id": "uuid",
  "cell_id": "B0005",
  "cycle_index": 100,
  "predicted_rul_cycles": 290.1,
  "is_censored": false,
  "input_cell_is_censored": false,
  "rul_status": "labelled",
  "model_used": "gb_rul",
  "result_type": "experimental_model_output",
  "scope": "individual_battery_cell_laboratory_conditions",
  "imputed_features": [],
  "feature_quality": "full",
  "eol_threshold_pct": 70.0,
  "warning": null
}
```

**Response 200 — censored cell (B0007, B0018):**
```json
{
  "request_id": "uuid",
  "cell_id": "B0007",
  "cycle_index": 100,
  "predicted_rul_cycles": null,
  "is_censored": true,
  "input_cell_is_censored": true,
  "rul_status": "censored",
  "model_used": "gb_rul",
  "result_type": "experimental_model_output",
  "scope": "individual_battery_cell_laboratory_conditions",
  "imputed_features": [],
  "feature_quality": "n/a",
  "eol_threshold_pct": 70.0,
  "warning": "Cell 'B0007' never reached the 70% SOH end-of-life threshold in the observed dataset. RUL is right-censored: the true remaining useful life is unknown. No RUL prediction is returned (PROJECT_RULE 1 — no fabricated results)."
}
```

**Response 200 — unknown cell ID:**
```json
{
  "request_id": "uuid",
  "cell_id": "UNKNOWN_X",
  "cycle_index": 100,
  "predicted_rul_cycles": 290.1,
  "is_censored": false,
  "input_cell_is_censored": false,
  "rul_status": "unknown_cell",
  "model_used": "gb_rul",
  "result_type": "experimental_model_output",
  "scope": "individual_battery_cell_laboratory_conditions",
  "imputed_features": [],
  "feature_quality": "full",
  "eol_threshold_pct": 70.0,
  "warning": "Cell 'UNKNOWN_X' is not in the processed dataset. Censoring status is unknown. The model prediction is provided but cannot be verified against observed data."
}
```

**Response fields:**

| Field | Type | Meaning |
|---|---|---|
| `predicted_rul_cycles` | float \| null | Predicted cycles to EOL. **Always `null` when `rul_status` is `censored`.** |
| `is_censored` | bool | Whether the prediction itself is a censored (non-numeric) result |
| `input_cell_is_censored` | bool | Whether the requested cell has no observed EOL in the training data |
| `rul_status` | string | `labelled` — cell has observed EOL, prediction is valid; `censored` — cell never reached EOL, **no numerical RUL is returned**; `unknown_cell` — cell not in the processed dataset, model output is provided but unverified |
| `imputed_features` | string[] | Features filled with training-data medians |
| `feature_quality` | string | `full` \| `partial` \| `basic`; `n/a` for censored responses |
| `eol_threshold_pct` | float | SOH threshold defining end-of-life (70.0 for the NASA PCoE dataset) |
| `warning` | string \| null | Human-readable explanation for censored or unknown-cell results |

**Response 503:** RUL model not loaded (never returns fabricated values).

**Censoring note:** B0007 and B0018 never reached the 70% SOH EOL threshold
in the observed dataset, so their true RUL is right-censored. The API returns
`predicted_rul_cycles: null` for these cells rather than an unverifiable
model extrapolation.

---

### POST /simulate

Run degradation simulation.

**Request body:**
```json
{
  "scenario": "daily_slow_charge",
  "n_cycles": 1000,
  "include_uncertainty": true,
  "n_monte_carlo": 200
}
```

Scenario options: `daily_slow_charge`, `daily_fast_charge`, `hot_climate`,
`cold_climate`, `mixed`, `nasa_reference`, `custom`.

For `custom`, provide `charge_c_rate`, `discharge_c_rate`, `temperature_c`,
`dod`, `v_upper`, `v_lower`, `n_cycles`.

**Response 200:**
```json
{
  "request_id": "uuid",
  "scenario_label": "MODEL_EXTRAPOLATION",
  "n_cycles": 600,
  "eol_cycle": 128,
  "final_soh_pct": 0.0,
  "cycles": [0, 1, ...],
  "capacity_ah": [2.0, 1.9953, ...],
  "soh_pct": [100.0, 99.76, ...],
  "calibration_horizon_cycles": 168,
  "result_type": "MODEL_SIMULATION",
  "scope_note": "Operating conditions match the NASA calibration setup (~24 °C, 0.5C charge, 2C discharge, full DoD), but simulating 600 cycles extrapolates beyond the 168-cycle calibration horizon."
}
```

`scenario_label` is `CALIBRATION_CONDITIONS` **only** when both operating
conditions match the NASA calibration setup and `n_cycles <= calibration_horizon_cycles`
(168 cycles). Otherwise it is `MODEL_EXTRAPOLATION`.

---

### POST /recommend

Intelligent charging recommendation.

**Request body:**
```json
{
  "temperature_c": 25.0,
  "discharge_c_rate": 1.0,
  "dod": 0.8,
  "v_upper": 4.20,
  "v_lower": 2.75,
  "n_cycles_to_simulate": 1000,
  "max_charge_time_h": 2.0,
  "current_soh_pct": 88.5
}
```

**Response 200:**
```json
{
  "request_id": "uuid",
  "recommended_strategy": {
    "name": "standard_charge",
    "charge_c_rate": 0.5,
    "estimated_charge_time_h": 1.6,
    "estimated_eol_cycle": 274,
    "rank": 2
  },
  "explanation": "Recommended strategy: ...",
  "constraint_applied": true,
  "result_type": "MODEL_SIMULATION_RECOMMENDATION"
}
```

---

### GET /runs

List recent simulation runs (last 50).

**Response 200:** Array of `SimulationRunSummary`.

---

## Error Response Format

All errors return a consistent JSON structure:

```json
{
  "error": "Service unavailable",
  "detail": "SOH model is not loaded. Run the training pipeline first.",
  "request_id": "uuid"
}
```

---

## Running the API

### Local development (SQLite, no Docker required)

```powershell
# Configure .env with DATABASE_URL=sqlite:///./voltsense_dev.db
python scripts/init_sqlite_db.py
# Optional if data/processed/discharge_cycles.parquet exists:
python scripts/populate_cycles.py

# Start API
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

### PostgreSQL / Docker Compose

```powershell
# Start PostgreSQL
docker compose -f infra/docker-compose.yml up -d postgres

# Apply migrations
cd backend; alembic upgrade head; cd ..

# Seed database
python scripts/seed_db.py

# Start API (development)
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

# Or via Docker Compose (full stack)
docker compose -f infra/docker-compose.yml up -d --build
```
