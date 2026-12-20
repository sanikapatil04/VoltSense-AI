# VoltSense AI

**EV Battery State of Health (SOH) & Remaining Useful Life (RUL) Prediction, Semi-Empirical Degradation Simulation, and Charging Recommendations**

Built for **KPIT Sparkle** — an end-to-end engineering prototype trained, evaluated, and calibrated on the public **NASA PCoE Li-ion Battery Aging Dataset** (cells `B0005`, `B0006`, `B0007`, `B0018`).

> **Scope notice:** All ML predictions and simulations describe **individual 18650 LiCoO₂ cells under laboratory conditions**. They are **not** validated EV battery-pack predictions or production Automotive BMS claims.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Proposed Solution](#proposed-solution)
- [Main Features](#main-features)
- [System Architecture & Data Flow](#system-architecture--data-flow)
- [Technology Stack (Verified)](#technology-stack-verified)
- [Dataset & Provenance](#dataset--provenance)
- [AI / ML Methodology](#ai--ml-methodology)
- [Model Evaluation & Actual Results](#model-evaluation--actual-results)
- [Simulation & Recommendation Methodology](#simulation--recommendation-methodology)
- [Installation & Local Execution (Windows & Docker)](#installation--local-execution-windows--docker)
- [API Quick Reference](#api-quick-reference)
- [Testing & Verification](#testing--verification)
- [Project Structure & Documentation](#project-structure--documentation)
- [Limitations](#limitations)
- [Future Scope](#future-scope)
- [Development & Attribution](#development--attribution)

---

## Problem Statement

Lithium-ion battery degradation limits electric vehicle range, resale value, warranty exposure, and total cost of ownership. Conventional BMS implementations often rely on static, rule-based capacity tracking that does not adapt easily to cell-to-cell ageing variability, while black-box ML prototypes frequently suffer from temporal data leakage, fabricated RUL targets for uncensored/right-censored cells, or unlabelled extrapolations beyond training conditions.

## Proposed Solution

VoltSense AI combines three transparent components behind a single FastAPI backend and React dashboard:

1. **Data-driven SOH & RUL prediction** using cell-wise Leave-One-Cell-Out (LOCO) validation, explicit median-imputation reporting (`imputed_features`, `feature_quality`), and right-censoring handling for cells that never reach EOL.
2. **Semi-empirical degradation simulation** (Arrhenius temperature + C-rate + DoD + upper-voltage stress) calibrated via `scipy.optimize` against NASA `B0005`/`B0006`/`B0007` curves, with strict `CALIBRATION_CONDITIONS` vs `MODEL_EXTRAPOLATION` labelling across **both** operating conditions and the **168-cycle calibration horizon**.
3. **Dynamic charging strategy recommendations** evaluating 5 charging C-rates (0.3C–3.0C) through the simulator, ranking them by estimated EOL cycle life, enforcing optional charge-time constraints, and explaining every selection using computed values.

---

## Main Features

- **Overview Dashboard (`/`)** — Live API/database/model/simulator status, dataset counts, and registered NASA cell cards.
- **Battery Explorer (`/explorer`)** — Observed NASA discharge SOH and capacity curves, configurable EOL threshold line, live `/predict/soh` and `/predict/rul` outputs with censoring status and imputed-feature counts.
- **Degradation Simulator (`/simulator`)** — 6 preset scenarios plus custom sliders (charge/discharge C-rate, temperature, DoD, upper voltage, cycle count, optional Monte-Carlo uncertainty bands), explicit scope badges on summary and chart cards, and extrapolation callouts naming the 168-cycle calibration horizon.
- **Charging Advice (`/recommend`)** — Ranks 5 strategies (0.3C–3.0C) dynamically from the simulator with optional maximum charge-time filtering and plain-English computed rationale.
- **Model Health (`/model`)** — Live model/DB availability, measured LOCO validation metrics from `docs/model_comparison.csv`, explicit caveats, MLflow/ONNX CLI instructions, and recent simulation runs from the database.
- **About & Limits (`/about`)** — Dataset citation, SOH/EOL/LOCO definitions, simulation equation, technology stack, and 11 documented limitations.

---

## System Architecture & Data Flow

```mermaid
flowchart TD
    NASA["NASA PCoE .mat files<br/>(B0005, B0006, B0007, B0018)"]
    INGEST["ML Data Pipeline<br/>ml/src/data/cli.py (validate, ingest)"]
    PARQUET["Processed Parquet Files<br/>discharge_cycles & cycle_features"]
    TRAIN["Training & LOCO Evaluation<br/>ml/src/models/cli.py (train)"]
    MODELS["Saved Model Artifacts<br/>gb_soh.pkl, gb_rul.pkl"]
    CAL["Calibration<br/>sim_calibrated_params.json<br/>(168 cycles, B0005-B0007)"]
    SIM["Simulation & Recommendation<br/>Arrhenius + power-law model"]
    DB["Database (SQLAlchemy + Alembic)<br/>SQLite (dev) / PostgreSQL (Docker)"]
    API["FastAPI Backend<br/>backend/app/main.py"]
    UI["React + Vite Dashboard<br/>frontend/src/App.tsx"]
    OPT["Optional Tooling<br/>PyTorch LSTM, XGBoost, MLflow, ONNX, SHAP"]

    NASA --> INGEST
    INGEST --> PARQUET
    PARQUET --> TRAIN
    PARQUET --> DB
    PARQUET --> CAL
    TRAIN --> MODELS
    TRAIN -.-> OPT
    CAL --> SIM
    MODELS --> API
    SIM --> API
    DB --> API
    API --> UI
```

**Data flow summary:**
1. Offline ingestion converts NASA `.mat` discharge cycles into `data/processed/discharge_cycles.parquet` and `data/processed/cycle_features.parquet` (636 discharge cycles, 22 features).
2. Training fits baselines (`LastObservedBaseline`, `LinearExtrapolationBaseline`) and `BatteryGBRegressor` using cell-wise LOCO validation, persisting `gb_soh.pkl`, `gb_rul.pkl` (with embedded training medians), and `docs/model_comparison.csv`.
3. Simulation calibration fits Arrhenius + power-law parameters to `B0005`/`B0006`/`B0007` and stores them in `ml/models/saved/sim_calibrated_params.json`.
4. At runtime, FastAPI loads the saved models, feature medians, cell censoring registry, calibrated parameters, and database (`SQLite` for local dev or `PostgreSQL` via Docker Compose), serving all 6 React dashboard pages over REST.

---

## Technology Stack (Verified)

Every item below reflects its **actual status in the repository**:

| Layer | Technology | Status | Notes |
|---|---|---|---|
| **Runtime** | Python 3.11 | Implemented | Required (`requires-python = ">=3.11"`) |
| **Core ML (active models)** | `scikit-learn` (`GradientBoostingRegressor`) | **Implemented** | Both committed artifacts (`gb_soh.pkl`, `gb_rul.pkl`) use `sklearn.ensemble.GradientBoostingRegressor` |
| **ML (optional backend)** | `xgboost` | Optional | Auto-detected in `ml/src/models/tree_model.py`; falls back to scikit-learn when not installed |
| **Deep Learning** | PyTorch 2-layer LSTM (`ml/src/models/lstm_model.py`) | Implemented (optional / not saved) | Code and tests exist; `torch` is commented out in `requirements.txt`; no `lstm_soh.pkl` artifact is committed |
| **Simulation & Calibration** | `scipy.optimize` (Nelder-Mead) + `numpy` | **Implemented** | Calibrated parameters committed at `ml/models/saved/sim_calibrated_params.json` |
| **Explainability** | `shap` (`ml/src/models/explainability.py`) | Optional | Code exists; requires separate `pip install shap`; not run for committed artifacts |
| **Experiment Tracking** | MLflow (`ml/src/models/mlflow_tracking.py`) | Optional | Integration implemented and optional MLflow service defined in `infra/docker-compose.yml` |
| **Edge Export / Runtime** | ONNX + `onnxruntime` (`ml/src/models/onnx_export.py`) | Optional / software-only demo | Export & benchmark CLI implemented; no `.onnx` model is exported/committed; `skl2onnx` not installed by default |
| **Data Versioning** | DVC (`dvc.yaml`, `.dvcignore`) | Optional / configured | Pipeline stages defined for `ingest`, `train`, and `eda`; raw/processed data are gitignored |
| **Backend API** | FastAPI + Pydantic v2 + Uvicorn | **Implemented** | 9 application endpoints + `/docs` and `/redoc` |
| **ORM & Migrations** | SQLAlchemy 2 + Alembic | **Implemented** | 7 tables defined; migration `0001_initial_schema.py` |
| **Database (local dev)** | SQLite (`sqlite:///./voltsense_dev.db`) | **Implemented** | Local dev path via `scripts/init_sqlite_db.py`; relative paths anchored to repo root |
| **Database (container/prod)** | PostgreSQL 16 (`infra/docker-compose.yml`) | Implemented (Docker) | Configured via `DATABASE_URL` and `psycopg2-binary` |
| **Frontend** | React 18 + TypeScript + Vite 5 + Tailwind CSS + Recharts | **Implemented** | 6 routed pages; Vite proxies `/api` to `http://localhost:8000` |
| **Testing** | `pytest` + `vitest` + `tsc --noEmit` | **Implemented** | 272 Python tests passing (9 skipped), 8 frontend unit tests passing |
| **CI/CD** | GitHub Actions (`.github/workflows/`) | Configured | `ci.yml`, `cd.yml` (branch `master`), and manual `retrain.yml` |
| **Cloud Deployment** | AWS EC2 / ECS / RDS (`docs/deploy_aws.md`) | Planned / reference only | Not deployed; documentation only |

---

## Dataset & Provenance

- **Name:** NASA PCoE Li-ion Battery Aging Dataset — Saha & Goebel (2007)
- **Cells:** `B0005`, `B0006`, `B0007`, `B0018`
- **Chemistry / Form Factor:** LiCoO₂ 18650, nominal capacity `2.0 Ah`
- **Conditions:** Constant-current charge/discharge at ~24 °C ambient, `2.7–4.2 V`
- **Source:** <https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/>
- **Download Guide:** [`docs/dataset_download.md`](docs/dataset_download.md)

| Cell | Discharge Cycles | Raw `cycle_index` Range | Min SOH (%) | Last SOH (%) | First EOL Cycle (< 70%) | RUL Status |
|---|---:|---|---:|---:|---:|---|
| `B0005` | 168 | 1 – 613 | 69.74% | 71.78% | 603 | **Labelled** |
| `B0006` | 168 | 1 – 613 | 56.99% | 58.56% | 374 | **Labelled** |
| `B0007` | 168 | 1 – 613 | 74.33% | 76.03% | — | **Censored** |
| `B0018` | 132 | 2 – 318 | 72.65% | 72.65% | — | **Censored** |

**Total processed discharge cycles:** **636** (raw `cycle_index` values extend up to 613 because charge and impedance cycles are interleaved with discharge cycles in the NASA `.mat` files). Raw and processed datasets are excluded from Git via `.gitignore`.

---

## AI / ML Methodology

- **SOH definition:** `SOH = (Q_current / Q_initial) × 100%`, where `Q_initial` is the mean capacity of the first 3 discharge cycles (`ml/src/data/soh_rul.py`).
- **EOL threshold:** `SOH < 70.0%` (configurable).
- **RUL definition:** `(EOL cycle_index) − (current cycle_index)`. Cells that never reach EOL (`B0007`, `B0018`) are marked **right-censored** (`NaN`, `is_censored=True`). The API returns `predicted_rul_cycles: null` and `rul_status: "censored"` for those cells — no RUL labels are fabricated.
- **Validation strategy:** **Leave-One-Cell-Out (LOCO)** cross-validation (`ml/src/evaluation/validation_splits.py`). Complete cells are held out per fold; individual cycles from the same cell are never split across train and test sets (see [`PROJECT_RULES.md`](PROJECT_RULES.md)).
- **Features (22 total):** 11 base cycle-summary features (`cycle_index`, `discharge_duration_s`, temperature/voltage statistics, `mean_current_a`, `capacity_ah`) + 11 optional features (`impedance_re_ohm`, `impedance_rct_ohm`, `voltage_drop_slope_v_per_s`, 3 ICA features, 5 voltage-threshold durations). Note: `impedance_re_ohm` and `impedance_rct_ohm` are 100% missing in NASA discharge rows and are consistently imputed to `0.0` in both training and inference.
- **Inference imputation transparency:** Persisted training medians inside `gb_soh.pkl` and `gb_rul.pkl` fill missing features at runtime; every prediction reports `imputed_features`, `feature_quality` (`full` / `partial` / `basic`), and a warning when time-series features are imputed.

---

## Model Evaluation & Actual Results

All metrics below are copied directly from [`docs/model_comparison.csv`](docs/model_comparison.csv) (generated by the training pipeline via LOCO evaluation; see [`docs/validation_report.md`](docs/validation_report.md) for per-fold breakdowns):

| Model | Target | LOCO Folds | Mean MAE ± Std | Mean RMSE ± Std | Mean MAPE ± Std | Notes |
|---|---|---:|---:|---:|---:|---|
| `persistence_baseline` | SOH (%) | 4 | `0.6014 ± 0.2106` | `1.1226 ± 0.5181` | `0.7175 ± 0.2555` | Requires prior cycle's measured SOH |
| `gb_soh` (`sklearn` GBR) | SOH (%) | 4 | `3.0202 ± 2.3848` | `3.3386 ± 2.4410` | `3.8943 ± 3.4368` | Feature-only; high fold variance (`B0006` RMSE `7.45%`) |
| `linear_extrapolation_baseline` | SOH (%) | 4 | `6.5215 ± 1.3381` | `7.1569 ± 1.5072` | `8.3365 ± 2.1633` | Linear trend from training cells |
| `gb_rul` (`sklearn` GBR) | RUL (cycles) | 2 | `169.24 ± 1.13` | `183.62 ± 2.24` | — | Relative Accuracy: `-0.5606 ± 0.9306`; **2 cells only** |

**Key honest findings:**
- `gb_soh` **underperforms** the persistence baseline under LOCO (`MAE 3.02%` vs `0.60%`) because cycle-to-cycle SOH change is small (`< 0.8%/cycle`), while `B0006` degrades substantially faster than the other cells.
- `gb_rul` has only **2 folds** (`B0005` trained on `B0006`, and vice versa) and **does not generalize reliably**. It demonstrates pipeline integrity, not production RUL accuracy.
- `lstm_soh` is implemented in code, but no trained `lstm_soh.pkl` artifact or benchmark row is present in `docs/model_comparison.csv`.

---

## Simulation & Recommendation Methodology

**Semi-empirical capacity fade model** (`ml/src/simulation/degradation_model.py`):

```text
ΔQ_cycle = A · exp(-Ea/R · (1/T − 1/T_ref))
             · (C_charge / C_ref)^α
             · (DoD / DoD_ref)^β
             · (1 + γ · max(0, (V_upper − 4.1) × 10))

Q(n)   = Q₀ · max(0, 1 − n · ΔQ_cycle)
SOH(n) = Q(n) / Q₀ × 100
```

- **Calibration artifact:** `ml/models/saved/sim_calibrated_params.json` (`scipy.optimize` Nelder-Mead, `scipy_success: true`, `calibration_rmse_ah: 0.04640 Ah`, cells `B0005`/`B0006`/`B0007`, `n_cycles_used: 168`).
- **Strict scope labelling:** A simulation is labelled `CALIBRATION_CONDITIONS` **only** when both:
  1. Operating conditions match NASA calibration setup (`~24 °C`, `0.5C` charge, `2.0C` discharge, full DoD, `2.70–4.20 V`), **and**
  2. Simulated cycle count is within the calibrated horizon (`n_cycles ≤ 168`).
  Otherwise it is labelled **`MODEL_EXTRAPOLATION`** with an explanatory `scope_note` and warning banner.
- **Verified NASA Reference checks:**
  - `150 cycles` → `CALIBRATION_CONDITIONS`, EOL `128`, Final SOH `64.6%`, warning hidden.
  - `600 cycles` → `MODEL_EXTRAPOLATION`, EOL `128`, Final SOH `0.0%`, warning explains the `168-cycle` calibration horizon.
- **Charging recommendations** (`ml/src/simulation/recommendation.py`): dynamically evaluates 5 C-rates (`0.3C`, `0.5C`, `1.0C`, `2.0C`, `3.0C`) via the simulator, approximates charge time as `DoD / C_rate`, applies optional `max_charge_time_h` filtering, and outputs computed cycle-life differences.

Full registers: [`docs/simulation_assumptions.md`](docs/simulation_assumptions.md) and [`docs/recommendation_methodology.md`](docs/recommendation_methodology.md).

---

## Installation & Local Execution (Windows & Docker)

### Prerequisites

- **Python 3.11+**
- **Node.js 22+** (or Node 18+ compatible with Vite 5) and `npm`
- **Docker Desktop** *(optional — only needed for PostgreSQL / containerized deployment)*

### Option A — Local Development Setup with SQLite (Recommended, No Docker Needed)

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/sanikapatil04/VoltSense-AI.git
   cd VoltSense-AI
   ```

2. **Create a Python virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements-dev.txt
   ```

3. **Configure environment variables (`.env`):**
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` to use SQLite for local development:
   ```env
   DATABASE_URL=sqlite:///./voltsense_dev.db
   APP_ENV=development
   LOG_LEVEL=INFO
   CORS_ORIGINS=http://localhost:3000,http://localhost:5173
   MODEL_DIR=ml/models/saved
   SIM_CONFIG_PATH=ml/configs/simulation.yaml
   MODEL_CONFIG_PATH=ml/configs/model.yaml
   ```
   Relative SQLite paths are anchored to the repository root automatically (`backend/app/db/session.py`).

4. **Initialize the SQLite database (tables + 4 NASA cell records):**
   ```powershell
   python scripts/init_sqlite_db.py
   ```

5. *(Optional — requires downloaded NASA `.mat` files)* **Ingest data, populate cycles, and retrain models:**
   Trained models (`gb_soh.pkl`, `gb_rul.pkl`) and `sim_calibrated_params.json` are already committed in `ml/models/saved/`, so retraining is **not** required to start the app. To reproduce from raw NASA data, follow [`docs/dataset_download.md`](docs/dataset_download.md) and then run:
   ```powershell
   python -m ml.src.data.cli validate --raw-data-dir data/raw/nasa
   python -m ml.src.data.cli ingest
   python scripts/populate_cycles.py
   python -m ml.src.models.cli train --no-mlflow --no-shap --no-onnx
   ```

6. **Start the FastAPI backend (Terminal 1):**
   ```powershell
   uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
   ```
   Swagger UI: `http://127.0.0.1:8000/docs` · Health: `http://127.0.0.1:8000/health`

7. **Install and start the React frontend (Terminal 2):**
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
   Open `http://localhost:3000` (Vite proxies `/api/*` to `http://localhost:8000`).

---

### Option B — PostgreSQL + Docker Compose Setup

```powershell
Copy-Item .env.example .env
# Keep or update DATABASE_URL and POSTGRES_* credentials in .env

# Start PostgreSQL only (run FastAPI locally)
docker compose -f infra/docker-compose.yml up -d postgres
cd backend; alembic upgrade head; cd ..
python scripts/seed_db.py
# (Optionally populate cycles if data/processed/discharge_cycles.parquet exists:)
python scripts/populate_cycles.py
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

Or run PostgreSQL, FastAPI (`api`), and optional MLflow (`mlflow`) containers together:
```powershell
docker compose -f infra/docker-compose.yml up -d --build
```
The API container automatically runs `alembic upgrade head` on startup (`infra/Dockerfile.api`). Run `docker compose -f infra/docker-compose.yml exec api python /app/scripts/seed_db.py` to seed the 4 NASA cell records.

> **Note:** On environments without a `psycopg2` wheel, install `psycopg2-binary` (included in `requirements.txt`) or use Docker/SQLite.

---

## API Quick Reference

Full schemas and example payloads: [`docs/api.md`](docs/api.md)

| Endpoint | Method | Description |
|---|---|---|
| `/health` | `GET` | Service status, DB connectivity, SOH/RUL model load state, simulator readiness |
| `/metrics` | `GET` | Aggregate counts (`n_cells`, `n_cycles_total`, predictions, runs, recommendations) |
| `/cells` | `GET` | List registered battery cells |
| `/cells/{cell_id}/cycles` | `GET` | Discharge cycle summaries for one cell (`?limit=500`) |
| `/predict/soh` | `POST` | SOH prediction with `imputed_features` & `feature_quality` |
| `/predict/rul` | `POST` | RUL prediction; returns `null` with `rul_status: "censored"` for `B0007`/`B0018` |
| `/simulate` | `POST` | Degradation simulation (`CALIBRATION_CONDITIONS` vs `MODEL_EXTRAPOLATION` + `calibration_horizon_cycles`) |
| `/recommend` | `POST` | Dynamic charging strategy ranking with optional `max_charge_time_h` constraint |
| `/runs` | `GET` | Recent simulation runs (`?limit=50`) |
| `/docs` / `/redoc` | `GET` | Interactive OpenAPI documentation |

---

## Testing & Verification

```powershell
# Backend & ML test suite
python -m pytest ml/tests/ backend/tests/ -q

# Frontend type-check, unit tests, and production build
cd frontend
npm run type-check
npm test
npm run build
```

*(Note: If PyTorch DLLs cannot load on Windows or `onnxruntime` / LSTM weights are absent, the 5 LSTM tests in `ml/tests/test_models.py` and 4 ONNX tests in `ml/tests/test_onnx.py` are skipped automatically.)*

---

## Project Structure & Documentation

```text
VoltSense-AI/
├── backend/              # FastAPI app, SQLAlchemy models, Alembic migrations, API tests
├── frontend/             # React 18 + Vite + TypeScript + Tailwind dashboard & Vitest tests
├── ml/
│   ├── configs/          # dataset.yaml, model.yaml, simulation.yaml
│   ├── models/saved/     # Committed artifacts: gb_soh.pkl, gb_rul.pkl, sim_calibrated_params.json
│   ├── notebooks/        # 01_eda_battery_degradation.py
│   ├── src/              # data, features, models, evaluation, simulation
│   └── tests/            # Unit & regression tests for ML and simulation
├── scripts/              # SQLite init, DB seeding, cycle population, validation utilities
├── infra/                # Dockerfile.api, docker-compose.yml (Postgres, API, optional MLflow)
├── docs/                 # Technical reports, API reference, plots (31 PNGs)
├── .github/workflows/    # ci.yml, cd.yml, retrain.yml
├── dvc.yaml              # Optional DVC pipeline definition
├── pyproject.toml        # Package metadata, ruff/black/pytest/mypy settings
└── PROJECT_RULES.md      # Engineering & scientific integrity rules
```

**Key documentation:**
- [`PROJECT_RULES.md`](PROJECT_RULES.md) — No fabricated results, LOCO validation, scope rules
- [`docs/api.md`](docs/api.md) — REST API schemas & examples
- [`docs/dataset_download.md`](docs/dataset_download.md) — NASA PCoE download & validation guide
- [`docs/model_card.md`](docs/model_card.md) — Model overview, intended use, ethics & limits
- [`docs/model_comparison.csv`](docs/model_comparison.csv) — Machine-generated LOCO metrics
- [`docs/model_report.md`](docs/model_report.md) — Summary report populated from LOCO metrics
- [`docs/validation_report.md`](docs/validation_report.md) — Detailed scientific validation & audit
- [`docs/simulation_assumptions.md`](docs/simulation_assumptions.md) — Simulation equation, assumptions & 168-cycle horizon
- [`docs/recommendation_methodology.md`](docs/recommendation_methodology.md) — Strategy ranking algorithm
- [`docs/pitch_onepager.md`](docs/pitch_onepager.md) — KPIT Sparkle project summary
- [`docs/video_script.md`](docs/video_script.md) — 3-minute demo script
- [`docs/deploy_aws.md`](docs/deploy_aws.md) — Reference AWS deployment architecture *(not deployed)*

---

## Limitations

- **Cell-level laboratory scope:** All outputs cover single LiCoO₂ 18650 cells at ~24 °C constant-current cycling — not full EV packs or real-world drive cycles.
- **Small sample size (`n = 4` cells):** LOCO metrics have high fold-to-fold variance.
- **Weak RUL generalization:** Only 2 cells (`B0005`, `B0006`) reach 70% SOH; `B0007` and `B0018` are right-censored.
- **SOH baseline comparison:** Under LOCO, `gb_soh` (MAE `3.02%`) underperforms the persistence baseline (MAE `0.60%`).
- **Impedance unavailable:** `impedance_re_ohm` and `impedance_rct_ohm` are missing in all 636 NASA discharge rows and are imputed as `0.0`.
- **Linear, cycling-only fade simulator:** Does not model calendar ageing, internal thermal rise, nonlinear knee points, or lithium plating at low temperature / high C-rate.
- **168-cycle calibration horizon:** Simulations beyond 168 cycles or outside `~24 °C, 0.5C charge, 2.0C discharge, full DoD, 2.7–4.2 V` are extrapolations (`MODEL_EXTRAPOLATION`).
- **No embedded hardware benchmark:** ONNX support is a software-level demonstration only, not an automotive MCU/ECU measurement.
- **Reference cloud guide only:** AWS deployment instructions are unprovisioned reference documentation.

---

## Future Scope

- Expand training and validation to larger public datasets (e.g., CALCE, Stanford/MIT, Oxford).
- Complete PyTorch LSTM and XGBoost training runs and benchmark against `scikit-learn` GBR.
- Add physics-informed neural networks (PINNs) and nonlinear knee-point / lithium-plating models.
- Export and benchmark ONNX models on real CPU/edge targets with `skl2onnx` and/or trained LSTM weights.
- Extend cell-level models to pack-level aggregation and thermal coupling.
- Add automated ESLint 9 configuration and CI `pytest` alignment (`pytest-timeout` or flag removal).

---

## Development & Attribution

This project was developed, integrated, and verified by **Sanika Patil** for **KPIT Sparkle**, with AI coding assistance (**Devin** and **Antigravity**) used for parts of development, repair, and verification.

*KPIT Sparkle Engineering Project · VoltSense AI v0.1.0*
