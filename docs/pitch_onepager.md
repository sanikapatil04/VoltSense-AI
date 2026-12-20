# VoltSense AI — KPIT Sparkle One-Pager

## Problem Statement

Lithium-ion battery degradation is the dominant factor limiting EV range, warranty cost and
resale value. Current BMS implementations use rule-based SOC/SOH estimation that cannot adapt
to individual cell ageing or predict end-of-life reliably. There is no accessible, open-source
platform combining data-driven health prediction, physics-informed simulation, and decision
support for charging optimisation.

---

## Proposed Innovation

VoltSense AI is an end-to-end battery intelligence platform that combines:

1. **Data-driven SOH/RUL prediction** using GradientBoosting and LSTM models validated on
   real NASA cycling data with cell-wise Leave-One-Cell-Out evaluation.
2. **Semi-empirical degradation simulation** (Arrhenius temperature stress + C-rate + DoD
   power laws) calibrated against experimental capacity curves.
3. **Intelligent charging recommendations** ranked dynamically by simulator-estimated cycle
   life — no hardcoded values.
4. **Interactive engineering dashboard** for battery engineers and BMS researchers.
5. **ONNX edge inference** demonstrating deployment on lightweight runtimes.

---

## Technical Approach

| Layer | Approach |
|-------|----------|
| Data | NASA PCoE B0005–B0018, 4 LiCoO₂ 18650 cells, 636 discharge cycles (raw indices up to 613) |
| SOH formula | Q_current / Q_initial × 100% — reproducible, documented |
| Validation | Leave-One-Cell-Out — no random cycle splits (data leakage prevention) |
| ML models | `sklearn` GradientBoostingRegressor (active saved models); XGBoost & 2-layer PyTorch LSTM optional |
| Simulation | Arrhenius + power-law, scipy.optimize calibration vs NASA curves (168-cycle horizon) |
| Recommendation | Dynamic simulation ranking across 5 C-rate strategies |
| Backend | FastAPI + SQLAlchemy/Alembic (SQLite dev / PostgreSQL Docker) + optional MLflow |
| Edge | Optional ONNX export + CPU inference benchmark script (software-only, not embedded) |
| Frontend | React + Recharts — all data from API, nothing hardcoded |

---

## AI Contribution

- Genuine machine learning models trained and evaluated on real battery data.
- Cell-wise cross-validation ensuring no temporal data leakage.
- SHAP explainability showing which features drive SOH predictions.
- Honest model comparison — if LSTM underperforms GradientBoosting, it is reported as such.
- RUL censoring — no fabricated labels for cells that never reached end-of-life.
- MLflow experiment tracking with reproducible training pipeline.

---

## Simulation Contribution

- Semi-empirical model grounded in published battery ageing literature (Arrhenius SEI growth).
- Parameters calibrated against experimental NASA data — not set arbitrarily.
- Clear scope labelling: CALIBRATION_CONDITIONS vs MODEL_EXTRAPOLATION.
- Monte-Carlo uncertainty bands from parameter perturbation.
- 6 preset scenarios covering automotive use cases.

---

## Uniqueness

Most battery health projects either: (a) provide only ML models without simulation, or
(b) provide physics simulation without data-driven prediction. VoltSense AI integrates both,
adds intelligent charging recommendations, and connects everything through a production-quality
API and dashboard — with honest labelling of experimental results vs extrapolations.

---

## Feasibility

- Complete working prototype: **272** Python tests pass (`9` skipped for optional PyTorch/ONNX env) and **8** frontend unit tests pass.
- Backend runs locally with SQLite (no Docker required) or with PostgreSQL via Docker Compose.
- Frontend builds and connects to real API — no mock data.
- Dataset is public domain (NASA PCoE).
- All dependencies are open-source.

---

## Expected Impact

- Battery engineers can explore cell degradation, run simulations, and get charging
  recommendations through a single interface.
- BMS researchers get a validated baseline ML model for SOH estimation.
- The ONNX export demonstrates a path towards lightweight embedded deployment.
- The honest uncertainty quantification and scope labelling prevents over-reliance on
  model extrapolations in engineering decisions.

---

## Prototype Demonstration

**Live dashboard at:** `http://localhost:3000` (local Docker deployment)

Steps demonstrated in the 3-minute video script (see below):
1. Overview page — system status, cell registry.
2. Battery Explorer — select B0005, view SOH degradation curve.
3. Simulator — run hot-climate vs standard scenario, compare EOL.
4. Recommendations — get optimal charging strategy with computed explanation.
5. Model Health — model availability, methodology, MLflow reference.

---

*VoltSense AI · KPIT Sparkle submission*
