# VoltSense AI — Project Rules

This document governs all implementation decisions across the VoltSense AI codebase.
Every contributor and AI assistant must follow these rules without exception.

---

## 1. No Fabricated Results

Never fabricate model metrics, experimental results, or performance claims.
All numbers reported in notebooks, documentation, or presentations must be generated
from reproducible scripts against real or explicitly synthetic data.

## 2. Reproducible Results

All results must be reproducible. Scripts must be parameterised, versioned, and
re-runnable from scratch. Random seeds must be set explicitly and documented.

## 3. Cell-Wise Validation Splits

All model evaluation uses battery-cell-wise splits, preferably Leave-One-Cell-Out (LOCO).
Individual cycles from the same battery cell must never be split across train and test.
Grouped K-Fold is acceptable as a secondary cross-validation strategy.

## 4. No Random Cycle Splits

Randomly splitting individual cycles across training and testing is strictly forbidden.
It causes data leakage because the model observes adjacent cycles from the same cell.

## 5. Distinguish Experimental vs Extrapolated Results

All reported results must be clearly labelled as one of:
- **Experimental**: evaluated on held-out cells from real datasets.
- **Assumption**: a modelling or engineering choice not directly validated by data.
- **Extrapolation**: model output on inputs beyond the range of the training data.

## 6. Scope of Predictions

Predictions represent individual battery-cell behaviour measured in a laboratory
setting. They are **not** validated full EV battery-pack performance claims.
Any pack-level statements must be clearly marked as engineering extrapolations.

## 7. Synthetic Data Labelling

Synthetic data must always be explicitly labelled "SYNTHETIC" in filenames,
database fields, notebook titles, and any figure captions.

## 8. Code Quality

- Modular code: one responsibility per module.
- Python type hints on all functions and class attributes.
- Docstrings (NumPy or Google style) on all public functions and classes.
- Pytest tests for all non-trivial logic.

## 9. Configuration and Secrets

- Configuration lives in YAML files under `ml/configs/` and `backend/`.
- Secrets (database credentials, API keys) are stored in environment variables only.
- `.env` files are never committed. Use `.env.example` with placeholder values.

## 10. Minimal Dependencies

Avoid unnecessary dependencies. Ask before introducing any technology outside the
agreed stack:

**Agreed stack**: Python 3.11, pandas, numpy, scipy, scikit-learn, PyTorch,
fastapi, SQLAlchemy, Alembic, PostgreSQL, DVC, Jupyter, pytest, ruff, black,
docker-compose, matplotlib, seaborn, pyarrow, pydantic.

## 11. Preserve Working Functionality

Never delete or disable working functionality to implement a new feature.
Extend, do not replace.

## 12. Test and Report After Each Implementation

After each implementation milestone, run the test suite and report:
- Tests passed.
- Tests failed or pending.
- Known issues.

---

*Last updated: 2026-12-11*
