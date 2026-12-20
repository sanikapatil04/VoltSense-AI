"""
Business logic for SOH and RUL prediction.

Separates model inference from HTTP concerns.
Never returns fabricated predictions — raises ServiceError when model unavailable.

Feature alignment
-----------------
The trained GradientBoosting model expects 22 features (see model.feature_cols).
13 are basic cycle-summary statistics; 9 are time-series derived features
(voltage slope, ICA, time-to-voltage thresholds).

``time_to_3_5v_s`` alone carries ~84% of GBR feature importance.
Sending 0.0 for absent time-series features would cause silently wrong predictions.

Imputation strategy
-------------------
When a feature is not supplied by the caller, we impute the **training-data median**
rather than 0.0.  Medians are computed from the processed dataset at startup and
cached on the ModelRegistry.  If the processed dataset is unavailable (e.g. in test
environments) the FeaturePreprocessor falls back to 0.0 and logs a warning.

Training-consistency note
-------------------------
The preferred imputation source is ``model.feature_medians`` — the exact medians
the FeaturePreprocessor computed on the training rows and persisted inside the
model artifact (see ``ml/src/models/train.py``).  For the RUL model these medians
were computed on labelled (non-censored) cells only, which differs from the
all-cells ``MedianStore`` values.  Artifacts lacking ``feature_medians`` fall
back to ``MedianStore`` with an explicit warning — that fallback is NOT guaranteed
to match the training-time imputation.

Partial input transparency
--------------------------
If key time-series features (time_to_3_5v_s, ica_peak_dqdv, …) are absent, the
response includes ``imputed_features`` listing which columns were filled with
medians, so callers know the prediction quality is reduced.

RUL censoring
-------------
Cells B0007 and B0018 never reached the 70% SOH EOL threshold in the observed
dataset. Their RUL labels are right-censored: the true RUL is unknown.
The RUL model was trained only on B0005 and B0006.

For censored cells we return:
  - predicted_rul_cycles = None
  - input_cell_is_censored = True
  - rul_status = "censored"
  - A plain-language explanation

We do NOT run the model and present its output as a valid prediction for cells
where no EOL was observed (PROJECT_RULE 1 — no fabricated results).

Unknown cell IDs (not in the processed dataset) are treated conservatively:
  - input_cell_is_censored = False  (we don't know)
  - rul_status = "unknown_cell"
  - The model runs but the response includes a clear warning
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.core.dependencies import ModelRegistry
from backend.app.schemas.requests import CycleFeatureInput

logger = logging.getLogger(__name__)

# ── Feature definitions ───────────────────────────────────────────────────────

_BASIC_FEATURES = {
    "cycle_index", "discharge_duration_s",
    "mean_temperature_c", "min_temperature_c", "max_temperature_c",
    "mean_voltage_v", "min_voltage_v", "max_voltage_v",
    "voltage_drop_v", "mean_current_a", "capacity_ah",
    "impedance_re_ohm", "impedance_rct_ohm",
}

_TIMESERIES_FEATURES = {
    "voltage_drop_slope_v_per_s",
    "ica_peak_dqdv", "ica_valley_dqdv", "ica_peak_voltage_v",
    "time_to_3_8v_s", "time_to_3_5v_s", "time_to_3_2v_s",
    "time_to_3_0v_s", "time_to_2_7v_s",
}

_ALL_TRAINING_FEATURES: list[str] = [
    "cycle_index", "discharge_duration_s",
    "mean_temperature_c", "min_temperature_c", "max_temperature_c",
    "mean_voltage_v", "min_voltage_v", "max_voltage_v",
    "voltage_drop_v", "mean_current_a", "capacity_ah",
    "impedance_re_ohm", "impedance_rct_ohm",
    "voltage_drop_slope_v_per_s",
    "ica_peak_dqdv", "ica_valley_dqdv", "ica_peak_voltage_v",
    "time_to_3_8v_s", "time_to_3_5v_s", "time_to_3_2v_s",
    "time_to_3_0v_s", "time_to_2_7v_s",
]


# ── Service error ─────────────────────────────────────────────────────────────

class ServiceError(Exception):
    """Raised when the service cannot fulfil a prediction request."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


# ── Cell censoring registry ───────────────────────────────────────────────────

class CellCensoringRegistry:
    """In-memory lookup of per-cell RUL censoring status.

    Populated at API startup from the processed discharge_cycles.parquet.
    Provides a single source of truth for which cells have observed EOL
    and which are right-censored.

    Data structure per cell::

        {
            "is_censored": bool,     # True = EOL never reached
            "eol_cycle": int | None, # Cycle at which SOH first < threshold
            "eol_threshold_pct": float,
        }
    """

    def __init__(self) -> None:
        self._cells: dict[str, dict[str, Any]] = {}
        self._loaded: bool = False

    def load(
        self,
        parquet_path: str | Path = "data/processed/discharge_cycles.parquet",
    ) -> None:
        """Read censoring metadata from the processed Parquet file."""
        path = Path(parquet_path)
        if not path.exists():
            logger.warning(
                "discharge_cycles.parquet not found at %s — "
                "RUL censoring check will fall back to 'unknown_cell' for all cells.",
                path,
            )
            self._loaded = True
            return
        try:
            import pandas as pd  # noqa: PLC0415
            df = pd.read_parquet(path)
            for cell_id, g in df.groupby("cell_id"):
                is_censored = bool(g["is_censored"].iloc[0]) \
                              if "is_censored" in g.columns else False
                eol_col = g["eol_cycle_index"].dropna() \
                          if "eol_cycle_index" in g.columns else pd.Series(dtype=float)
                eol_cycle = int(eol_col.iloc[0]) if len(eol_col) > 0 else None
                eol_thresh = float(g["eol_threshold_pct"].iloc[0]) \
                             if "eol_threshold_pct" in g.columns else 70.0
                self._cells[str(cell_id)] = {
                    "is_censored": is_censored,
                    "eol_cycle": eol_cycle,
                    "eol_threshold_pct": eol_thresh,
                }
            self._loaded = True
            censored = [c for c, v in self._cells.items() if v["is_censored"]]
            labelled  = [c for c, v in self._cells.items() if not v["is_censored"]]
            logger.info(
                "CellCensoringRegistry loaded %d cells: labelled=%s, censored=%s",
                len(self._cells), labelled, censored,
            )
        except Exception as exc:
            logger.warning(
                "CellCensoringRegistry failed to load: %s — "
                "all unknown cells will return rul_status='unknown_cell'.", exc
            )
            self._loaded = True

    def rul_status(self, cell_id: str) -> dict[str, Any]:
        """Return the RUL status dict for *cell_id*.

        Returns
        -------
        dict with keys:
            status: "labelled" | "censored" | "unknown_cell"
            is_censored: bool
            eol_cycle: int | None
            eol_threshold_pct: float
            message: str  — human-readable explanation
        """
        if cell_id not in self._cells:
            return {
                "status": "unknown_cell",
                "is_censored": False,
                "eol_cycle": None,
                "eol_threshold_pct": 70.0,
                "message": (
                    f"Cell '{cell_id}' is not in the processed dataset. "
                    "Censoring status is unknown. The model prediction is provided "
                    "but cannot be verified against observed data."
                ),
            }
        meta = self._cells[cell_id]
        if meta["is_censored"]:
            thresh = meta["eol_threshold_pct"]
            return {
                "status": "censored",
                "is_censored": True,
                "eol_cycle": None,
                "eol_threshold_pct": thresh,
                "message": (
                    f"Cell '{cell_id}' never reached the {thresh:.0f}% SOH "
                    f"end-of-life threshold in the observed dataset. "
                    f"RUL is right-censored: the true remaining useful life is unknown. "
                    f"No RUL prediction is returned (PROJECT_RULE 1 — no fabricated results)."
                ),
            }
        return {
            "status": "labelled",
            "is_censored": False,
            "eol_cycle": meta["eol_cycle"],
            "eol_threshold_pct": meta["eol_threshold_pct"],
            "message": None,
        }

    @property
    def loaded(self) -> bool:
        return self._loaded


# Singletons — populated at API startup


class MedianStore:
    """Holds training-data medians for all 22 features."""

    def __init__(self) -> None:
        self._medians: dict[str, float] = {}
        self._loaded: bool = False

    def load(
        self, parquet_path: str | Path = "data/processed/cycle_features.parquet"
    ) -> None:
        path = Path(parquet_path)
        if not path.exists():
            logger.warning(
                "Processed feature data not found at %s — "
                "missing time-series features will be imputed with 0.0.", path,
            )
            self._loaded = True
            return
        try:
            import pandas as pd  # noqa: PLC0415
            df = pd.read_parquet(path)
            for col in _ALL_TRAINING_FEATURES:
                if col in df.columns:
                    med = float(df[col].median())
                    self._medians[col] = med if not np.isnan(med) else 0.0
                else:
                    self._medians[col] = 0.0
            self._loaded = True
            logger.info("MedianStore loaded medians for %d features.", len(self._medians))
        except Exception as exc:
            logger.warning("MedianStore failed to load: %s — using 0.0.", exc)
            self._loaded = True

    def get(self, col: str) -> float:
        return self._medians.get(col, 0.0)

    @property
    def loaded(self) -> bool:
        return self._loaded


# Module-level singletons
median_store = MedianStore()
cell_censoring_registry = CellCensoringRegistry()


# ── Feature extraction ────────────────────────────────────────────────────────

def _feature_dict(features: CycleFeatureInput) -> dict[str, Any]:
    """Extract ALL 22 training features from the API input."""
    return {
        "cycle_index":              features.cycle_index,
        "discharge_duration_s":     features.discharge_duration_s,
        "mean_temperature_c":       features.mean_temperature_c,
        "min_temperature_c":        features.min_temperature_c,
        "max_temperature_c":        features.max_temperature_c,
        "mean_voltage_v":           features.mean_voltage_v,
        "min_voltage_v":            features.min_voltage_v,
        "max_voltage_v":            features.max_voltage_v,
        "voltage_drop_v":           features.voltage_drop_v,
        "mean_current_a":           features.mean_current_a,
        "capacity_ah":              features.capacity_ah,
        "impedance_re_ohm":         features.impedance_re_ohm,
        "impedance_rct_ohm":        features.impedance_rct_ohm,
        "voltage_drop_slope_v_per_s": features.voltage_drop_slope_v_per_s,
        "ica_peak_dqdv":            features.ica_peak_dqdv,
        "ica_valley_dqdv":          features.ica_valley_dqdv,
        "ica_peak_voltage_v":       features.ica_peak_voltage_v,
        "time_to_3_8v_s":           features.time_to_3_8v_s,
        "time_to_3_5v_s":           features.time_to_3_5v_s,
        "time_to_3_2v_s":           features.time_to_3_2v_s,
        "time_to_3_0v_s":           features.time_to_3_0v_s,
        "time_to_2_7v_s":           features.time_to_2_7v_s,
    }


def _get_model_feature_cols(model_wrapper: Any) -> list[str]:
    cols = getattr(model_wrapper, "feature_cols", None)
    if cols and len(cols) > 0:
        return list(cols)
    return _ALL_TRAINING_FEATURES


def _to_X(
    features: CycleFeatureInput,
    model_feature_cols: list[str],
    medians: dict[str, float] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Build (1, n_features) array; impute missing with training medians.

    Parameters
    ----------
    medians:
        Exact training-time medians persisted on the model artifact
        (``model.feature_medians``).  When ``None``, falls back to the
        dataset-level ``median_store`` — which may differ from the values
        used at training time (callers should warn about this).
    """
    row = _feature_dict(features)
    result: list[float] = []
    imputed: list[str] = []
    for col in model_feature_cols:
        val = row.get(col)
        is_missing = val is None or (isinstance(val, float) and np.isnan(val))
        if is_missing:
            if medians is not None:
                result.append(float(medians.get(col, 0.0)))
            else:
                result.append(median_store.get(col))
            imputed.append(col)
        else:
            result.append(float(val))
    return np.array([result], dtype=np.float64), imputed


def _model_medians(model: Any) -> dict[str, float] | None:
    """Return persisted training medians from a model artifact, or None."""
    medians = getattr(model, "feature_medians", None)
    return medians if medians else None


# ── Prediction functions ──────────────────────────────────────────────────────

def predict_soh(
    features: CycleFeatureInput,
    registry: ModelRegistry,
) -> dict[str, Any]:
    """Run SOH prediction (unchanged — censoring does not affect SOH)."""
    if not registry.has_soh_model:
        raise ServiceError(
            "SOH model is not loaded. Run: python scripts/run_training.py",
            status_code=503,
        )
    model = registry.gb_soh
    feature_cols = _get_model_feature_cols(model)
    medians = _model_medians(model)
    X, imputed = _to_X(features, feature_cols, medians)
    if imputed and medians is None:
        logger.warning(
            "SOH model artifact lacks persisted training medians — "
            "dataset medians used; imputation may differ from training-time values."
        )
    predicted = float(model.predict(X)[0])
    ts_absent = [c for c in imputed if c in _TIMESERIES_FEATURES]
    quality = "full" if not imputed else ("partial" if not ts_absent else "basic")
    logger.info(
        "SOH prediction: cell=%s cycle=%d predicted=%.2f%% quality=%s",
        features.cell_id, features.cycle_index, predicted, quality,
    )
    return {
        "request_id": str(uuid.uuid4()),
        "cell_id": features.cell_id,
        "cycle_index": features.cycle_index,
        "predicted_soh_pct": predicted,
        "model_used": "gb_soh",
        "imputed_features": imputed,
        "feature_quality": quality,
    }


def predict_rul(
    features: CycleFeatureInput,
    registry: ModelRegistry,
) -> dict[str, Any]:
    """Run RUL prediction with explicit censoring status check.

    Decision logic
    --------------
    1. Model not loaded → 503 (never a fabricated value).
    2. Cell is censored (B0007, B0018) → return None RUL, status='censored'.
       The model is NOT run. No number is presented as a valid prediction.
    3. Cell is known and labelled (B0005, B0006) → run model, return prediction.
    4. Cell ID is unknown → run model but flag rul_status='unknown_cell' with warning.
    """
    if not registry.has_rul_model:
        raise ServiceError(
            "RUL model is not loaded. This may be because no cells reached EOL "
            "in the training data, or the model has not been trained yet.",
            status_code=503,
        )

    cell_meta = cell_censoring_registry.rul_status(features.cell_id)
    rul_status = cell_meta["status"]

    # ── Censored cell: do not run the model ───────────────────────────────
    if rul_status == "censored":
        logger.info(
            "RUL request for censored cell %s — returning null prediction.",
            features.cell_id,
        )
        return {
            "request_id": str(uuid.uuid4()),
            "cell_id": features.cell_id,
            "cycle_index": features.cycle_index,
            "predicted_rul_cycles": None,
            "is_censored": True,
            "input_cell_is_censored": True,
            "rul_status": "censored",
            "model_used": "gb_rul",
            "imputed_features": [],
            "feature_quality": "n/a",
            "eol_threshold_pct": cell_meta["eol_threshold_pct"],
            "warning": cell_meta["message"],
        }

    # ── Labelled or unknown cell: run the model ───────────────────────────
    model = registry.gb_rul
    feature_cols = _get_model_feature_cols(model)
    medians = _model_medians(model)
    X, imputed = _to_X(features, feature_cols, medians)
    if imputed and medians is None:
        logger.warning(
            "RUL model artifact lacks persisted training medians — "
            "dataset medians used; imputation may differ from training-time values."
        )
    predicted = float(model.predict(X)[0])
    ts_absent = [c for c in imputed if c in _TIMESERIES_FEATURES]
    quality = "full" if not imputed else ("partial" if not ts_absent else "basic")

    warning: str | None = None
    if rul_status == "unknown_cell":
        warning = cell_meta["message"]
        logger.warning(
            "RUL prediction for unknown cell '%s': no censoring metadata available.",
            features.cell_id,
        )
    else:
        logger.info(
            "RUL prediction: cell=%s cycle=%d predicted=%.1f cycles quality=%s",
            features.cell_id, features.cycle_index, predicted, quality,
        )

    return {
        "request_id": str(uuid.uuid4()),
        "cell_id": features.cell_id,
        "cycle_index": features.cycle_index,
        "predicted_rul_cycles": predicted,
        "is_censored": False,
        "input_cell_is_censored": False,
        "rul_status": rul_status,          # "labelled" or "unknown_cell"
        "model_used": "gb_rul",
        "imputed_features": imputed,
        "feature_quality": quality,
        "eol_threshold_pct": cell_meta["eol_threshold_pct"],
        "warning": warning,
    }

