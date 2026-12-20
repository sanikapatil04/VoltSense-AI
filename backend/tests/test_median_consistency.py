"""
Regression tests for training/inference imputation-median consistency.

Verifies that ``model.feature_medians`` — the exact medians the
``FeaturePreprocessor`` computed on the training rows — are persisted inside
the model artifacts and used by ``predict_soh`` / ``predict_rul`` for
missing-value imputation, instead of the all-cells ``MedianStore`` values
(which differ for the RUL model, trained on labelled cells only).

Requires the processed parquet files and trained model artifacts; tests are
skipped when they are absent.
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("DATABASE_URL", "sqlite:///./test_median_cons.db")
os.environ.setdefault("APP_ENV", "test")

from backend.app.core.dependencies import ModelRegistry
from backend.app.schemas.requests import CycleFeatureInput
from backend.app.services.prediction_service import (
    _ALL_TRAINING_FEATURES,
    _feature_dict,
    _get_model_feature_cols,
    _to_X,
    median_store,
    cell_censoring_registry,
    predict_rul,
    predict_soh,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURES_PATH = REPO_ROOT / "data" / "processed" / "cycle_features.parquet"
MODEL_DIR = REPO_ROOT / "ml" / "models" / "saved"
GB_RUL_PATH = MODEL_DIR / "gb_rul.pkl"
GB_SOH_PATH = MODEL_DIR / "gb_soh.pkl"

_DATA_AND_MODELS = (
    FEATURES_PATH.exists() and GB_RUL_PATH.exists() and GB_SOH_PATH.exists()
)

pytestmark = pytest.mark.skipif(
    not _DATA_AND_MODELS,
    reason="Processed features or trained model artifacts not present",
)


@pytest.fixture(scope="module", autouse=True)
def _load_stores():
    median_store.load(str(FEATURES_PATH))
    cell_censoring_registry.load(
        str(REPO_ROOT / "data" / "processed" / "discharge_cycles.parquet"))


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    reg = ModelRegistry()
    reg.load(MODEL_DIR)
    assert reg.has_soh_model and reg.has_rul_model
    return reg


@pytest.fixture(scope="module")
def features_df() -> pd.DataFrame:
    return pd.read_parquet(FEATURES_PATH)


def _full_features(cell_id: str = "B0005", **overrides) -> CycleFeatureInput:
    base = dict(
        cell_id=cell_id,
        cycle_index=50,
        discharge_duration_s=3200.0,
        mean_temperature_c=32.5,
        min_temperature_c=24.0,
        max_temperature_c=39.0,
        mean_voltage_v=3.52,
        min_voltage_v=2.70,
        max_voltage_v=4.19,
        voltage_drop_v=1.20,
        mean_current_a=-1.85,
        capacity_ah=1.75,
        impedance_re_ohm=0.012,
        impedance_rct_ohm=0.045,
        voltage_drop_slope_v_per_s=-0.00042,
        ica_peak_dqdv=7.3,
        ica_valley_dqdv=-9.1,
        ica_peak_voltage_v=3.42,
        time_to_3_8v_s=310.0,
        time_to_3_5v_s=1480.0,
        time_to_3_2v_s=2590.0,
        time_to_3_0v_s=2720.0,
        time_to_2_7v_s=2800.0,
    )
    base.update(overrides)
    return CycleFeatureInput(**base)


def _expected_medians(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, float]:
    """Replicate FeaturePreprocessor.fit() median computation."""
    out: dict[str, float] = {}
    for col in feature_cols:
        if col in df.columns:
            med = float(df[col].median())
            out[col] = med if not np.isnan(med) else 0.0
        else:
            out[col] = 0.0
    return out


# ── Persisted medians match training medians ─────────────────────────────────


class TestPersistedMedians:
    def test_rul_medians_match_labelled_cells_only(self, features_df) -> None:
        """gb_rul medians must be computed on non-censored rows only."""
        with open(GB_RUL_PATH, "rb") as f:
            model = pickle.load(f)
        labelled = features_df[~features_df["is_censored"].astype(bool)]
        assert sorted(labelled["cell_id"].unique()) == ["B0005", "B0006"]
        expected = _expected_medians(labelled, model.feature_cols)
        assert model.feature_medians == pytest.approx(expected, rel=1e-12)

    def test_rul_medians_differ_from_all_cells_store(self, features_df) -> None:
        """Documents WHY the fix matters: all-cells medians differ for RUL."""
        with open(GB_RUL_PATH, "rb") as f:
            model = pickle.load(f)
        all_cells = _expected_medians(features_df, model.feature_cols)
        differing = [
            c for c in model.feature_cols
            if not np.isclose(model.feature_medians[c], all_cells[c])
        ]
        assert differing, "expected at least one median to differ (B0007/B0018 rows excluded at training)"

    def test_soh_medians_match_all_rows(self, features_df) -> None:
        """gb_soh was trained on all rows → persisted medians == MedianStore."""
        with open(GB_SOH_PATH, "rb") as f:
            model = pickle.load(f)
        soh_df = features_df.dropna(subset=["soh_pct"])
        expected = _expected_medians(soh_df, model.feature_cols)
        assert model.feature_medians == pytest.approx(expected, rel=1e-12)
        # And equal to the runtime MedianStore (loaded from same parquet)
        median_store.load(str(FEATURES_PATH))
        for col in model.feature_cols:
            assert model.feature_medians[col] == pytest.approx(median_store.get(col))


# ── Inference uses persisted medians ─────────────────────────────────────────


class TestInferenceUsesPersistedMedians:
    def test_to_X_uses_supplied_medians(self) -> None:
        features = _full_features()
        # Build a CycleFeatureInput with all optional fields absent
        sparse = CycleFeatureInput(cell_id="B0005", cycle_index=50,
                                   capacity_ah=1.75)
        medians = {c: 111.0 + i for i, c in enumerate(_ALL_TRAINING_FEATURES)}
        X, imputed = _to_X(sparse, _ALL_TRAINING_FEATURES, medians)
        assert "time_to_3_5v_s" in imputed
        idx = _ALL_TRAINING_FEATURES.index("time_to_3_5v_s")
        assert X[0, idx] == pytest.approx(medians["time_to_3_5v_s"])

    def test_predict_rul_partial_input_uses_training_medians(self, registry) -> None:
        """End-to-end: missing features imputed with model.feature_medians."""
        model = registry.gb_rul
        medians = model.feature_medians
        sparse = CycleFeatureInput(cell_id="B0005", cycle_index=50,
                                   capacity_ah=1.75, mean_voltage_v=3.5)
        cols = _get_model_feature_cols(model)
        result = predict_rul(sparse, registry)

        # Reconstruct expected prediction manually with persisted medians
        row = _feature_dict(sparse)
        manual = []
        for col in cols:
            v = row.get(col)
            if v is None:
                manual.append(medians.get(col, 0.0))
            else:
                manual.append(float(v))
        expected = float(model.predict(np.array([manual], dtype=np.float64))[0])
        assert result["predicted_rul_cycles"] == pytest.approx(expected, rel=1e-9)
        assert result["rul_status"] == "labelled"

    def test_fallback_warns_when_medians_missing(self, registry, caplog) -> None:
        """Old artifact without feature_medians → dataset fallback + warning."""
        import logging
        model = registry.gb_rul
        saved = model.feature_medians
        model.feature_medians = {}
        try:
            sparse = CycleFeatureInput(cell_id="B0005", cycle_index=50,
                                       capacity_ah=1.75)
            with caplog.at_level(logging.WARNING):
                predict_rul(sparse, registry)
            assert any("lacks persisted training medians" in r.message
                       for r in caplog.records)
        finally:
            model.feature_medians = saved


# ─� Full-feature predictions unchanged ───────────────────────────────────────


class TestFullFeaturePredictions:
    def test_rul_full_features_no_imputation(self, registry) -> None:
        result = predict_rul(_full_features("B0005"), registry)
        assert result["imputed_features"] == []
        assert result["predicted_rul_cycles"] is not None

    def test_soh_full_features_no_imputation(self, registry) -> None:
        result = predict_soh(_full_features("B0005"), registry)
        assert result["imputed_features"] == []
        assert 0 <= result["predicted_soh_pct"] <= 110

    def test_rul_full_features_matches_direct_model_predict(self, registry) -> None:
        """API prediction equals raw model.predict on supplied features."""
        features = _full_features("B0005")
        model = registry.gb_rul
        cols = _get_model_feature_cols(model)
        row = _feature_dict(features)
        X = np.array([[float(row[c]) for c in cols]], dtype=np.float64)
        expected = float(model.predict(X)[0])
        result = predict_rul(features, registry)
        assert result["predicted_rul_cycles"] == pytest.approx(expected, rel=1e-9)


# ── Censoring behaviour unchanged ────────────────────────────────────────────


class TestCensoringUnchanged:
    def test_censored_cell_still_null(self, registry) -> None:
        result = predict_rul(_full_features("B0007"), registry)
        assert result["predicted_rul_cycles"] is None
        assert result["rul_status"] == "censored"
        assert result["input_cell_is_censored"] is True

    def test_unknown_cell_still_flagged(self, registry) -> None:
        result = predict_rul(_full_features("NOPE_X"), registry)
        assert result["rul_status"] == "unknown_cell"
        assert result["warning"] is not None
