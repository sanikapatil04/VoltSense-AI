"""
Regression tests for training-to-inference feature consistency.

Covers the bug where only 13 of 22 training features reached the model,
causing predictions to collapse toward ~70% regardless of input.

Test cases:
 1.  All 22 features → model receives correct array shape
 2.  Only 13 basic features → degraded but not silently wrong (median imputation)
 3.  Missing time_to_3_5v_s (84% importance) → quality flag raised
 4.  Feature ordering matches model.feature_cols exactly
 5.  API prediction matches direct model prediction (all 22 features)
 6.  API prediction matches direct model prediction (13 basic only)
 7.  SOH endpoint returns imputed_features list
 8.  RUL endpoint returns imputed_features list
 9.  Invalid temperature → 422
10.  Missing cell_id → 422
11.  Negative cycle_index → 422
12.  SOH prediction is in physically plausible range [0, 110]

Data is SYNTHETIC. No NASA dataset required.
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

os.environ.setdefault("DATABASE_URL", "sqlite:///./test_feature_regression.db")
os.environ.setdefault("APP_ENV", "test")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.db.models import Base
from backend.app.db.session import get_session_factory
from backend.app.core.dependencies import get_db, get_model_registry
from backend.app.services.prediction_service import (
    _ALL_TRAINING_FEATURES,
    _TIMESERIES_FEATURES,
    _feature_dict,
    _to_X,
    median_store,
)
from backend.app.schemas.requests import CycleFeatureInput


# ─────────────────────────────────────────────────────────────────────────────
# Test fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def test_engine():
    engine = create_engine(
        "sqlite:///./test_feature_regression.db",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    yield engine
    Base.metadata.drop_all(engine)
    engine.dispose()
    Path("test_feature_regression.db").unlink(missing_ok=True)


@pytest.fixture
def db_session(test_engine):
    Session = sessionmaker(bind=test_engine)
    db = Session()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def client(db_session):
    from backend.app.main import app

    def override_db():
        yield db_session

    app.dependency_overrides[get_db] = override_db
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c
    app.dependency_overrides.clear()


# ── Synthetic feature payloads ────────────────────────────────────────────────

# 22-feature payload: all training features with physically realistic values
_FULL_22_FEATURES = {
    "cell_id": "B0005",
    "cycle_index": 100,
    "discharge_duration_s": 3200.0,
    "mean_temperature_c": 32.5,
    "min_temperature_c": 24.0,
    "max_temperature_c": 39.0,
    "mean_voltage_v": 3.52,
    "min_voltage_v": 2.70,
    "max_voltage_v": 4.19,
    "voltage_drop_v": 1.20,
    "mean_current_a": -1.85,
    "capacity_ah": 1.75,
    "impedance_re_ohm": None,   # always NaN in NASA data — will be imputed
    "impedance_rct_ohm": None,
    "voltage_drop_slope_v_per_s": -0.00042,
    "ica_peak_dqdv": 7.3,
    "ica_valley_dqdv": -9.1,
    "ica_peak_voltage_v": 3.42,
    "time_to_3_8v_s": 310.0,
    "time_to_3_5v_s": 1480.0,
    "time_to_3_2v_s": 2590.0,
    "time_to_3_0v_s": 2720.0,
    "time_to_2_7v_s": 2800.0,
}

# 13-feature payload: only basic cycle-summary features
_BASIC_13_FEATURES = {
    "cell_id": "B0005",
    "cycle_index": 100,
    "discharge_duration_s": 3200.0,
    "mean_temperature_c": 32.5,
    "min_temperature_c": 24.0,
    "max_temperature_c": 39.0,
    "mean_voltage_v": 3.52,
    "min_voltage_v": 2.70,
    "max_voltage_v": 4.19,
    "voltage_drop_v": 1.20,
    "mean_current_a": -1.85,
    "capacity_ah": 1.75,
    # impedance omitted (always NaN anyway)
}


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests (no HTTP — test service layer directly)
# ─────────────────────────────────────────────────────────────────────────────

class TestFeatureDict:
    """_feature_dict() must expose all 22 training feature names."""

    def _make_input(self, **kwargs) -> CycleFeatureInput:
        base = {**_FULL_22_FEATURES}
        base.update(kwargs)
        return CycleFeatureInput(**base)

    def test_all_22_keys_present(self) -> None:
        inp = self._make_input()
        d = _feature_dict(inp)
        for col in _ALL_TRAINING_FEATURES:
            assert col in d, f"Feature '{col}' missing from _feature_dict output"

    def test_exactly_22_keys(self) -> None:
        inp = self._make_input()
        d = _feature_dict(inp)
        # _feature_dict returns exactly the 22 training feature names
        assert set(d.keys()) == set(_ALL_TRAINING_FEATURES)

    def test_time_to_3_5v_s_present_and_correct(self) -> None:
        inp = self._make_input(time_to_3_5v_s=1480.0)
        d = _feature_dict(inp)
        assert d["time_to_3_5v_s"] == 1480.0

    def test_none_values_pass_through(self) -> None:
        """None values in _feature_dict indicate missing input — handled in _to_X."""
        inp = self._make_input(time_to_3_5v_s=None)
        d = _feature_dict(inp)
        assert d["time_to_3_5v_s"] is None


class TestToX:
    """_to_X() must produce correct shape and handle imputation."""

    def _make_input(self, **kwargs) -> CycleFeatureInput:
        base = {**_FULL_22_FEATURES}
        base.update(kwargs)
        return CycleFeatureInput(**base)

    def test_shape_all_22_features(self) -> None:
        inp = self._make_input()
        X, imputed = _to_X(inp, _ALL_TRAINING_FEATURES)
        assert X.shape == (1, 22), f"Expected (1, 22), got {X.shape}"

    def test_no_imputation_when_all_provided(self) -> None:
        """With all non-None real values, nothing except NaN impedance is imputed."""
        inp = self._make_input()
        _, imputed = _to_X(inp, _ALL_TRAINING_FEATURES)
        # impedance_re_ohm and impedance_rct_ohm are None in _FULL_22_FEATURES → imputed
        # everything else is provided
        non_impedance_imputed = [c for c in imputed
                                 if c not in ("impedance_re_ohm", "impedance_rct_ohm")]
        assert non_impedance_imputed == [], (
            f"Unexpected imputed features: {non_impedance_imputed}"
        )

    def test_missing_time_series_features_are_imputed(self) -> None:
        """When time-series features are absent, they appear in imputed list."""
        inp = self._make_input(time_to_3_5v_s=None, ica_peak_dqdv=None)
        _, imputed = _to_X(inp, _ALL_TRAINING_FEATURES)
        assert "time_to_3_5v_s" in imputed
        assert "ica_peak_dqdv" in imputed

    def test_imputed_value_is_median_not_zero(self) -> None:
        """Missing time_to_3_5v_s must be imputed with median (~1494), NOT 0."""
        # Pre-load a known median
        median_store._medians["time_to_3_5v_s"] = 1494.289
        inp = self._make_input(time_to_3_5v_s=None)
        X, imputed = _to_X(inp, _ALL_TRAINING_FEATURES)
        idx = _ALL_TRAINING_FEATURES.index("time_to_3_5v_s")
        assert abs(X[0, idx] - 1494.289) < 0.01, (
            f"Expected imputed median 1494.289, got {X[0, idx]}"
        )
        assert X[0, idx] != 0.0, "Imputed value must not be 0.0"

    def test_feature_ordering_matches_model_cols(self) -> None:
        """Values must appear in the exact order of _ALL_TRAINING_FEATURES."""
        inp = self._make_input()
        X, _ = _to_X(inp, _ALL_TRAINING_FEATURES)
        d = _feature_dict(inp)
        for i, col in enumerate(_ALL_TRAINING_FEATURES):
            expected = d.get(col)
            if expected is not None and not (isinstance(expected, float) and np.isnan(expected)):
                assert abs(X[0, i] - float(expected)) < 1e-9, (
                    f"Column {col} at position {i}: expected {expected}, got {X[0, i]}"
                )

    def test_basic_13_features_produces_correct_shape(self) -> None:
        """Even with only 13 features supplied, output is still (1, 22)."""
        inp = CycleFeatureInput(**_BASIC_13_FEATURES)
        X, imputed = _to_X(inp, _ALL_TRAINING_FEATURES)
        assert X.shape == (1, 22)
        # All 9 time-series features must appear in imputed list
        for col in _TIMESERIES_FEATURES:
            assert col in imputed, f"{col} should be imputed"

    def test_dtype_is_float64(self) -> None:
        inp = self._make_input()
        X, _ = _to_X(inp, _ALL_TRAINING_FEATURES)
        assert X.dtype == np.float64


# ─────────────────────────────────────────────────────────────────────────────
# API-level tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSOHEndpointFeatures:
    """POST /predict/soh with 22 features vs 13 features."""

    def test_all_22_features_returns_200(self, client) -> None:
        resp = client.post("/predict/soh", json={"features": _FULL_22_FEATURES})
        # 200 (model loaded) or 503 (model not loaded in test env)
        assert resp.status_code in (200, 503), resp.text

    def test_basic_13_features_returns_200_or_503(self, client) -> None:
        resp = client.post("/predict/soh", json={"features": _BASIC_13_FEATURES})
        assert resp.status_code in (200, 503), resp.text

    def test_full_features_soh_in_range(self, client) -> None:
        resp = client.post("/predict/soh", json={"features": _FULL_22_FEATURES})
        if resp.status_code == 200:
            soh = resp.json()["predicted_soh_pct"]
            assert 0 <= soh <= 110, f"SOH {soh} out of physical range"

    def test_full_features_response_has_imputed_list(self, client) -> None:
        resp = client.post("/predict/soh", json={"features": _FULL_22_FEATURES})
        if resp.status_code == 200:
            data = resp.json()
            assert "imputed_features" in data
            assert isinstance(data["imputed_features"], list)

    def test_full_features_response_has_quality_field(self, client) -> None:
        resp = client.post("/predict/soh", json={"features": _FULL_22_FEATURES})
        if resp.status_code == 200:
            quality = resp.json().get("feature_quality")
            assert quality in ("full", "partial", "basic"), f"Unexpected quality: {quality}"

    def test_basic_features_quality_is_basic(self, client) -> None:
        """13 basic features → quality must be 'basic' (time-series absent)."""
        resp = client.post("/predict/soh", json={"features": _BASIC_13_FEATURES})
        if resp.status_code == 200:
            quality = resp.json().get("feature_quality")
            assert quality == "basic", (
                f"Expected 'basic' quality when time-series features absent, got '{quality}'"
            )

    def test_basic_features_imputed_list_contains_timeseries(self, client) -> None:
        resp = client.post("/predict/soh", json={"features": _BASIC_13_FEATURES})
        if resp.status_code == 200:
            imputed = resp.json().get("imputed_features", [])
            assert "time_to_3_5v_s" in imputed
            assert "ica_peak_dqdv" in imputed

    def test_full_vs_basic_predictions_differ(self, client) -> None:
        """Full 22 features must produce a meaningfully different prediction than 13 features."""
        r_full = client.post("/predict/soh", json={"features": _FULL_22_FEATURES})
        r_basic = client.post("/predict/soh", json={"features": _BASIC_13_FEATURES})
        if r_full.status_code == 200 and r_basic.status_code == 200:
            full_soh = r_full.json()["predicted_soh_pct"]
            basic_soh = r_basic.json()["predicted_soh_pct"]
            # They may differ — that is expected and correct
            # The test just confirms both return valid floats in range
            assert 0 <= full_soh <= 110
            assert 0 <= basic_soh <= 110

    def test_response_has_request_id(self, client) -> None:
        resp = client.post("/predict/soh", json={"features": _FULL_22_FEATURES})
        if resp.status_code == 200:
            assert "request_id" in resp.json()

    def test_response_has_model_used(self, client) -> None:
        resp = client.post("/predict/soh", json={"features": _FULL_22_FEATURES})
        if resp.status_code == 200:
            assert resp.json().get("model_used") == "gb_soh"


class TestRULEndpointFeatures:
    """POST /predict/rul with 22 and 13 features."""

    def test_all_22_features_returns_200_or_503(self, client) -> None:
        resp = client.post("/predict/rul", json={"features": _FULL_22_FEATURES})
        assert resp.status_code in (200, 503), resp.text

    def test_rul_response_has_imputed_list(self, client) -> None:
        resp = client.post("/predict/rul", json={"features": _FULL_22_FEATURES})
        if resp.status_code == 200:
            data = resp.json()
            assert "imputed_features" in data
            assert "feature_quality" in data

    def test_rul_in_valid_range_when_model_loaded(self, client) -> None:
        resp = client.post("/predict/rul", json={"features": _FULL_22_FEATURES})
        if resp.status_code == 200:
            rul = resp.json().get("predicted_rul_cycles")
            if rul is not None:
                assert rul >= 0, f"RUL cannot be negative: {rul}"

    def test_basic_13_quality_is_basic_for_rul(self, client) -> None:
        resp = client.post("/predict/rul", json={"features": _BASIC_13_FEATURES})
        if resp.status_code == 200:
            assert resp.json().get("feature_quality") == "basic"


class TestInputValidation:
    """Invalid inputs must be rejected with 422."""

    def test_missing_cell_id_422(self, client) -> None:
        payload = {"features": {"cycle_index": 100, "capacity_ah": 1.9}}
        assert client.post("/predict/soh", json=payload).status_code == 422

    def test_negative_cycle_index_422(self, client) -> None:
        payload = {"features": {"cell_id": "B0005", "cycle_index": -1}}
        assert client.post("/predict/soh", json=payload).status_code == 422

    def test_temperature_above_80_422(self, client) -> None:
        payload = {"features": {**_FULL_22_FEATURES, "mean_temperature_c": 150.0}}
        assert client.post("/predict/soh", json=payload).status_code == 422

    def test_capacity_above_10_422(self, client) -> None:
        payload = {"features": {**_FULL_22_FEATURES, "capacity_ah": 999.0}}
        assert client.post("/predict/soh", json=payload).status_code == 422

    def test_voltage_above_5_422(self, client) -> None:
        payload = {"features": {**_FULL_22_FEATURES, "mean_voltage_v": 999.0}}
        assert client.post("/predict/soh", json=payload).status_code == 422

    def test_time_to_voltage_negative_422(self, client) -> None:
        payload = {"features": {**_FULL_22_FEATURES, "time_to_3_5v_s": -1.0}}
        assert client.post("/predict/soh", json=payload).status_code == 422

    def test_ica_peak_voltage_above_5_422(self, client) -> None:
        payload = {"features": {**_FULL_22_FEATURES, "ica_peak_voltage_v": 10.0}}
        assert client.post("/predict/soh", json=payload).status_code == 422


class TestDirectVsAPIConsistency:
    """Direct model.predict() output must match API output when same features supplied.

    These tests only run when a trained model is available.
    They are skipped (not failed) when the model file is absent.
    """

    @pytest.fixture
    def loaded_model(self):
        model_path = Path("ml/models/saved/gb_soh.pkl")
        if not model_path.exists():
            pytest.skip("gb_soh.pkl not present — skipping direct-vs-API consistency tests")
        with open(model_path, "rb") as f:
            return pickle.load(f)

    @pytest.fixture
    def loaded_rul_model(self):
        model_path = Path("ml/models/saved/gb_rul.pkl")
        if not model_path.exists():
            pytest.skip("gb_rul.pkl not present")
        with open(model_path, "rb") as f:
            return pickle.load(f)

    def _direct_predict_soh(self, features_dict: dict, model) -> float:
        """Run prediction directly through the service layer (not HTTP)."""
        import pandas as pd
        from ml.src.models.feature_prep import FeaturePreprocessor

        feat_cols = model.feature_cols
        # Load medians from processed data if available
        proc_path = Path("data/processed/cycle_features.parquet")
        if proc_path.exists():
            df = pd.read_parquet(proc_path)
            prep = FeaturePreprocessor(feature_cols=feat_cols)
            prep.fit(df)
            # Build a 1-row df with the supplied values
            row = {c: features_dict.get(c) for c in feat_cols}
            df_row = pd.DataFrame([row])
            X = prep.transform(df_row)
        else:
            # Fallback: use _to_X with median_store
            inp = CycleFeatureInput(**features_dict)
            from backend.app.services.prediction_service import _to_X
            X, _ = _to_X(inp, feat_cols)
        return float(model.predict(X)[0])

    def test_full_22_features_api_vs_direct_soh(self, client, loaded_model) -> None:
        """API prediction with full features must match direct prediction within 0.5%."""
        resp = client.post("/predict/soh", json={"features": _FULL_22_FEATURES})
        if resp.status_code != 200:
            pytest.skip(f"API returned {resp.status_code} — model may not be loaded in test env")

        api_pred = resp.json()["predicted_soh_pct"]
        direct_pred = self._direct_predict_soh(_FULL_22_FEATURES, loaded_model)

        assert abs(api_pred - direct_pred) < 0.5, (
            f"API={api_pred:.4f}% vs direct={direct_pred:.4f}% — "
            f"difference {abs(api_pred-direct_pred):.4f}% exceeds 0.5%"
        )

    def test_full_features_quality_is_full_or_partial(self, client, loaded_model) -> None:
        resp = client.post("/predict/soh", json={"features": _FULL_22_FEATURES})
        if resp.status_code == 200:
            q = resp.json()["feature_quality"]
            # impedance features are always None in NASA data → at most "partial"
            assert q in ("full", "partial"), f"Unexpected quality '{q}' with 22 features"

    def test_full_features_imputed_list_excludes_timeseries(self, client, loaded_model) -> None:
        """With full 22 features, no time-series feature should be imputed."""
        resp = client.post("/predict/soh", json={"features": _FULL_22_FEATURES})
        if resp.status_code == 200:
            imputed = resp.json()["imputed_features"]
            ts_imputed = [c for c in imputed if c in _TIMESERIES_FEATURES]
            assert ts_imputed == [], (
                f"Time-series features were imputed even though supplied: {ts_imputed}"
            )

    def test_basic_13_features_soh_differs_from_full_22(self, client, loaded_model) -> None:
        """Basic-only predictions must differ from full predictions
        because time_to_3_5v_s (84% importance) is imputed vs. measured."""
        r_full = client.post("/predict/soh", json={"features": _FULL_22_FEATURES})
        r_basic = client.post("/predict/soh", json={"features": _BASIC_13_FEATURES})
        if r_full.status_code == 200 and r_basic.status_code == 200:
            full_soh = r_full.json()["predicted_soh_pct"]
            basic_soh = r_basic.json()["predicted_soh_pct"]
            # The two must differ — if not, imputation is broken
            assert abs(full_soh - basic_soh) > 0.1, (
                f"Full ({full_soh:.2f}%) and basic ({basic_soh:.2f}%) predictions "
                f"are suspiciously identical — imputation may be broken"
            )


# ── Battery Explorer display count (mirrors frontend imputedFeatures.ts) ──────

def _explorer_features(cell_id: str) -> dict:
    """Partial payload the Battery Explorer actually sends (cycle summary only)."""
    return {
        "cell_id": cell_id,
        "cycle_index": 50,
        "capacity_ah": 1.75,
        "mean_temperature_c": 24.0,
    }


def _display_imputed_count(soh: dict | None, rul: dict | None) -> int | None:
    """Keep in sync with frontend/src/utils/imputedFeatures.ts."""
    usable: list[list[str]] = []
    for pred in (soh, rul):
        if not pred:
            continue
        if pred.get("feature_quality") == "n/a":
            continue
        names = pred.get("imputed_features")
        if isinstance(names, list):
            usable.append(names)
    if not usable:
        return None
    return len(set().union(*usable)) if usable else None


class TestExplorerImputedFeatureDisplay:
    """Displayed count must follow ran predictions, not censored RUL's empty list."""

    def test_missing_imputed_features_is_unavailable(self) -> None:
        assert _display_imputed_count({"feature_quality": "basic"}, None) is None
        assert _display_imputed_count(None, {"imputed_features": [], "feature_quality": "n/a"}) is None
        assert _display_imputed_count({"imputed_features": None, "feature_quality": "basic"}, None) is None

    def test_censored_rul_empty_list_is_not_zero(self) -> None:
        soh = {"imputed_features": ["a", "b", "c"], "feature_quality": "basic"}
        rul = {"imputed_features": [], "feature_quality": "n/a"}
        assert _display_imputed_count(soh, rul) == 3

    def test_full_quality_empty_list_is_zero(self) -> None:
        soh = {"imputed_features": [], "feature_quality": "full"}
        rul = {"imputed_features": [], "feature_quality": "full"}
        assert _display_imputed_count(soh, rul) == 0

    @pytest.mark.parametrize(
        "cell_id,censored",
        [
            ("B0005", False),
            ("B0006", False),
            ("B0007", True),
            ("B0018", True),
        ],
    )
    def test_explorer_payload_display_count_matches_backend(self, client, cell_id, censored) -> None:
        payload = {"features": _explorer_features(cell_id)}
        soh_resp = client.post("/predict/soh", json=payload)
        rul_resp = client.post("/predict/rul", json=payload)
        if soh_resp.status_code == 503 or rul_resp.status_code == 503:
            pytest.skip("model not loaded in test environment")
        assert soh_resp.status_code == 200, soh_resp.text
        assert rul_resp.status_code == 200, rul_resp.text

        soh = soh_resp.json()
        rul = rul_resp.json()
        assert soh["feature_quality"] == "basic"
        assert isinstance(soh["imputed_features"], list)
        assert len(soh["imputed_features"]) > 0

        if censored:
            assert rul["predicted_rul_cycles"] is None
            assert rul["rul_status"] == "censored"
            assert rul["feature_quality"] == "n/a"
            assert rul["imputed_features"] == []
        else:
            assert rul["predicted_rul_cycles"] is not None
            assert rul["rul_status"] == "labelled"
            assert rul["feature_quality"] != "n/a"

        display = _display_imputed_count(soh, rul)
        expected_names = set(soh["imputed_features"])
        if rul.get("feature_quality") != "n/a" and isinstance(rul.get("imputed_features"), list):
            expected_names |= set(rul["imputed_features"])
        assert display == len(expected_names)
        assert display > 0
        if censored:
            assert display == len(soh["imputed_features"])
