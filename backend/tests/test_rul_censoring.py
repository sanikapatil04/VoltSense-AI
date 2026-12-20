"""
Regression tests for RUL censoring handling.

Verifies the fix for Issue 6:
  Previously, POST /predict/rul returned a numerical prediction for B0007 and
  B0018 without any indication that these cells are censored and have no EOL.

Correct behaviour:
  - B0005 and B0006 (labelled): return a numerical RUL prediction, rul_status='labelled'.
  - B0007 and B0018 (censored): return predicted_rul_cycles=None, rul_status='censored',
    input_cell_is_censored=True, warning explaining why.
  - Unknown cell ID: run model, rul_status='unknown_cell', warning present.

Data is SYNTHETIC. No NASA dataset required for these tests.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("DATABASE_URL", "sqlite:///./test_rul_cens.db")
os.environ.setdefault("APP_ENV", "test")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.db.models import Base
from backend.app.core.dependencies import get_db
from backend.app.services.prediction_service import (
    CellCensoringRegistry,
    cell_censoring_registry,
)


# ── Test database ─────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def test_engine():
    engine = create_engine(
        "sqlite:///./test_rul_cens.db",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    yield engine
    Base.metadata.drop_all(engine)
    engine.dispose()
    Path("test_rul_cens.db").unlink(missing_ok=True)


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


# ── Shared test payload ───────────────────────────────────────────────────────

def _rul_payload(cell_id: str, cycle_index: int = 50) -> dict:
    """22-feature RUL request payload."""
    return {
        "features": {
            "cell_id": cell_id,
            "cycle_index": cycle_index,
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
    }


# ── Unit tests: CellCensoringRegistry ────────────────────────────────────────

class TestCellCensoringRegistry:
    """Test the registry independently from the HTTP layer."""

    def _registry_with_data(self) -> CellCensoringRegistry:
        """Build a registry with known synthetic data."""
        reg = CellCensoringRegistry()
        reg._cells = {
            "B0005": {"is_censored": False, "eol_cycle": 603, "eol_threshold_pct": 70.0},
            "B0006": {"is_censored": False, "eol_cycle": 374, "eol_threshold_pct": 70.0},
            "B0007": {"is_censored": True,  "eol_cycle": None, "eol_threshold_pct": 70.0},
            "B0018": {"is_censored": True,  "eol_cycle": None, "eol_threshold_pct": 70.0},
        }
        reg._loaded = True
        return reg

    def test_b0005_is_labelled(self) -> None:
        reg = self._registry_with_data()
        result = reg.rul_status("B0005")
        assert result["status"] == "labelled"
        assert result["is_censored"] is False
        assert result["eol_cycle"] == 603
        assert result["message"] is None

    def test_b0006_is_labelled(self) -> None:
        reg = self._registry_with_data()
        result = reg.rul_status("B0006")
        assert result["status"] == "labelled"
        assert result["is_censored"] is False
        assert result["eol_cycle"] == 374

    def test_b0007_is_censored(self) -> None:
        reg = self._registry_with_data()
        result = reg.rul_status("B0007")
        assert result["status"] == "censored"
        assert result["is_censored"] is True
        assert result["eol_cycle"] is None
        assert "70" in result["message"]  # threshold mentioned
        assert "censored" in result["message"].lower() or "threshold" in result["message"].lower()

    def test_b0018_is_censored(self) -> None:
        reg = self._registry_with_data()
        result = reg.rul_status("B0018")
        assert result["status"] == "censored"
        assert result["is_censored"] is True

    def test_unknown_cell_returns_unknown_cell_status(self) -> None:
        reg = self._registry_with_data()
        result = reg.rul_status("UNKNOWN_CELL_XYZ")
        assert result["status"] == "unknown_cell"
        assert result["is_censored"] is False
        assert "unknown" in result["message"].lower() or "not in" in result["message"].lower()

    def test_censored_message_mentions_eol_threshold(self) -> None:
        reg = self._registry_with_data()
        result = reg.rul_status("B0007")
        assert "70" in result["message"], "Message must mention the EOL threshold"

    def test_eol_threshold_preserved(self) -> None:
        reg = self._registry_with_data()
        assert reg.rul_status("B0005")["eol_threshold_pct"] == 70.0
        assert reg.rul_status("B0007")["eol_threshold_pct"] == 70.0
        assert reg.rul_status("UNKNOWN")["eol_threshold_pct"] == 70.0

    def test_unloaded_registry_returns_unknown(self) -> None:
        """Before load(), every cell is unknown."""
        reg = CellCensoringRegistry()
        # _loaded=False, _cells={}
        result = reg.rul_status("B0005")
        assert result["status"] == "unknown_cell"


# ── API-level tests ───────────────────────────────────────────────────────────

class TestRULCensoringAPI:
    """Test POST /predict/rul censoring behaviour via HTTP."""

    # ── Censored cells ──────────────────────────────────────────────────────

    def test_b0007_returns_null_rul(self, client) -> None:
        """B0007 is censored — predicted_rul_cycles must be null."""
        resp = client.post("/predict/rul", json=_rul_payload("B0007"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded in test environment")
        assert resp.status_code == 200
        assert resp.json()["predicted_rul_cycles"] is None

    def test_b0007_rul_status_is_censored(self, client) -> None:
        resp = client.post("/predict/rul", json=_rul_payload("B0007"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        assert resp.json()["rul_status"] == "censored"

    def test_b0007_input_cell_is_censored_true(self, client) -> None:
        resp = client.post("/predict/rul", json=_rul_payload("B0007"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        assert resp.json()["input_cell_is_censored"] is True

    def test_b0007_has_warning_text(self, client) -> None:
        resp = client.post("/predict/rul", json=_rul_payload("B0007"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        warning = resp.json().get("warning")
        assert warning is not None and len(warning) > 10

    def test_b0007_warning_mentions_censored_or_threshold(self, client) -> None:
        resp = client.post("/predict/rul", json=_rul_payload("B0007"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        warning = resp.json().get("warning", "").lower()
        assert any(word in warning for word in ["censored", "threshold", "not reached"]), (
            f"Warning does not explain censoring: {warning}"
        )

    def test_b0018_returns_null_rul(self, client) -> None:
        resp = client.post("/predict/rul", json=_rul_payload("B0018"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        assert resp.json()["predicted_rul_cycles"] is None

    def test_b0018_rul_status_is_censored(self, client) -> None:
        resp = client.post("/predict/rul", json=_rul_payload("B0018"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        assert resp.json()["rul_status"] == "censored"

    def test_b0018_input_cell_is_censored_true(self, client) -> None:
        resp = client.post("/predict/rul", json=_rul_payload("B0018"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        assert resp.json()["input_cell_is_censored"] is True

    # ── Labelled cells ──────────────────────────────────────────────────────

    def test_b0005_returns_numerical_rul(self, client) -> None:
        """B0005 is labelled — must return a non-null numerical prediction."""
        resp = client.post("/predict/rul", json=_rul_payload("B0005"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        rul = resp.json()["predicted_rul_cycles"]
        assert rul is not None, "B0005 is labelled — must return a RUL number"
        assert isinstance(rul, (int, float))

    def test_b0005_rul_status_is_labelled(self, client) -> None:
        resp = client.post("/predict/rul", json=_rul_payload("B0005"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        assert resp.json()["rul_status"] == "labelled"

    def test_b0005_input_cell_is_censored_false(self, client) -> None:
        resp = client.post("/predict/rul", json=_rul_payload("B0005"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        assert resp.json()["input_cell_is_censored"] is False

    def test_b0006_returns_numerical_rul(self, client) -> None:
        resp = client.post("/predict/rul", json=_rul_payload("B0006"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        rul = resp.json()["predicted_rul_cycles"]
        assert rul is not None
        assert rul >= 0

    def test_b0006_rul_status_is_labelled(self, client) -> None:
        resp = client.post("/predict/rul", json=_rul_payload("B0006"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        assert resp.json()["rul_status"] == "labelled"

    def test_b0005_no_warning_for_labelled_cell(self, client) -> None:
        resp = client.post("/predict/rul", json=_rul_payload("B0005"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        # Labelled cell with full features — warning should be None
        warning = resp.json().get("warning")
        assert warning is None, f"Unexpected warning for labelled cell: {warning}"

    def test_b0005_rul_in_physical_range(self, client) -> None:
        """RUL must be non-negative and not astronomically large."""
        resp = client.post("/predict/rul", json=_rul_payload("B0005", cycle_index=1))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        rul = resp.json()["predicted_rul_cycles"]
        if rul is not None:
            assert 0 <= rul <= 10_000, f"RUL {rul} outside physical range"

    # ── Unknown cell ID ─────────────────────────────────────────────────────

    def test_unknown_cell_returns_200(self, client) -> None:
        """Unknown cells get model output but with rul_status='unknown_cell'."""
        resp = client.post("/predict/rul", json=_rul_payload("UNKNOWN_CELL_XYZ"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200

    def test_unknown_cell_rul_status_is_unknown_cell(self, client) -> None:
        resp = client.post("/predict/rul", json=_rul_payload("UNKNOWN_CELL_XYZ"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        assert resp.json()["rul_status"] == "unknown_cell"

    def test_unknown_cell_has_warning(self, client) -> None:
        resp = client.post("/predict/rul", json=_rul_payload("UNKNOWN_CELL_XYZ"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        warning = resp.json().get("warning")
        assert warning is not None and len(warning) > 10

    def test_unknown_cell_input_censored_is_false(self, client) -> None:
        """Unknown cell → we don't know censoring → is_censored=False (not assumed)."""
        resp = client.post("/predict/rul", json=_rul_payload("UNKNOWN_CELL_XYZ"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        assert resp.json()["input_cell_is_censored"] is False

    # ── Response schema completeness ────────────────────────────────────────

    def test_all_expected_fields_present(self, client) -> None:
        """Every RUL response must include all schema fields."""
        resp = client.post("/predict/rul", json=_rul_payload("B0005"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        data = resp.json()
        required = [
            "request_id", "cell_id", "cycle_index",
            "predicted_rul_cycles", "is_censored", "input_cell_is_censored",
            "rul_status", "model_used", "imputed_features", "feature_quality",
            "eol_threshold_pct",
        ]
        for field in required:
            assert field in data, f"Field '{field}' missing from RUL response"

    def test_censored_response_has_all_fields(self, client) -> None:
        resp = client.post("/predict/rul", json=_rul_payload("B0007"))
        if resp.status_code == 503:
            pytest.skip("RUL model not loaded")
        assert resp.status_code == 200
        data = resp.json()
        required = [
            "request_id", "cell_id", "cycle_index",
            "predicted_rul_cycles", "is_censored", "input_cell_is_censored",
            "rul_status", "model_used", "feature_quality", "eol_threshold_pct", "warning",
        ]
        for field in required:
            assert field in data, f"Field '{field}' missing from censored RUL response"

    def test_eol_threshold_is_70_for_nasa_cells(self, client) -> None:
        for cell in ["B0005", "B0006", "B0007", "B0018"]:
            resp = client.post("/predict/rul", json=_rul_payload(cell))
            if resp.status_code == 503:
                pytest.skip("RUL model not loaded")
            assert resp.status_code == 200
            assert resp.json()["eol_threshold_pct"] == 70.0, (
                f"{cell}: expected eol_threshold_pct=70.0"
            )

    # ── SOH unaffected ──────────────────────────────────────────────────────

    def test_soh_still_works_for_all_cells(self, client) -> None:
        """Censoring fix must NOT affect SOH predictions."""
        for cell in ["B0005", "B0006", "B0007", "B0018"]:
            resp = client.post("/predict/soh", json={
                "features": {
                    "cell_id": cell,
                    "cycle_index": 50,
                    "mean_voltage_v": 3.52,
                    "capacity_ah": 1.75,
                    "time_to_3_5v_s": 1480.0,
                }
            })
            # 200 (model loaded) or 503 (model not loaded) — both are correct
            assert resp.status_code in (200, 503), (
                f"SOH for {cell} returned unexpected status {resp.status_code}"
            )
            if resp.status_code == 200:
                soh = resp.json()["predicted_soh_pct"]
                assert 0 <= soh <= 110, f"{cell} SOH {soh} out of range"
