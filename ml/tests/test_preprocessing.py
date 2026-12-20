"""
Tests for data preprocessing functions.

Data is SYNTHETIC.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.src.data.preprocessing import (
    _align,
    clean_summary_df,
    cycles_to_summary_df,
    cycles_to_timeseries_df,
)


def make_synthetic_records(
    cell_id: str = "SYNTH_A",
    n_discharge: int = 10,
    n_charge: int = 10,
) -> list[dict]:
    """Create synthetic cycle records mimicking NASABatteryLoader output."""
    rng = np.random.default_rng(0)
    records = []
    idx = 0
    for i in range(n_discharge + n_charge):
        t = np.linspace(0, 3600, 50)
        cycle_type = "discharge" if i % 2 == 0 else "charge"
        records.append(
            {
                "cell_id": cell_id,
                "cycle_index": idx,
                "cycle_type": cycle_type,
                "ambient_temperature_c": 24.0,
                "voltage": rng.uniform(2.7, 4.2, 50),
                "current": rng.uniform(-2.0, 0.0, 50),
                "temperature": rng.uniform(20.0, 35.0, 50),
                "time": t,
                "voltage_charge": np.array([]),
                "current_charge": np.array([]),
                "capacity_ah": float(rng.uniform(1.8, 2.0)),
                "impedance_re_ohm": None,
                "impedance_rct_ohm": None,
                "n_samples": 50,
            }
        )
        idx += 1
    return records


class TestCyclesToSummaryDf:
    def test_shape(self) -> None:
        records = make_synthetic_records("SYNTH_A", 10, 10)
        df = cycles_to_summary_df(records, cell_id="SYNTH_A")
        assert len(df) == 20

    def test_cell_id_matches(self) -> None:
        records = make_synthetic_records("SYNTH_B", 5, 5)
        df = cycles_to_summary_df(records, cell_id="SYNTH_B")
        assert (df["cell_id"] == "SYNTH_B").all()

    def test_required_columns_present(self) -> None:
        records = make_synthetic_records("SYNTH_C", 5, 5)
        df = cycles_to_summary_df(records, cell_id="SYNTH_C")
        for col in ["cycle_index", "cycle_type", "capacity_ah", "mean_voltage_v"]:
            assert col in df.columns

    def test_cell_mismatch_raises(self) -> None:
        records = make_synthetic_records("SYNTH_D", 2, 2)
        with pytest.raises(AssertionError):
            cycles_to_summary_df(records, cell_id="WRONG_CELL")


class TestCleanSummaryDf:
    def test_removes_zero_capacity(self) -> None:
        records = make_synthetic_records("SYNTH_E", 5, 5)
        df = cycles_to_summary_df(records, cell_id="SYNTH_E")
        # Inject bad capacity
        df.loc[df["cycle_type"] == "discharge", "capacity_ah"] = 0.0
        cleaned = clean_summary_df(df, min_cycles=1)
        # All discharge rows with zero capacity should be removed
        discharge_cleaned = cleaned[cleaned["cycle_type"] == "discharge"]
        assert len(discharge_cleaned) == 0 or (discharge_cleaned["capacity_ah"] > 0).all()

    def test_removes_cells_with_too_few_cycles(self) -> None:
        records_a = make_synthetic_records("CELL_MANY", 50, 50)
        records_b = make_synthetic_records("CELL_FEW", 2, 2)
        df_a = cycles_to_summary_df(records_a, cell_id="CELL_MANY")
        df_b = cycles_to_summary_df(records_b, cell_id="CELL_FEW")
        combined = pd.concat([df_a, df_b], ignore_index=True)
        cleaned = clean_summary_df(combined, min_cycles=10)
        assert "CELL_FEW" not in cleaned["cell_id"].values
        assert "CELL_MANY" in cleaned["cell_id"].values


class TestAlign:
    def test_exact_length_unchanged(self) -> None:
        arr = np.array([1.0, 2.0, 3.0])
        result = _align(arr, 3)
        np.testing.assert_array_equal(result, arr)

    def test_truncation(self) -> None:
        arr = np.array([1.0, 2.0, 3.0, 4.0])
        result = _align(arr, 2)
        assert len(result) == 2

    def test_padding_with_nan(self) -> None:
        arr = np.array([1.0, 2.0])
        result = _align(arr, 5)
        assert len(result) == 5
        assert np.isnan(result[2:]).all()
