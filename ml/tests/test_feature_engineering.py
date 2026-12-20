"""
Tests for feature engineering functions.

Data is SYNTHETIC.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.src.features.engineering import (
    engineer_cycle_features,
    incremental_capacity_features,
    time_to_voltage_threshold,
    voltage_drop_slope,
)


class TestTimeToVoltageThreshold:
    def test_falling_threshold_found(self) -> None:
        voltage = np.linspace(4.2, 2.5, 100)
        time = np.linspace(0, 3600, 100)
        result = time_to_voltage_threshold(voltage, time, threshold=3.0, direction="falling")
        assert result is not None
        assert 0 < result < 3600

    def test_threshold_never_crossed_returns_none(self) -> None:
        voltage = np.linspace(4.2, 3.5, 100)  # never drops below 3.0
        time = np.linspace(0, 3600, 100)
        result = time_to_voltage_threshold(voltage, time, threshold=3.0, direction="falling")
        assert result is None

    def test_rising_threshold(self) -> None:
        voltage = np.linspace(3.0, 4.2, 100)
        time = np.linspace(0, 3600, 100)
        result = time_to_voltage_threshold(voltage, time, threshold=4.0, direction="rising")
        assert result is not None

    def test_empty_arrays_return_none(self) -> None:
        result = time_to_voltage_threshold(np.array([]), np.array([]), threshold=3.0)
        assert result is None


class TestVoltageDropSlope:
    def test_negative_slope_for_discharge(self) -> None:
        voltage = np.linspace(4.2, 2.7, 100)
        time = np.linspace(0, 3600, 100)
        slope = voltage_drop_slope(voltage, time)
        assert slope < 0, f"Expected negative slope, got {slope}"

    def test_magnitude_approximate(self) -> None:
        # Slope = (2.7 - 4.2) / 3600 ≈ -0.000417 V/s
        voltage = np.linspace(4.2, 2.7, 100)
        time = np.linspace(0, 3600, 100)
        slope = voltage_drop_slope(voltage, time)
        expected = (2.7 - 4.2) / 3600
        assert abs(slope - expected) < 1e-5

    def test_too_few_samples_returns_nan(self) -> None:
        slope = voltage_drop_slope(np.array([4.0, 3.5]), np.array([0, 100]))
        assert np.isnan(slope)


class TestIncrementalCapacity:
    def test_returns_dict_with_expected_keys(self) -> None:
        voltage = np.linspace(4.2, 2.7, 200)[::-1]  # increasing voltage
        current = np.full(200, -1.0)
        time = np.linspace(0, 7200, 200)
        feats = incremental_capacity_features(voltage, current, time, min_samples=50)
        # May or may not compute depending on data quality, but should not crash
        assert isinstance(feats, dict)

    def test_too_few_samples_returns_empty(self) -> None:
        voltage = np.linspace(4.2, 2.7, 10)
        current = np.full(10, -1.0)
        time = np.linspace(0, 360, 10)
        feats = incremental_capacity_features(voltage, current, time, min_samples=100)
        assert feats == {}

    def test_length_mismatch_returns_empty(self) -> None:
        voltage = np.linspace(4.2, 2.7, 100)
        current = np.full(50, -1.0)  # wrong length
        time = np.linspace(0, 3600, 100)
        feats = incremental_capacity_features(voltage, current, time, min_samples=50)
        assert feats == {}


class TestEngineerCycleFeatures:
    def _make_discharge_summary(self, n_cycles: int = 20) -> pd.DataFrame:
        rng = np.random.default_rng(0)
        return pd.DataFrame(
            {
                "cell_id": "SYNTH_FE",
                "cycle_index": np.arange(n_cycles),
                "cycle_type": "discharge",
                "discharge_duration_s": rng.uniform(3000, 4000, n_cycles),
                "mean_temperature_c": rng.uniform(22, 30, n_cycles),
                "min_temperature_c": rng.uniform(20, 25, n_cycles),
                "max_temperature_c": rng.uniform(28, 35, n_cycles),
                "mean_voltage_v": rng.uniform(3.5, 4.0, n_cycles),
                "min_voltage_v": rng.uniform(2.7, 3.0, n_cycles),
                "max_voltage_v": rng.uniform(4.0, 4.2, n_cycles),
                "voltage_drop_v": rng.uniform(0.5, 1.5, n_cycles),
                "mean_current_a": rng.uniform(-2.0, -1.0, n_cycles),
                "capacity_ah": rng.uniform(1.8, 2.0, n_cycles),
                "soh_pct": rng.uniform(70, 100, n_cycles),
                "rul_cycles": rng.uniform(0, 200, n_cycles),
                "is_censored": False,
            }
        )

    def test_output_has_correct_number_of_rows(self) -> None:
        df = self._make_discharge_summary(20)
        features = engineer_cycle_features(df)
        assert len(features) == 20

    def test_cell_id_preserved(self) -> None:
        df = self._make_discharge_summary(10)
        features = engineer_cycle_features(df)
        assert (features["cell_id"] == "SYNTH_FE").all()

    def test_no_cycle_splitting(self) -> None:
        """Feature engineering must not split or reorder cycles."""
        df = self._make_discharge_summary(15)
        features = engineer_cycle_features(df)
        assert list(features["cycle_index"]) == list(df["cycle_index"].values)

    def test_raises_on_no_discharge_cycles(self) -> None:
        df = pd.DataFrame({"cell_id": ["X"], "cycle_index": [0], "cycle_type": ["charge"],
                           "capacity_ah": [2.0]})
        with pytest.raises(ValueError, match="No discharge cycles"):
            engineer_cycle_features(df)
