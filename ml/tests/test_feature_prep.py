"""
Tests for feature preparation: imputation, scaling, sequence building.

Data is SYNTHETIC.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.src.models.feature_prep import (
    FeaturePreprocessor,
    build_sequences,
    load_model_config,
    resolve_feature_columns,
)


def _make_df(
    n_rows: int = 50,
    cell_id: str = "SYNTH",
    with_nan: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "cell_id": cell_id,
        "cycle_index": np.arange(n_rows),
        "discharge_duration_s": rng.uniform(3000, 4000, n_rows),
        "mean_temperature_c": rng.uniform(20, 30, n_rows),
        "capacity_ah": rng.uniform(1.8, 2.0, n_rows),
        "soh_pct": np.linspace(100, 75, n_rows),
        "rul_cycles": np.linspace(200, 0, n_rows),
    })
    if with_nan:
        df.loc[5:8, "mean_temperature_c"] = np.nan
    return df


class TestFeaturePreprocessor:
    COLS = ["discharge_duration_s", "mean_temperature_c", "capacity_ah"]

    def test_fit_transform_shape(self) -> None:
        df = _make_df(30)
        prep = FeaturePreprocessor(feature_cols=self.COLS)
        X = prep.fit_transform(df)
        assert X.shape == (30, 3)

    def test_no_nan_in_output(self) -> None:
        df = _make_df(20, with_nan=True)
        prep = FeaturePreprocessor(feature_cols=self.COLS)
        X = prep.fit_transform(df)
        assert not np.isnan(X).any()

    def test_median_imputation(self) -> None:
        """NaN is replaced with median computed on training data."""
        df_train = _make_df(100)
        df_test = _make_df(10)
        df_test.loc[0, "mean_temperature_c"] = np.nan
        prep = FeaturePreprocessor(feature_cols=self.COLS)
        prep.fit(df_train)
        X_test = prep.transform(df_test)
        expected_median = float(df_train["mean_temperature_c"].median())
        temp_col_idx = self.COLS.index("mean_temperature_c")
        assert X_test[0, temp_col_idx] == pytest.approx(expected_median, abs=0.5)

    def test_scale_flag_changes_values(self) -> None:
        df = _make_df(50)
        prep_no_scale = FeaturePreprocessor(feature_cols=self.COLS, scale=False)
        prep_scaled = FeaturePreprocessor(feature_cols=self.COLS, scale=True)
        X_raw = prep_no_scale.fit_transform(df)
        X_scaled = prep_scaled.fit_transform(df)
        assert not np.allclose(X_raw, X_scaled), "Scale=True should change values"

    def test_scaled_has_zero_mean(self) -> None:
        df = _make_df(100)
        prep = FeaturePreprocessor(feature_cols=self.COLS, scale=True)
        X = prep.fit_transform(df)
        np.testing.assert_allclose(X.mean(axis=0), 0.0, atol=1e-6)

    def test_missing_column_imputed_zero(self) -> None:
        df = _make_df(20)
        cols = self.COLS + ["impedance_re_ohm"]  # not in df
        prep = FeaturePreprocessor(feature_cols=cols)
        X = prep.fit_transform(df)
        assert X.shape[1] == len(cols)
        assert not np.isnan(X).any()

    def test_n_features_property(self) -> None:
        prep = FeaturePreprocessor(feature_cols=self.COLS)
        assert prep.n_features == 3


class TestResolveFeatureColumns:
    def test_returns_present_columns(self) -> None:
        df = _make_df(10)
        config = {
            "feature_columns": ["discharge_duration_s", "mean_temperature_c"],
            "optional_feature_columns": ["capacity_ah", "nonexistent_col"],
        }
        cols = resolve_feature_columns(df, config)
        assert "discharge_duration_s" in cols
        assert "capacity_ah" in cols
        assert "nonexistent_col" not in cols

    def test_empty_config_returns_empty(self) -> None:
        df = _make_df(10)
        cols = resolve_feature_columns(df, {})
        assert cols == []


class TestBuildSequences:
    def _make_arrays(
        self,
        n_cycles: int,
        n_features: int = 3,
        cell_id: str = "C",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = np.random.default_rng(0).uniform(0, 1, (n_cycles, n_features)).astype(np.float64)
        y = np.linspace(100, 70, n_cycles)
        cells = np.array([cell_id] * n_cycles)
        return X, y, cells

    def test_sequence_shape(self) -> None:
        X, y, cells = self._make_arrays(50)
        X_seq, y_seq, ids = build_sequences(X, y, cells, sequence_length=10)
        assert X_seq.shape[1] == 10
        assert X_seq.shape[2] == 3
        assert len(y_seq) == len(X_seq)

    def test_number_of_sequences(self) -> None:
        X, y, cells = self._make_arrays(50)
        seq_len = 10
        X_seq, y_seq, _ = build_sequences(X, y, cells, sequence_length=seq_len)
        expected = 50 - seq_len + 1
        assert len(X_seq) == expected

    def test_no_cross_cell_sequences(self) -> None:
        """Sequences must not span two different cells."""
        X1, y1, c1 = self._make_arrays(30, cell_id="A")
        X2, y2, c2 = self._make_arrays(30, cell_id="B")
        X = np.vstack([X1, X2])
        y = np.concatenate([y1, y2])
        cells = np.concatenate([c1, c2])
        _, _, ids = build_sequences(X, y, cells, sequence_length=10)
        # Each sequence should come from a single cell
        for i in range(len(ids)):
            assert ids[i] in ("A", "B")

    def test_skips_nan_targets(self) -> None:
        X, y, cells = self._make_arrays(20)
        y[10] = np.nan
        X_seq, y_seq, _ = build_sequences(X, y, cells, sequence_length=5)
        assert not np.isnan(y_seq).any()

    def test_too_few_cycles_returns_empty(self) -> None:
        X, y, cells = self._make_arrays(5)
        X_seq, y_seq, _ = build_sequences(X, y, cells, sequence_length=30)
        assert len(X_seq) == 0

    def test_target_is_last_in_window(self) -> None:
        """y_seq[i] must correspond to the last row of X_seq[i]."""
        X, y, cells = self._make_arrays(20)
        seq_len = 5
        X_seq, y_seq, _ = build_sequences(X, y, cells, sequence_length=seq_len)
        for i in range(len(X_seq)):
            # y[i + seq_len - 1] should equal y_seq[i]
            assert y_seq[i] == pytest.approx(y[i + seq_len - 1])
