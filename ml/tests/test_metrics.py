"""
Tests for evaluation metrics.

All test data is SYNTHETIC.
"""

from __future__ import annotations

import numpy as np
import pytest

from ml.src.evaluation.metrics import (
    FoldResult,
    ModelEvalResult,
    aggregate_results,
    compare_models,
    compute_fold_result,
    mae,
    mape,
    relative_accuracy,
    rmse,
)


class TestMAE:
    def test_perfect_predictions(self) -> None:
        y = np.array([80.0, 75.0, 70.0])
        assert mae(y, y) == pytest.approx(0.0)

    def test_known_value(self) -> None:
        y_true = np.array([100.0, 90.0, 80.0])
        y_pred = np.array([98.0, 92.0, 78.0])
        expected = (2 + 2 + 2) / 3
        assert mae(y_true, y_pred) == pytest.approx(expected)

    def test_ignores_nan(self) -> None:
        y_true = np.array([100.0, np.nan, 80.0])
        y_pred = np.array([98.0, 90.0, 78.0])
        expected = (2 + 2) / 2
        assert mae(y_true, y_pred) == pytest.approx(expected)

    def test_all_nan_returns_nan(self) -> None:
        assert np.isnan(mae(np.array([np.nan]), np.array([1.0])))


class TestRMSE:
    def test_perfect_predictions(self) -> None:
        y = np.array([80.0, 75.0, 70.0])
        assert rmse(y, y) == pytest.approx(0.0)

    def test_known_value(self) -> None:
        y_true = np.array([3.0, 4.0])
        y_pred = np.array([0.0, 0.0])
        expected = np.sqrt((9 + 16) / 2)
        assert rmse(y_true, y_pred) == pytest.approx(expected)

    def test_rmse_ge_mae(self) -> None:
        """RMSE ≥ MAE always."""
        rng = np.random.default_rng(0)
        y_t = rng.uniform(70, 100, 100)
        y_p = y_t + rng.normal(0, 2, 100)
        assert rmse(y_t, y_p) >= mae(y_t, y_p) - 1e-10


class TestMAPE:
    def test_zero_error_gives_zero(self) -> None:
        y = np.array([80.0, 75.0])
        assert mape(y, y) == pytest.approx(0.0)

    def test_known_value(self) -> None:
        y_true = np.array([100.0, 50.0])
        y_pred = np.array([110.0, 40.0])
        # MAPE = mean(|10/100|, |10/50|) * 100 = mean(0.1, 0.2) * 100 = 15%
        assert mape(y_true, y_pred) == pytest.approx(15.0)

    def test_excludes_near_zero_denominator(self) -> None:
        """Values < min_denominator must be excluded."""
        y_true = np.array([0.5, 100.0])
        y_pred = np.array([1.0, 95.0])
        # Only the second element should count (0.5 < min_denominator=1.0)
        expected = abs((100.0 - 95.0) / 100.0) * 100
        result = mape(y_true, y_pred, min_denominator=1.0)
        assert result == pytest.approx(expected)

    def test_all_below_denominator_returns_nan(self) -> None:
        y_true = np.array([0.1, 0.2])
        y_pred = np.array([0.2, 0.3])
        assert np.isnan(mape(y_true, y_pred, min_denominator=1.0))


class TestRelativeAccuracy:
    def test_perfect_gives_one(self) -> None:
        y = np.array([100.0, 50.0])
        assert relative_accuracy(y, y) == pytest.approx(1.0)

    def test_hundred_pct_error_gives_zero(self) -> None:
        y_true = np.array([100.0])
        y_pred = np.array([200.0])
        assert relative_accuracy(y_true, y_pred) == pytest.approx(0.0)


class TestComputeFoldResult:
    def test_all_metrics_populated(self) -> None:
        y_t = np.linspace(100, 70, 50)
        y_p = y_t + np.random.default_rng(1).normal(0, 1, 50)
        result = compute_fold_result(
            "test_model", "soh", 0, "B0005", y_t, y_p
        )
        assert result.mae_val >= 0
        assert result.rmse_val >= 0
        assert not np.isnan(result.mape_val)
        assert result.n_test == 50

    def test_cycle_indices_stored(self) -> None:
        y_t = np.array([100.0, 90.0, 80.0])
        y_p = np.array([99.0, 91.0, 79.0])
        cycles = np.array([10, 20, 30])
        result = compute_fold_result("m", "soh", 0, "X", y_t, y_p, cycles)
        np.testing.assert_array_equal(result.cycle_indices, cycles)


class TestModelEvalResult:
    def _make_folds(self, n_folds: int = 4) -> list[FoldResult]:
        return [
            FoldResult(
                model_name="gb_soh",
                target="soh",
                fold=i,
                test_cell_id=f"CELL_{i}",
                n_test=50,
                mae_val=1.0 + i * 0.1,
                rmse_val=1.5 + i * 0.1,
                mape_val=1.2 + i * 0.1,
                relative_accuracy_val=float("nan"),
                residual_std=0.5,
            )
            for i in range(n_folds)
        ]

    def test_mean_mae_computed(self) -> None:
        folds = self._make_folds(4)
        result = ModelEvalResult("gb_soh", "soh", folds)
        expected = np.mean([f.mae_val for f in folds])
        assert result.mean_mae == pytest.approx(expected)

    def test_std_mae_computed(self) -> None:
        folds = self._make_folds(4)
        result = ModelEvalResult("gb_soh", "soh", folds)
        expected = np.std([f.mae_val for f in folds])
        assert result.std_mae == pytest.approx(expected)

    def test_summary_dict_keys(self) -> None:
        folds = self._make_folds(2)
        result = ModelEvalResult("gb_soh", "soh", folds)
        d = result.summary_dict()
        for key in ["model_name", "target", "mean_mae", "mean_rmse", "n_folds"]:
            assert key in d


class TestCompareModels:
    def test_sorted_by_rmse(self) -> None:
        folds_a = [
            FoldResult("model_a", "soh", 0, "X", 50, 1.0, 2.0, 1.5, float("nan"), 0.3)
        ]
        folds_b = [
            FoldResult("model_b", "soh", 0, "X", 50, 0.5, 1.0, 0.8, float("nan"), 0.2)
        ]
        r_a = aggregate_results(folds_a)
        r_b = aggregate_results(folds_b)
        df = compare_models([r_a, r_b])
        assert df.iloc[0]["model_name"] == "model_b"  # lower RMSE first
