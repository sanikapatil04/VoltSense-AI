"""
Tests for model training, inference, and serialisation.

Data is SYNTHETIC. Tests do NOT require the NASA dataset.
"""

from __future__ import annotations

import pickle
import tempfile
from pathlib import Path

import numpy as np
import pytest

from ml.src.models.baseline import LastObservedBaseline, LinearExtrapolationBaseline
from ml.src.models.tree_model import BatteryGBRegressor


# ── Helpers ───────────────────────────────────────────────────────────────────


def _make_soh_df(n_cycles: int = 100, cell_id: str = "SYNTH") -> "pd.DataFrame":
    import pandas as pd

    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "cell_id": cell_id,
        "cycle_index": np.arange(n_cycles),
        "discharge_duration_s": rng.uniform(3000, 4000, n_cycles),
        "mean_temperature_c": rng.uniform(22, 28, n_cycles),
        "mean_voltage_v": rng.uniform(3.5, 4.0, n_cycles),
        "capacity_ah": np.linspace(2.0, 1.4, n_cycles) + rng.normal(0, 0.01, n_cycles),
        "soh_pct": np.linspace(100, 70, n_cycles) + rng.normal(0, 0.5, n_cycles),
        "rul_cycles": np.linspace(100, 0, n_cycles),
    })


def _make_X_y(n: int = 80) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (n, 5))
    y = 100 - 0.3 * np.arange(n) + rng.normal(0, 0.5, n)
    return X, y


# ── Baselines ─────────────────────────────────────────────────────────────────


class TestLastObservedBaseline:
    def test_first_pred_uses_train_fallback(self) -> None:
        train = _make_soh_df(100, "TRAIN")
        test = _make_soh_df(20, "TEST")
        model = LastObservedBaseline().fit(train)
        preds = model.predict(test)
        assert len(preds) == len(test)
        assert not np.isnan(preds).any()

    def test_shift_by_one(self) -> None:
        """pred[i] == actual[i-1] for i>0."""
        train = _make_soh_df(50, "TRAIN")
        test = _make_soh_df(10, "TEST")
        model = LastObservedBaseline().fit(train)
        preds = model.predict(test)
        actual = test.sort_values("cycle_index")["soh_pct"].values
        np.testing.assert_allclose(preds[1:], actual[:-1])

    def test_repr_works(self) -> None:
        assert "LastObservedBaseline" in repr(LastObservedBaseline())


class TestLinearExtrapolationBaseline:
    def test_predict_shape(self) -> None:
        train = _make_soh_df(100, "T")
        test = _make_soh_df(20, "V")
        model = LinearExtrapolationBaseline().fit(train)
        preds = model.predict(test)
        assert len(preds) == len(test)

    def test_predictions_in_valid_range(self) -> None:
        train = _make_soh_df(100, "T")
        test = _make_soh_df(20, "V")
        model = LinearExtrapolationBaseline().fit(train)
        preds = model.predict(test)
        assert (preds >= 0).all()
        assert (preds <= 110).all()

    def test_predict_before_fit_raises(self) -> None:
        with pytest.raises(RuntimeError, match="fit"):
            LinearExtrapolationBaseline().predict(_make_soh_df(5, "X"))

    def test_fitted_slope_in_repr(self) -> None:
        model = LinearExtrapolationBaseline().fit(_make_soh_df(50, "T"))
        assert "slope" in repr(model)


# ── GradientBoosting ──────────────────────────────────────────────────────────


class TestBatteryGBRegressor:
    def test_soh_fit_predict(self) -> None:
        X, y = _make_X_y(80)
        model = BatteryGBRegressor(target="soh")
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == 80
        assert (preds >= 0).all()
        assert (preds <= 110).all()

    def test_rul_fit_predict(self) -> None:
        X, y = _make_X_y(80)
        y_rul = np.linspace(100, 0, 80)
        model = BatteryGBRegressor(target="rul")
        model.fit(X, y_rul)
        preds = model.predict(X)
        assert (preds >= 0).all()

    def test_predict_before_fit_raises(self) -> None:
        model = BatteryGBRegressor()
        with pytest.raises(RuntimeError, match="fit"):
            model.predict(np.zeros((5, 5)))

    def test_fit_ignores_nan_targets(self) -> None:
        X, y = _make_X_y(20)
        y[5] = np.nan
        model = BatteryGBRegressor(target="soh")
        model.fit(X, y)  # Should not raise
        preds = model.predict(X)
        assert len(preds) == 20

    def test_all_nan_targets_raises(self) -> None:
        X = np.zeros((5, 3))
        y = np.full(5, np.nan)
        with pytest.raises(ValueError, match="No valid"):
            BatteryGBRegressor().fit(X, y)

    def test_feature_importances_shape(self) -> None:
        X, y = _make_X_y(50)
        feature_cols = [f"f{i}" for i in range(5)]
        model = BatteryGBRegressor(target="soh", feature_cols=feature_cols)
        model.fit(X, y)
        importances = model.feature_importances()
        assert len(importances) == 5
        assert all(isinstance(v, float) for v in importances.values())

    def test_feature_importances_sum_one(self) -> None:
        X, y = _make_X_y(50)
        model = BatteryGBRegressor(target="soh")
        model.fit(X, y)
        total = sum(model.feature_importances().values())
        assert abs(total - 1.0) < 0.01

    def test_serialisation_roundtrip(self) -> None:
        X, y = _make_X_y(60)
        model = BatteryGBRegressor(target="soh")
        model.fit(X, y)
        preds_before = model.predict(X)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            tmp_path = Path(f.name)
        model.save(tmp_path)
        loaded = BatteryGBRegressor.load(tmp_path)
        preds_after = loaded.predict(X)

        np.testing.assert_allclose(preds_before, preds_after, rtol=1e-5)
        tmp_path.unlink()

    def test_deterministic_with_same_seed(self) -> None:
        X, y = _make_X_y(50)
        config = {"gradient_boosting": {"random_state": 7}, "random_seed": 7}
        m1 = BatteryGBRegressor(target="soh", config=config)
        m2 = BatteryGBRegressor(target="soh", config=config)
        m1.fit(X, y)
        m2.fit(X, y)
        np.testing.assert_allclose(m1.predict(X), m2.predict(X))


def _torch_available() -> bool:
    """Return True only if PyTorch loads without DLL errors."""
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


# ── LSTM ──────────────────────────────────────────────────────────────────────


@pytest.mark.skipif(not _torch_available(), reason="PyTorch DLL unavailable on this machine")
class TestBatteryLSTMRegressor:
    def _make_sequences(
        self, n_seq: int = 60, seq_len: int = 10, n_feat: int = 5
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(0)
        X_seq = rng.uniform(0, 1, (n_seq, seq_len, n_feat)).astype(np.float32)
        y_seq = np.linspace(100, 70, n_seq).astype(np.float32)
        return X_seq, y_seq

    def test_fit_predict_shape(self) -> None:
        from ml.src.models.lstm_model import BatteryLSTMRegressor
        X, y = self._make_sequences()
        config = {"lstm": {"max_epochs": 3, "hidden_size": 16, "num_layers": 1,
                           "dropout": 0.0, "batch_size": 16, "patience": 2,
                           "random_seed": 42}}
        model = BatteryLSTMRegressor(target="soh", config=config, n_features=5)
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == len(X)

    def test_predictions_in_range(self) -> None:
        from ml.src.models.lstm_model import BatteryLSTMRegressor
        X, y = self._make_sequences()
        config = {"lstm": {"max_epochs": 3, "hidden_size": 16, "num_layers": 1,
                           "dropout": 0.0, "batch_size": 16, "patience": 2,
                           "random_seed": 42}}
        model = BatteryLSTMRegressor(target="soh", config=config, n_features=5)
        model.fit(X, y)
        preds = model.predict(X)
        assert (preds >= 0).all()
        assert (preds <= 110).all()

    def test_predict_before_fit_raises(self) -> None:
        from ml.src.models.lstm_model import BatteryLSTMRegressor
        model = BatteryLSTMRegressor(target="soh", n_features=3)
        with pytest.raises(RuntimeError, match="fit"):
            model.predict(np.zeros((5, 10, 3), dtype=np.float32))

    def test_train_loss_recorded(self) -> None:
        from ml.src.models.lstm_model import BatteryLSTMRegressor
        X, y = self._make_sequences()
        config = {"lstm": {"max_epochs": 5, "hidden_size": 8, "num_layers": 1,
                           "dropout": 0.0, "batch_size": 16, "patience": 3,
                           "random_seed": 0}}
        model = BatteryLSTMRegressor(target="soh", config=config, n_features=5)
        model.fit(X, y)
        assert len(model.train_losses) == 5

    def test_serialisation_roundtrip(self) -> None:
        from ml.src.models.lstm_model import BatteryLSTMRegressor
        X, y = self._make_sequences(40, 10, 4)
        config = {"lstm": {"max_epochs": 3, "hidden_size": 8, "num_layers": 1,
                           "dropout": 0.0, "batch_size": 8, "patience": 2,
                           "random_seed": 1}}
        model = BatteryLSTMRegressor(target="soh", config=config, n_features=4)
        model.fit(X, y)
        preds_before = model.predict(X)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            tmp_path = Path(f.name)
        model.save(tmp_path)
        loaded = BatteryLSTMRegressor.load(tmp_path)
        preds_after = loaded.predict(X)
        np.testing.assert_allclose(preds_before, preds_after, rtol=1e-5)
        tmp_path.unlink()
