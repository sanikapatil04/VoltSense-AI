"""
Gradient-Boosting SOH / RUL regressor.

Primary backend: XGBoost when the ``xgboost`` package is installed.
Fallback backend: sklearn GradientBoostingRegressor (always available).

The public API is identical regardless of which backend is active, so
downstream code never needs to branch on the backend choice.

Usage::

    from ml.src.models.tree_model import BatteryGBRegressor
    model = BatteryGBRegressor(target="soh", config=cfg)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)

# Try XGBoost; fall back gracefully
try:
    import xgboost as xgb  # noqa: F401
    _XGBOOST_AVAILABLE = True
except ImportError:
    _XGBOOST_AVAILABLE = False
    logger.info(
        "xgboost not installed — using sklearn GradientBoostingRegressor. "
        "Install xgboost for better performance: pip install xgboost"
    )


def _make_estimator(
    target: Literal["soh", "rul"],
    config: dict[str, Any],
    use_xgboost: bool | None = None,
) -> Any:
    """Instantiate the best available gradient-boosting estimator."""
    seed = config.get("random_seed", 42)

    want_xgb = _XGBOOST_AVAILABLE if use_xgboost is None else use_xgboost
    if want_xgb and not _XGBOOST_AVAILABLE:
        logger.warning("xgboost requested but not installed — falling back to sklearn")
        want_xgb = False

    if want_xgb:
        xgb_cfg = config.get("xgboost", {})
        import xgboost as _xgb  # noqa: PLC0415
        estimator = _xgb.XGBRegressor(
            n_estimators=xgb_cfg.get("n_estimators", 300),
            max_depth=xgb_cfg.get("max_depth", 4),
            learning_rate=xgb_cfg.get("learning_rate", 0.05),
            subsample=xgb_cfg.get("subsample", 0.8),
            colsample_bytree=xgb_cfg.get("colsample_bytree", 0.8),
            reg_alpha=xgb_cfg.get("reg_alpha", 0.1),
            reg_lambda=xgb_cfg.get("reg_lambda", 1.0),
            min_child_weight=xgb_cfg.get("min_child_weight", 5),
            random_state=seed,
            tree_method=xgb_cfg.get("tree_method", "hist"),
            verbosity=0,
        )
        logger.info("Using XGBRegressor for target=%s", target)
    else:
        from sklearn.ensemble import GradientBoostingRegressor  # noqa: PLC0415
        gb_cfg = config.get("gradient_boosting", {})
        estimator = GradientBoostingRegressor(
            n_estimators=gb_cfg.get("n_estimators", 300),
            max_depth=gb_cfg.get("max_depth", 4),
            learning_rate=gb_cfg.get("learning_rate", 0.05),
            subsample=gb_cfg.get("subsample", 0.8),
            min_samples_leaf=gb_cfg.get("min_samples_leaf", 5),
            random_state=seed,
        )
        logger.info("Using sklearn GradientBoostingRegressor for target=%s", target)

    return estimator


class BatteryGBRegressor:
    """Gradient-boosting regressor for battery SOH or RUL prediction.

    Parameters
    ----------
    target:
        ``"soh"`` for State of Health prediction (%), or
        ``"rul"`` for Remaining Useful Life (cycles).
    config:
        Model configuration dict (from ``model.yaml``).
    feature_cols:
        Ordered list of feature column names — must match X passed to fit/predict.
    use_xgboost:
        Force XGBoost (True), sklearn (False), or auto-detect (None).
    """

    def __init__(
        self,
        target: Literal["soh", "rul"] = "soh",
        config: dict[str, Any] | None = None,
        feature_cols: list[str] | None = None,
        use_xgboost: bool | None = None,
    ) -> None:
        self.target = target
        self.config = config or {}
        self.feature_cols = feature_cols or []
        self.use_xgboost = use_xgboost
        self._estimator = _make_estimator(target, self.config, use_xgboost)
        self._backend = "xgboost" if (_XGBOOST_AVAILABLE and use_xgboost is not False) else "sklearn"
        self._fitted = False
        # Training-time feature medians, populated by the training pipeline via
        # ``model.feature_medians = dict(prep._medians)``.  Persisted inside the
        # pickle so inference imputes exactly the values seen at training time.
        # Empty dict on older artifacts → inference must fall back explicitly.
        self.feature_medians: dict[str, float] = {}

    # ── Training ──────────────────────────────────────────────────────────

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "BatteryGBRegressor":
        """Train on (X, y).

        Parameters
        ----------
        X: shape (n, n_features)
        y: shape (n,) — target values (SOH % or RUL cycles)
        X_val, y_val: optional validation arrays (used by XGBoost early stopping)
        """
        # Drop NaN targets
        valid = ~np.isnan(y)
        X_fit, y_fit = X[valid], y[valid]
        if len(X_fit) == 0:
            raise ValueError(f"No valid (non-NaN) {self.target} labels to train on.")

        fit_kwargs: dict[str, Any] = {}
        if _XGBOOST_AVAILABLE and self._backend == "xgboost" and X_val is not None:
            valid_v = ~np.isnan(y_val)
            fit_kwargs["eval_set"] = [(X_val[valid_v], y_val[valid_v])]
            fit_kwargs["verbose"] = False

        self._estimator.fit(X_fit, y_fit, **fit_kwargs)
        self._fitted = True
        logger.info(
            "BatteryGBRegressor[%s] fitted on %d samples", self.target, len(X_fit)
        )
        return self

    # ── Inference ─────────────────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict SOH (%) or RUL (cycles).

        Parameters
        ----------
        X: shape (n, n_features)

        Returns
        -------
        np.ndarray, shape (n,)
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before predict().")
        preds = self._estimator.predict(X).astype(np.float64)
        if self.target == "soh":
            preds = np.clip(preds, 0, 110)
        else:
            preds = np.clip(preds, 0, None)
        return preds

    # ── Feature importance ─────────────────────────────────────────────────

    def feature_importances(self) -> dict[str, float]:
        """Return feature importance scores (impurity-based for sklearn, gain for XGBoost)."""
        if not self._fitted:
            raise RuntimeError("Call fit() before feature_importances().")
        importances = self._estimator.feature_importances_
        if self.feature_cols and len(self.feature_cols) == len(importances):
            return dict(zip(self.feature_cols, importances.tolist()))
        return {f"feature_{i}": float(v) for i, v in enumerate(importances)}

    def get_booster(self) -> Any:
        """Return the underlying estimator (for SHAP or ONNX export)."""
        return self._estimator

    # ── Serialisation ──────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Pickle the model to *path*."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("Saved BatteryGBRegressor to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "BatteryGBRegressor":
        """Load a pickled model from *path*."""
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info("Loaded BatteryGBRegressor from %s", path)
        return obj

    def __repr__(self) -> str:
        return (
            f"BatteryGBRegressor(target={self.target!r}, "
            f"backend={self._backend!r}, fitted={self._fitted})"
        )


# ── Optional Optuna tuning ────────────────────────────────────────────────────


def tune_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    target: Literal["soh", "rul"] = "soh",
    n_trials: int = 50,
    timeout: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Optuna hyperparameter search for XGBoost.

    Returns the best hyperparameter dict. Only called after the basic
    evaluation pipeline is confirmed working.

    Parameters
    ----------
    X_train, y_train:
        Training data.
    X_val, y_val:
        Validation data for early-stopping.
    target:
        ``"soh"`` or ``"rul"``.
    n_trials:
        Number of Optuna trials.
    timeout:
        Maximum search time in seconds.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    dict[str, Any]
        Best hyperparameters found.

    Raises
    ------
    ImportError
        If optuna or xgboost is not installed.
    """
    try:
        import optuna  # noqa: PLC0415
        import xgboost as xgb  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "tune_xgboost requires both optuna and xgboost. "
            f"Install them with: pip install optuna xgboost\n{exc}"
        ) from exc

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    valid_train = ~np.isnan(y_train)
    valid_val = ~np.isnan(y_val)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "random_state": seed,
            "tree_method": "hist",
            "verbosity": 0,
        }
        model = xgb.XGBRegressor(**params)
        model.fit(
            X_train[valid_train], y_train[valid_train],
            eval_set=[(X_val[valid_val], y_val[valid_val])],
            verbose=False,
        )
        preds = model.predict(X_val[valid_val])
        rmse = float(np.sqrt(np.mean((preds - y_val[valid_val]) ** 2)))
        return rmse

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, timeout=timeout)

    best = study.best_params
    logger.info(
        "Optuna best RMSE=%.4f with params: %s",
        study.best_value,
        best,
    )
    return best
