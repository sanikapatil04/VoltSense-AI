"""
Naive baseline models for SOH prediction.

Two baselines are implemented:

A. Last-Observed (Persistence):
   Predict the SOH of cycle N as the SOH measured at cycle N-1.
   This is the simplest possible predictor — zero-lag copy.

B. Linear Extrapolation:
   Fit a linear trend to the training cell(s), extrapolate to the
   test cell using its cycle indices.
   Assumption (clearly labelled): the degradation rate is transferable
   across cells. This is an engineering assumption, not validated here.

These baselines set the floor: any real model must beat both.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

logger = logging.getLogger(__name__)


class LastObservedBaseline:
    """Persistence baseline: predict SOH[n] = SOH[n-1].

    For the first cycle in a test cell, falls back to the mean SOH of the
    training cells at the same cycle index (or the global training mean).
    """

    def __init__(self) -> None:
        self._train_mean_soh: float = float("nan")
        self._train_soh_by_cycle: pd.Series | None = None

    def fit(self, train_df: pd.DataFrame) -> "LastObservedBaseline":
        """Record statistics from the training cells.

        Parameters
        ----------
        train_df:
            Training discharge cycles. Must have ``soh_pct`` and ``cycle_index``.
        """
        self._train_mean_soh = float(train_df["soh_pct"].mean())
        self._train_soh_by_cycle = (
            train_df.groupby("cycle_index")["soh_pct"].mean()
        )
        return self

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        """Return persistence predictions for each row in *test_df*.

        Parameters
        ----------
        test_df:
            Test discharge cycles, sorted by cycle_index.

        Returns
        -------
        np.ndarray
            Predicted SOH values.
        """
        test = test_df.sort_values("cycle_index").copy()
        soh_values = test["soh_pct"].to_numpy(dtype=np.float64)

        # Shift by one: prediction[i] = actual[i-1]
        preds = np.empty_like(soh_values)
        preds[0] = (
            self._train_soh_by_cycle.get(int(test["cycle_index"].iloc[0]),
                                          self._train_mean_soh)
            if self._train_soh_by_cycle is not None
            else self._train_mean_soh
        )
        preds[1:] = soh_values[:-1]
        return preds

    def __repr__(self) -> str:
        return "LastObservedBaseline()"


class LinearExtrapolationBaseline:
    """Linear trend extrapolation baseline.

    Fits a linear regression of SOH ~ cycle_index on the training cells
    and applies that trend to predict SOH on the test cell.

    Assumption: degradation slope is transferable across cells.
    This is a modelling assumption — not empirically validated.
    """

    def __init__(self) -> None:
        self._model = LinearRegression()
        self._fitted = False

    def fit(self, train_df: pd.DataFrame) -> "LinearExtrapolationBaseline":
        """Fit linear regression on training cells.

        Parameters
        ----------
        train_df:
            Training discharge cycles. Columns: ``cycle_index``, ``soh_pct``.
        """
        X = train_df[["cycle_index"]].to_numpy(dtype=np.float64)
        y = train_df["soh_pct"].to_numpy(dtype=np.float64)
        mask = ~np.isnan(y)
        self._model.fit(X[mask], y[mask])
        self._fitted = True
        logger.debug(
            "LinearExtrapolation: slope=%.5f, intercept=%.3f",
            self._model.coef_[0],
            self._model.intercept_,
        )
        return self

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        """Predict SOH for each cycle in *test_df*.

        Parameters
        ----------
        test_df:
            Test discharge cycles. Must have ``cycle_index``.

        Returns
        -------
        np.ndarray
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before predict().")
        X = test_df[["cycle_index"]].to_numpy(dtype=np.float64)
        preds = self._model.predict(X)
        return preds.clip(0, 110)   # SOH physically bounded

    def __repr__(self) -> str:
        if self._fitted:
            return (
                f"LinearExtrapolationBaseline("
                f"slope={self._model.coef_[0]:.5f}, "
                f"intercept={self._model.intercept_:.3f})"
            )
        return "LinearExtrapolationBaseline(unfitted)"
