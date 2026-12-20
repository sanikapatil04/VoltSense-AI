"""
Feature drift monitoring using Population Stability Index (PSI).

Compares incoming request feature distributions against the training
data distribution to detect data drift.

IMPORTANT SCOPE NOTE:
This drift monitor flags statistical distribution shifts in incoming
API request features. It does NOT imply continuous real-vehicle battery
monitoring. It requires sufficient incoming prediction requests to have
meaningful distribution estimates.

PSI interpretation:
  PSI < 0.1  : No significant shift
  0.1 ≤ PSI < 0.2 : Moderate shift — monitor
  PSI ≥ 0.2  : Significant shift — investigate

Reference: Siddiqi & Siddiqi (2005), "Credit risk scorecards."
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

PSI_THRESHOLD_WARN = 0.10
PSI_THRESHOLD_ALERT = 0.20


@dataclass
class DriftReport:
    """PSI drift report for one feature."""

    feature: str
    psi: float
    n_reference: int
    n_incoming: int
    status: str  # ok | warn | alert

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "psi": round(self.psi, 4),
            "n_reference": self.n_reference,
            "n_incoming": self.n_incoming,
            "status": self.status,
        }


def compute_psi(
    reference: np.ndarray,
    incoming: np.ndarray,
    n_bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Compute Population Stability Index between two distributions.

    Parameters
    ----------
    reference:
        Reference (training) distribution samples.
    incoming:
        Incoming (inference) distribution samples.
    n_bins:
        Number of histogram bins.
    epsilon:
        Small constant to avoid log(0).

    Returns
    -------
    float
        PSI value.
    """
    reference = reference[~np.isnan(reference)]
    incoming = incoming[~np.isnan(incoming)]

    if len(reference) < 10 or len(incoming) < 5:
        return 0.0  # insufficient data — no drift conclusion

    # Use reference distribution to define bin edges
    bins = np.histogram_bin_edges(reference, bins=n_bins)
    ref_counts, _ = np.histogram(reference, bins=bins)
    inc_counts, _ = np.histogram(incoming, bins=bins)

    ref_pct = (ref_counts / len(reference)) + epsilon
    inc_pct = (inc_counts / len(incoming)) + epsilon

    psi = float(np.sum((inc_pct - ref_pct) * np.log(inc_pct / ref_pct)))
    return psi


def _status(psi: float) -> str:
    if psi < PSI_THRESHOLD_WARN:
        return "ok"
    if psi < PSI_THRESHOLD_ALERT:
        return "warn"
    return "alert"


class DriftMonitor:
    """In-memory drift monitor.

    Stores a reference distribution (from training data snapshot) and
    accumulates incoming inference feature values for PSI computation.

    Usage::

        monitor = DriftMonitor()
        monitor.set_reference(reference_df[feature_cols])
        # On each inference request:
        monitor.record(features_dict)
        # Periodically:
        report = monitor.compute_psi_report()
    """

    def __init__(self) -> None:
        self._reference: dict[str, np.ndarray] = {}
        self._incoming: dict[str, list[float]] = {}
        self._n_requests: int = 0

    def set_reference(self, reference_dict: dict[str, list[float] | np.ndarray]) -> None:
        """Load reference distributions from training data."""
        for feature, values in reference_dict.items():
            arr = np.array(values, dtype=np.float64)
            self._reference[feature] = arr[~np.isnan(arr)]
            self._incoming[feature] = []
        logger.info("Drift monitor: loaded %d reference features", len(self._reference))

    def record(self, features: dict[str, float | None]) -> None:
        """Record one inference request's features."""
        self._n_requests += 1
        for feature, value in features.items():
            if feature in self._incoming and value is not None:
                self._incoming[feature].append(float(value))

    def compute_psi_report(self) -> list[DriftReport]:
        """Compute PSI for all monitored features."""
        reports: list[DriftReport] = []
        for feature, ref in self._reference.items():
            inc_list = self._incoming.get(feature, [])
            inc = np.array(inc_list)
            psi = compute_psi(ref, inc)
            reports.append(DriftReport(
                feature=feature,
                psi=psi,
                n_reference=len(ref),
                n_incoming=len(inc),
                status=_status(psi),
            ))
        return sorted(reports, key=lambda r: r.psi, reverse=True)

    def summary(self) -> dict[str, Any]:
        """Return a summary dict for the /metrics endpoint."""
        reports = self.compute_psi_report()
        n_alert = sum(1 for r in reports if r.status == "alert")
        n_warn = sum(1 for r in reports if r.status == "warn")
        return {
            "n_requests_monitored": self._n_requests,
            "n_features_monitored": len(self._reference),
            "n_alert": n_alert,
            "n_warn": n_warn,
            "overall_status": "alert" if n_alert > 0 else "warn" if n_warn > 0 else "ok",
            "scope_note": (
                "PSI drift monitor for API request feature distributions. "
                "Not a real-vehicle continuous monitoring system."
            ),
            "features": [r.to_dict() for r in reports],
        }


# Singleton monitor — populated at API startup if training data available
_drift_monitor = DriftMonitor()


def get_drift_monitor() -> DriftMonitor:
    return _drift_monitor
