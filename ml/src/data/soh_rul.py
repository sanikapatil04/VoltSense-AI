"""
State of Health (SOH) and Remaining Useful Life (RUL) calculations.

Definitions used
----------------
SOH  = (Q_current / Q_initial) × 100  (percent)

Where:
  Q_current = discharge capacity at cycle n (Ah)
  Q_initial = mean discharge capacity over the first
              `warmup_cycles` discharge cycles (Ah)

EOL (End of Life) is defined as SOH < eol_threshold (default 70%).

RUL  = (cycle index at EOL) − (current cycle index)

For cells that **never reach** the EOL threshold within the observed
data, RUL labels are marked as CENSORED (NaN + is_censored=True).
This prevents fabricating labels beyond measured data.

References
----------
- Saha, B. & Goebel, K. (2007). Battery Data Set. NASA Ames Research Center,
  Moffett Field, CA, USA. Available at:
  https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── EOL definition ────────────────────────────────────────────────────────────

DEFAULT_EOL_SOH_THRESHOLD: float = 70.0  # percent
DEFAULT_WARMUP_CYCLES: int = 3  # number of initial cycles for Q_initial


# ── SOH calculation ──────────────────────────────────────────────────────────


def calculate_soh(
    df: pd.DataFrame,
    eol_threshold: float = DEFAULT_EOL_SOH_THRESHOLD,
    warmup_cycles: int = DEFAULT_WARMUP_CYCLES,
) -> pd.DataFrame:
    """Add SOH and EOL columns to a discharge-cycle summary DataFrame.

    The function operates per battery cell. It must receive only
    **discharge** cycle rows.

    Parameters
    ----------
    df:
        DataFrame with columns: ``cell_id``, ``cycle_index``, ``capacity_ah``.
        Must contain only discharge cycles.
    eol_threshold:
        SOH percentage below which a cell is considered at end of life.
        Default 70.0.
    warmup_cycles:
        Number of initial discharge cycles averaged to establish Q_initial.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with additional columns:
        - ``soh_pct``: SOH in percent (float).
        - ``q_initial_ah``: Reference capacity used for normalisation.
        - ``is_eol``: Boolean — True when SOH < eol_threshold.
        - ``eol_threshold_pct``: The threshold applied (for traceability).
    """
    _require_columns(df, ["cell_id", "cycle_index", "capacity_ah"])

    frames: list[pd.DataFrame] = []
    for cell_id, group in df.groupby("cell_id", sort=False):
        g = group.sort_values("cycle_index").copy()

        # Use first `warmup_cycles` cycles that have valid capacity
        valid = g["capacity_ah"].dropna()
        warmup_data = valid.iloc[:warmup_cycles]
        if len(warmup_data) == 0:
            logger.warning(
                "Cell %s: no valid capacity in warmup window — skipping SOH", cell_id
            )
            g["soh_pct"] = np.nan
            g["q_initial_ah"] = np.nan
            g["is_eol"] = False
            g["eol_threshold_pct"] = eol_threshold
            frames.append(g)
            continue

        q_initial = float(warmup_data.mean())
        if q_initial <= 0:
            logger.warning("Cell %s: Q_initial ≤ 0 (%.4f Ah) — skipping SOH", cell_id, q_initial)
            g["soh_pct"] = np.nan
            g["q_initial_ah"] = np.nan
            g["is_eol"] = False
            g["eol_threshold_pct"] = eol_threshold
            frames.append(g)
            continue

        g["q_initial_ah"] = q_initial
        g["soh_pct"] = (g["capacity_ah"] / q_initial) * 100.0
        g["is_eol"] = g["soh_pct"] < eol_threshold
        g["eol_threshold_pct"] = eol_threshold

        logger.debug(
            "Cell %s: Q_initial=%.4f Ah, min SOH=%.1f%%, EOL reached: %s",
            cell_id,
            q_initial,
            g["soh_pct"].min(),
            g["is_eol"].any(),
        )
        frames.append(g)

    if not frames:
        return df.copy()

    result = pd.concat(frames, ignore_index=True)
    return result


# ── RUL calculation ───────────────────────────────────────────────────────────


def calculate_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Add RUL and censoring columns to a SOH-labelled discharge DataFrame.

    Requires :func:`calculate_soh` to have been called first (column ``is_eol``
    must be present).

    For cells that never reach EOL, RUL is **NaN** and ``is_censored=True``.
    This correctly represents that we do not know the true remaining life.

    Parameters
    ----------
    df:
        DataFrame with columns: ``cell_id``, ``cycle_index``, ``is_eol``.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with additional columns:
        - ``rul_cycles``: Remaining useful life in discharge cycles (int or NaN).
        - ``is_censored``: True when the cell never reached EOL.
        - ``eol_cycle_index``: Cycle index at which EOL was first reached (or NaN).
    """
    _require_columns(df, ["cell_id", "cycle_index", "is_eol"])

    frames: list[pd.DataFrame] = []
    for cell_id, group in df.groupby("cell_id", sort=False):
        g = group.sort_values("cycle_index").copy()

        eol_cycles = g.loc[g["is_eol"], "cycle_index"]
        if len(eol_cycles) == 0:
            # Cell never reached EOL — censored observation
            g["eol_cycle_index"] = np.nan
            g["rul_cycles"] = np.nan
            g["is_censored"] = True
            logger.info(
                "Cell %s: never reached EOL — RUL labels are CENSORED "
                "(EOL threshold not observed in data)",
                cell_id,
            )
        else:
            eol_cycle = int(eol_cycles.iloc[0])
            g["eol_cycle_index"] = eol_cycle
            g["rul_cycles"] = (eol_cycle - g["cycle_index"]).clip(lower=0)
            g["is_censored"] = False
            logger.debug(
                "Cell %s: EOL at cycle %d, RUL range [0, %d]",
                cell_id,
                eol_cycle,
                int(g["rul_cycles"].max()),
            )

        frames.append(g)

    if not frames:
        return df.copy()

    return pd.concat(frames, ignore_index=True)


# ── Validation ────────────────────────────────────────────────────────────────


@dataclass
class SOHValidationResult:
    """Results of SOH calculation validation checks."""

    cell_id: str
    n_discharge_cycles: int
    q_initial_ah: float
    min_soh_pct: float
    max_soh_pct: float
    eol_reached: bool
    eol_cycle_index: int | None
    n_censored: int
    issues: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.issues) == 0


def validate_soh_rul(df: pd.DataFrame) -> list[SOHValidationResult]:
    """Run validation checks on SOH and RUL columns.

    Parameters
    ----------
    df:
        DataFrame output of :func:`calculate_rul`.

    Returns
    -------
    list[SOHValidationResult]
        One result per cell.
    """
    _require_columns(df, ["cell_id", "cycle_index", "soh_pct", "rul_cycles", "is_censored"])

    results = []
    for cell_id, group in df.groupby("cell_id", sort=False):
        issues: list[str] = []

        q_initial_vals = group["q_initial_ah"].dropna()
        q_initial = float(q_initial_vals.iloc[0]) if len(q_initial_vals) > 0 else 0.0

        soh_vals = group["soh_pct"].dropna()
        min_soh = float(soh_vals.min()) if len(soh_vals) > 0 else np.nan
        max_soh = float(soh_vals.max()) if len(soh_vals) > 0 else np.nan

        # SOH should not exceed ~110% under normal conditions
        if max_soh > 110.0:
            issues.append(f"SOH exceeds 110%: max={max_soh:.1f}%")

        # SOH should not be negative
        if min_soh < 0:
            issues.append(f"Negative SOH: min={min_soh:.1f}%")

        # RUL should not be negative
        rul_vals = group["rul_cycles"].dropna()
        if len(rul_vals) > 0 and float(rul_vals.min()) < 0:
            issues.append(f"Negative RUL detected")

        # Monotonicity check: SOH should trend downward
        if len(soh_vals) > 10:
            first_half = soh_vals.iloc[: len(soh_vals) // 2].mean()
            second_half = soh_vals.iloc[len(soh_vals) // 2 :].mean()
            if second_half > first_half * 1.05:
                issues.append(
                    f"SOH non-monotonic: first_half_mean={first_half:.1f}%, "
                    f"second_half_mean={second_half:.1f}%"
                )

        eol_rows = group[group["is_eol"]] if "is_eol" in group.columns else pd.DataFrame()
        eol_cycle = int(eol_rows["cycle_index"].iloc[0]) if len(eol_rows) > 0 else None
        n_censored = int(group["is_censored"].sum())

        result = SOHValidationResult(
            cell_id=str(cell_id),
            n_discharge_cycles=len(group),
            q_initial_ah=q_initial,
            min_soh_pct=min_soh,
            max_soh_pct=max_soh,
            eol_reached=eol_cycle is not None,
            eol_cycle_index=eol_cycle,
            n_censored=n_censored,
            issues=issues,
        )
        results.append(result)

        if issues:
            logger.warning("Cell %s validation issues: %s", cell_id, issues)
        else:
            logger.debug("Cell %s validation PASSED", cell_id)

    return results


# ── Utilities ────────────────────────────────────────────────────────────────


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")
