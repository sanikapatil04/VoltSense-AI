"""
Tests for SOH and RUL calculations.

All tests use synthetic but physically realistic data.
Synthetic status is explicitly noted per PROJECT_RULES.md Rule 7.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.src.data.soh_rul import (
    DEFAULT_EOL_SOH_THRESHOLD,
    calculate_rul,
    calculate_soh,
    validate_soh_rul,
)


# ── Fixtures (SYNTHETIC DATA) ─────────────────────────────────────────────────


def make_discharge_df(
    cell_id: str = "SYNTH_A",
    n_cycles: int = 200,
    initial_capacity: float = 2.0,
    degradation_rate: float = 0.002,
) -> pd.DataFrame:
    """Create a synthetic discharge cycle DataFrame.

    Capacity degrades linearly at *degradation_rate* Ah per cycle.
    Data is SYNTHETIC — not from a real battery.
    """
    cycles = np.arange(n_cycles)
    capacity = initial_capacity - degradation_rate * cycles
    capacity = np.clip(capacity, 0.1, None)

    return pd.DataFrame(
        {
            "cell_id": cell_id,
            "cycle_index": cycles,
            "cycle_type": "discharge",
            "capacity_ah": capacity,
        }
    )


# ── SOH tests ─────────────────────────────────────────────────────────────────


class TestCalculateSOH:
    def test_soh_at_cycle_zero_is_100(self) -> None:
        """SOH at the first cycle should be ~100%."""
        df = make_discharge_df()
        result = calculate_soh(df)
        first_soh = result.loc[result["cycle_index"] == 0, "soh_pct"].values[0]
        assert abs(first_soh - 100.0) < 1.0, f"Expected ~100%, got {first_soh:.2f}%"

    def test_soh_decreases_monotonically(self) -> None:
        """SOH should trend downward with cycle count for degrading battery."""
        df = make_discharge_df(n_cycles=200)
        result = calculate_soh(df)
        soh = result["soh_pct"].values
        # Allow small noise — just check the first vs last 50 cycles
        assert soh[:10].mean() > soh[-10:].mean(), (
            "SOH did not decrease: first_half_mean={:.2f}, last_half_mean={:.2f}".format(
                soh[:10].mean(), soh[-10:].mean()
            )
        )

    def test_soh_formula(self) -> None:
        """SOH = (Q_current / Q_initial) * 100 — verify formula explicitly."""
        df = make_discharge_df(initial_capacity=2.0, degradation_rate=0.004, n_cycles=10)
        result = calculate_soh(df, warmup_cycles=1)
        # Q_initial from first 1 cycle = 2.0 Ah
        # Cycle 5: capacity = 2.0 - 0.004*5 = 1.98 Ah → SOH = 1.98/2.0 * 100 = 99.0%
        expected_soh_cycle5 = (2.0 - 0.004 * 5) / 2.0 * 100
        actual = result.loc[result["cycle_index"] == 5, "soh_pct"].values[0]
        assert abs(actual - expected_soh_cycle5) < 0.5, (
            f"Expected {expected_soh_cycle5:.2f}%, got {actual:.2f}%"
        )

    def test_eol_flag_set_below_threshold(self) -> None:
        """is_eol should be True for cycles below the EOL threshold."""
        df = make_discharge_df(n_cycles=300, degradation_rate=0.003)
        result = calculate_soh(df, eol_threshold=70.0)
        eol_rows = result[result["is_eol"]]
        assert len(eol_rows) > 0, "Expected some cycles to reach EOL"
        # All EOL rows must have SOH < threshold
        assert (eol_rows["soh_pct"] < 70.0).all(), "is_eol True but SOH ≥ 70%"

    def test_no_eol_for_healthy_battery(self) -> None:
        """A battery that never degrades below 80% should have no EOL cycles."""
        df = make_discharge_df(n_cycles=50, degradation_rate=0.0005)
        result = calculate_soh(df, eol_threshold=70.0)
        # SOH after 50 cycles: 2.0 - 0.0005*49 = 1.9755 → SOH ≈ 98.8%
        assert not result["is_eol"].any(), (
            "Expected no EOL cycles but got: {}".format(result["soh_pct"].min())
        )

    def test_q_initial_uses_warmup_cycles(self) -> None:
        """q_initial should be the mean of the first warmup_cycles capacities."""
        caps = [2.0, 2.05, 2.02, 1.95, 1.90]
        df = pd.DataFrame(
            {
                "cell_id": "SYNTH_B",
                "cycle_index": range(len(caps)),
                "cycle_type": "discharge",
                "capacity_ah": caps,
            }
        )
        result = calculate_soh(df, warmup_cycles=3)
        expected_q_init = np.mean(caps[:3])
        actual_q_init = result["q_initial_ah"].iloc[0]
        assert abs(actual_q_init - expected_q_init) < 1e-6

    def test_missing_capacity_handled(self) -> None:
        """NaN capacities should not crash the calculation."""
        df = make_discharge_df(n_cycles=10)
        df.loc[3:6, "capacity_ah"] = np.nan
        result = calculate_soh(df)
        assert len(result) == 10
        assert result["soh_pct"].isna().sum() == 4  # cycles 3-6

    def test_eol_threshold_documented_in_output(self) -> None:
        """The EOL threshold used must be traceable in the output."""
        df = make_discharge_df(n_cycles=10)
        result = calculate_soh(df, eol_threshold=80.0)
        assert "eol_threshold_pct" in result.columns
        assert (result["eol_threshold_pct"] == 80.0).all()


# ── RUL tests ─────────────────────────────────────────────────────────────────


class TestCalculateRUL:
    def test_rul_zero_at_eol(self) -> None:
        """RUL should be 0 at the EOL cycle."""
        df = make_discharge_df(n_cycles=300, degradation_rate=0.003)
        df = calculate_soh(df, eol_threshold=70.0)
        df = calculate_rul(df)
        eol_cycle = int(df.loc[df["is_eol"], "cycle_index"].iloc[0])
        rul_at_eol = df.loc[df["cycle_index"] == eol_cycle, "rul_cycles"].values[0]
        assert rul_at_eol == 0, f"RUL at EOL cycle should be 0, got {rul_at_eol}"

    def test_rul_decreases_before_eol(self) -> None:
        """RUL must be monotonically non-increasing before EOL."""
        df = make_discharge_df(n_cycles=300, degradation_rate=0.003)
        df = calculate_soh(df, eol_threshold=70.0)
        df = calculate_rul(df)

        pre_eol = df[~df["is_censored"] & (df["rul_cycles"].notna())]
        pre_eol = pre_eol.sort_values("cycle_index")
        rul = pre_eol["rul_cycles"].values
        # Allow at most 0 increase (strict or equal)
        diffs = np.diff(rul)
        assert (diffs <= 0).all(), f"RUL is not non-increasing; max increase: {diffs.max()}"

    def test_censored_when_eol_not_reached(self) -> None:
        """When EOL is never reached, all RUL labels must be censored."""
        df = make_discharge_df(n_cycles=50, degradation_rate=0.0001)
        df = calculate_soh(df, eol_threshold=70.0)
        df = calculate_rul(df)
        assert df["is_censored"].all(), (
            "Expected all RUL labels to be censored for a healthy battery"
        )
        assert df["rul_cycles"].isna().all(), "Censored RUL must be NaN"

    def test_no_negative_rul(self) -> None:
        """RUL must never be negative."""
        df = make_discharge_df(n_cycles=300, degradation_rate=0.003)
        df = calculate_soh(df, eol_threshold=70.0)
        df = calculate_rul(df)
        valid_rul = df["rul_cycles"].dropna()
        assert (valid_rul >= 0).all(), f"Negative RUL found: min={valid_rul.min()}"

    def test_eol_cycle_stored(self) -> None:
        """eol_cycle_index column must be populated for non-censored cells."""
        df = make_discharge_df(n_cycles=300, degradation_rate=0.003)
        df = calculate_soh(df, eol_threshold=70.0)
        df = calculate_rul(df)
        non_censored = df[~df["is_censored"]]
        assert non_censored["eol_cycle_index"].notna().all()


# ── Multi-cell tests ──────────────────────────────────────────────────────────


class TestMultiCellSOHRUL:
    def test_cells_independent(self) -> None:
        """SOH normalisation must be computed per cell, not globally."""
        df_a = make_discharge_df("SYNTH_C", n_cycles=100, initial_capacity=2.0,
                                 degradation_rate=0.002)
        df_b = make_discharge_df("SYNTH_D", n_cycles=100, initial_capacity=1.5,
                                 degradation_rate=0.002)
        combined = pd.concat([df_a, df_b], ignore_index=True)
        result = calculate_soh(combined, warmup_cycles=1)

        q_init_c = result.loc[result["cell_id"] == "SYNTH_C", "q_initial_ah"].iloc[0]
        q_init_d = result.loc[result["cell_id"] == "SYNTH_D", "q_initial_ah"].iloc[0]
        assert abs(q_init_c - 2.0) < 0.01, f"Cell C q_initial wrong: {q_init_c}"
        assert abs(q_init_d - 1.5) < 0.01, f"Cell D q_initial wrong: {q_init_d}"


# ── Validation tests ──────────────────────────────────────────────────────────


class TestSOHValidation:
    def test_validation_passes_for_good_data(self) -> None:
        df = make_discharge_df(n_cycles=300, degradation_rate=0.003)
        df = calculate_soh(df)
        df = calculate_rul(df)
        results = validate_soh_rul(df)
        assert all(r.passed for r in results), [r.issues for r in results]

    def test_validation_fails_for_inflated_soh(self) -> None:
        """SOH > 110% should raise a validation issue."""
        df = make_discharge_df(n_cycles=10)
        df = calculate_soh(df, warmup_cycles=1)
        df = calculate_rul(df)
        # Artificially inflate SOH
        df["soh_pct"] = 150.0
        results = validate_soh_rul(df)
        assert any(len(r.issues) > 0 for r in results), (
            "Expected validation to catch inflated SOH"
        )
