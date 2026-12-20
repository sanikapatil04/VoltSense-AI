"""
Pydantic v2 request schemas with physical range validation.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


# ── Shared feature input ──────────────────────────────────────────────────────


class CycleFeatureInput(BaseModel):
    """Feature vector for one discharge cycle (prediction input).

    Base features (always available from summary statistics):
    - cell_id, cycle_index, discharge_duration_s, temperature stats,
      voltage stats, mean_current_a, capacity_ah, impedance (if measured)

    Optional time-series features (computed from raw waveforms, more accurate):
    - voltage_drop_slope_v_per_s, ica_*, time_to_*v_s
    These improve prediction quality when provided. The model imputes medians
    for any missing optional features.
    """

    cell_id: str = Field(..., description="Battery cell identifier", examples=["B0005"])
    cycle_index: int = Field(..., ge=0, description="Discharge cycle number")
    discharge_duration_s: float | None = Field(None, ge=0, le=100_000)
    mean_temperature_c: float | None = Field(None, ge=-40, le=80)
    min_temperature_c: float | None = Field(None, ge=-40, le=80)
    max_temperature_c: float | None = Field(None, ge=-40, le=80)
    mean_voltage_v: float | None = Field(None, ge=1.5, le=5.0)
    min_voltage_v: float | None = Field(None, ge=1.5, le=5.0)
    max_voltage_v: float | None = Field(None, ge=1.5, le=5.0)
    voltage_drop_v: float | None = Field(None, ge=0, le=5.0)
    mean_current_a: float | None = Field(None, ge=-20, le=20)
    capacity_ah: float | None = Field(None, ge=0, le=10)
    impedance_re_ohm: float | None = Field(None, ge=0, le=1)
    impedance_rct_ohm: float | None = Field(None, ge=0, le=1)
    # Optional time-series features — improve prediction quality significantly
    voltage_drop_slope_v_per_s: float | None = Field(None, description="V/s slope during discharge")
    ica_peak_dqdv: float | None = Field(None, description="ICA peak dQ/dV")
    ica_valley_dqdv: float | None = Field(None, description="ICA valley dQ/dV")
    ica_peak_voltage_v: float | None = Field(None, ge=1.5, le=5.0)
    time_to_3_8v_s: float | None = Field(None, ge=0, description="Time to 3.8V threshold (s)")
    time_to_3_5v_s: float | None = Field(None, ge=0, description="Time to 3.5V threshold (s)")
    time_to_3_2v_s: float | None = Field(None, ge=0, description="Time to 3.2V threshold (s)")
    time_to_3_0v_s: float | None = Field(None, ge=0, description="Time to 3.0V threshold (s)")
    time_to_2_7v_s: float | None = Field(None, ge=0, description="Time to 2.7V threshold (s)")


# ── Predict SOH ───────────────────────────────────────────────────────────────


class PredictSOHRequest(BaseModel):
    """Request body for POST /predict/soh."""

    features: CycleFeatureInput
    model_name: Literal["gb_soh", "auto"] = Field(
        "auto",
        description="Model to use. 'auto' selects the best available model.",
    )


# ── Predict RUL ───────────────────────────────────────────────────────────────


class PredictRULRequest(BaseModel):
    """Request body for POST /predict/rul."""

    features: CycleFeatureInput
    model_name: Literal["gb_rul", "auto"] = Field("auto")


# ── Simulate ──────────────────────────────────────────────────────────────────


class SimulateRequest(BaseModel):
    """Request body for POST /simulate."""

    scenario: Literal[
        "daily_slow_charge",
        "daily_fast_charge",
        "hot_climate",
        "cold_climate",
        "mixed",
        "nasa_reference",
        "custom",
    ] = Field("custom", description="Preset scenario key or 'custom'.")

    # Custom conditions (used when scenario='custom' or override presets)
    charge_c_rate: float | None = Field(None, ge=0.1, le=5.0, description="Charging C-rate")
    discharge_c_rate: float | None = Field(None, ge=0.1, le=5.0)
    temperature_c: float | None = Field(None, ge=-20, le=60, description="Ambient °C")
    dod: float | None = Field(None, ge=0.1, le=1.0, description="Depth of discharge (fraction)")
    v_upper: float | None = Field(None, ge=3.5, le=4.4, description="Upper voltage cutoff V")
    v_lower: float | None = Field(None, ge=2.0, le=3.5, description="Lower voltage cutoff V")
    n_cycles: int | None = Field(None, ge=1, le=5000)
    include_uncertainty: bool = Field(False, description="Include Monte-Carlo uncertainty bands")
    n_monte_carlo: int = Field(100, ge=0, le=1000)

    @model_validator(mode="after")
    def validate_voltage_range(self) -> "SimulateRequest":
        if self.v_upper is not None and self.v_lower is not None:
            if self.v_upper <= self.v_lower:
                raise ValueError("v_upper must be greater than v_lower")
        return self


# ── Recommend ─────────────────────────────────────────────────────────────────


class RecommendRequest(BaseModel):
    """Request body for POST /recommend."""

    temperature_c: float = Field(25.0, ge=-20, le=60)
    discharge_c_rate: float = Field(1.0, ge=0.1, le=5.0)
    dod: float = Field(0.8, ge=0.1, le=1.0)
    v_upper: float = Field(4.20, ge=3.5, le=4.4)
    v_lower: float = Field(2.75, ge=2.0, le=3.5)
    n_cycles_to_simulate: int = Field(1000, ge=10, le=5000)
    max_charge_time_h: float | None = Field(
        None, ge=0.1, le=24, description="Maximum acceptable charge time (hours)"
    )
    current_soh_pct: float | None = Field(
        None, ge=0, le=110, description="Current measured SOH (%)"
    )
    cell_id: str | None = Field(None, description="Cell to log recommendation for")
    cycle_index: int | None = Field(None, ge=0)

    @model_validator(mode="after")
    def validate_voltages(self) -> "RecommendRequest":
        if self.v_upper <= self.v_lower:
            raise ValueError("v_upper must be greater than v_lower")
        return self
