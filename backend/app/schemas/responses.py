"""
Pydantic v2 response schemas.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
    request_id: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str = "0.1.0"
    db_connected: bool
    soh_model_loaded: bool
    rul_model_loaded: bool
    simulation_ready: bool


class MetricsResponse(BaseModel):
    n_cells: int
    n_cycles_total: int
    n_predictions_total: int
    n_simulation_runs: int
    n_recommendations: int


# ── Prediction responses ──────────────────────────────────────────────────────


class SOHPredictionResponse(BaseModel):
    request_id: str
    cell_id: str
    cycle_index: int
    predicted_soh_pct: float
    model_used: str
    result_type: str = "experimental_model_output"
    scope: str = "individual_battery_cell_laboratory_conditions"
    imputed_features: list[str] = []
    feature_quality: str = "full"   # full | partial | basic
    warning: str | None = None


class RULPredictionResponse(BaseModel):
    request_id: str
    cell_id: str
    cycle_index: int
    predicted_rul_cycles: float | None
    is_censored: bool = False
    input_cell_is_censored: bool = False
    rul_status: str = "labelled"   # labelled | censored | unknown_cell
    model_used: str
    result_type: str = "experimental_model_output"
    scope: str = "individual_battery_cell_laboratory_conditions"
    imputed_features: list[str] = []
    feature_quality: str = "full"
    eol_threshold_pct: float = 70.0
    warning: str | None = None


# ── Cell & cycle responses ────────────────────────────────────────────────────


class BatteryCellResponse(BaseModel):
    cell_id: str
    data_source: str
    nominal_capacity_ah: float | None
    chemistry: str | None
    is_synthetic: bool
    n_cycles: int | None = None


class CycleSummaryResponse(BaseModel):
    cell_id: str
    cycle_index: int
    cycle_type: str
    capacity_ah: float | None
    soh_pct: float | None
    rul_cycles: float | None
    is_censored: bool | None
    ambient_temperature_c: float | None


# ── Simulation response ───────────────────────────────────────────────────────


class SimulationResponse(BaseModel):
    request_id: str
    scenario_label: str
    n_cycles: int
    eol_cycle: int | None
    final_soh_pct: float
    cycles: list[int]
    capacity_ah: list[float]
    soh_pct: list[float]
    uncertainty_lower: list[float] | None = None
    uncertainty_upper: list[float] | None = None
    conditions: dict[str, Any]
    calibration_horizon_cycles: int | None = None
    result_type: str = "MODEL_SIMULATION"
    scope_note: str = (
        "This is a semi-empirical model simulation. "
        "Results labelled MODEL_EXTRAPOLATION are outside calibration conditions."
    )


# ── Recommendation response ───────────────────────────────────────────────────


class StrategyResponse(BaseModel):
    name: str
    charge_c_rate: float
    estimated_charge_time_h: float
    estimated_eol_cycle: int | None
    final_soh_pct: float
    scenario_label: str
    rank: int


class RecommendationResponse(BaseModel):
    request_id: str
    recommended_strategy: StrategyResponse
    all_strategies: list[StrategyResponse]
    explanation: str
    constraint_applied: bool
    current_soh_pct: float | None
    result_type: str = "MODEL_SIMULATION_RECOMMENDATION"
    scope_note: str = (
        "Recommendations are based on simulated estimates under calibrated model assumptions. "
        "They are not validated real-world improvements."
    )


# ── Runs response ─────────────────────────────────────────────────────────────


class SimulationRunSummary(BaseModel):
    id: int
    run_name: str
    n_cycles_simulated: int | None
    is_synthetic: bool
    created_at: datetime
