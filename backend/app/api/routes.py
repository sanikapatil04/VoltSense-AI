"""
FastAPI route definitions for VoltSense AI.

Endpoints
---------
POST /predict/soh          — SOH prediction
POST /predict/rul          — RUL prediction
GET  /cells                — List all battery cells
GET  /cells/{cell_id}/cycles — Cycles for one cell
POST /simulate             — Run degradation simulation
POST /recommend            — Charging recommendation
GET  /runs                 — List simulation runs
GET  /health               — Service health check
GET  /metrics              — Dataset/prediction statistics
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from backend.app.core.dependencies import (
    ModelRegistry,
    get_db,
    get_degradation_params,
    get_model_registry,
)
from backend.app.db.models import (
    BatteryCell,
    Cycle,
    Prediction,
    Recommendation,
    SimulationRun,
)
from backend.app.schemas.requests import (
    PredictRULRequest,
    PredictSOHRequest,
    RecommendRequest,
    SimulateRequest,
)
from backend.app.schemas.responses import (
    BatteryCellResponse,
    CycleSummaryResponse,
    ErrorResponse,
    HealthResponse,
    MetricsResponse,
    RecommendationResponse,
    RULPredictionResponse,
    SimulationResponse,
    SimulationRunSummary,
    SOHPredictionResponse,
    StrategyResponse,
)
from backend.app.services.prediction_service import ServiceError, predict_rul, predict_soh
from backend.app.services.simulation_service import run_recommendation, run_simulation

logger = logging.getLogger(__name__)
router = APIRouter()


def _request_id(request: Request) -> str:
    return request.headers.get("X-Request-ID", str(uuid.uuid4()))


# ── Health ────────────────────────────────────────────────────────────────────


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["Monitoring"],
    summary="Service health check",
)
def health(
    db: Session = Depends(get_db),
    registry: ModelRegistry = Depends(get_model_registry),
) -> HealthResponse:
    """Check database connectivity and model availability."""
    db_ok = True
    try:
        db.execute(__import__("sqlalchemy").text("SELECT 1"))
    except Exception:
        db_ok = False

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        db_connected=db_ok,
        soh_model_loaded=registry.has_soh_model,
        rul_model_loaded=registry.has_rul_model,
        simulation_ready=True,
    )


# ── Metrics ───────────────────────────────────────────────────────────────────


@router.get(
    "/metrics",
    response_model=MetricsResponse,
    tags=["Monitoring"],
    summary="Dataset and prediction statistics",
)
def metrics(db: Session = Depends(get_db)) -> MetricsResponse:
    """Return aggregate counts from the database."""
    return MetricsResponse(
        n_cells=db.query(BatteryCell).count(),
        n_cycles_total=db.query(Cycle).count(),
        n_predictions_total=db.query(Prediction).count(),
        n_simulation_runs=db.query(SimulationRun).count(),
        n_recommendations=db.query(Recommendation).count(),
    )


# ── Cells ─────────────────────────────────────────────────────────────────────


@router.get(
    "/cells",
    response_model=list[BatteryCellResponse],
    tags=["Cells"],
    summary="List all registered battery cells",
)
def list_cells(db: Session = Depends(get_db)) -> list[BatteryCellResponse]:
    cells = db.query(BatteryCell).all()
    result = []
    for c in cells:
        n = db.query(Cycle).filter(Cycle.cell_id == c.cell_id).count()
        result.append(BatteryCellResponse(
            cell_id=c.cell_id,
            data_source=c.data_source.value,
            nominal_capacity_ah=c.nominal_capacity_ah,
            chemistry=c.chemistry,
            is_synthetic=c.is_synthetic,
            n_cycles=n,
        ))
    return result


@router.get(
    "/cells/{cell_id}/cycles",
    response_model=list[CycleSummaryResponse],
    tags=["Cells"],
    summary="Get discharge cycle summaries for one cell",
)
def get_cell_cycles(
    cell_id: str,
    limit: int = 500,
    db: Session = Depends(get_db),
) -> list[CycleSummaryResponse]:
    cell = db.query(BatteryCell).filter(BatteryCell.cell_id == cell_id).first()
    if cell is None:
        raise HTTPException(status_code=404, detail=f"Cell '{cell_id}' not found.")
    cycles = (
        db.query(Cycle)
        .filter(Cycle.cell_id == cell_id)
        .order_by(Cycle.cycle_index)
        .limit(limit)
        .all()
    )
    return [
        CycleSummaryResponse(
            cell_id=c.cell_id,
            cycle_index=c.cycle_index,
            cycle_type=c.cycle_type.value,
            capacity_ah=c.capacity_ah,
            soh_pct=c.soh_pct,
            rul_cycles=c.rul_cycles,
            is_censored=c.is_censored,
            ambient_temperature_c=c.ambient_temperature_c,
        )
        for c in cycles
    ]


# ── SOH Prediction ────────────────────────────────────────────────────────────


@router.post(
    "/predict/soh",
    response_model=SOHPredictionResponse,
    tags=["Predictions"],
    summary="Predict State of Health (SOH %)",
    responses={
        503: {"model": ErrorResponse, "description": "Model not loaded"},
        422: {"description": "Invalid input"},
    },
)
def predict_soh_endpoint(
    body: PredictSOHRequest,
    request: Request,
    db: Session = Depends(get_db),
    registry: ModelRegistry = Depends(get_model_registry),
) -> SOHPredictionResponse:
    """
    Predict the State of Health for a battery cycle.

    Returns SOH in percent. Scope: individual laboratory battery cell.
    Not validated for full EV battery pack behaviour.
    """
    req_id = _request_id(request)
    try:
        result = predict_soh(body.features, registry)
    except ServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    # Persist prediction
    _store_prediction(db, result, req_id)

    return SOHPredictionResponse(
        request_id=req_id,
        cell_id=result["cell_id"],
        cycle_index=result["cycle_index"],
        predicted_soh_pct=result["predicted_soh_pct"],
        model_used=result["model_used"],
        imputed_features=result.get("imputed_features", []),
        feature_quality=result.get("feature_quality", "unknown"),
        warning=(
            f"Prediction quality degraded: {len(result.get('imputed_features', []))} "
            f"features were imputed with training-data medians. "
            f"Provide time-series features (time_to_*v_s, ica_*, voltage_drop_slope_v_per_s) "
            f"for full prediction accuracy."
        ) if result.get("feature_quality") == "basic" else None,
    )


# ── RUL Prediction ────────────────────────────────────────────────────────────


@router.post(
    "/predict/rul",
    response_model=RULPredictionResponse,
    tags=["Predictions"],
    summary="Predict Remaining Useful Life (RUL cycles)",
    responses={
        503: {"model": ErrorResponse, "description": "RUL model not loaded"},
    },
)
def predict_rul_endpoint(
    body: PredictRULRequest,
    request: Request,
    db: Session = Depends(get_db),
    registry: ModelRegistry = Depends(get_model_registry),
) -> RULPredictionResponse:
    """
    Predict remaining discharge cycles until end-of-life.

    Only available when the training data contained cells that reached EOL.
    Returns 503 otherwise — not a silent fabricated value.
    """
    req_id = _request_id(request)
    try:
        result = predict_rul(body.features, registry)
    except ServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    _store_prediction(db, result, req_id, is_rul=True)

    return RULPredictionResponse(
        request_id=req_id,
        cell_id=result["cell_id"],
        cycle_index=result["cycle_index"],
        predicted_rul_cycles=result.get("predicted_rul_cycles"),
        is_censored=result.get("is_censored", False),
        input_cell_is_censored=result.get("input_cell_is_censored", False),
        rul_status=result.get("rul_status", "labelled"),
        model_used=result["model_used"],
        imputed_features=result.get("imputed_features", []),
        feature_quality=result.get("feature_quality", "unknown"),
        eol_threshold_pct=result.get("eol_threshold_pct", 70.0),
        warning=result.get("warning"),
    )


# ── Simulate ──────────────────────────────────────────────────────────────────


@router.post(
    "/simulate",
    response_model=SimulationResponse,
    tags=["Simulation"],
    summary="Run capacity degradation simulation",
)
def simulate_endpoint(
    body: SimulateRequest,
    request: Request,
    db: Session = Depends(get_db),
    params=Depends(get_degradation_params),
) -> SimulationResponse:
    """
    Simulate battery capacity degradation over cycles.

    Uses a semi-empirical Arrhenius + power-law model calibrated against
    NASA PCoE B0005/B0006/B0007. Results labelled MODEL_EXTRAPOLATION
    are outside the calibration scope.
    """
    req_id = _request_id(request)
    result = run_simulation(body.model_dump(), params)
    result["request_id"] = req_id

    # Persist simulation run (best-effort)
    try:
        sim_run = SimulationRun(
            run_name=f"sim_{req_id[:8]}",
            parameters=json.dumps(body.model_dump()),
            n_cycles_simulated=body.n_cycles or result["n_cycles"],
            result_summary=json.dumps({
                "eol_cycle": result["eol_cycle"],
                "final_soh_pct": result["final_soh_pct"],
                "scenario_label": result["scenario_label"],
            }),
            is_synthetic=True,
        )
        db.add(sim_run)
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.debug("Simulation run persistence skipped: %s", exc)

    # Trim cycle arrays for large simulations (keep every Nth point for response)
    max_points = 500
    n = len(result["cycles"])
    if n > max_points:
        step = max(1, n // max_points)
        result["cycles"] = result["cycles"][::step]
        result["capacity_ah"] = result["capacity_ah"][::step]
        result["soh_pct"] = result["soh_pct"][::step]
        if result.get("uncertainty_lower"):
            result["uncertainty_lower"] = result["uncertainty_lower"][::step]
            result["uncertainty_upper"] = result["uncertainty_upper"][::step]

    return SimulationResponse(**result)


# ── Recommend ─────────────────────────────────────────────────────────────────


@router.post(
    "/recommend",
    response_model=RecommendationResponse,
    tags=["Recommendation"],
    summary="Get intelligent charging strategy recommendation",
)
def recommend_endpoint(
    body: RecommendRequest,
    request: Request,
    db: Session = Depends(get_db),
    params=Depends(get_degradation_params),
) -> RecommendationResponse:
    """
    Recommend the optimal charging strategy for given operating conditions.

    Evaluates multiple charging C-rates, ranks them by estimated cycle life,
    applies optional time constraint, and explains the selection with
    computed values. All estimates are from simulation — not validated data.
    """
    req_id = _request_id(request)
    result = run_recommendation(body.model_dump(), params)
    result["request_id"] = req_id

    # Persist recommendation
    if body.cell_id:
        cell = db.query(BatteryCell).filter(BatteryCell.cell_id == body.cell_id).first()
        if cell:
            rec = Recommendation(
                cell_id=body.cell_id,
                cycle_index=body.cycle_index or 0,
                current_soh_pct=body.current_soh_pct,
                recommended_charge_rate_c=result["recommended_strategy"]["charge_c_rate"],
                recommended_max_voltage_v=body.v_upper,
                recommended_min_voltage_v=body.v_lower,
                recommendation_text=result["recommended_strategy"]["name"],
                rationale=result["explanation"],
            )
            db.add(rec)
            db.commit()

    return RecommendationResponse(
        request_id=req_id,
        recommended_strategy=StrategyResponse(**result["recommended_strategy"]),
        all_strategies=[StrategyResponse(**s) for s in result["all_strategies"]],
        explanation=result["explanation"],
        constraint_applied=result["constraint_applied"],
        current_soh_pct=result["current_soh_pct"],
    )


# ── Runs ──────────────────────────────────────────────────────────────────────


@router.get(
    "/runs",
    response_model=list[SimulationRunSummary],
    tags=["Simulation"],
    summary="List recent simulation runs",
)
def list_runs(
    limit: int = 50,
    db: Session = Depends(get_db),
) -> list[SimulationRunSummary]:
    runs = (
        db.query(SimulationRun)
        .order_by(SimulationRun.created_at.desc())
        .limit(limit)
        .all()
    )
    return [
        SimulationRunSummary(
            id=r.id,
            run_name=r.run_name,
            n_cycles_simulated=r.n_cycles_simulated,
            is_synthetic=r.is_synthetic,
            created_at=r.created_at,
        )
        for r in runs
    ]


# ── Helpers ───────────────────────────────────────────────────────────────────


def _store_prediction(
    db: Session,
    result: dict[str, Any],
    request_id: str,
    is_rul: bool = False,
) -> None:
    """Persist a prediction to the database (best-effort; non-critical)."""
    try:
        pred = Prediction(
            model_run_id=1,  # placeholder — no model_run row without full training
            cell_id=result["cell_id"],
            cycle_index=result["cycle_index"],
            predicted_soh_pct=result.get("predicted_soh_pct") if not is_rul else None,
            predicted_rul_cycles=result.get("predicted_rul_cycles") if is_rul else None,
        )
        db.add(pred)
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.debug("Prediction persistence skipped: %s", exc)
