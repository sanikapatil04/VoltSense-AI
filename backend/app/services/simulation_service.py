"""
Business logic for simulation and recommendation endpoints.
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from backend.app.core.config import get_settings
from ml.src.simulation.degradation_model import DegradationParams, OperatingConditions
from ml.src.simulation.recommendation import recommend_charging_strategy
from ml.src.simulation.scenarios import load_simulation_config, preset_conditions, run_scenario

logger = logging.getLogger(__name__)


def run_simulation(
    request_data: dict[str, Any],
    params: DegradationParams,
) -> dict[str, Any]:
    """Run a degradation simulation and return serialisable result dict.

    Parameters
    ----------
    request_data : dict
        Validated fields from SimulateRequest.
    params : DegradationParams
        Calibrated or default model parameters.

    Returns
    -------
    dict suitable for SimulationResponse.
    """
    cfg = load_simulation_config(get_settings().SIM_CONFIG_PATH)
    scenario = request_data.get("scenario", "custom")

    if scenario != "custom":
        # Start from preset, then apply any overrides
        cond = preset_conditions(scenario, cfg)
        # Apply explicit overrides from request
        cond = _apply_overrides(cond, request_data)
    else:
        # Build from scratch — use defaults where not provided
        cond = OperatingConditions(
            charge_c_rate=request_data.get("charge_c_rate", 0.5),
            discharge_c_rate=request_data.get("discharge_c_rate", 2.0),
            temperature_c=request_data.get("temperature_c", 24.0),
            dod=request_data.get("dod", 1.0),
            v_upper=request_data.get("v_upper", 4.20),
            v_lower=request_data.get("v_lower", 2.70),
            n_cycles=request_data.get("n_cycles", 600),
        )

    include_unc = request_data.get("include_uncertainty", False)
    n_mc = int(request_data.get("n_monte_carlo", 100)) if include_unc else 0

    result = run_scenario(cond, params, n_monte_carlo=n_mc)

    within_conditions = cond.is_calibration_conditions()
    horizon = result.calibration_horizon_cycles
    if result.scenario_label == "CALIBRATION_CONDITIONS":
        horizon_text = f" and cycle horizon ({cond.n_cycles} ≤ {horizon} cycles)" if horizon is not None else ""
        scope_note = (
            f"Operating conditions{horizon_text} are within the NASA PCoE B0005/B0006/B0007 calibration scope."
        )
    elif within_conditions and horizon is not None and cond.n_cycles > horizon:
        scope_note = (
            f"Operating conditions match the NASA calibration setup (~24 °C, 0.5C charge, 2C discharge, "
            f"full DoD), but simulating {cond.n_cycles} cycles extrapolates beyond the {horizon}-cycle "
            f"calibration horizon."
        )
    else:
        horizon_clause = (
            f" and simulate {cond.n_cycles} cycles beyond the {horizon}-cycle calibration horizon"
            if horizon is not None and cond.n_cycles > horizon
            else ""
        )
        scope_note = (
            f"Operating conditions are outside the NASA calibration scope (~24 °C, 0.5C charge, "
            f"2C discharge, full DoD){horizon_clause}. Results represent model predictions, "
            f"not experimentally validated outcomes."
        )

    output: dict[str, Any] = {
        "request_id": str(uuid.uuid4()),
        "scenario_label": result.scenario_label,
        "n_cycles": int(cond.n_cycles),
        "eol_cycle": result.eol_cycle,
        "final_soh_pct": float(result.soh_pct[-1]),
        "cycles": result.cycles.tolist(),
        "capacity_ah": [round(v, 5) for v in result.capacity_ah.tolist()],
        "soh_pct": [round(v, 3) for v in result.soh_pct.tolist()],
        "conditions": {
            "charge_c_rate": cond.charge_c_rate,
            "discharge_c_rate": cond.discharge_c_rate,
            "temperature_c": cond.temperature_c,
            "dod": cond.dod,
            "v_upper": cond.v_upper,
            "v_lower": cond.v_lower,
        },
        "calibration_horizon_cycles": horizon,
        "scope_note": scope_note,
    }

    if result.uncertainty_lower is not None:
        output["uncertainty_lower"] = [round(v, 5) for v in result.uncertainty_lower.tolist()]
        output["uncertainty_upper"] = [round(v, 5) for v in result.uncertainty_upper.tolist()]

    logger.info(
        "Simulation: scenario=%s label=%s eol=%s",
        scenario, result.scenario_label, result.eol_cycle,
    )
    return output


def _apply_overrides(
    cond: OperatingConditions,
    data: dict[str, Any],
) -> OperatingConditions:
    """Apply explicit request fields to override preset conditions."""
    from dataclasses import replace  # noqa: PLC0415
    kwargs: dict[str, Any] = {}
    mapping = {
        "charge_c_rate": "charge_c_rate",
        "discharge_c_rate": "discharge_c_rate",
        "temperature_c": "temperature_c",
        "dod": "dod",
        "v_upper": "v_upper",
        "v_lower": "v_lower",
        "n_cycles": "n_cycles",
    }
    for req_key, attr in mapping.items():
        val = data.get(req_key)
        if val is not None:
            kwargs[attr] = val
    if not kwargs:
        return cond
    # Rebuild to avoid dataclass immutability issue
    return OperatingConditions(
        charge_c_rate=kwargs.get("charge_c_rate", cond.charge_c_rate),
        discharge_c_rate=kwargs.get("discharge_c_rate", cond.discharge_c_rate),
        temperature_c=kwargs.get("temperature_c", cond.temperature_c),
        dod=kwargs.get("dod", cond.dod),
        v_upper=kwargs.get("v_upper", cond.v_upper),
        v_lower=kwargs.get("v_lower", cond.v_lower),
        n_cycles=kwargs.get("n_cycles", cond.n_cycles),
        scenario_label=cond.scenario_label,
    )


def run_recommendation(
    request_data: dict[str, Any],
    params: DegradationParams,
) -> dict[str, Any]:
    """Run the recommendation engine and return a serialisable result dict."""
    base_cond = OperatingConditions(
        charge_c_rate=request_data.get("discharge_c_rate", 1.0),  # will vary per strategy
        discharge_c_rate=request_data.get("discharge_c_rate", 1.0),
        temperature_c=request_data.get("temperature_c", 25.0),
        dod=request_data.get("dod", 0.8),
        v_upper=request_data.get("v_upper", 4.20),
        v_lower=request_data.get("v_lower", 2.75),
        n_cycles=request_data.get("n_cycles_to_simulate", 1000),
    )

    result = recommend_charging_strategy(
        params=params,
        base_conditions=base_cond,
        current_soh_pct=request_data.get("current_soh_pct"),
        max_charge_time_h=request_data.get("max_charge_time_h"),
        n_cycles_to_simulate=request_data.get("n_cycles_to_simulate", 1000),
    )

    return {
        "request_id": str(uuid.uuid4()),
        "recommended_strategy": result.recommended_strategy.to_dict(),
        "all_strategies": [s.to_dict() for s in result.all_strategies],
        "explanation": result.explanation,
        "constraint_applied": result.constraint_applied,
        "current_soh_pct": result.current_soh_pct,
    }
