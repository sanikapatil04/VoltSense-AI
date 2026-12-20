"""
Scenario simulation and comparison engine.

Provides preset scenarios (from simulation.yaml) and a scenario
comparison framework. All outputs are labelled with their scope:
CALIBRATION_CONDITIONS or MODEL_EXTRAPOLATION.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ml.src.simulation.degradation_model import (
    DegradationParams,
    OperatingConditions,
    SimulationResult,
    simulate,
)

logger = logging.getLogger(__name__)

# ml/src/simulation/scenarios.py → repo root is parents[3]
_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONFIG_PATH = _REPO_ROOT / "ml" / "configs" / "simulation.yaml"


def load_simulation_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load simulation.yaml, resolving relative paths against the repo root."""
    p = Path(path) if path is not None else _CONFIG_PATH
    p = (_REPO_ROOT / p).resolve() if not p.is_absolute() else p.resolve()
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    logger.warning("Simulation config not found at %s", p)
    return {}


def preset_conditions(
    scenario_key: str,
    config: dict[str, Any] | None = None,
) -> OperatingConditions:
    """Return OperatingConditions for a named preset scenario.

    Parameters
    ----------
    scenario_key:
        One of: daily_slow_charge, daily_fast_charge, hot_climate,
        cold_climate, mixed, nasa_reference.
    config:
        Simulation config dict (loads from YAML if None).

    Returns
    -------
    OperatingConditions
    """
    if config is None:
        config = load_simulation_config()
    scenarios = config.get("scenarios", {})
    if scenario_key not in scenarios:
        available = list(scenarios.keys())
        raise ValueError(
            f"Unknown scenario '{scenario_key}'. Available: {available}"
        )
    s = scenarios[scenario_key]
    return OperatingConditions(
        charge_c_rate=s["charge_c_rate"],
        discharge_c_rate=s["discharge_c_rate"],
        temperature_c=s["temperature_c"],
        dod=s["dod"],
        v_upper=s["v_upper"],
        v_lower=s["v_lower"],
        n_cycles=s["n_cycles"],
        scenario_label=s.get("label", "MODEL_EXTRAPOLATION"),
    )


def run_scenario(
    conditions: OperatingConditions,
    params: DegradationParams,
    n_monte_carlo: int = 200,
) -> SimulationResult:
    """Run a single scenario simulation.

    Parameters
    ----------
    conditions:
        Operating conditions.
    params:
        Degradation model parameters.
    n_monte_carlo:
        Monte-Carlo samples for uncertainty bands (0 = off).

    Returns
    -------
    SimulationResult
    """
    return simulate(conditions, params, n_monte_carlo=n_monte_carlo)


@dataclass
class ScenarioComparisonResult:
    """Results of comparing multiple scenarios.

    All values are computed from simulation outputs — never hardcoded.

    Attributes
    ----------
    scenario_names : list[str]
        Names of the scenarios compared.
    results : list[SimulationResult]
        One result per scenario (same order as scenario_names).
    eol_cycles : list[int | None]
        EOL cycle for each scenario (None = not reached within n_cycles).
    best_scenario : str
        Scenario with the most EOL cycles (longest estimated life).
    worst_scenario : str
        Scenario with the fewest EOL cycles.
    summary : list[dict]
        Per-scenario summary dicts (cycle life, final SOH, label).
    """

    scenario_names: list[str]
    results: list[SimulationResult]
    eol_cycles: list[int | None]
    best_scenario: str
    worst_scenario: str
    summary: list[dict] = field(default_factory=list)


def compare_scenarios(
    scenario_specs: list[dict[str, Any]],
    params: DegradationParams,
    n_monte_carlo: int = 0,
) -> ScenarioComparisonResult:
    """Compare multiple scenarios by estimated cycle life.

    Parameters
    ----------
    scenario_specs:
        List of dicts, each with keys:
        ``name`` (str) and all OperatingConditions fields.
    params:
        Degradation model parameters.
    n_monte_carlo:
        Monte-Carlo samples per scenario (0 = off; slow).

    Returns
    -------
    ScenarioComparisonResult
    """
    if not scenario_specs:
        raise ValueError("At least one scenario required for comparison.")

    names: list[str] = []
    results: list[SimulationResult] = []
    eol_cycles: list[int | None] = []

    for spec in scenario_specs:
        name = spec.get("name", f"scenario_{len(names)}")
        cond = OperatingConditions(
            charge_c_rate=spec.get("charge_c_rate", 0.5),
            discharge_c_rate=spec.get("discharge_c_rate", 2.0),
            temperature_c=spec.get("temperature_c", 24.0),
            dod=spec.get("dod", 1.0),
            v_upper=spec.get("v_upper", 4.20),
            v_lower=spec.get("v_lower", 2.70),
            n_cycles=spec.get("n_cycles", 1000),
            scenario_label=spec.get("scenario_label", "MODEL_EXTRAPOLATION"),
        )
        res = simulate(cond, params, n_monte_carlo=n_monte_carlo)
        names.append(name)
        results.append(res)
        eol_cycles.append(res.eol_cycle)

    # Determine best/worst by EOL cycles
    # None (never reached) = treated as max cycle count
    max_cycles = max(r.conditions.n_cycles for r in results)
    effective_eol = [e if e is not None else max_cycles for e in eol_cycles]
    best_idx = int(np.argmax(effective_eol))
    worst_idx = int(np.argmin(effective_eol))

    summary = []
    for name, res, eol in zip(names, results, eol_cycles):
        summary.append({
            "name": name,
            "eol_cycle": eol,
            "final_soh_pct": float(res.soh_pct[-1]),
            "scenario_label": res.scenario_label,
            "charge_c_rate": res.conditions.charge_c_rate,
            "temperature_c": res.conditions.temperature_c,
            "dod": res.conditions.dod,
        })

    logger.info(
        "Scenario comparison: best=%s (EOL=%s), worst=%s (EOL=%s)",
        names[best_idx], effective_eol[best_idx],
        names[worst_idx], effective_eol[worst_idx],
    )

    return ScenarioComparisonResult(
        scenario_names=names,
        results=results,
        eol_cycles=eol_cycles,
        best_scenario=names[best_idx],
        worst_scenario=names[worst_idx],
        summary=summary,
    )
