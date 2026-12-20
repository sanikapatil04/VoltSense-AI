"""
Intelligent charging recommendation engine.

The recommender evaluates a fixed set of charging strategies using the
semi-empirical degradation simulator, ranks them by estimated cycle life,
applies a maximum-acceptable-charging-time constraint, and generates a
plain-English explanation.

Design rules
------------
- All cycle-life estimates come from simulator output — never hardcoded.
- Explanations quote computed values (e.g. "Strategy A extends life by
  estimated N cycles vs Strategy B under these calibrated assumptions").
- Results are labelled MODEL_EXTRAPOLATION for non-calibration conditions.
- The best strategy is chosen dynamically by EOL cycle count.
- If two strategies produce the same EOL cycle, the one with the lower
  C-rate is preferred (gentler charging tie-break).
- Do not describe a recommendation as a proven real-world improvement.

Charging-time estimation
------------------------
Approximate charge time (hours) = DoD / C_rate.
This is an idealised constant-current approximation, not an electrochemical
model. Actual charge time depends on CC-CV profile, temperature, and
internal resistance.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ml.src.simulation.degradation_model import (
    DegradationParams,
    OperatingConditions,
    simulate,
)

logger = logging.getLogger(__name__)


# ── Candidate strategies ──────────────────────────────────────────────────────

_DEFAULT_STRATEGIES: list[dict[str, Any]] = [
    {
        "name": "gentle_slow_charge",
        "charge_c_rate": 0.3,
        "charge_time_description": "approx 3.3 h for full DoD",
    },
    {
        "name": "standard_charge",
        "charge_c_rate": 0.5,
        "charge_time_description": "approx 2.0 h for full DoD",
    },
    {
        "name": "moderate_fast_charge",
        "charge_c_rate": 1.0,
        "charge_time_description": "approx 1.0 h for full DoD",
    },
    {
        "name": "fast_charge",
        "charge_c_rate": 2.0,
        "charge_time_description": "approx 0.5 h for full DoD",
    },
    {
        "name": "rapid_charge",
        "charge_c_rate": 3.0,
        "charge_time_description": "approx 0.33 h for full DoD",
    },
]


# ── Result dataclass ──────────────────────────────────────────────────────────


@dataclass
class ChargingStrategy:
    """One evaluated charging strategy.

    Attributes
    ----------
    name : str
    charge_c_rate : float
    estimated_charge_time_h : float
        Approximate constant-current charge time (hours).
    estimated_eol_cycle : int or None
        Simulated cycle at EOL, or None if not reached.
    final_soh_pct : float
        SOH at end of simulation window.
    scenario_label : str
        CALIBRATION_CONDITIONS or MODEL_EXTRAPOLATION.
    rank : int
        1 = best (longest estimated life).
    """

    name: str
    charge_c_rate: float
    estimated_charge_time_h: float
    estimated_eol_cycle: int | None
    final_soh_pct: float
    scenario_label: str
    rank: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "charge_c_rate": self.charge_c_rate,
            "estimated_charge_time_h": round(self.estimated_charge_time_h, 2),
            "estimated_eol_cycle": self.estimated_eol_cycle,
            "final_soh_pct": round(self.final_soh_pct, 2),
            "scenario_label": self.scenario_label,
            "rank": self.rank,
        }


@dataclass
class RecommendationResult:
    """Output of the recommendation engine.

    Attributes
    ----------
    recommended_strategy : ChargingStrategy
        Best strategy after applying constraints.
    all_strategies : list[ChargingStrategy]
        All evaluated strategies, sorted by rank.
    explanation : str
        Human-readable explanation quoting computed values.
    constraint_applied : bool
        True when max_charge_time_h filtered out some strategies.
    current_soh_pct : float or None
        SOH of the battery at the time of recommendation.
    """

    recommended_strategy: ChargingStrategy
    all_strategies: list[ChargingStrategy]
    explanation: str
    constraint_applied: bool
    current_soh_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommended_strategy": self.recommended_strategy.to_dict(),
            "all_strategies": [s.to_dict() for s in self.all_strategies],
            "explanation": self.explanation,
            "constraint_applied": self.constraint_applied,
            "current_soh_pct": self.current_soh_pct,
        }


# ── Estimation helper ─────────────────────────────────────────────────────────


def _estimate_charge_time_h(charge_c_rate: float, dod: float) -> float:
    """Approximate constant-current charge time in hours.

    Assumption: ideal constant-current, full DoD charge.
    Real charge time is typically 10–30% longer due to CV phase.
    """
    if charge_c_rate <= 0:
        return float("inf")
    return dod / charge_c_rate


# ── Main recommendation function ──────────────────────────────────────────────


def recommend_charging_strategy(
    params: DegradationParams,
    base_conditions: OperatingConditions,
    current_soh_pct: float | None = None,
    max_charge_time_h: float | None = None,
    n_cycles_to_simulate: int = 1000,
    candidate_strategies: list[dict[str, Any]] | None = None,
) -> RecommendationResult:
    """Rank charging strategies by estimated cycle life.

    Parameters
    ----------
    params:
        Calibrated (or default) degradation model parameters.
    base_conditions:
        Fixed operating conditions shared across all strategies
        (temperature, discharge C-rate, DoD, voltage limits, etc.).
        Only charge_c_rate varies between strategies.
    current_soh_pct:
        Current battery SOH %. Used in the explanation text; does not
        alter the simulation (simulation always starts from 100% SOH).
    max_charge_time_h:
        Maximum acceptable charging time (hours). Strategies exceeding
        this are excluded from selection.
    n_cycles_to_simulate:
        How many future cycles to simulate per strategy.
    candidate_strategies:
        Custom list of strategy dicts. Each dict must have:
        ``name`` (str) and ``charge_c_rate`` (float).
        Defaults to _DEFAULT_STRATEGIES.

    Returns
    -------
    RecommendationResult
    """
    if candidate_strategies is None:
        candidate_strategies = _DEFAULT_STRATEGIES

    strategies: list[ChargingStrategy] = []
    max_eol = n_cycles_to_simulate  # fallback if EOL not reached

    for strat in candidate_strategies:
        c_rate = float(strat["charge_c_rate"])
        charge_time_h = _estimate_charge_time_h(c_rate, base_conditions.dod)

        cond = OperatingConditions(
            charge_c_rate=c_rate,
            discharge_c_rate=base_conditions.discharge_c_rate,
            temperature_c=base_conditions.temperature_c,
            dod=base_conditions.dod,
            v_upper=base_conditions.v_upper,
            v_lower=base_conditions.v_lower,
            n_cycles=n_cycles_to_simulate,
            scenario_label=base_conditions.scenario_label,
        )
        result = simulate(cond, params)

        strategies.append(
            ChargingStrategy(
                name=strat["name"],
                charge_c_rate=c_rate,
                estimated_charge_time_h=charge_time_h,
                estimated_eol_cycle=result.eol_cycle,
                final_soh_pct=float(result.soh_pct[-1]),
                scenario_label=result.scenario_label,
            )
        )

    # Apply charging-time constraint
    constraint_applied = False
    eligible = strategies
    if max_charge_time_h is not None and max_charge_time_h > 0:
        filtered = [s for s in strategies if s.estimated_charge_time_h <= max_charge_time_h]
        if filtered:
            eligible = filtered
            constraint_applied = len(filtered) < len(strategies)
        else:
            # No strategy meets constraint — warn and use all
            logger.warning(
                "No strategy meets max_charge_time_h=%.2f h. "
                "Using all strategies.", max_charge_time_h
            )

    # Sort by EOL cycles descending (None = EOL not reached = very good)
    def sort_key(s: ChargingStrategy) -> tuple[int, float]:
        eol = s.estimated_eol_cycle if s.estimated_eol_cycle is not None else max_eol + 1
        return (-eol, s.charge_c_rate)  # secondary: prefer lower C-rate on tie

    eligible_sorted = sorted(eligible, key=sort_key)
    all_sorted = sorted(strategies, key=sort_key)

    # Assign ranks
    for i, s in enumerate(all_sorted, start=1):
        s.rank = i

    best = eligible_sorted[0]
    second = eligible_sorted[1] if len(eligible_sorted) > 1 else None

    # Build explanation from computed values
    explanation = _build_explanation(
        best=best,
        second=second,
        all_strategies=all_sorted,
        current_soh_pct=current_soh_pct,
        max_charge_time_h=max_charge_time_h,
        constraint_applied=constraint_applied,
        base_conditions=base_conditions,
        n_cycles_to_simulate=n_cycles_to_simulate,
    )

    return RecommendationResult(
        recommended_strategy=best,
        all_strategies=all_sorted,
        explanation=explanation,
        constraint_applied=constraint_applied,
        current_soh_pct=current_soh_pct,
    )


def _build_explanation(
    best: ChargingStrategy,
    second: ChargingStrategy | None,
    all_strategies: list[ChargingStrategy],
    current_soh_pct: float | None,
    max_charge_time_h: float | None,
    constraint_applied: bool,
    base_conditions: OperatingConditions,
    n_cycles_to_simulate: int,
) -> str:
    """Build a plain-English explanation quoting simulated values."""
    lines: list[str] = []

    soh_note = ""
    if current_soh_pct is not None:
        soh_note = f" (current SOH: {current_soh_pct:.1f}%)"

    best_eol_str = (
        f"cycle {best.estimated_eol_cycle}"
        if best.estimated_eol_cycle is not None
        else f"beyond {n_cycles_to_simulate} cycles"
    )
    lines.append(
        f"Recommended strategy: '{best.name}' "
        f"(charge rate: {best.charge_c_rate:.1f}C, "
        f"approx. charge time: {best.estimated_charge_time_h:.2f} h){soh_note}."
    )
    lines.append(
        f"Under the calibrated simulation assumptions, this strategy "
        f"reaches estimated end-of-life at {best_eol_str}."
    )

    if second is not None and best.estimated_eol_cycle is not None and second.estimated_eol_cycle is not None:
        diff = best.estimated_eol_cycle - second.estimated_eol_cycle
        lines.append(
            f"Under the calibrated simulation assumptions, '{best.name}' "
            f"produces an estimated {abs(diff)} additional cycles "
            f"compared with '{second.name}' "
            f"({best.estimated_eol_cycle} vs {second.estimated_eol_cycle} cycles to EOL)."
        )
    elif second is not None:
        lines.append(
            f"'{best.name}' outperforms '{second.name}' "
            f"in estimated cycle life within the simulated {n_cycles_to_simulate}-cycle window."
        )

    if constraint_applied and max_charge_time_h is not None:
        lines.append(
            f"Time constraint applied: strategies requiring more than "
            f"{max_charge_time_h:.2f} h were excluded."
        )

    lines.append(
        f"Operating conditions: T={base_conditions.temperature_c:.0f}°C, "
        f"discharge={base_conditions.discharge_c_rate:.1f}C, "
        f"DoD={base_conditions.dod:.0%}, "
        f"V={base_conditions.v_lower:.2f}–{base_conditions.v_upper:.2f} V."
    )

    scope = best.scenario_label
    lines.append(
        f"Scope: {scope}. "
        + (
            "These results are within the calibration conditions of the NASA PCoE dataset."
            if scope == "CALIBRATION_CONDITIONS"
            else
            "These results are model extrapolations — not validated against experimental data "
            "for these specific conditions. Do not interpret as proven real-world improvements."
        )
    )

    return " ".join(lines)
