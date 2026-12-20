"""
Semi-empirical Li-ion battery capacity degradation model.

Model structure
---------------
Capacity fade per cycle accumulates as:

    ΔQ_cycle = A · exp(-Ea/R · (1/T − 1/T_ref))
              · (C_charge / C_ref)^α
              · (DoD / DoD_ref)^β
              · (1 + γ · max(0, V_upper − 4.1))

where:
    A       = pre-exponential (calibrated)
    Ea/R    = activation energy / gas constant (K), Arrhenius term
    T       = absolute temperature (K)
    T_ref   = reference temperature (K) used during calibration
    C_rate  = charging C-rate
    α       = C-rate stress exponent
    DoD     = depth of discharge (fraction)
    β       = DoD exponent
    V_upper = upper voltage cutoff (V)
    γ       = upper voltage stress coefficient

Total capacity at cycle n:
    Q(n) = Q_0 · max(0, 1 − n · ΔQ_cycle)

SOH(n) = Q(n) / Q_0 × 100

Calibration
-----------
Parameters {A, Ea/R, α, β, γ} are fitted via scipy.optimize.minimize
(Nelder-Mead) to minimise RMSE between simulated and NASA-observed
capacity curves for cells B0005/B0006/B0007 (constant-current cycling,
~24 °C, 2.7–4.2 V, 0.5C charge / 2C discharge).

Scope and limitations
---------------------
- Results labelled CALIBRATION_CONDITIONS are within the calibration scope.
- All other scenarios are labelled MODEL_EXTRAPOLATION.
- The model does not capture:
  - Temperature-dependent SEI growth kinetics in detail.
  - Lithium plating at low temperatures or high C-rates.
  - Electrolyte decomposition side reactions.
  - Calendar ageing.
- See docs/simulation_assumptions.md for the full assumption register.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)

_R_GAS = 8.314472  # J/(mol·K) — not used directly; Ea/R already has units K


# ── Parameter container ───────────────────────────────────────────────────────


@dataclass
class DegradationParams:
    """Model parameters.

    Attributes
    ----------
    A_arrhenius:
        Pre-exponential capacity fade rate (fraction per cycle at T_ref).
    Ea_over_R:
        Activation energy / R  [K].
    T_ref_K:
        Reference temperature [K].
    c_rate_exponent:
        Power-law exponent for C-rate stress.
    c_rate_ref:
        Reference C-rate for normalisation.
    dod_exponent:
        Power-law exponent for DoD stress.
    dod_ref:
        Reference DoD (fraction) for normalisation.
    v_upper_stress_per_100mV:
        Additional fade per 100 mV above 4.1 V.
    initial_capacity_ah:
        Initial full capacity [Ah].
    eol_threshold:
        Fraction of initial capacity defining end of life (default 0.70).
    """

    A_arrhenius: float = 3.5e-4
    Ea_over_R: float = 6000.0
    T_ref_K: float = 297.15
    c_rate_exponent: float = 0.5
    c_rate_ref: float = 0.5
    dod_exponent: float = 1.2
    dod_ref: float = 0.8
    v_upper_stress_per_100mV: float = 0.0005
    initial_capacity_ah: float = 2.0
    eol_threshold: float = 0.70
    calibration_cycles: int | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "DegradationParams":
        m = config.get("model", {})
        return cls(
            A_arrhenius=m.get("A_arrhenius", cls.A_arrhenius),
            Ea_over_R=m.get("Ea_over_R", cls.Ea_over_R),
            T_ref_K=m.get("T_ref_K", cls.T_ref_K),
            c_rate_exponent=m.get("c_rate_exponent", cls.c_rate_exponent),
            c_rate_ref=m.get("c_rate_ref", cls.c_rate_ref),
            dod_exponent=m.get("dod_exponent", cls.dod_exponent),
            dod_ref=m.get("dod_ref", cls.dod_ref),
            v_upper_stress_per_100mV=m.get("v_upper_stress_per_100mV", cls.v_upper_stress_per_100mV),
            initial_capacity_ah=m.get("initial_capacity_ah", cls.initial_capacity_ah),
            eol_threshold=m.get("eol_threshold", cls.eol_threshold),
            calibration_cycles=m.get("calibration_cycles", cls.calibration_cycles),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "A_arrhenius": self.A_arrhenius,
            "Ea_over_R": self.Ea_over_R,
            "T_ref_K": self.T_ref_K,
            "c_rate_exponent": self.c_rate_exponent,
            "c_rate_ref": self.c_rate_ref,
            "dod_exponent": self.dod_exponent,
            "dod_ref": self.dod_ref,
            "v_upper_stress_per_100mV": self.v_upper_stress_per_100mV,
            "initial_capacity_ah": self.initial_capacity_ah,
            "eol_threshold": self.eol_threshold,
        }


# ── Operating conditions ──────────────────────────────────────────────────────


@dataclass
class OperatingConditions:
    """Input conditions for one simulation run.

    Attributes
    ----------
    charge_c_rate:
        Charging current rate (C). Range: 0.1–5.0.
    discharge_c_rate:
        Discharging current rate (C). Range: 0.1–5.0.
    temperature_c:
        Ambient temperature (°C). Range: -20–60.
    dod:
        Depth of discharge as fraction [0, 1].
    v_upper:
        Upper voltage cutoff (V). Range: 3.5–4.4.
    v_lower:
        Lower voltage cutoff (V). Range: 2.0–3.5.
    n_cycles:
        Number of cycles to simulate. Range: 1–5000.
    scenario_label:
        CALIBRATION_CONDITIONS or MODEL_EXTRAPOLATION.
    """

    charge_c_rate: float = 0.5
    discharge_c_rate: float = 2.0
    temperature_c: float = 24.0
    dod: float = 1.0
    v_upper: float = 4.20
    v_lower: float = 2.70
    n_cycles: int = 600
    scenario_label: str = "MODEL_EXTRAPOLATION"

    @property
    def temperature_K(self) -> float:
        return self.temperature_c + 273.15

    def is_calibration_conditions(self) -> bool:
        """True when conditions approximately match NASA calibration setup."""
        return (
            abs(self.temperature_c - 24.0) <= 2.0
            and self.charge_c_rate <= 0.6
            and self.discharge_c_rate <= 2.1
            and abs(self.dod - 1.0) <= 0.05
            and abs(self.v_upper - 4.20) <= 0.05
            and abs(self.v_lower - 2.70) <= 0.05
        )

    def is_within_calibration_horizon(self, calibration_cycles: int | None) -> bool:
        """True when simulated cycles do not exceed the calibrated horizon."""
        if calibration_cycles is None:
            return True
        return self.n_cycles <= calibration_cycles


# ── Simulation result ─────────────────────────────────────────────────────────


@dataclass
class SimulationResult:
    """Output of one degradation simulation run.

    Attributes
    ----------
    cycles : np.ndarray
        Cycle indices [0, 1, …, n_cycles].
    capacity_ah : np.ndarray
        Simulated capacity at each cycle (Ah).
    soh_pct : np.ndarray
        Simulated SOH at each cycle (%).
    eol_cycle : int or None
        First cycle where SOH < eol_threshold, or None if not reached.
    conditions : OperatingConditions
        Input conditions used.
    params : DegradationParams
        Model parameters used.
    scenario_label : str
        CALIBRATION_CONDITIONS or MODEL_EXTRAPOLATION.
    calibration_rmse_ah : float or None
        RMSE vs NASA data at calibration conditions (or None).
    uncertainty_lower : np.ndarray or None
        Lower 10th-percentile capacity from Monte-Carlo (or None).
    uncertainty_upper : np.ndarray or None
        Upper 90th-percentile capacity from Monte-Carlo (or None).
    """

    cycles: np.ndarray
    capacity_ah: np.ndarray
    soh_pct: np.ndarray
    eol_cycle: int | None
    conditions: OperatingConditions
    params: DegradationParams
    scenario_label: str
    calibration_rmse_ah: float | None = None
    calibration_horizon_cycles: int | None = None
    uncertainty_lower: np.ndarray | None = None
    uncertainty_upper: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycles": self.cycles.tolist(),
            "capacity_ah": self.capacity_ah.tolist(),
            "soh_pct": self.soh_pct.tolist(),
            "eol_cycle": self.eol_cycle,
            "scenario_label": self.scenario_label,
            "calibration_rmse_ah": self.calibration_rmse_ah,
            "conditions": {
                "charge_c_rate": self.conditions.charge_c_rate,
                "discharge_c_rate": self.conditions.discharge_c_rate,
                "temperature_c": self.conditions.temperature_c,
                "dod": self.conditions.dod,
                "v_upper": self.conditions.v_upper,
                "v_lower": self.conditions.v_lower,
                "n_cycles": self.conditions.n_cycles,
            },
        }


# ── Core simulation ───────────────────────────────────────────────────────────


def _per_cycle_fade(
    params: DegradationParams,
    conditions: OperatingConditions,
) -> float:
    """Compute the per-cycle fractional capacity fade.

    Parameters
    ----------
    params:
        Calibrated degradation parameters.
    conditions:
        Operating conditions for the simulation.

    Returns
    -------
    float
        Fractional capacity fade per cycle (dimensionless, positive).
    """
    # Arrhenius temperature stress
    arrhenius = params.A_arrhenius * np.exp(
        -params.Ea_over_R * (1.0 / conditions.temperature_K - 1.0 / params.T_ref_K)
    )

    # C-rate stress (power law)
    c_stress = (conditions.charge_c_rate / params.c_rate_ref) ** params.c_rate_exponent

    # DoD stress (power law)
    dod_stress = (conditions.dod / params.dod_ref) ** params.dod_exponent

    # Upper voltage stress
    v_excess_100mV = max(0.0, (conditions.v_upper - 4.1) * 10.0)
    v_stress = 1.0 + params.v_upper_stress_per_100mV * v_excess_100mV

    fade_per_cycle = arrhenius * c_stress * dod_stress * v_stress
    return float(fade_per_cycle)


def simulate(
    conditions: OperatingConditions,
    params: DegradationParams,
    n_monte_carlo: int = 0,
    mc_noise_pct: float = 0.05,
    rng_seed: int = 42,
) -> SimulationResult:
    """Run the semi-empirical degradation simulation.

    Produces a capacity fade curve over *n_cycles* cycles.

    Parameters
    ----------
    conditions:
        Operating conditions.
    params:
        Degradation model parameters.
    n_monte_carlo:
        Number of Monte-Carlo samples for uncertainty bounds.
        0 = no uncertainty (faster). Note: bounds are model uncertainty,
        not measurement uncertainty.
    mc_noise_pct:
        Fractional noise applied to parameters in Monte-Carlo (default 5%).
    rng_seed:
        Random seed for reproducibility.

    Returns
    -------
    SimulationResult
    """
    n = conditions.n_cycles
    cycles = np.arange(n + 1)
    fade = _per_cycle_fade(params, conditions)

    # Capacity: Q(n) = Q0 * max(0, 1 - n*fade)
    capacity_ah = params.initial_capacity_ah * np.maximum(0.0, 1.0 - fade * cycles)
    soh_pct = (capacity_ah / params.initial_capacity_ah) * 100.0

    # EOL cycle
    below_eol = np.where(soh_pct < params.eol_threshold * 100.0)[0]
    eol_cycle = int(below_eol[0]) if len(below_eol) > 0 else None

    # Label: requires both operating conditions AND cycle horizon within calibration scope
    within_conditions = conditions.is_calibration_conditions()
    within_horizon = conditions.is_within_calibration_horizon(params.calibration_cycles)
    label = (
        "CALIBRATION_CONDITIONS"
        if (within_conditions and within_horizon)
        else "MODEL_EXTRAPOLATION"
    )

    # Monte-Carlo uncertainty (parameter perturbation)
    unc_lower: np.ndarray | None = None
    unc_upper: np.ndarray | None = None
    if n_monte_carlo > 0:
        rng = np.random.default_rng(rng_seed)
        mc_caps = []
        for _ in range(n_monte_carlo):
            noise = 1.0 + rng.normal(0, mc_noise_pct, 5)
            p_mc = DegradationParams(
                A_arrhenius=params.A_arrhenius * noise[0],
                Ea_over_R=params.Ea_over_R * noise[1],
                c_rate_exponent=params.c_rate_exponent * noise[2],
                dod_exponent=params.dod_exponent * noise[3],
                v_upper_stress_per_100mV=params.v_upper_stress_per_100mV * noise[4],
                T_ref_K=params.T_ref_K,
                c_rate_ref=params.c_rate_ref,
                dod_ref=params.dod_ref,
                initial_capacity_ah=params.initial_capacity_ah,
                eol_threshold=params.eol_threshold,
            )
            fade_mc = _per_cycle_fade(p_mc, conditions)
            cap_mc = params.initial_capacity_ah * np.maximum(0.0, 1.0 - fade_mc * cycles)
            mc_caps.append(cap_mc)
        mc_array = np.array(mc_caps)
        unc_lower = np.percentile(mc_array, 10, axis=0)
        unc_upper = np.percentile(mc_array, 90, axis=0)
        logger.debug(
            "Monte-Carlo uncertainty bands computed (%d samples, noise=%.0f%%)",
            n_monte_carlo, mc_noise_pct * 100
        )

    result = SimulationResult(
        cycles=cycles,
        capacity_ah=capacity_ah,
        soh_pct=soh_pct,
        eol_cycle=eol_cycle,
        conditions=conditions,
        params=params,
        scenario_label=label,
        calibration_horizon_cycles=params.calibration_cycles,
        uncertainty_lower=unc_lower,
        uncertainty_upper=unc_upper,
    )
    logger.debug(
        "Simulation: label=%s, fade_per_cycle=%.2e, EOL_cycle=%s",
        label, fade, eol_cycle,
    )
    return result
