"""
Calibration of the semi-empirical degradation model against NASA data.

Calibration approach
--------------------
1. Load processed NASA discharge cycles (capacity vs cycle index).
2. Build a reference capacity curve by averaging over B0005/B0006/B0007
   (B0018 is excluded — far fewer cycles, different ageing trajectory).
3. Run scipy.optimize.minimize (Nelder-Mead) to find {A, Ea/R, α, β, γ}
   that minimise RMSE between simulated and observed capacity.
4. Report calibration RMSE and save calibrated parameters to JSON.

Assumptions
-----------
- NASA cells cycled at ~24 °C, 0.5C charge / 2C discharge, 2.7–4.2 V.
- Constant-current cycling; no rest periods modelled.
- Calibration is ONLY valid for these conditions.
- All other scenarios are MODEL_EXTRAPOLATION.

If the processed NASA data is not available, default parameters
from simulation.yaml are used and calibration is skipped.
Callers receive a clear warning.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from ml.src.simulation.degradation_model import (
    DegradationParams,
    OperatingConditions,
    _per_cycle_fade,
    simulate,
)

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_PARAMS_PATH = _REPO_ROOT / "ml" / "models" / "saved" / "sim_calibrated_params.json"
_CALIBRATION_CELLS = ["B0005", "B0006", "B0007"]  # B0018 excluded (see docstring)

# NASA cycling conditions (approximate)
_NASA_CONDITIONS = OperatingConditions(
    charge_c_rate=0.5,
    discharge_c_rate=2.0,
    temperature_c=24.0,
    dod=1.0,
    v_upper=4.20,
    v_lower=2.70,
    n_cycles=600,
    scenario_label="CALIBRATION_CONDITIONS",
)


def load_nasa_capacity_curves(
    processed_dir: str | Path = "data/processed",
) -> dict[str, np.ndarray] | None:
    """Load observed capacity curves from processed Parquet files.

    Returns
    -------
    dict mapping cell_id → 1-D capacity array (Ah), or None if data unavailable.
    """
    path = Path(processed_dir) / "discharge_cycles.parquet"
    if not path.exists():
        logger.warning(
            "NASA processed data not found at %s — calibration skipped. "
            "Using default model parameters.", path
        )
        return None
    try:
        import pandas as pd  # noqa: PLC0415
        df = pd.read_parquet(path)
    except Exception as exc:
        logger.warning("Failed to load %s: %s — using default params.", path, exc)
        return None

    curves: dict[str, np.ndarray] = {}
    for cell_id in _CALIBRATION_CELLS:
        cell_df = df[df["cell_id"] == cell_id].sort_values("cycle_index")
        if len(cell_df) == 0:
            continue
        cap = cell_df["capacity_ah"].dropna().to_numpy(dtype=np.float64)
        if len(cap) >= 20:
            curves[cell_id] = cap
            logger.debug("Loaded %s: %d discharge cycles", cell_id, len(cap))

    if not curves:
        logger.warning("No calibration cells found in processed data.")
        return None
    return curves


def build_reference_curve(
    curves: dict[str, np.ndarray],
    n_cycles: int | None = None,
) -> np.ndarray:
    """Average capacity curves across calibration cells.

    Trims all curves to the shortest observed length, then averages.

    Parameters
    ----------
    curves:
        Cell-id → capacity array mapping.
    n_cycles:
        If set, trim to this many cycles.

    Returns
    -------
    np.ndarray
        Mean capacity curve (Ah), indexed from cycle 0.
    """
    min_len = min(len(c) for c in curves.values())
    if n_cycles is not None:
        min_len = min(min_len, n_cycles)
    stacked = np.array([c[:min_len] for c in curves.values()])
    return stacked.mean(axis=0)


def _simulation_rmse(
    params_vec: np.ndarray,
    observed: np.ndarray,
    conditions: OperatingConditions,
    base_params: DegradationParams,
) -> float:
    """Objective function for scipy optimisation.

    Parameters
    ----------
    params_vec:
        [A_arrhenius, Ea_over_R, c_rate_exponent, dod_exponent, v_stress]
    observed:
        Reference capacity curve (Ah).
    conditions:
        Fixed operating conditions.
    base_params:
        Parameters not being optimised (kept fixed).
    """
    A, Ea_R, alpha, beta, gamma = params_vec
    # Bounds protection
    if A <= 0 or Ea_R <= 0 or alpha <= 0 or beta <= 0 or gamma < 0:
        return 1e6

    p = DegradationParams(
        A_arrhenius=A,
        Ea_over_R=Ea_R,
        c_rate_exponent=alpha,
        dod_exponent=beta,
        v_upper_stress_per_100mV=gamma,
        T_ref_K=base_params.T_ref_K,
        c_rate_ref=base_params.c_rate_ref,
        dod_ref=base_params.dod_ref,
        initial_capacity_ah=base_params.initial_capacity_ah,
        eol_threshold=base_params.eol_threshold,
    )
    n = len(observed)
    cond = OperatingConditions(
        charge_c_rate=conditions.charge_c_rate,
        discharge_c_rate=conditions.discharge_c_rate,
        temperature_c=conditions.temperature_c,
        dod=conditions.dod,
        v_upper=conditions.v_upper,
        v_lower=conditions.v_lower,
        n_cycles=n - 1,
    )
    result = simulate(cond, p)
    simulated = result.capacity_ah[:n]
    return float(np.sqrt(np.mean((simulated - observed) ** 2)))


def calibrate(
    processed_dir: str | Path = "data/processed",
    base_params: DegradationParams | None = None,
    output_path: str | Path | None = None,
    max_iter: int = 2000,
    ftol: float = 1e-6,
) -> tuple[DegradationParams, float]:
    """Calibrate degradation model against NASA data.

    Parameters
    ----------
    processed_dir:
        Directory containing discharge_cycles.parquet.
    base_params:
        Starting parameter estimates (from simulation.yaml).
    output_path:
        Where to save calibrated params JSON.
    max_iter:
        scipy.optimize max function evaluations.
    ftol:
        scipy.optimize function tolerance.

    Returns
    -------
    (calibrated_params, calibration_rmse_ah)
        calibration_rmse_ah is in Ah — lower is better.
        On calibration failure, returns default params with rmse=NaN.
    """
    from scipy.optimize import minimize  # noqa: PLC0415

    if base_params is None:
        base_params = DegradationParams()

    # Load data
    curves = load_nasa_capacity_curves(processed_dir)
    if curves is None or len(curves) == 0:
        logger.warning(
            "Calibration skipped (no data). Using default parameters. "
            "Run the ingestion pipeline first."
        )
        return base_params, float("nan")

    ref_curve = build_reference_curve(curves)
    logger.info(
        "Calibrating against %d cells, %d cycles: %s",
        len(curves), len(ref_curve), list(curves.keys()),
    )

    x0 = np.array([
        base_params.A_arrhenius,
        base_params.Ea_over_R,
        base_params.c_rate_exponent,
        base_params.dod_exponent,
        base_params.v_upper_stress_per_100mV,
    ])

    result = minimize(
        _simulation_rmse,
        x0,
        args=(ref_curve, _NASA_CONDITIONS, base_params),
        method="Nelder-Mead",
        options={"maxiter": max_iter, "xatol": ftol, "fatol": ftol},
    )

    best = result.x
    final_rmse = float(result.fun)

    calibrated = DegradationParams(
        A_arrhenius=float(best[0]),
        Ea_over_R=float(best[1]),
        c_rate_exponent=float(best[2]),
        dod_exponent=float(best[3]),
        v_upper_stress_per_100mV=float(best[4]),
        T_ref_K=base_params.T_ref_K,
        c_rate_ref=base_params.c_rate_ref,
        dod_ref=base_params.dod_ref,
        initial_capacity_ah=base_params.initial_capacity_ah,
        eol_threshold=base_params.eol_threshold,
    )

    logger.info(
        "Calibration complete: RMSE=%.5f Ah (%d iterations, success=%s)",
        final_rmse, result.nit, result.success,
    )

    # Save calibrated params
    if output_path is None:
        output_path = _DEFAULT_PARAMS_PATH
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "params": calibrated.to_dict(),
        "calibration_rmse_ah": final_rmse,
        "calibration_cells": list(curves.keys()),
        "n_cycles_used": len(ref_curve),
        "scipy_success": bool(result.success),
        "note": (
            "Calibrated against NASA PCoE B0005/B0006/B0007. "
            "Valid only at ~24°C, 0.5C charge, 2C discharge, full DoD."
        ),
    }
    output_path.write_text(json.dumps(record, indent=2))
    logger.info("Saved calibrated parameters: %s", output_path)

    return calibrated, final_rmse


def load_calibrated_params(
    path: str | Path | None = None,
) -> tuple[DegradationParams, float]:
    """Load calibrated parameters from JSON, or return defaults.

    Parameters
    ----------
    path:
        Path to saved calibrated params JSON.

    Returns
    -------
    (DegradationParams, calibration_rmse_ah)
    """
    p = Path(path) if path is not None else _DEFAULT_PARAMS_PATH
    if not p.is_absolute():
        repo_candidate = (_REPO_ROOT / p).resolve()
        p = p.resolve() if p.exists() else repo_candidate
    if not p.exists():
        logger.info(
            "No calibrated params at %s — using defaults from simulation.yaml.", p
        )
        return DegradationParams(), float("nan")
    try:
        data = json.loads(p.read_text())
        n_cycles_used = data.get("n_cycles_used")
        params = DegradationParams(
            **{
                k: v for k, v in data["params"].items()
                if k in DegradationParams.__dataclass_fields__
            },
            calibration_cycles=int(n_cycles_used) if n_cycles_used is not None else None,
        )
        rmse = float(data.get("calibration_rmse_ah", float("nan")))
        logger.info("Loaded calibrated params (RMSE=%.5f Ah) from %s", rmse, p)
        return params, rmse
    except Exception as exc:
        logger.warning("Failed to load calibrated params: %s — using defaults.", exc)
        return DegradationParams(), float("nan")
