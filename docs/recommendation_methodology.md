# VoltSense AI — Charging Recommendation Methodology

## Overview

The recommendation engine evaluates multiple charging strategies using the
semi-empirical degradation simulator, ranks them by estimated cycle life,
applies optional time constraints, and generates a plain-English explanation.

**All cycle-life estimates are computed dynamically from simulation outputs.**
No recommendation values are hardcoded.

---

## Charging Strategies Evaluated

| Strategy | Charge C-Rate | Approx. Charge Time (full DoD) |
|----------|--------------|-------------------------------|
| gentle_slow_charge | 0.3C | ~3.3 h |
| standard_charge | 0.5C | ~2.0 h |
| moderate_fast_charge | 1.0C | ~1.0 h |
| fast_charge | 2.0C | ~0.5 h |
| rapid_charge | 3.0C | ~0.33 h |

Charge time estimation uses an idealised constant-current approximation:
`charge_time ≈ DoD / C_rate`. Real charge times are typically 10–30% longer
due to the constant-voltage (CV) phase.

---

## Ranking Algorithm

1. For each strategy, run the degradation simulator with the given
   operating conditions but varying the charge C-rate.
2. Record the estimated EOL cycle (first cycle where SOH < 70%).
3. Strategies where EOL is not reached within the simulation window are
   treated as having the maximum cycle count.
4. Sort by EOL cycles descending (more cycles = better).
5. Tie-break: prefer the lower C-rate strategy (gentler charge).
6. Apply maximum-charge-time constraint if specified:
   - Remove strategies exceeding the constraint.
   - If no strategy meets the constraint, all strategies are retained with a warning.
7. Assign ranks 1 (best) to N (worst).

---

## Explanation Format

The explanation is generated from actual simulation values:

> "Recommended strategy: '{name}' (charge rate: {C}C, approx. charge time: {T} h).
> Under the calibrated simulation assumptions, this strategy reaches estimated
> end-of-life at cycle {EOL_best}. Under the calibrated simulation assumptions,
> '{best_name}' produces an estimated {diff} additional cycles compared with
> '{second_name}' ({EOL_best} vs {EOL_second} cycles to EOL)."

The value `diff` is computed as `EOL_best − EOL_second` from simulator output.

---

## Limitations

1. **Simulation scope**: All recommendations are based on a semi-empirical model,
   not direct experimental measurements of the target cell.
2. **Constant conditions**: The simulator assumes constant temperature, C-rate,
   and DoD throughout the entire life cycle. Real usage is variable.
3. **No thermal model**: Temperature rise during fast charging is not captured.
   High C-rate results may underestimate degradation.
4. **Model_extrapolation label**: Any scenario outside the NASA calibration
   conditions (24 °C, 0.5C charge, 2C discharge) is MODEL_EXTRAPOLATION.
5. **Not real-world validation**: Do not interpret recommendations as proven
   real-world battery-life improvements.

---

## Example Output

Computed via `backend.app.services.simulation_service.run_recommendation` at `T=25°C`, `discharge=1.0C`, `DoD=0.8`, `V=2.75–4.20 V`, `n_cycles_to_simulate=1000`, `max_charge_time_h=2.0`, `current_soh_pct=88.5`:

```json
{
  "recommended_strategy": {
    "name": "standard_charge",
    "charge_c_rate": 0.5,
    "estimated_charge_time_h": 1.6,
    "estimated_eol_cycle": 274,
    "rank": 2
  },
  "explanation": "Recommended strategy: 'standard_charge' (charge rate: 0.5C, approx. charge time: 1.60 h) (current SOH: 88.5%). Under the calibrated simulation assumptions, this strategy reaches estimated end-of-life at cycle 274. Under the calibrated simulation assumptions, 'standard_charge' produces an estimated 25 additional cycles compared with 'moderate_fast_charge' (274 vs 249 cycles to EOL). Time constraint applied: strategies requiring more than 2.00 h were excluded. Operating conditions: T=25°C, discharge=1.0C, DoD=80%, V=2.75–4.20 V. Scope: MODEL_EXTRAPOLATION. These results are model extrapolations — not validated against experimental data for these specific conditions. Do not interpret as proven real-world improvements."
}
```

*Values above are actual simulator outputs under `ml/models/saved/sim_calibrated_params.json` (`MODEL_EXTRAPOLATION`).*

---

*See `ml/src/simulation/recommendation.py` for implementation.*
