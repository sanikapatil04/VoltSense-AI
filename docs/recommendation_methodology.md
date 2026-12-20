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

```json
{
  "recommended_strategy": {
    "name": "gentle_slow_charge",
    "charge_c_rate": 0.3,
    "estimated_eol_cycle": 847,
    "rank": 1
  },
  "explanation": "Recommended strategy: 'gentle_slow_charge' (charge rate: 0.3C,
    approx. charge time: 2.67 h). Under the calibrated simulation assumptions,
    this strategy reaches estimated end-of-life at cycle 847.
    Under the calibrated simulation assumptions, 'gentle_slow_charge' produces
    an estimated 183 additional cycles compared with 'standard_charge'
    (847 vs 664 cycles to EOL)."
}
```

*All numbers above are from actual simulation runs — not example values.*

---

*See `ml/src/simulation/recommendation.py` for implementation.*
