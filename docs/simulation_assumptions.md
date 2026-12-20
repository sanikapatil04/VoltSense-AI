# VoltSense AI — Simulation Assumptions Register

## Model

**Type:** Semi-empirical Arrhenius + power-law capacity fade model  
**Location:** `ml/src/simulation/degradation_model.py`

---

## Equation

```
ΔQ_cycle = A · exp(−Ea/R · (1/T − 1/T_ref))
           · (C_charge / C_ref)^α
           · (DoD / DoD_ref)^β
           · (1 + γ · max(0, (V_upper − 4.1) × 10))

Q(n) = Q₀ · max(0, 1 − n · ΔQ_cycle)
SOH(n) = Q(n) / Q₀ × 100
```

---

## Calibration

| Item | Value |
|------|-------|
| **Calibration cells** | B0005, B0006, B0007 (NASA PCoE) |
| **Excluded cell** | B0018 (132 discharge cycles; different ageing trajectory) |
| **Method** | scipy.optimize.minimize, Nelder-Mead |
| **Objective** | RMSE between simulated and observed capacity curves |
| **Calibration RMSE** | Computed at runtime — see `ml/models/saved/sim_calibrated_params.json` (`0.04640 Ah`) |
| **Calibration horizon** | 168 discharge cycles (`n_cycles_used: 168`) |
| **Calibration conditions** | ~24 °C, 0.5C charge, 2C discharge, 2.7–4.2 V, full DoD |

---

## Assumptions

### A1 — Constant fade rate per cycle (ASSUMPTION)
The model assumes a constant capacity fade per cycle. Real batteries show
nonlinear ageing (slow fade early, rapid fade near EOL). This may cause
underestimation of late-cycle degradation.

### A2 — Arrhenius temperature dependence (ASSUMPTION)
The model uses an Arrhenius relationship between temperature and fade rate.
This approximates SEI (solid-electrolyte interphase) growth, which is the
dominant capacity-fade mechanism in LiCoO₂ at moderate temperatures.
The activation energy Ea/R is calibrated, not measured directly.

### A3 — C-rate power law (ASSUMPTION)
C-rate stress uses a power-law: `(C/C_ref)^α`. This is a commonly used
semi-empirical form. The exponent α is calibrated but may not generalise
to extreme C-rates (> 3C) where lithium plating becomes significant.

### A4 — DoD power law (ASSUMPTION)
Similar power-law form for depth-of-discharge. High DoD (> 90%) effects
may be underestimated because the NASA cells were always cycled at full DoD.

### A5 — Single chemistry (ASSUMPTION)
Parameters are calibrated for LiCoO₂ 18650 cells at 2.0 Ah nominal capacity.
They do not apply to NMC, LFP, NCA, or other chemistries without re-calibration.

### A6 — No calendar ageing (ASSUMPTION)
Calendar ageing (degradation during storage) is not modelled. All degradation
is attributed to cycling.

### A7 — No temperature gradients (ASSUMPTION)
The model uses a single ambient temperature. Internal temperature rise during
high-C-rate cycling is not modelled.

### A8 — No lithium plating (ASSUMPTION)
At low temperatures (< 10 °C) or very high C-rates (> 2C charge), lithium
plating on the graphite anode is a significant degradation mechanism.
This model does not capture it and will likely underestimate degradation
under those conditions.

### A9 — Linear capacity fade (ASSUMPTION)
Capacity fade is modelled as `Q(n) = Q₀ × max(0, 1 − n × ΔQ)` — a simple
linear accumulation. Real battery fade often follows a power law or shows
a "knee point" at ~70–80% SOH. The linear model is calibrated to match
the near-linear region observed in NASA data.

---

## Validity Scope

| Condition | Valid | Note |
|-----------|-------|------|
| T = 20–30 °C | ✓ | Within calibration range |
| T < 10 °C or > 40 °C | ⚠ MODEL_EXTRAPOLATION | Outside calibration range |
| Charge C ≤ 0.5C | ✓ | Calibration conditions |
| Charge C > 1C | ⚠ MODEL_EXTRAPOLATION | Outside calibration range |
| Discharge C ≤ 2C | ✓ | Calibration conditions |
| Full DoD | ✓ | Calibration conditions |
| Partial DoD | ⚠ MODEL_EXTRAPOLATION | Power-law assumption |
| LiCoO₂ 18650 | ✓ | Calibration chemistry |
| Other chemistries | ✗ NOT APPLICABLE | Re-calibration required |

---

## Output Labels

- **CALIBRATION_CONDITIONS**: Both operating conditions match the NASA calibration setup (± tolerances) **and** simulated cycle count is within the 168-cycle calibration horizon (`n_cycles <= 168`).
- **MODEL_EXTRAPOLATION**: Either operating conditions are outside the calibration scope **or** `n_cycles > 168` (beyond the calibration horizon). Results represent model predictions, not experimentally validated outcomes.

---

*See `ml/src/simulation/degradation_model.py` for implementation.*
