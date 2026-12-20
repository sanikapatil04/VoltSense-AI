# VoltSense AI — Model Card

## Model Overview

| Field | Value |
|-------|-------|
| **Model name** | VoltSense Battery SOH Predictor |
| **Version** | 0.1.0 |
| **Task** | Regression — State of Health (SOH) and Remaining Useful Life (RUL) |
| **Scope** | Individual Li-ion battery cell (laboratory setting) |
| **Status** | Experimental — not production-validated |

---

## Intended Use

**Primary intended use:**  
Predict the State of Health (SOH, %) and Remaining Useful Life (RUL, discharge cycles)
of lithium-ion battery cells from cycle-level operational features.

**Intended users:**  
Battery engineers, researchers, and BMS prototype developers evaluating
AI-based health estimation approaches.

**Out-of-scope uses:**  
- Direct deployment in automotive Battery Management Systems without further validation.
- Prediction of full EV battery pack behaviour (predictions are individual cell only).
- Real-time embedded MCU deployment (ONNX export is a software-level demonstration).
- Safety-critical decision-making without human expert review.

---

## Dataset

**Name:** NASA PCoE Li-ion Battery Aging Dataset  
**Publisher:** NASA Ames Research Center, Prognostics Center of Excellence  
**Citation:** Saha, B. and Goebel, K. (2007). "Battery Data Set",
NASA Ames Prognostics Data Repository.  
**URL:** https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/

**Cells used:** B0005, B0006, B0007, B0018  
**Chemistry:** LiCoO₂ 18650  
**Nominal capacity:** 2.0 Ah  
**Cycling conditions:** Constant-current charge/discharge at room temperature  
**Number of independent cells:** 4  

**Data limitations:**  
- Only 4 independent cells — a small dataset for learning generalisable patterns.
- Laboratory conditions only. Real-world drive cycles, temperature variation,
  and partial state-of-charge operation are not represented.
- 636 total processed discharge cycles: `B0005`, `B0006`, and `B0007` each have
  168 discharge cycles (raw `cycle_index` up to 613 due to interleaved charge/impedance
  cycles), and `B0018` has 132 discharge cycles (raw `cycle_index` up to 318).

---

## Model Architecture

Three model tiers are implemented and compared:

### Baselines
- **Persistence (Last-Observed):** Predict SOH[n] = SOH[n-1].
- **Linear Extrapolation:** Fit a linear trend on training cells, extrapolate to test cell.

### Gradient Boosting (Primary — Active Saved Artifacts)
- **Backend:** XGBoost (optional, if installed) or `sklearn.ensemble.GradientBoostingRegressor` (used by both committed artifacts: `gb_soh.pkl` and `gb_rul.pkl`).
- **Input:** Cycle-level scalar features (22 total: 11 base + 11 optional impedance/ICA/voltage-threshold features). Note: `impedance_re_ohm` and `impedance_rct_ohm` are missing in all NASA discharge rows and are consistently imputed to `0.0`.
- **Output:** SOH (%) or RUL (cycles) — separate models per target.
- **Hyperparameters:** Configurable in `ml/configs/model.yaml`.

### LSTM (Deep Learning — Implemented, Optional / Not Saved)
- **Architecture:** 2-layer LSTM with dropout + linear regression head.
- **Input:** Sliding window of `sequence_length` (default 30) consecutive cycle features.
- **Output:** SOH (%) at the end of each window.
- **Training controls:** Early stopping (patience=20), L2 weight decay, gradient clipping.
- **Status:** Code and tests are implemented; `torch` is commented out in `requirements.txt` and no `lstm_soh.pkl` artifact is currently committed.

---

## Evaluation Methodology

**Strategy:** Leave-One-Cell-Out (LOCO) cross-validation.

Each fold withholds one complete battery cell for testing. All cycles from
the same cell remain together — individual cycles are never split across
train and test sets. This prevents temporal data leakage.

**SOH metrics:** MAE, RMSE, MAPE (near-zero denominator guard: exclude SOH < 1%).  
**RUL metrics:** MAE (cycles), RMSE (cycles), Relative Accuracy.  
**Uncertainty:** Residual standard deviation per fold.

**Result type:** Experimental — computed from real held-out cell measurements.

---

## Limitations

1. **Small independent cell count (n=4):** LOCO estimates are noisy with high fold-to-fold variance.
2. **Single chemistry and form factor:** Results may not transfer to NMC, LFP, or pouch cells.
3. **Laboratory conditions:** Room-temperature, constant-current cycling differs from real EV use.
4. **RUL censoring:** Cells that never reach 70% SOH in observed data have censored RUL.
   RUL models only cover cells where EOL was reached.
5. **No pack-level validation:** Individual cell predictions are not validated EV pack predictions.
6. **ONNX deployment:** The edge inference benchmark is software-only, not an MCU measurement.

---

## Ethical Considerations

- Results are clearly labelled Experimental (measured) vs Assumption vs Extrapolation.
- Synthetic data is always explicitly labelled SYNTHETIC.
- No fabricated metrics or performance claims.
- Not suitable for safety-critical applications without independent validation.

---

*VoltSense AI — KPIT Sparkle Engineering Project*
