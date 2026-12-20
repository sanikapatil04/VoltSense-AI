# VoltSense AI — 3-Minute Feasibility Video Script

**Total runtime:** 3 minutes  
**Format:** Screen recording with narration  
**Setup:** Backend running locally, frontend at http://localhost:3000

---

## [0:00 – 0:20] — Opening

**Screen:** VoltSense AI dashboard overview page  
**Narration:**  
> "Battery degradation is one of the biggest challenges in EV adoption. VoltSense AI is an
> end-to-end battery intelligence platform combining machine learning, physics-informed
> simulation, and intelligent charging recommendations — all validated on real NASA battery data."

---

## [0:20 – 0:50] — Overview page

**Action:** Scroll through Overview page  
**Narration:**  
> "The Overview page shows the system status — database connection, model availability, and
> simulation readiness — all from the live backend API. No hardcoded data here.
> We have four NASA PCoE LiCoO₂ cells loaded: B0005 through B0018, with 636 discharge
> cycles total (raw cycle indices up to 613)."

**Highlight:** System status indicators (green dots), cell cards with cycle counts.

---

## [0:50 – 1:20] — Battery Explorer

**Action:** Navigate to Battery Explorer, select B0005  
**Narration:**  
> "In the Battery Explorer, I select cell B0005. This shows the actual experimental SOH curve
> from the NASA dataset — not simulated data. You can see the degradation from ~100% down to
> below the 70% EOL threshold at cycle index 603, ending at ~71.8% at cycle index 613.
> The EOL threshold is configurable — here at 70%. The red dashed line marks end-of-life.
> The capacity curve below shows the raw measured discharge capacity in ampere-hours."

**Highlight:** SOH curve, EOL reference line, capacity chart.

---

## [1:20 – 1:50] — Simulator

**Action:** Navigate to Simulator. Click "Hot Climate" preset.  
**Narration:**  
> "Now the simulation engine. I'll compare a hot-climate scenario — 40°C — against standard
> conditions. The backend runs a semi-empirical Arrhenius model calibrated against B0005,
> B0006, and B0007 capacity curves using scipy optimize.
> Notice the label: MODEL_EXTRAPOLATION, because 40°C is outside the calibration range.
> The simulation shows EOL at approximately [result] cycles versus [standard result] at 24°C —
> a difference of [computed value] cycles."

**Highlight:** Scenario label badge (amber = extrapolation), EOL cycle values, SOH curve comparison.

> "All these numbers are computed live from the simulation — nothing hardcoded."

---

## [1:50 – 2:20] — Charging Recommendations

**Action:** Navigate to Recommendations. Set temperature 25°C, discharge 1C, max charge time 2h. Click "Get Recommendations".  
**Narration:**  
> "The recommendation engine evaluates five charging strategies from 0.3C to 3C, runs the
> simulator for each, and ranks them by estimated cycle life. With a 2-hour charge time
> constraint, the slow gentle_slow_charge strategy (2.67 h) is filtered out.
> The recommended strategy is selected dynamically based on the operating conditions and time constraint. The explanation reads:
> [quote actual explanation from screen showing computed cycle difference].
> This value is computed dynamically — it changes if you adjust the operating conditions."

**Highlight:** Recommended strategy card, explanation text, bar chart comparison.

---

## [2:20 – 2:50] — Model Health and Limitations

**Action:** Navigate to Model Health  
**Narration:**  
> "The Model Health page shows what's available. The evaluation methodology section explains
> Leave-One-Cell-Out validation — the most rigorous cell-level validation strategy. No
> individual cycles from the same cell are ever split across training and test.
> With only 4 cells, our confidence intervals are wide — we're honest about that.
> The About page documents every assumption: Arrhenius approximation, no lithium plating model,
> lab conditions only, cell-level scope."

---

## [2:50 – 3:00] — Closing

**Screen:** Overview page or architecture diagram  
**Narration:**  
> "VoltSense AI: genuine battery health intelligence, honest about its scope, and ready for
> extension to larger datasets and pack-level integration. All 272 backend/ML tests pass
> (9 skipped for optional PyTorch/ONNX env) and 8 frontend unit tests pass.
> The complete source code and documentation are available in the repository."

---

## Technical Setup for Recording

```powershell
# Start backend (SQLite local dev — or start Postgres via Docker Compose)
uvicorn backend.app.main:app --port 8000 --reload

# Start frontend
cd frontend; npm run dev

# Open browser
# http://localhost:3000
```

Ensure all NASA cells are seeded in the database before recording.
