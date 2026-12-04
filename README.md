# CausalTwin — Causal Digital Twin AI

**SpectoV National Hackathon 2026 | AI Track (SNH-AI-01)**

Most ML predicts **what** will fail, not **why**. **CausalTwin** builds and continuously updates a lag-aware causal model of an industrial/energy system, separates correlation from intervention-based causality (`do(X = x)`), simulates what-if counterfactual rollouts, and recommends the **smallest actionable intervention** that mitigates an emerging failure—with bootstrap confidence intervals and plain-language explanations.

> **Example CausalTwin Output (Pre-Shift Step 498):**
> *"Increasing `coolant_flow` by 34.0% (52.2 -> 70.0) reduces failure probability from 87.1% (drop 83.3 pp) to predicted 3.7% (90% CI 0.0% to 12.9%), while changing `fan_noise` produces negligible improvement."*

---

## Architecture

```mermaid
flowchart LR
    SIM["sim/\nGround-Truth Lagged SCM\n(10 vars, lags 1-5, regime shift)"] -->|"timeseries.csv + events.csv"| ING["ingest/\nAlign, Resample,\nImpute & Lag Features"]
    ING --> DISC["discovery/\nPCMCI-Style Partial Corr\n+ Logistic Tests & Granger"]
    DISC --> DYN["dynamic/\nSliding-Window Versioning,\nStability & Regime Drift"]
    DISC --> INF["inference/\nStructural Equations (Linear/GBR),\ndo() Graph Surgery & Backdoor Check"]
    DYN --> INF
    INF --> SIMU["simulator/\nWhat-If Counterfactual\nMonte-Carlo Rollouts"]
    SIMU --> REC["recommend/\nSmallest-Intervention Search\nvs Correlation Baseline"]
    INF --> CONF["confidence/\nBlock-Bootstrap Stability,\n90% CIs & Explainer"]
    REC --> CONF
    CONF --> APP["app/\n6-Tab Streamlit + Plotly\nDigital Twin Dashboard"]
    SIM -.->|"Known SCM & Oracle do()"| VAL["Validation\nPrecision / Recall / F1 / SHD\n& Oracle Effect Error"]
    DISC -.-> VAL
    SIMU -.-> VAL
```

## Project Structure

```text
01-causaltwin/
├── sim/          # Known 10-variable lagged SCM, controllability metadata, generator & oracle do()
├── ingest/       # CSV loader, timestamp alignment, event encoding, imputation, lag builder
├── discovery/    # PCMCI-style lagged discovery (PC1 + full-lag rescue + MCI) & Granger baseline
├── dynamic/      # Sliding-window graph versions, diffs, edge stability & regime-drift detector
├── inference/    # Structural equations (Linear/Ridge & GBR), do() MC rollouts, backdoor check
├── simulator/    # High-level WhatIfSimulator (% or absolute interventions, downstream trajectories)
├── recommend/    # Minimum-intervention search + correlation-baseline trap comparison
├── confidence/   # Moving-block bootstrap edge stability, intervention CIs & plain-language explainer
├── app/          # 6-tab interactive Streamlit + Plotly dashboard
├── tests/        # Unit, validation, end-to-end, and Streamlit AppTest suites
└── Makefile      # Single-command dataset generation, test, and dashboard targets
```

---

## Setup & Run Commands

### 1. Environment Setup (Python 3.11+)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Reproducible Dataset (`seed=42`)
Pre-generated sample files (`data/timeseries.csv`, `data/events.csv`, and `data/metadata.json`, < 400 KB total) are included in the repository. To regenerate them from scratch:
```bash
.venv/bin/python -m sim.generator
```
Outputs `data/timeseries.csv` (1,500 steps, regime shift at step 750), `data/events.csv` (`alarm` & `maintenance` events), and `data/metadata.json`.

### 3. Run Full Test Suite & Validation
```bash
.venv/bin/pytest
```
Or verbose mode plus oracle sanity check and 20-step-per-regime calibration:
```bash
.venv/bin/pytest -v
.venv/bin/python -m sim.sanity_check
.venv/bin/python -m sim.calibration --output docs/calibration_report.txt
```
Latest saved calibration summary: [`docs/calibration_report.txt`](docs/calibration_report.txt).
Or run data generation + full test suite in one command:
```bash
make demo
```

### 4. Launch Interactive Dashboard
Run: `.venv/bin/python -m streamlit run app/dashboard.py` (or activate `.venv` first and run `streamlit run app/dashboard.py`, or `make app`).
```bash
.venv/bin/python -m streamlit run app/dashboard.py
```

---

## Key Validation Highlights

- **Causal Discovery vs Granger Baseline** (against known SCM):
  - **Pre-shift (`steps 0..749`)**: PCMCI summary `Precision = 0.941`, `Recall = 0.842`, `F1 = 0.889`, `SHD = 4` vs Granger `Precision = 0.422`, `F1 = 0.594`, `SHD = 26`.
  - **Post-shift (`steps 750..1499`)**: PCMCI summary `Precision = 0.850`, `Recall = 0.895`, `F1 = 0.872`, `SHD = 5` vs Granger `Precision = 0.452`, `F1 = 0.623`, `SHD = 23`.
- **Confounding & Spurious Trap Separation**:
  - `ambient_temp` confounds `coolant_flow -> motor_temp`: naive slope is `+0.061` (wrong sign), while backdoor adjustment recovers `-0.789` (true SCM: `-0.800`).
  - `fan_noise` is a controllable downstream symptom of `motor_temp` strongly correlated with `failure` (`r = +0.494` pre-shift, `+0.606` post-shift). A correlation-only baseline recommends reducing `fan_noise` (`0.0` actual risk drop), whereas CausalTwin identifies it as negligible.
- **Regime-Adaptive Recommendations**:
  - **Pre-shift episode (`step 498`)**: recommends **increasing `coolant_flow` by `+34.0%`** (`52.2 -> 70.0`), lowering predicted 8-step failure risk from `87.1%` to `3.7%` (`90% CI: 0.0% to 12.9%`, Oracle: `74.2% -> 0.8%`).
  - **Post-shift episode (`step 1302`, after cooling fouling & `load -> vibration` activation)**: recognizes `coolant_flow` can no longer mitigate risk and switches to **reducing `load` by `-40.0%`** (`71.6 -> 43.0`), lowering predicted failure risk from `52.1%` to `13.3%` (`90% CI: 0.0% to 44.6%`, Oracle: `77.6% -> 12.9%`), labeled *"Limited by the allowed range (+/-40%)"* since the 90% upper CI bound exceeds the `15%` target.

---

## 3-Minute Hackathon Demo Script

1. **0:00–0:30 — Problem & Data (`Tab 1: Data & Events`)**
   - Show the 10-variable continuous telemetry (`motor_temp`, `vibration`, `coolant_flow`, `load`, `fan_noise`) alongside discrete `alarm` and `maintenance` logs. Point out the mid-stream regime change at step `750` and the two labeled overload episodes.
2. **0:30–1:10 — Dynamic Causal Graph (`Tab 2: Dynamic Causal Graph`)**
   - Drag the **Time Window Version** slider from Version 1 (pre-shift) across Version 6 (`drift_detected`, steps `750..1099`) to Version 10 (post-shift).
   - Highlight the live graph diff: `coolant_flow -> motor_temp` disappears (heat exchanger fouled) while `load -> vibration` appears (highlighted in amber). Note `fan_noise` is a pure sink with zero outgoing causal edges.
3. **1:10–1:50 — What-If Counterfactuals (`Tab 3: What-If Simulator`)**
   - Select **Pre-Shift Thermal Overload (step 498)**. Slide `fan_noise` down `-30%`: failure probability stays flat (`0.0 pp` drop). Reset and slide `coolant_flow` up `+15%`: watch the per-step hazard curve and downstream `motor_temp` plunge.
   - Switch sidebar scenario to **Post-Shift Overload (step 1302)** and show `coolant_flow +20%` no longer helps, whereas `load -20%` slashes both `vibration` and failure risk.
4. **1:50–2:30 — Minimal Fix & Why Correlation Fails (`Tab 4: Recommendations` & `Tab 5: Explanation & Confidence`)**
   - Show the ranked table and headline recommendation (*smallest relative % change* to drop failure probability below 15%), contrasted directly against the **Correlation Baseline Trap** (`fan_noise`).
   - Open Tab 5 to show the plain-language explanation: causal pathways, `ambient_temp` backdoor adjustment (`+0.061` -> `-0.789`), bootstrap edge stability, and the 90% confidence interval histogram.
5. **2:30–3:00 — Ground-Truth Validation (`Tab 6: Validation vs Ground Truth`)**
   - Show live Precision/Recall/F1/SHD vs the known SCM (PCMCI vs Granger) and the side-by-side table comparing CausalTwin's estimated `do()` probabilities against the exact Oracle SCM.

---

## Limitations

- **Simulated data with known ground truth**: All datasets (`data/timeseries.csv`, `data/events.csv`), causal discovery benchmarks, counterfactual comparisons, and calibration metrics in this repository are evaluated on **synthetic data generated by a known 10-variable ground-truth Structural Causal Model (`sim/scm.py`)**, rather than live industrial sensor telemetry.
- **Causal assumptions**: Real-world deployment would require verifying causal sufficiency (no unmeasured confounders beyond the modeled variables), checking sensor alignment/stationarity within discovery windows, and validating discovered edges with domain engineers.
- **Action range & interval calibration**: Interventions are bounded to `±40%` of the current operating value (`max_pct_change = 40.0`), so severe overload states can report *"Limited by the allowed range (+/-40%)"* when the 90% upper confidence bound remains above the target risk. The 90% bootstrap intervals combine structural + parameter resampling with a conformal calibration factor (`2.0x`) fitted on an independent simulation seed (`seed=999`).
