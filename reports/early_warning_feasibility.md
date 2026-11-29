# MetroGuard AI — Early-Warning Horizon Feasibility Report (`Failure_Upcoming`)

## 1. Objective & Target Definition
Unlike the primary `failure` label (which equals `1` *during* an active air leak), the **early-warning experiment** defines a separate future target `Failure_Upcoming_<H>m` equal to `1` strictly in the $H \in \{15, 30, 60\}$ minutes **before** each documented failure start timestamp.

To ensure zero target contamination:
- All active failure rows (`failure == 1`) are **excluded** (`ew_valid_mask == False`).
- A **2-hour post-failure recovery window** following each failure end timestamp is **excluded**, preventing post-repair transients from polluting negative labels.
- Features use strictly causal telemetry available at prediction time (`MODEL_FEATURE_COLS`, calendar features removed, no gap bridging `> 60s`).

---

## 2. Empirical Results (`notebooks/04_classification_experiments.ipynb`)
Evaluated on strictly pre-failure / normal telemetry (`train`: pre-F1 & pre-F2; `val`: pre-F3; `test`: pre-F4):

| Horizon (min) | Model | Train Positives | Val Positives | Test Positives | Val PR-AUC | Val ROC-AUC | Test PR-AUC | Test ROC-AUC | Test Precision | Test Recall | Test F1 | Test FP | Test TP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 15 | LogisticRegression | 165 | 91 | 90 | 0.0786 | 0.9122 | 0.0002 | 0.4403 | 0.0000 | 0.0000 | 0.0000 | 650 | 0 |
| 15 | LightGBM_Reg | 165 | 91 | 90 | 0.0146 | 0.4375 | 0.0012 | 0.7188 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| 30 | LogisticRegression | 331 | 182 | 181 | 0.0359 | 0.6280 | 0.0004 | 0.4101 | 0.0000 | 0.0000 | 0.0000 | 167 | 0 |
| 30 | LightGBM_Reg | 331 | 182 | 181 | 0.0008 | 0.4953 | 0.0004 | 0.1428 | 0.0005 | 0.0552 | 0.0010 | 20,463 | 10 |
| 60 | LogisticRegression | 661 | 363 | 363 | 0.0088 | 0.5213 | 0.0025 | 0.5861 | 0.0206 | 0.0248 | 0.0225 | 427 | 9 |
| 60 | LightGBM_Reg | 661 | 363 | 363 | 0.0016 | 0.5666 | 0.0011 | 0.5691 | 0.0003 | 0.0882 | 0.0006 | 111,203 | 32 |

---

## 3. Scientific Assessment
**Early-warning horizon prediction on MetroPT-3 is strictly exploratory and NOT reliable for production alerting.**

### Key Limitations
1. **Extreme Independent-Event Scarcity:** While `train` has `165–661` positive rows, those rows come from **only 2 independent pre-failure trajectories** (F1 and F2), validated on **1** trajectory (F3) and tested on **1** trajectory (F4). Adjacent 10-second rows within a single pre-failure window are heavily autocorrelated, so effective statistical sample size is $N_{\text{events}} = 2 / 1 / 1$.
2. **Ultra-Low Prevalence (`0.02%–0.10%`):** With only `90–363` positive observations out of `365,000+` test observations, models tuned on F3 suffer extreme false-positive rates (`up to 111,203 FP`) or miss F4 completely (`0 TP`).
3. **Failure-Mode & Seasonal Shift:** Failure #4 occurs in warmer July conditions with distinct `DV_pressure` behavior compared to Failures #1–#3, breaking fixed pre-onset thresholds.
4. **Why Member 2's Earlier Lead-Time Claim Was Misleading:** Member 2 previously claimed "60-minute early warning" on Failure #4 using `temp_model`, but that was simply counting false alarms inside `[t_start - 60m, t_start)` while ignoring `29,123` identical false alarms across the rest of the test set (`Test PR-AUC = 0.0333`).

---

## 4. Recommendation
Retain `Failure_Upcoming` strictly as an **exploratory research finding** in academic reporting. Do **not** market or deploy MetroGuard AI as a calibrated 15/30/60-minute pre-failure predictor; deploy it as a **real-time failure-state detector + unsupervised anomaly monitor**.
