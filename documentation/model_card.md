# Model Card — MetroGuard AI (`metroguard_xgb_v2`)

## 1. Model Overview
- **Model Name:** `metroguard_xgb_v2`
- **Algorithm:** `XGBClassifier` (`xgboost==3.2.0`, `tree_method="hist"`, `n_estimators=200`, `max_depth=4`, `learning_rate=0.05`, `reg_lambda=25.0`, `min_child_weight=50`, `subsample=0.8`, `colsample_bytree=0.8`, `scale_pos_weight=77.547`, `random_state=42`)
- **Model Artifact:** `models/metroguard_xgb_model.joblib`
- **Auxiliary Preprocessor:** `models/standard_preprocessor.joblib` (`StandardScaler` + binary `passthrough`, used for linear/distance/PCA/clustering/anomaly consumers; `XGBClassifier` operates directly on unscaled `MODEL_FEATURE_COLS`)
- **Task:** Real-time binary failure-state detection (`failure = 1` during active air-leak stress vs `0` normal operation) for railway Air Production Unit (APU) compressors.
- **Operating Threshold:** `0.008338` (selected strictly on the chronological validation split `Failure #3` to maximize validation F1 score; test set untouched during tuning/selection).

---

## 2. Intended Use & Scope
- **Intended Use:** Condition-based monitoring and fault-state alerting on operational metro train air compressors using 15 raw telemetry channels and 15 causal physical/temporal engineered features (`30` total inputs).
- **Out-of-Scope / Prohibited Uses:**
  - **Companion RUL Regression Model:** Continuous unbounded RUL regression (`0–1,848 h`) is unreliable (`R² < -45`), so a separate bounded regression model (`models/metroguard_rul_regressor.joblib`, `DecisionTreeRegressor` on `RUL_capped_12h`, `models/rul_metadata.json`) is exported as an advisory 0–12 h RUL companion (`reports/regression_evaluation.md`).
  - **Not a Long-Horizon Early-Warning Oracle:** Short-horizon `Failure_Upcoming` (15/30/60 min) achieved `test_pr_auc <= 0.0025` (`reports/early_warning_feasibility.md`).
  - **Not Autonomous Safety Shutdown:** Alerts must trigger depot inspection/maintenance workflows alongside physical safety interlocks (`LPS`, pressure relief valves).

---

## 3. Training & Evaluation Data
- **Source:** Official UCI MetroPT-3 Air Compressor Dataset (`1,516,948` 10-second-subsampled rows, Feb 1 – Sep 1, 2020; `332` continuous operational segments with gaps `<= 60s`).
- **Chronological Partitioning (Zero Overlap, Gap-Aware Features):**
  - **Training (`train`):** `865,355` rows (`2020-02-01` – `2020-06-01`), `11,017` failure rows (`1.273%`), covering Failures #1 & #2.
  - **Validation (`val`):** `284,645` rows (`2020-06-02` – `2020-07-12`), `17,315` failure rows (`6.083%`), covering pre-Failure #3, Failure #3, and recovery.
  - **Test (`test`):** `366,948` rows (`2020-07-12` – `2020-09-01`), `1,622` failure rows (`0.442%`), covering Failure #4 (`2020-07-15 14:30` – `19:00`).
- **Leakage Controls (`reports/data_leakage_audit.md`):** Calendar features (`dayofweek`, `hour_sin`, `hour_cos`) removed; rolling/lag features strictly bounded within `(split, segment_id)` without crossing `> 60s` gaps or split cutoffs.

---

## 4. Performance Metrics (`reports/final_evaluation.json`)

| Evaluation Split / Mode | Prevalence | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Specificity | FPR | FNR | Confusion Matrix (TN / FP / FN / TP) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Validation (Failure #3)** | 6.083% | 0.9912 | 0.9235 | 0.9328 | 0.9281 | 0.9968 | 0.9434 | 0.9950 | 0.0050 | 0.0672 | 265,992 / 1,338 / 1,163 / 16,152 |
| **Test Baseline (`DummyMostFreq`)** | 0.442% | 0.9956 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0044 | 1.0000 | 0.0000 | 1.0000 | 365,326 / 0 / 1,622 / 0 |
| **Test Untouched (Failure #4, Raw)** | 0.442% | 0.9895 | 0.2957 | **1.0000** | 0.4565 | **0.9971** | **0.3978** | 0.9894 | 0.0106 | 0.0000 | 361,463 / 3,863 / 0 / 1,622 |
| **Test Untouched (6-Step = 1-min Persistence)** | 0.442% | 0.9908 | **0.3255** | **1.0000** | **0.4911** | 0.9954 | — | 0.9908 | 0.0092 | 0.0000 | 361,965 / 3,361 / 0 / 1,622 |

- **Episode-Level Alert Burden on 50.9-Day Test Window:** Detects **1 / 1** failure event (`100%` event recall) with `172` raw false-alarm episodes (`3.38/day`), reduced by **59%** to `70` episodes (`1.38/day`) under a 1-minute (6-consecutive-sample) persistence filter without losing any recall.

---

## 5. Limitations, Covariate Shift & Ethical / Operational Considerations
1. **Small Independent Event Count ($N=4$):** Only 4 failure episodes exist on a single train unit; generalization to unseen failure modes (e.g., non-air-leak mechanical seizures) or different train fleets requires ongoing monitoring and domain adaptation.
2. **Seasonal & Regime Shift:** July–August test data exhibits higher ambient/oil temperatures and frequent `Oil_level == 0` flags compared to February–June training data.
3. **Human-in-the-Loop Reliability:** With ~29.6%–32.6% row precision at `0.44%` test prevalence, false alarms occur (~1.4–3.4 episodes/day depending on persistence). Maintenance dispatch must treat alerts as decision-support signals paired with persistence checks and physical inspection—never automated braking/service interruption.
