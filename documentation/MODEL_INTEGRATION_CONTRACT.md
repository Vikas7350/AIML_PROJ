# MetroGuard AI — Model Integration Readiness Audit & FastAPI Contract

**Audit Date:** 2026-11-26  
**Scope:** Pre-Stage-3 inspection of all exported artifacts in `models/` and unsupervised notebooks (`05_clustering_pca.ipynb`, `06_anomaly_detection.ipynb`). No existing project files were modified.

---

## 1. Exported Artifact Inventory (`models/`)

| File | Size | Purpose |
|---|---|---|
| `models/metroguard_xgb_model.joblib` | 282,248 bytes | Primary failure-state binary classifier (`XGBClassifier`) |
| `models/metroguard_rul_regressor.joblib` | 5,585 bytes | Advisory short-horizon RUL regressor (`DecisionTreeRegressor`) |
| `models/standard_preprocessor.joblib` | 4,189 bytes | `ColumnTransformer` (`StandardScaler` + binary `passthrough`) fitted on `train` (used by linear/clustering/anomaly workflows; **not** used by `XGBClassifier` or `DecisionTreeRegressor`) |
| `models/rul_preprocessor.joblib` | 4,189 bytes | `ColumnTransformer` (`StandardScaler` + binary `passthrough`) fitted on RUL `Cycles 1–2` (used by `LinearRegression` RUL baseline; **not** used by `DecisionTreeRegressor`) |
| `models/model_metadata.json` | 4,292 bytes | Classifier metadata, feature order, threshold (`0.008338`), evaluation metrics, dependency versions |
| `models/rul_metadata.json` | 1,738 bytes | Regressor metadata, feature order, RUL cap (`12.0` h), evaluation metrics, dependency versions |
| `models/feature_definitions.json` | 2,453 bytes | Canonical 30-feature schema, raw sensor lists, excluded calendar columns, gap threshold (`60.0` s) |
| `models/training_config.json` | 409 bytes | Exact `XGBClassifier` hyperparameters and training configuration |

---

## 2. Model Specifications (Items 1–12)

### 2.1 Classification Model & Regression Model Comparison

| Audit Item | Failure Classifier (`metroguard_xgb_model.joblib`) | RUL Regressor (`metroguard_rul_regressor.joblib`) |
|---|---|---|
| **1. Exact Model Class & Library Version** | `xgboost.sklearn.XGBClassifier` (`xgboost==3.2.0`) | `sklearn.tree._classes.DecisionTreeRegressor` (`scikit-learn==1.7.2`) |
| **2. Exact Input Feature Names & Ordering** | Identical 30-feature list in `model_metadata.json["input_feature_names"]` == `clf.feature_names_in_` (listed in Section 2.2) | Identical 30-feature list in `rul_metadata.json["input_feature_names"]` == `reg.feature_names_in_` (listed in Section 2.2) |
| **3. Number of Expected Features** | `30` (`n_features_in_ == 30`) | `30` (`n_features_in_ == 30`) |
| **4. Expected Raw Sensor Inputs (15)** | 7 analogue (`TP2`, `TP3`, `H1`, `DV_pressure`, `Reservoirs`, `Oil_temperature`, `Motor_current`) + 8 digital (`COMP`, `DV_eletric`, `Towers`, `MPG`, `LPS`, `Pressure_switch`, `Oil_level`, `Caudal_impulses`) + `timestamp` for ordering/gap detection | Same 15 raw sensors + `timestamp` |
| **5. Required Rolling & Lag Features (15 total engineered)** | 4 instantaneous (`pressure_diff_TP3_Reservoirs`, `pressure_ratio_TP2_TP3`, `motor_power_proxy`, `motor_active`), 3 lags/diffs (`temp_change_1min`, `TP2_lag_1`, `Motor_current_lag_1`), 5 1-min rolling (`TP2_rolling_mean_1min`, `TP2_rolling_std_1min`, `Motor_current_rolling_mean_1min`, `Motor_current_rolling_std_1min`, `Oil_temp_rolling_mean_1min`), 3 5-min rolling (`TP2_rolling_mean_5min`, `Oil_temp_rolling_mean_5min`, `motor_duty_5min`) | Identical 15 engineered sensor features |
| **6. Historical Window Length & Sampling Interval** | Nominal **10-second** sampling interval (`~8–13 s` jitter). Longest window is **5 minutes = 30 consecutive observations** (`rolling(30)`), split at telemetry gaps `> 60.0 s`. | Identical: **5 minutes (30 consecutive ~10s samples)**, gap-reset at `dt > 60.0 s`. |
| **7. Exact Preprocessing Steps** | Compute 15 causal gap-aware features (`src/features.py:compute_gap_aware_features`) on unscaled values in exact 30-column order. **No feature scaling** is applied before `XGBClassifier`. Calendar features (`dayofweek`, `hour_sin`, `hour_cos`) are excluded. | Compute identical 15 causal gap-aware features in exact 30-column order. **No feature scaling** is applied before `DecisionTreeRegressor`. |
| **8. Single Observation vs. Sequence/Window** | Model `predict_proba` takes a **single 30-feature row (`1 × 30`)**, **but** computing accurate 1-min and 5-min rolling/lag features requires a **trailing 30-row (~5-min) raw sensor sequence** (stateless single-row raw requests fall back to `lag_1 = current`, `std = 0`, `diff = 0`, `rolling_mean = current`, which degrades accuracy). | Model `predict` takes a **single 30-feature row (`1 × 30`)**, likewise requiring a **trailing 30-row (~5-min) raw sensor sequence** for exact rolling/lag feature computation. |
| **9. Target Definition & Output Interpretation** | Target: `failure` (`1` during documented air-leak stress intervals, `0` normal). Output: `predict_proba(X)[:, 1]` = calibrated/ranked probability score in `[0, 1]` of active air-leak state; `1` if `prob >= 0.008338` else `0`. | Target: `RUL_capped_12h = min(RUL_hours_corrected, 12.0)` (censored post-Failure #4 excluded). Output: advisory remaining hours in `[0.0, 12.0]` within the 12-hour degradation horizon (`0.0` = active failure, `12.0` = healthy plateau). |
| **10. Prediction Threshold** | **`0.008337954059243202`** (`~0.008338`, selected strictly on Validation Failure #3 to maximize Val F1). Optional deployment 6-step (1-min) persistence filter reduces test false-alarm episodes from `172` to `70` while preserving `100%` recall. | N/A (continuous regression). |
| **11. RUL Cap & Units** | N/A | **Cap:** `12.0` **hours** (`rul_cap_hours: 12.0`). |
| **12. Output Range Constraint `[0, 12]` h** | N/A | Leaf values in `tree_.value` span **`[0.005758, 12.0]`** (inherently bounded in `[0, 12]`), and inference applies `np.clip(pred, 0.0, 12.0)` defensively. |

### 2.2 Exact Canonical 30-Feature Ordering
```json
[
  "TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current",
  "COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses",
  "pressure_diff_TP3_Reservoirs", "pressure_ratio_TP2_TP3", "motor_power_proxy", "temp_change_1min", "motor_active",
  "TP2_rolling_mean_1min", "TP2_rolling_std_1min", "Motor_current_rolling_mean_1min",
  "Motor_current_rolling_std_1min", "Oil_temp_rolling_mean_1min", "TP2_lag_1", "Motor_current_lag_1",
  "TP2_rolling_mean_5min", "Oil_temp_rolling_mean_5min", "motor_duty_5min"
]
```

---

## 3. Verified Real Example Inputs, Outputs & Notebook Parity (Items 13–15)

### Fresh-Process Load & Notebook Parity Verification
- Loaded `models/metroguard_xgb_model.joblib`, `models/metroguard_rul_regressor.joblib`, `models/model_metadata.json`, and `models/rul_metadata.json` in an isolated Python subprocess (`python3.10`, `xgboost==3.2.0`, `scikit-learn==1.7.2`).
- **Notebook 08 Parity (`verify_sample.parquet`, `n=1000`):** `max_abs_diff = 0.0`
- **Notebook 09 Parity (`verify_rul_sample.parquet`, `n=1000`):** `max_abs_diff = 0.0`

### Real Test-Set Observations (`data/processed/metroguard_processed.parquet`)
1. **Normal Operation Sample (`2020-07-12 06:58:15`, `actual failure = 0`, `actual RUL_hours_corrected = 79.53 h`, `capped = 12.0 h`):**
   - Key raw sensors: `TP2=-0.014, TP3=9.878, H1=9.868, DV_pressure=-0.018, Reservoirs=9.88, Oil_temperature=72.5, Motor_current=3.81, COMP=1.0, DV_eletric=0.0, Towers=1.0, MPG=1.0, LPS=0.0, Pressure_switch=1.0, Oil_level=1.0, Caudal_impulses=1.0`
   - Classifier output: `failure_probability = 0.000071` (`< 0.008338` -> **`failure_prediction = 0`**)
   - Regressor output: `raw_rul = 11.8454 h`, `clipped_rul = 11.8454 h`
2. **Active Failure #4 Sample (`2020-07-15 16:44:00`, `actual failure = 1`, `actual RUL_hours_corrected = 0.0 h`):**
   - Key raw sensors: `TP2=8.514, TP3=8.114, H1=-0.004, DV_pressure=-0.006, Reservoirs=8.114, Oil_temperature=85.45, Motor_current=5.4775, COMP=0.0, DV_eletric=1.0, Towers=0.0, MPG=0.0, LPS=0.0, Pressure_switch=1.0, Oil_level=1.0, Caudal_impulses=1.0`
   - Classifier output: `failure_probability = 0.350476` (`>= 0.008338` -> **`failure_prediction = 1`**)
   - Regressor output: `raw_rul = 11.9825 h`, `clipped_rul = 11.9825 h` *(reflecting Failure #4's low `DV_pressure` covariate shift documented in `reports/regression_evaluation.md`—confirming why the classifier is primary for fault detection and the regressor is advisory).*

---

## 4. Verification of Clustering & Anomaly Detection Implementation

| Component | Notebook & Execution Status | Saved Output Artifacts | Observed Evaluation Outputs |
|---|---|---|---|
| **PCA & Feature Selection** | `notebooks/05_clustering_pca.ipynb`: **6/6 code cells executed, 0 errors** | `reports/figures/05_pca_analysis.png`, `reports/figures/05_feature_selection.png` | Train-fitted PCA: `9` PCs = `90%` variance, `12` PCs = `95%` variance; Mutual Info, RFE top-10, RF & LightGBM importance computed on `train` only. |
| **K-Means & Hierarchical Clustering** | `notebooks/05_clustering_pca.ipynb`: **6/6 code cells executed, 0 errors** | `reports/figures/05_clustering_pca.png` | Best `k=2`: **K-Means Silhouette = `0.6004`** (`15k` subset); **Ward Hierarchical Silhouette = `0.6048`** (`3k` subset). Cluster 0 (`n=10,563`, `0.23%` failure rate) vs Cluster 1 (`n=4,437`, `67.07%` failure rate). *(No `.joblib` clustering artifact exported; offline analytical component.)* |
| **Isolation Forest Anomaly Detection** | `notebooks/06_anomaly_detection.ipynb`: **4/4 code cells executed, 0 errors** | `reports/figures/06_anomaly_detection.png` | Fitted on `854,338` normal `train` rows (`9.08 s`): **Val (`Failure #3`) `ROC-AUC = 0.8388`, `PR-AUC = 0.1495`**; **Test (`Failure #4`) `ROC-AUC = 0.9537`, `PR-AUC = 0.0581`** (`Recall = 97.35%`, `FPR = 12.99%` at default threshold `0.0`). *(No `.joblib` Isolation Forest artifact exported; offline analytical component unless explicitly exported in Stage 3.)* |

---

## 5. Exact FastAPI JSON Input/Output Contract

### 5.1 `GET /health`
```json
{
  "status": "ok",
  "models_loaded": {
    "classifier": true,
    "regressor": true
  },
  "classifier_version": "metroguard_xgb_v2",
  "regressor_version": "metroguard_rul_decisiontreeregressor_v1"
}
```

### 5.2 `GET /model-info`
Returns summary metadata directly from `models/model_metadata.json`, `models/rul_metadata.json`, and `models/feature_definitions.json`.

### 5.3 `POST /predict` (Pre-Engineered 30-Feature Single Observation)
Use when caller/replay client provides all 30 features (or when streaming service maintains the 5-minute buffer):
- **Request JSON:**
```json
{
  "timestamp": "2020-07-15T16:44:00",
  "features": {
    "TP2": 8.514, "TP3": 8.114, "H1": -0.004, "DV_pressure": -0.006,
    "Reservoirs": 8.114, "Oil_temperature": 85.45, "Motor_current": 5.4775,
    "COMP": 0.0, "DV_eletric": 1.0, "Towers": 0.0, "MPG": 0.0,
    "LPS": 0.0, "Pressure_switch": 1.0, "Oil_level": 1.0, "Caudal_impulses": 1.0,
    "pressure_diff_TP3_Reservoirs": 0.0, "pressure_ratio_TP2_TP3": 1.0365,
    "motor_power_proxy": 46.6354, "temp_change_1min": 0.075, "motor_active": 1.0,
    "TP2_rolling_mean_1min": 8.5577, "TP2_rolling_std_1min": 0.0887,
    "Motor_current_rolling_mean_1min": 5.5267, "Motor_current_rolling_std_1min": 0.0519,
    "Oil_temp_rolling_mean_1min": 85.4167, "TP2_lag_1": 8.512, "Motor_current_lag_1": 5.6125,
    "TP2_rolling_mean_5min": 8.6181, "Oil_temp_rolling_mean_5min": 85.2558, "motor_duty_5min": 1.0
  }
}
```
- **Response JSON:**
```json
{
  "timestamp": "2020-07-15T16:44:00",
  "classification": {
    "failure_probability": 0.350476,
    "threshold": 0.008338,
    "predicted_failure": 1,
    "status": "FAILURE_ALERT"
  },
  "regression": {
    "predicted_rul_hours": 11.9825,
    "rul_cap_hours": 12.0,
    "advisory_note": "Bounded 0-12h PHM advisory indicator; primary fault decision uses classifier."
  }
}
```

### 5.4 `POST /predict/sequence` (Raw Sensor Window -> Causal Feature Engineering + Latest/Sequence Inference)
Recommended for live sensor telemetry clients that only emit the **15 raw sensors + `timestamp`**:
- **Request JSON:**
```json
{
  "observations": [
    {
      "timestamp": "2020-07-15T16:39:10",
      "TP2": 8.60, "TP3": 8.15, "H1": -0.004, "DV_pressure": -0.006,
      "Reservoirs": 8.15, "Oil_temperature": 85.10, "Motor_current": 5.50,
      "COMP": 0.0, "DV_eletric": 1.0, "Towers": 0.0, "MPG": 0.0,
      "LPS": 0.0, "Pressure_switch": 1.0, "Oil_level": 1.0, "Caudal_impulses": 1.0
    }
  ],
  "return_all_steps": false,
  "persistence_steps": 6
}
```
- **Server Processing:** Sorts `observations` chronologically by `timestamp`, runs `src.features.compute_gap_aware_features` (splitting at `dt > 60s`), evaluates `metroguard_xgb_model.joblib` and `np.clip(rul_model.predict(...), 0.0, 12.0)` on the latest observation (or all steps if `return_all_steps=true`), and computes optional persistence flag (`consecutive_alerts >= persistence_steps`).
- **Response JSON:**
```json
{
  "latest": {
    "timestamp": "2020-07-15T16:44:00",
    "window_length": 30,
    "failure_probability": 0.350476,
    "threshold": 0.008338,
    "predicted_failure": 1,
    "persistent_alert": true,
    "predicted_rul_hours": 11.9825,
    "rul_cap_hours": 12.0
  },
  "steps": null
}
```

### 5.5 `POST /predict/batch`
Accepts `{ "records": [ <30-feature objects> ] }` (up to e.g. `10,000` rows per request) for vectorized batch inference returning `{ "count": N, "predictions": [ ... ] }`.
