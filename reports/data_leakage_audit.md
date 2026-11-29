# MetroGuard AI — Data Leakage & Preprocessing Audit Report

## 1. Executive Summary
A line-by-line audit of the original preprocessing (`metroguard_ai/MetroGuard_AI_Person1_Data_Preprocessing.ipynb`) and training (`MetroGuard_AI_Model_Training_ipynb.ipynb`) pipelines uncovered five leakage or target-integrity issues that caused severe generalization failure on Test Failure #4. All issues have been resolved in `src/features.py` and `notebooks/03_improved_preprocessing.ipynb` without modifying any original files.

---

## 2. Findings & Resolutions

| # | Leakage / Defect Category | Original Behavior | Impact Observed | Stage 2 Fix |
|---|---|---|---|---|
| **1** | **Calendar Feature Memorization** (`dayofweek`, `hour_sin`, `hour_cos`) | Included in `X_train.csv` and `X_test.csv`. Failures #1–#3 occurred predominantly on weekend/specific hours (`dayofweek` scaled `0.50`), whereas Failure #4 occurred on Wednesday (`-0.25`). | `lgb_model` assigned 4.61% gain to calendar features and achieved **0.00% Test Recall** (`0/1,622` failures detected). | **Removed** `dayofweek`, `hour_sin`, `hour_cos` from `MODEL_FEATURE_COLS` (30 sensor/physical features used instead). |
| **2** | **Cross-Gap Rolling & Lag Bridging** | `df.rolling(6)` and `df.diff(6)` computed across the entire unsorted/unsegmented timeline despite `331` telemetry gaps `> 60s` (`160` gaps `> 1h`, max `48h`). | Rolling means/stds and 1-minute temperature derivatives averaged pre-shutdown and post-startup states across multi-day depot stops. | Telemetry is partitioned into **332 continuous operational segments** (`dt <= 60s`); all rolling, diff, and lag features are computed strictly inside `(split, segment_id)`. |
| **3** | **Train/Test Rolling Boundary Crossing** | Rolling and lag features were computed on the combined dataframe *before* slicing at index `1,150,000`. | First 6 rows of `X_test` consumed trailing observations from `X_train`. | Features are grouped by `(split_id, segment_id)` **after** chronological split assignment (`train`, `val`, `test`). |
| **4** | **Validation-to-Scaler Leakage & Split Boundary** | Original `RobustScaler` in `preprocessing_pipeline.joblib` was fitted on `0..1,149,999` (which included `X_val` and Failure #3). Furthermore, Member 2 split `X_val` at index `890,810`—the exact first row of Failure #3. | Validation statistics leaked into `X_tr` scaling; `X_val` contained zero pre-failure context before Failure #3. | Chronological `val` starts at `2020-06-02 00:00:00` (3.4 days before Failure #3); all scalers, PCA, mutual information, RFE, and tuning pipelines fit **strictly on `train`** (`0..865,354`). |
| **5** | **Corrupted `RUL_hours` Target** | Used `prev_start` instead of `prev_end`, and assigned `0.0` to all `345,861` right-censored rows after Failure #4. | Active Failures #1–#3 received `RUL_hours` of `148–1,007.5 h`, while post-Failure #4 normal operation received `0.0`. | Original column preserved as `RUL_hours_original_audit`; `RUL_hours_corrected` fixes boundaries and marks post-Failure #4 rows as `NaN` (`RUL_is_censored = 1`). |

---

## 3. Causal Feature Verification
Every feature in `MODEL_FEATURE_COLS` (30 features: 7 raw analogue, 8 raw digital, 15 causal physical/rolling/lag features) uses **only** measurements at time $t$ or earlier within the same continuous operational segment:
- Instantaneous physical features: `pressure_diff_TP3_Reservoirs`, `pressure_ratio_TP2_TP3`, `motor_power_proxy`, `motor_active`.
- Causal segment-bounded lags/diffs: `TP2_lag_1`, `Motor_current_lag_1`, `temp_change_1min` (filled with current value / `0.0` at segment start—never `bfill`!).
- Causal segment-bounded 1-min (`window=6`) and 5-min (`window=30`) rolling features: `TP2_rolling_mean_1min`, `TP2_rolling_std_1min`, `Motor_current_rolling_mean_1min`, `Motor_current_rolling_std_1min`, `Oil_temp_rolling_mean_1min`, `TP2_rolling_mean_5min`, `Oil_temp_rolling_mean_5min`, `motor_duty_5min`.

No future-peeking features (`center=True`, negative shifts, or full-dataset statistics) exist anywhere in the corrected pipeline.
