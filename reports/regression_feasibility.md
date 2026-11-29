# MetroGuard AI — Remaining Useful Life (RUL) Regression Feasibility Report

## 1. Executive Conclusion
**Remaining Useful Life (RUL) regression on the UCI MetroPT-3 dataset is NOT scientifically defensible for production deployment.** While we fixed the corrupted RUL target calculation (`RUL_hours_corrected` + `RUL_is_censored`) for rigorous academic evaluation, both theoretical survival constraints and empirical validation experiments (`notebooks/07_regression_feasibility.ipynb`) show negative out-of-sample $R^2$ and >230-hour errors.

---

## 2. Audit of Original `RUL_hours` Defect
In `metroguard_ai/MetroGuard_AI_Person1_Output/cleaned_dataset.csv` (preserved untouched for audit), the original `RUL_hours` column suffered from two fatal errors:
1. **Boundary Bug (`prev_start` instead of `prev_end`):** Each failure interval overlapped the next countdown window, assigning `983.52–1,007.50 hours` during active Failure #1, `148.00–154.50 hours` during active Failure #2, and `912.17–964.50 hours` during active Failure #3 instead of `0.0`.
2. **Right-Censoring Conflation:** All `344,233` normal post-Failure #4 observations (`2020-07-15 19:00:10` to `2020-09-01 03:59:50`, `22.69%` of the dataset) were initialized to `0.0`, making healthy post-maintenance operation indistinguishable from active failure.

`RUL_hours_corrected` resolves both issues (`0.0` during active failure; `NaN` with `RUL_is_censored = 1` after Failure #4).

---

## 3. Structural Obstacles Preventing Reliable RUL Regression

| Cycle | Interval Start | Failure Start | Rows in Cycle | Wall-Clock Duration (h) | Active Motor Operating Time (h) |
|---|---|---|---|---|---|
| Cycle 1 -> Failure #1 | `2020-02-01 00:00:00` (left-truncated) | `2020-04-18 00:00:00` | 562,564 | 1,848.00 | 573.75 |
| Cycle 2 -> Failure #2 | `2020-04-18 23:59:00` | `2020-05-29 23:30:00` | 269,519 | 983.52 | 317.62 |
| Cycle 3 -> Failure #3 | `2020-05-30 06:00:00` | `2020-06-05 10:00:00` | 47,710 | 148.00 | 56.26 |
| Cycle 4 -> Failure #4 | `2020-06-07 14:30:00` | `2020-07-15 14:30:00` | 262,968 | 912.00 | 412.40 |

1. **Sample Size ($N = 4$ Episodes):** Only 4 failure events exist on a single train APU; Cycle 1 is left-truncated and post-Failure #4 (`344,233` rows) is right-censored.
2. **12x Cycle-Length Variance:** Time-to-failure varies from `148.0 h` (`56.3` motor operating hours) in Cycle 3 to `1,848.0 h` (`573.8` motor hours) in Cycle 1.
3. **Lack of Long-Horizon Monotonic Degradation:** Air leaks and valve faults manifest acutely near failure onset rather than degrading linearly over 1,000+ hours of normal intermittent passenger duty.

---

## 4. Empirical Feasibility Benchmark (Train Cycles 1–2 -> Validate Cycle 3)
Executed in `notebooks/07_regression_feasibility.ipynb` on uncensored rows:

| Model | Validation MAE (hours) | Validation RMSE (hours) | Validation $R^2$ | Mean Predicted (h) | Mean Actual (h) |
|---|---|---|---|---|---|
| Mean Baseline | 348.13 | 428.48 | -1.4397 | 762.21 | 433.06 |
| Ridge Regression (`StandardScaler`) | 234.96 | 280.73 | -0.0473 | 452.54 | 433.06 |
| LightGBM Regressor | 254.17 | 310.75 | -0.2832 | 318.66 | 433.06 |

All models produce **negative $R^2$** and `235–348 hours` of MAE on a `148-hour` failure cycle.

---

## 5. Recommendation
Do **not** deploy a continuous RUL regressor. Use **instantaneous failure detection + anomaly scoring + short-horizon early-warning feasibility** as the primary predictive maintenance outputs, and document RUL regression as scientifically infeasible on MetroPT-3 without multi-unit run-to-failure fleet histories (e.g., C-MAPSS-style fleets).
