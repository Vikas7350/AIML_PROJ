# MetroGuard AI — RUL Target Methodology (`RUL_hours` Audit, Correction & Bounded Formulation)

## 1. Purpose
This document specifies the exact methodology used to construct Remaining Useful Life (RUL) labels from the UCI MetroPT-3 air compressor dataset without fabricating targets, violating temporal causality, or mislabeling right-censored observations.

---

## 2. Audit of Original Corrupted `RUL_hours` Target
In `metroguard_ai/MetroGuard_AI_Person1_Output/cleaned_dataset.csv` (preserved untouched for auditability), Person 1 generated `RUL_hours` via:
```python
prev_start = failure_starts[f_idx - 1] if f_idx > 0 else df_raw["timestamp"].iloc[0]
mask = (ts_series <= f_start) & (ts_series >= prev_start)
```
This introduced two critical errors:
1. **Overlapping Interval Overwrite (`prev_start` instead of `prev_end`):** During an active failure interval `[f_start, f_end]`, the next iteration (`f_idx + 1`) overwrote the RUL countdown starting from `prev_start`. Consequently:
   - Active Failure #1 (`2020-04-18`) received `983.52–1,007.50` hours instead of `0.0`.
   - Active Failure #2 (`2020-05-29..30`) received `148.00–154.50` hours instead of `0.0`.
   - Active Failure #3 (`2020-06-05..07`) received `912.17–964.50` hours instead of `0.0`.
2. **Right-Censoring Conflation:** All `344,233` normal observations recorded after Failure #4 ended (`2020-07-15 19:00:10` to `2020-09-01 03:59:50`, `22.69%` of the dataset) defaulted to `0.0` in `np.zeros(...)`, falsely equating healthy post-repair operation with imminent/active failure.

---

## 3. Corrected Base RUL Target (`RUL_hours_corrected`)
In `src/features.py` (`assign_failure_labels`), we preserve the buggy column as `RUL_hours_original_audit` and construct `RUL_hours_corrected` + `RUL_is_censored`:
- **Active Failure Intervals (`failure == 1`):** `RUL_hours_corrected = 0.0` for all documented failure timestamps (`F1`, `F2`, `F3`, `F4`).
- **Completed Run-to-Failure Cycles (`prev_end < ts < next_start`):** Exact wall-clock hours remaining until the next documented failure start:
  $$\text{RUL}_{\text{corrected}}(t) = \frac{t_{\text{next\_start}} - t}{3600}$$
  - **Cycle 1 (`2020-02-01 00:00:00` to `2020-04-18 23:59:00`):** `562,564` pre-failure + `8,657` failure rows (`max = 1,848.00 h`). *(Note: Cycle 1 is left-truncated because no maintenance log precedes `2020-02-01`.)*
  - **Cycle 2 (`2020-04-18 23:59:01` to `2020-05-30 06:00:00`):** `269,519` pre-failure + `2,360` failure rows (`max = 983.52 h`).
  - **Cycle 3 (`2020-05-30 06:00:01` to `2020-06-07 14:30:00`):** `47,710` pre-failure + `17,315` failure rows (`max = 148.00 h`).
  - **Cycle 4 (`2020-06-07 14:30:01` to `2020-07-15 19:00:00`):** `262,968` pre-failure + `1,622` failure rows (`max = 912.00 h`, `890.70 h` observed after telemetry gap at `2020-06-08 11:48:04`).
- **Right-Censored Post-Failure #4 Data (`ts > 2020-07-15 19:00:00`):** `344,233` observations (`22.69%`) are assigned `RUL_hours_corrected = NaN` and `RUL_is_censored = 1`, and are **strictly excluded** from all supervised RUL training and evaluation.

---

## 4. Cycle-Isolated Chronological Splitting
To prevent intra-cycle temporal leakage (which would occur if `Cycle 3` were split across `train` and `val`), regression splits follow complete failure-cycle boundaries:
- **Train (`Cycles 1–2`):** `843,100` rows (`2020-02-01` – `2020-05-30 05:59:54`)
- **Validation (`Cycle 3`):** `65,025` rows (`2020-05-30 06:00:04` – `2020-06-07 14:19:39`)
- **Test (`Cycle 4`):** `264,590` rows (`2020-06-08 11:48:04` – `2020-07-15 19:00:00`)

---

## 5. Justification for Piecewise-Linear Capped RUL (`RUL_capped_12h`)
Evaluating unbounded `RUL_hours_corrected` (`0–1,848 h`) on `Train (Cycles 1–2) -> Val (Cycle 3)` produces severe negative $R^2$ (`-65.85` for Linear Regression, `-68.83` for Decision Tree; `MAE > 350 h`) because inter-cycle lengths vary 12x (`148 h` vs `1,848 h`) and sensor readings hundreds of hours before failure contain no monotonic degradation signal.

Following standard Prognostics and Health Management (PHM) practice (piecewise-linear RUL capping, as used in NASA C-MAPSS), we evaluate capping horizons $R_{\max} \in \{120, 72, 48, 24, 12\}$ hours strictly on `Train -> Val` (`notebooks/09_rul_regression.ipynb` Cell 5):

| Target Horizon $R_{\max}$ | LinearRegression Val MAE / $R^2$ | DecisionTree(d=6) Val MAE / $R^2$ |
|---|---|---|
| Unbounded (`0–1,848 h`) | `355.74 h` / `-65.8538` | `352.50 h` / `-68.8315` |
| `120 h` | `53.27 h` / `-0.8658` | `50.25 h` / `-0.8611` |
| `72 h` | `26.87 h` / `-0.2493` | `24.76 h` / `-0.2197` |
| `48 h` | `15.44 h` / `-0.0401` | `13.96 h` / `-0.0024` |
| `24 h` | `6.19 h` / `+0.1594` | `5.44 h` / `+0.2078` |
| **`12 h` (`RUL_capped_12h`)** | **`2.68 h` / `+0.2582`** | **`2.25 h` / `+0.3133`** |

**Adopted Formulation:** `RUL_capped_12h = min(RUL_hours_corrected, 12.0)`. This target uses exact documented timestamps (zero synthetic labels), concentrates modeling capacity on the physically observable 12-hour operational shift prior to and during failure, and yields positive out-of-sample explanatory power across all four mandatory regression algorithms on validation.
