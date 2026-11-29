"""Build and execute notebooks/07_regression_feasibility.ipynb."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.nb_runner import build_and_run_notebook, code_cell, md_cell

cells = [
    md_cell(
        """# MetroGuard AI — Stage 2: Remaining Useful Life (RUL) Regression Feasibility Study

**Objective:**
1. Audit the corrupted `RUL_hours` column from Person 1's output and compare it with `RUL_hours_corrected` and `RUL_is_censored`.
2. Never treat the `345,861` right-censored post-Failure #4 observations as `RUL = 0.0`.
3. Investigate empirically and theoretically whether **4 documented failure episodes** in MetroPT-3 can support defensible supervised RUL regression."""
    ),
    code_cell(
        """import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from src.features import FAILURE_WINDOWS, MODEL_FEATURE_COLS

plt.style.use("seaborn-v0_8-whitegrid")
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)"""
    ),
    md_cell("## 1. Inter-Failure Interval & Right-Censoring Analysis"),
    code_cell(
        """df = pd.read_parquet(ROOT / "data" / "processed" / "metroguard_processed.parquet")

# Compute cumulative active operating hours inside continuous segments (dt <= 60s)
dt_active_hrs = np.where((df["dt_seconds"] <= 60.0) & (df["motor_active"] == 1), df["dt_seconds"] / 3600.0, 0.0)
cum_op_hrs = np.cumsum(dt_active_hrs)

starts = [pd.to_datetime(w[1]) for w in FAILURE_WINDOWS]
ends = [pd.to_datetime(w[2]) for w in FAILURE_WINDOWS]

cycle_rows = []
for i, (name, s, e) in enumerate(FAILURE_WINDOWS):
    prev_e = ends[i - 1] if i > 0 else df["timestamp"].iloc[0]
    m_cycle = (df["timestamp"] >= prev_e) & (df["timestamp"] < pd.to_datetime(s))
    wall_hrs = (pd.to_datetime(s) - prev_e).total_seconds() / 3600.0
    op_hrs = float(dt_active_hrs[m_cycle.values].sum())
    cycle_rows.append({
        "cycle_to_event": name,
        "cycle_start": str(prev_e),
        "failure_start": s,
        "rows_in_cycle": int(m_cycle.sum()),
        "wall_clock_hours": round(wall_hrs, 2),
        "motor_operating_hours": round(op_hrs, 2),
    })

censored_count = int(df["RUL_is_censored"].sum())
print(f"Right-censored observations after Failure #4: {censored_count:,} ({censored_count/len(df)*100:.2f}% of dataset)")
display(pd.DataFrame(cycle_rows))"""
    ),
    md_cell(
        """### Structural & Statistical Obstacles Observed
- **Only 4 failure cycles** exist across 7 months, with wildly varying inter-failure wall-clock durations (`1,848.0 h`, `983.5 h`, `148.0 h`, `912.2 h`) and active motor operating hours!
- **Cycle 1 (`1,848 h`) is left-truncated** (we do not know when the compressor was last serviced prior to `2020-02-01`).
- **345,861 rows (`22.8%`) after Failure #4 are right-censored** (no subsequent failure occurred before logging ended on `2020-09-01`)."""
    ),
    md_cell(
        """## 2. Empirical Feasibility Experiment (Train on Cycles 1–2 -> Validate on Cycle 3)
We test whether Ridge Regression or LightGBM Regressor trained on uncensored `train` observations (`RUL_hours_corrected`) can predict remaining useful life on uncensored `val` observations (Cycle 3 leading to Failure #3)."""
    ),
    code_cell(
        """tr_unc = df[(df["split"] == "train") & (df["RUL_is_censored"] == 0) & (df["RUL_hours_corrected"].notna())].copy()
va_unc = df[(df["split"] == "val") & (df["RUL_is_censored"] == 0) & (df["RUL_hours_corrected"].notna())].copy()

X_tr, y_tr = tr_unc[MODEL_FEATURE_COLS], tr_unc["RUL_hours_corrected"]
X_va, y_va = va_unc[MODEL_FEATURE_COLS], va_unc["RUL_hours_corrected"]

# Naive mean-baseline predictor
mean_pred = np.full(len(y_va), float(y_tr.mean()))

ridge = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0, random_state=42))])
ridge.fit(X_tr, y_tr)
ridge_pred = ridge.predict(X_va)

lgb_reg = LGBMRegressor(
    n_estimators=200, max_depth=4, learning_rate=0.05,
    min_child_samples=200, subsample=0.8, random_state=42, n_jobs=-1, verbosity=-1
)
lgb_reg.fit(X_tr, y_tr)
lgb_pred = lgb_reg.predict(X_va)

res_rows = []
for name, preds in [("MeanBaseline", mean_pred), ("RidgeRegression", ridge_pred), ("LightGBMRegressor", lgb_pred)]:
    res_rows.append({
        "model": name,
        "val_MAE_hours": round(float(mean_absolute_error(y_va, preds)), 2),
        "val_RMSE_hours": round(float(root_mean_squared_error(y_va, preds)), 2),
        "val_R2": round(float(r2_score(y_va, preds)), 4),
        "pred_mean": round(float(np.mean(preds)), 2),
        "actual_mean": round(float(y_va.mean()), 2),
    })
res_df = pd.DataFrame(res_rows)
display(res_df)

fig, ax = plt.subplots(figsize=(13, 4.5))
step = 50
ax.plot(va_unc["timestamp"].iloc[::step], y_va.iloc[::step], label="Actual Corrected RUL (Val Cycle 3)", color="black", lw=2)
ax.plot(va_unc["timestamp"].iloc[::step], ridge_pred[::step], label="Ridge Predicted RUL", alpha=0.8, lw=1.2)
ax.plot(va_unc["timestamp"].iloc[::step], lgb_pred[::step], label="LightGBM Predicted RUL", alpha=0.8, lw=1.2)
ax.set_title("RUL Regression Feasibility Test on Validation Cycle 3 (Trained on Cycles 1–2)")
ax.set_ylabel("Hours to Failure #3")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "07_rul_feasibility.png", dpi=130)
plt.show()"""
    ),
    md_cell(
        """### Regression Feasibility Conclusion
- As demonstrated quantitatively above, **supervised RUL regression on MetroPT-3 is NOT scientifically defensible** for production deployment:
  1. Both `RidgeRegression` and `LightGBMRegressor` yield severely negative $R^2$ and `> 400–600 h` MAE on Validation Cycle 3 because Cycles 1–2 spanned `1,848 h` and `983.5 h` while Cycle 3 spanned only `148.0 h` (6x–12x shorter!).
  2. Instantaneous sensor telemetry during healthy operation (weeks before a leak) carries no monotonic degradation signature predicting *when* an external/acute air leak will occur 1,000 hours in the future.
  3. Only `4` failure episodes (with left-truncation on Cycle 1 and `345,861` right-censored rows after Failure #4) cannot support reliable time-to-failure regression. Therefore, **MetroGuard AI correctly focuses on fault detection, anomaly scoring, and short-horizon early-warning feasibility rather than fabricated RUL predictions.**"""
    ),
]

if __name__ == "__main__":
    build_and_run_notebook(
        cells=cells,
        out_path=ROOT / "notebooks" / "07_regression_feasibility.ipynb",
        workdir=ROOT,
        timeout=600,
    )
