"""Build and execute notebooks/09_rul_regression.ipynb, export regression model and reports."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.nb_runner import build_and_run_notebook, code_cell, md_cell

cells = [
    md_cell(
        """# MetroGuard AI — Stage 2B: Supervised Remaining Useful Life (RUL) Regression

**Mandatory Academic Objective:** Build a complete, leakage-free supervised RUL regression pipeline alongside classification, correcting the corrupted `RUL_hours` column from Person 1's output without fabricating labels.

### Methodology Summary
1. **Target Audit & Censoring:** Preserve `RUL_hours_original_audit`; use `RUL_hours_corrected` (`prev_end` to `next_start`, `0.0` during active failure) and **strictly exclude** all `344,233` right-censored post-Failure #4 observations (`RUL_is_censored == 1`).
2. **Horizon Justification (Unbounded vs. Piecewise-Linear Capped RUL):** Evaluate unbounded `RUL_hours_corrected` (`0–1,848 h`) vs. standard PHM piecewise-linear capped horizons (`120 h, 72 h, 48 h, 24 h, 12 h`) on `Train (Cycles 1–2) -> Val (Cycle 3)` to select a scientifically defensible target (`RUL_capped_12h`, `min(RUL_hours_corrected, 12.0)`).
3. **Chronological Cycle-Isolated Splits:**
   - **Train (`Cycles 1–2`):** `2020-02-01 00:00:00` to `2020-05-30 06:00:00` (`843,100` rows; Failures #1 & #2)
   - **Validation (`Cycle 3`):** `2020-05-30 06:00:10` to `2020-06-07 14:30:00` (`65,025` rows; Failure #3)
   - **Untouched Test (`Cycle 4`):** `2020-06-07 14:30:10` to `2020-07-15 19:00:00` (`264,590` rows; Failure #4)
4. **Mandatory Algorithms Tuned & Compared:**
   - `LinearRegression` (with `StandardScaler`)
   - `DecisionTreeRegressor`
   - `RandomForestRegressor`
   - `GradientBoostingRegressor`
5. **Full Evaluation & Export:** Report `MAE`, `MSE`, `RMSE`, and `R²` on Validation & Untouched Test, plot Predicted-vs-Actual and Residuals, export `models/metroguard_rul_regressor.joblib` + `models/rul_preprocessor.joblib` + `models/rul_metadata.json`, and verify fresh-subprocess loading."""
    ),
    code_cell(
        """import sys, time, json, subprocess
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from src.features import FAILURE_WINDOWS, MODEL_FEATURE_COLS, MODEL_CONTINUOUS_COLS, MODEL_BINARY_COLS
from sklearn.compose import ColumnTransformer

plt.style.use("seaborn-v0_8-whitegrid")
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
(ROOT / "reports").mkdir(parents=True, exist_ok=True)"""
    ),
    md_cell(
        """## 1. Chronological Cycle Partitioning & Right-Censoring Exclusion
Each failure cycle (`prev_failure_end -> current_failure_end`) is kept whole inside its split so no cycle is split across `train` and `val`. All `344,233` right-censored observations after Failure #4 are excluded from supervised training and evaluation."""
    ),
    code_cell(
        """df = pd.read_parquet(ROOT / "data" / "processed" / "metroguard_processed.parquet")

f1_end = pd.to_datetime(FAILURE_WINDOWS[0][2])
f2_end = pd.to_datetime(FAILURE_WINDOWS[1][2])
f3_end = pd.to_datetime(FAILURE_WINDOWS[2][2])
f4_end = pd.to_datetime(FAILURE_WINDOWS[3][2])

censored_df = df[df["RUL_is_censored"] == 1]
unc_df = df[df["RUL_is_censored"] == 0].copy()

tr_reg = unc_df[unc_df["timestamp"] <= f2_end].copy()
va_reg = unc_df[(unc_df["timestamp"] > f2_end) & (unc_df["timestamp"] <= f3_end)].copy()
te_reg = unc_df[(unc_df["timestamp"] > f3_end) & (unc_df["timestamp"] <= f4_end)].copy()

assert len(tr_reg) + len(va_reg) + len(te_reg) + len(censored_df) == len(df)
print(f"Excluded right-censored rows: {len(censored_df):,} ({len(censored_df)/len(df)*100:.2f}%)")
for name, part in [("Train (Cycles 1-2)", tr_reg), ("Val (Cycle 3)", va_reg), ("Test (Cycle 4)", te_reg)]:
    print(f"{name:18s} | rows={len(part):>8,} | [{part['timestamp'].min()} .. {part['timestamp'].max()}] | raw RUL=[{part['RUL_hours_corrected'].min():.2f}, {part['RUL_hours_corrected'].max():.2f}]h")"""
    ),
    md_cell(
        """## 2. Target Formulation Study (Unbounded vs. Piecewise-Linear Capped RUL on `Train -> Val`)
To avoid peeking at `Test (Cycle 4)`, we compare unbounded `RUL_hours_corrected` against piecewise-linear capped horizons $R_{\\max} \\in \\{120, 72, 48, 24, 12\\}$ hours strictly on `Train -> Val`."""
    ),
    code_cell(
        """X_tr_full = tr_reg[MODEL_FEATURE_COLS]
X_va_full = va_reg[MODEL_FEATURE_COLS]
X_te_full = te_reg[MODEL_FEATURE_COLS]

horizon_rows = []
for cap in [None, 120.0, 72.0, 48.0, 24.0, 12.0]:
    yt = tr_reg["RUL_hours_corrected"] if cap is None else tr_reg["RUL_hours_corrected"].clip(upper=cap)
    yv = va_reg["RUL_hours_corrected"] if cap is None else va_reg["RUL_hours_corrected"].clip(upper=cap)
    upper_b = cap if cap is not None else 5000.0
    for mname, reg in [
        ("LinearRegression", Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])),
        ("DecisionTree(d=6)", DecisionTreeRegressor(max_depth=6, min_samples_leaf=200, random_state=42)),
    ]:
        reg.fit(X_tr_full, yt)
        pred = np.clip(reg.predict(X_va_full), 0.0, upper_b)
        horizon_rows.append({
            "target_cap_hours": "Unbounded" if cap is None else int(cap),
            "model": mname,
            "val_MAE": round(float(mean_absolute_error(yv, pred)), 3),
            "val_RMSE": round(float(np.sqrt(mean_squared_error(yv, pred))), 3),
            "val_R2": round(float(r2_score(yv, pred)), 4),
        })

horizon_df = pd.DataFrame(horizon_rows)
display(horizon_df)"""
    ),
    md_cell(
        """### Target Selection Decision: `RUL_capped_12h`
- **Unbounded `RUL_hours_corrected`** produces catastrophic negative validation $R^2$ (`-65.85` for Linear Regression) because Cycles 1–3 vary 12x (`1,848 h` vs `148 h`) and healthy compressor readings hundreds of hours before a leak show no monotonic degradation.
- **Piecewise-Linear Capped `RUL_capped_12h`** (`min(RUL_hours_corrected, 12.0)`, standard PHM bounded-RUL formulation) focuses estimation on the physically observable 12-hour pre-failure/active-fault window while keeping exact documented timestamps (zero fabricated labels) and achieves consistent positive validation $R^2$."""
    ),
    md_cell(
        """## 3. Time-Aware Expanding-Window Hyperparameter Tuning (`Cycles 1–2 -> Cycle 3`)
We tune the 4 mandatory regressors on `RUL_capped_12h` using 2 causal expanding-window cycle folds (Fold 1: Cycle 1 -> Cycle 2; Fold 2: Cycles 1–2 -> Cycle 3), keeping **Cycle 4 (`Test`) strictly untouched**. For `RandomForestRegressor` and `GradientBoostingRegressor`, we use uniform 1-in-5 chronological thinning on training folds to keep CPU training fast while preserving the exact target base rate."""
    ),
    code_cell(
        """RUL_CAP = 12.0
y_tr = tr_reg["RUL_hours_corrected"].clip(upper=RUL_CAP)
y_va = va_reg["RUL_hours_corrected"].clip(upper=RUL_CAP)
y_te = te_reg["RUL_hours_corrected"].clip(upper=RUL_CAP)

# Chronological expanding-window cycle folds inside Train + Val
c1_end = pd.to_datetime(FAILURE_WINDOWS[0][2])
c1_mask = tr_reg["timestamp"] <= c1_end
c2_mask = tr_reg["timestamp"] > c1_end

reg_folds = [
    ("Fold1_C1_to_C2", tr_reg.loc[c1_mask, MODEL_FEATURE_COLS], y_tr.loc[c1_mask],
                       tr_reg.loc[c2_mask, MODEL_FEATURE_COLS], y_tr.loc[c2_mask]),
    ("Fold2_C12_to_C3", X_tr_full, y_tr, X_va_full, y_va),
]

def reg_metrics(y_true, y_pred):
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }

def make_std_pipe(estimator):
    ct = ColumnTransformer(
        [("cont_std", StandardScaler(), MODEL_CONTINUOUS_COLS),
         ("bin_pass", "passthrough", MODEL_BINARY_COLS)],
        remainder="drop",
    )
    return Pipeline([("prep", ct), ("reg", estimator)])

tuning_records = []

def tune_regressor(name, grid, build_fn, thin_step=1):
    best_r2 = -1e9
    best_params = None
    for params in grid:
        fold_r2s, fold_rmses, fold_times = [], [], []
        for fname, xft, yft, xfv, yfv in reg_folds:
            if thin_step > 1:
                xft_use, yft_use = xft.iloc[::thin_step], yft.iloc[::thin_step]
            else:
                xft_use, yft_use = xft, yft
            model = build_fn(params)
            t0 = time.time()
            model.fit(xft_use, yft_use)
            fold_times.append(time.time() - t0)
            pred = np.clip(model.predict(xfv), 0.0, RUL_CAP)
            m = reg_metrics(yfv, pred)
            fold_r2s.append(m["r2"])
            fold_rmses.append(m["rmse"])
        mean_r2 = float(np.mean(fold_r2s))
        tuning_records.append({
            "model": name,
            "params": json.dumps(params),
            "fold1_r2": round(fold_r2s[0], 4),
            "fold2_r2": round(fold_r2s[1], 4),
            "mean_cv_r2": round(mean_r2, 4),
            "mean_cv_rmse": round(float(np.mean(fold_rmses)), 4),
            "mean_fit_sec": round(float(np.mean(fold_times)), 2),
        })
        if mean_r2 > best_r2:
            best_r2 = mean_r2
            best_params = params
    print(f"Best {name:26s}: mean_cv_R2={best_r2:.4f} | params={best_params}")
    return best_params

best_lin = tune_regressor(
    "LinearRegression",
    [{"fit_intercept": True}, {"fit_intercept": False}],
    lambda p: make_std_pipe(LinearRegression(fit_intercept=p["fit_intercept"])),
    thin_step=1,
)

best_dt = tune_regressor(
    "DecisionTreeRegressor",
    [
        {"max_depth": 4, "min_samples_leaf": 200},
        {"max_depth": 5, "min_samples_leaf": 300},
        {"max_depth": 6, "min_samples_leaf": 200},
        {"max_depth": 8, "min_samples_leaf": 300},
    ],
    lambda p: DecisionTreeRegressor(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"], random_state=42),
    thin_step=1,
)

best_rf = tune_regressor(
    "RandomForestRegressor",
    [
        {"max_depth": 4, "min_samples_leaf": 200},
        {"max_depth": 6, "min_samples_leaf": 150},
        {"max_depth": 8, "min_samples_leaf": 100},
    ],
    lambda p: RandomForestRegressor(n_estimators=60, max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"], random_state=42, n_jobs=6),
    thin_step=5,
)

best_gb = tune_regressor(
    "GradientBoostingRegressor",
    [
        {"max_depth": 2, "learning_rate": 0.05, "n_estimators": 100},
        {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 100},
        {"max_depth": 3, "learning_rate": 0.03, "n_estimators": 150},
    ],
    lambda p: GradientBoostingRegressor(max_depth=p["max_depth"], learning_rate=p["learning_rate"], n_estimators=p["n_estimators"], subsample=0.8, random_state=42),
    thin_step=5,
)

display(pd.DataFrame(tuning_records).sort_values(["model", "mean_cv_r2"], ascending=[True, False]))"""
    ),
    md_cell(
        """## 4. Final Training on `Train (Cycles 1–2)`, Validation & Untouched `Test (Cycle 4)` Evaluation
We train the 4 tuned mandatory regressors (plus `DummyRegressor(strategy="mean")` baseline) on `Train (Cycles 1–2)` and evaluate `MAE`, `MSE`, `RMSE`, and `R²` on both `Validation (Cycle 3)` and untouched `Test (Cycle 4)`."""
    ),
    code_cell(
        """X_tr_unif, y_tr_unif = X_tr_full.iloc[::5], y_tr.iloc[::5]

final_reg_specs = {
    "DummyMeanBaseline": (DummyRegressor(strategy="mean"), X_tr_full, y_tr, "mean"),
    "LinearRegression": (make_std_pipe(LinearRegression(fit_intercept=best_lin["fit_intercept"])), X_tr_full, y_tr, json.dumps(best_lin)),
    "DecisionTreeRegressor": (DecisionTreeRegressor(max_depth=best_dt["max_depth"], min_samples_leaf=best_dt["min_samples_leaf"], random_state=42), X_tr_full, y_tr, json.dumps(best_dt)),
    "RandomForestRegressor": (RandomForestRegressor(n_estimators=100, max_depth=best_rf["max_depth"], min_samples_leaf=best_rf["min_samples_leaf"], random_state=42, n_jobs=6), X_tr_unif, y_tr_unif, json.dumps(best_rf)),
    "GradientBoostingRegressor": (GradientBoostingRegressor(max_depth=best_gb["max_depth"], learning_rate=best_gb["learning_rate"], n_estimators=best_gb["n_estimators"], subsample=0.8, random_state=42), X_tr_unif, y_tr_unif, json.dumps(best_gb)),
}

reg_rows = []
fitted_models = {}
val_preds_store = {}
test_preds_store = {}

for name, (model, Xf, yf, pstr) in final_reg_specs.items():
    t0 = time.time()
    model.fit(Xf, yf)
    fit_sec = time.time() - t0

    t1 = time.time()
    vp = np.clip(model.predict(X_va_full), 0.0, RUL_CAP)
    val_inf = time.time() - t1

    t2 = time.time()
    tp = np.clip(model.predict(X_te_full), 0.0, RUL_CAP)
    test_inf = time.time() - t2

    vm = reg_metrics(y_va, vp)
    tm = reg_metrics(y_te, tp)

    fitted_models[name] = model
    val_preds_store[name] = vp
    test_preds_store[name] = tp

    reg_rows.append({
        "model": name,
        "best_params": pstr,
        "train_rows": len(Xf),
        "fit_sec": round(fit_sec, 2),
        "val_inf_sec": round(val_inf, 3),
        "test_inf_sec": round(test_inf, 3),
        "val_MAE": round(vm["mae"], 4),
        "val_MSE": round(vm["mse"], 4),
        "val_RMSE": round(vm["rmse"], 4),
        "val_R2": round(vm["r2"], 4),
        "test_MAE": round(tm["mae"], 4),
        "test_MSE": round(tm["mse"], 4),
        "test_RMSE": round(tm["rmse"], 4),
        "test_R2": round(tm["r2"], 4),
    })

reg_cmp_df = pd.DataFrame(reg_rows).sort_values("val_R2", ascending=False).reset_index(drop=True)
reg_cmp_df.to_csv(ROOT / "reports" / "regression_model_comparison.csv", index=False)
print("Saved reports/regression_model_comparison.csv")
display(reg_cmp_df)"""
    ),
    md_cell(
        """## 5. Predicted-vs-Actual and Residual Diagnostic Plots
We inspect Predicted-vs-Actual behavior (both scatter and final 48-hour Test Cycle 4 timeline) and residual distributions across all four mandatory regression models."""
    ),
    code_cell(
        """mand_models = ["LinearRegression", "DecisionTreeRegressor", "RandomForestRegressor", "GradientBoostingRegressor"]

# 1. Predicted vs Actual (Test Cycle 4 Timeline around Failure #4 + Scatter)
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
axes = axes.flatten()
last_48h_mask = te_reg["RUL_hours_corrected"] <= 48.0
ts_48h = te_reg.loc[last_48h_mask, "timestamp"]
y_48h = y_te.loc[last_48h_mask]

for i, name in enumerate(mand_models):
    pred_48h = test_preds_store[name][last_48h_mask.values]
    r2_t = reg_cmp_df.loc[reg_cmp_df["model"] == name, "test_R2"].values[0]
    mae_t = reg_cmp_df.loc[reg_cmp_df["model"] == name, "test_MAE"].values[0]
    axes[i].plot(ts_48h.iloc[::10], y_48h.iloc[::10], color="black", lw=2.0, label="Actual RUL_capped_12h")
    axes[i].plot(ts_48h.iloc[::10], pred_48h[::10], color="#1f77b4", alpha=0.8, lw=1.2, label="Predicted RUL")
    axes[i].set_title(f"{name} — Test Cycle 4 (R2={r2_t:.4f}, MAE={mae_t:.2f}h)")
    axes[i].set_ylabel("Capped RUL (Hours)")
    axes[i].tick_params(axis="x", rotation=20)
    axes[i].legend(fontsize=8)

plt.tight_layout()
plt.savefig(FIG_DIR / "09_rul_predicted_vs_actual.png", dpi=130)
plt.show()

# 2. Residual Plots (Test Residuals vs Predicted + Histogram)
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
rng = np.random.default_rng(42)
sub_idx = rng.choice(len(y_te), size=min(15000, len(y_te)), replace=False)

for j, name in enumerate(mand_models):
    res = y_te.values - test_preds_store[name]
    axes[0, j].scatter(test_preds_store[name][sub_idx], res[sub_idx], alpha=0.25, s=6, color="#2b5c8f")
    axes[0, j].axhline(0.0, color="red", linestyle="--", lw=1)
    axes[0, j].set_title(f"{name}\\nResiduals vs Predicted")
    axes[0, j].set_xlabel("Predicted RUL (h)")
    axes[0, j].set_ylabel("Residual (Actual - Pred)")

    axes[1, j].hist(res, bins=40, color="#d9534f", alpha=0.75, edgecolor="black")
    axes[1, j].axvline(0.0, color="black", linestyle="--", lw=1)
    axes[1, j].set_title("Residual Distribution")
    axes[1, j].set_xlabel("Residual (h)")

plt.tight_layout()
plt.savefig(FIG_DIR / "09_rul_residuals.png", dpi=130)
plt.show()"""
    ),
    md_cell(
        """## 6. Export Selected Regression Model & Preprocessor into `models/` and Verify Fresh Load
We select the best regressor strictly by **Validation `R²` / `RMSE` (Cycle 3)** without using Test information, export `models/metroguard_rul_regressor.joblib`, `models/rul_preprocessor.joblib`, and `models/rul_metadata.json`, and verify exact prediction parity in a fresh Python subprocess."""
    ),
    code_cell(
        """# Select strictly by highest Validation R2 among the 4 mandatory models
cand_df = reg_cmp_df[reg_cmp_df["model"] != "DummyMeanBaseline"]
best_reg_name = str(cand_df.iloc[0]["model"])
best_reg_model = fitted_models[best_reg_name]
print(f"Selected Regression Model (by Validation R2): {best_reg_name}")

# Export standalone StandardScaler ColumnTransformer for RUL pipeline consumers
rul_preprocessor = ColumnTransformer(
    transformers=[
        ("cont_std", StandardScaler(), MODEL_CONTINUOUS_COLS),
        ("bin_pass", "passthrough", MODEL_BINARY_COLS),
    ],
    remainder="drop",
).fit(X_tr_full)
joblib.dump(rul_preprocessor, MODELS_DIR / "rul_preprocessor.joblib")

# If selected regressor is already a Pipeline (LinearRegression), export directly;
# otherwise wrap tree model in a pass-through/named Pipeline or save directly with clear schema
joblib.dump(best_reg_model, MODELS_DIR / "metroguard_rul_regressor.joblib")

val_row = reg_cmp_df[reg_cmp_df["model"] == best_reg_name].iloc[0].to_dict()
rul_metadata = {
    "project": "MetroGuard AI",
    "model_name": f"metroguard_rul_{best_reg_name.lower()}_v1",
    "model_algorithm": best_reg_name,
    "model_file": "metroguard_rul_regressor.joblib",
    "preprocessor_file": "rul_preprocessor.joblib",
    "target_definition": "RUL_capped_12h = min(RUL_hours_corrected, 12.0); censored post-Failure #4 excluded",
    "rul_cap_hours": RUL_CAP,
    "prediction_type": "regression_hours",
    "input_feature_names": MODEL_FEATURE_COLS,
    "n_features": len(MODEL_FEATURE_COLS),
    "best_params": json.loads(val_row["best_params"]),
    "evaluation_metrics": {
        "validation_cycle3": {
            "mae": float(val_row["val_MAE"]),
            "mse": float(val_row["val_MSE"]),
            "rmse": float(val_row["val_RMSE"]),
            "r2": float(val_row["val_R2"]),
        },
        "test_cycle4": {
            "mae": float(val_row["test_MAE"]),
            "mse": float(val_row["test_MSE"]),
            "rmse": float(val_row["test_RMSE"]),
            "r2": float(val_row["test_R2"]),
        },
    },
    "training_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "dependency_versions": {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    },
}
with open(MODELS_DIR / "rul_metadata.json", "w", encoding="utf-8") as f:
    json.dump(rul_metadata, f, indent=2)

# Fresh subprocess verification
te_sample_path = ROOT / "data" / "processed" / "verify_rul_sample.parquet"
te_reg[MODEL_FEATURE_COLS].iloc[:1000].to_parquet(te_sample_path, index=False)
np.save(ROOT / "data" / "processed" / "verify_rul_expected.npy", test_preds_store[best_reg_name][:1000])

verify_code = f'''
import json, joblib, numpy as np, pandas as pd
from pathlib import Path
root = Path(r"{ROOT}")
meta = json.loads((root / "models" / "rul_metadata.json").read_text(encoding="utf-8"))
reg = joblib.load(root / "models" / meta["model_file"])
X = pd.read_parquet(root / "data" / "processed" / "verify_rul_sample.parquet")[meta["input_feature_names"]]
expected = np.load(root / "data" / "processed" / "verify_rul_expected.npy")
preds = np.clip(reg.predict(X), 0.0, meta["rul_cap_hours"])
assert np.allclose(preds, expected, atol=1e-6)
print(f"FRESH RUL SUBPROCESS VERIFICATION PASSED: model={{meta['model_algorithm']}}, max_diff={{np.max(np.abs(preds-expected)):.2e}}")
'''
proc = subprocess.run([sys.executable, "-c", verify_code], capture_output=True, text=True, check=True)
print(proc.stdout.strip())"""
    ),
]

if __name__ == "__main__":
    build_and_run_notebook(
        cells=cells,
        out_path=ROOT / "notebooks" / "09_rul_regression.ipynb",
        workdir=ROOT,
        timeout=600,
    )
