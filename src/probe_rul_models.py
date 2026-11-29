"""Compare the 4 mandatory regressors on capped RUL (24h and 12h) on Train (Cycles 1-2) -> Val (Cycle 3)."""

from __future__ import annotations

import sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.features import FAILURE_WINDOWS, MODEL_FEATURE_COLS


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "processed" / "metroguard_processed.parquet")
    f2_end = pd.to_datetime(FAILURE_WINDOWS[1][2])
    f3_end = pd.to_datetime(FAILURE_WINDOWS[2][2])

    tr = df[df["timestamp"] <= f2_end].copy()
    va = df[(df["timestamp"] > f2_end) & (df["timestamp"] <= f3_end)].copy()

    # For computationally heavy RF/GB regressors on 843k rows, preserve 100% of near-failure rows (RUL <= 48h)
    # and subsample plateau rows (RUL > 48h) every 10th step chronologically
    near_mask = tr["RUL_hours_corrected"] <= 48.0
    far_idx = tr.index[~near_mask][::10]
    keep_idx = np.sort(np.concatenate([tr.index[near_mask].to_numpy(), far_idx.to_numpy()]))
    tr_sub = tr.loc[keep_idx]
    print(f"Full Train: {len(tr):,} | Near-failure-preserving Train Subsample: {len(tr_sub):,}")

    X_tr, X_tr_sub = tr[MODEL_FEATURE_COLS], tr_sub[MODEL_FEATURE_COLS]
    X_va = va[MODEL_FEATURE_COLS]

    for cap in [24.0, 12.0]:
        y_tr_full = tr["RUL_hours_corrected"].clip(upper=cap)
        y_tr_sub = tr_sub["RUL_hours_corrected"].clip(upper=cap)
        y_va = va["RUL_hours_corrected"].clip(upper=cap)
        print(f"\n=== RUL_capped_{int(cap)}h on Validation (Cycle 3) ===")
        for name, model, Xf, yf in [
            ("LinearRegression", Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]), X_tr, y_tr_full),
            ("DecisionTree(d=6)", DecisionTreeRegressor(max_depth=6, min_samples_leaf=150, random_state=42), X_tr, y_tr_full),
            ("RandomForest(d=8)", RandomForestRegressor(n_estimators=80, max_depth=8, min_samples_leaf=100, random_state=42, n_jobs=6), X_tr_sub, y_tr_sub),
            ("GradientBoosting(d=3)", GradientBoostingRegressor(n_estimators=120, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42), X_tr_sub, y_tr_sub),
        ]:
            t0 = time.time()
            model.fit(Xf, yf)
            pred = np.clip(model.predict(X_va), 0.0, cap)
            mae = mean_absolute_error(y_va, pred)
            mse = mean_squared_error(y_va, pred)
            rmse = float(np.sqrt(mse))
            r2 = r2_score(y_va, pred)
            print(f"  {name:24s} | {time.time()-t0:5.1f}s | MAE={mae:5.2f}h | RMSE={rmse:5.2f}h | R2={r2:7.4f}", flush=True)


if __name__ == "__main__":
    main()
