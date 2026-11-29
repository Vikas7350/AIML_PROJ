"""Verify unbiased uniform chronological thinning for RF and GradientBoosting on RUL_capped_24h and 12h (Train->Val)."""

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

    # Uniform chronological thinning preserves exact target distribution & base rate
    tr_unif = tr.iloc[::5].copy()
    print(f"Full Train: {len(tr):,} | Uniform 1-in-5 Train: {len(tr_unif):,}")

    X_tr, X_unif, X_va = tr[MODEL_FEATURE_COLS], tr_unif[MODEL_FEATURE_COLS], va[MODEL_FEATURE_COLS]

    for cap in [24.0, 12.0]:
        y_tr = tr["RUL_hours_corrected"].clip(upper=cap)
        y_unif = tr_unif["RUL_hours_corrected"].clip(upper=cap)
        y_va = va["RUL_hours_corrected"].clip(upper=cap)
        print(f"\n=== Unbiased RUL_capped_{int(cap)}h on Validation (Cycle 3) ===")
        for name, model, Xf, yf in [
            ("LinearRegression", Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]), X_tr, y_tr),
            ("DecisionTree(d=6)", DecisionTreeRegressor(max_depth=6, min_samples_leaf=200, random_state=42), X_tr, y_tr),
            ("RandomForest(d=8,unif)", RandomForestRegressor(n_estimators=80, max_depth=8, min_samples_leaf=50, random_state=42, n_jobs=6), X_unif, y_unif),
            ("GradientBoosting(d=3,unif)", GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42), X_unif, y_unif),
        ]:
            t0 = time.time()
            model.fit(Xf, yf)
            pred = np.clip(model.predict(X_va), 0.0, cap)
            mae = mean_absolute_error(y_va, pred)
            rmse = float(np.sqrt(mean_squared_error(y_va, pred)))
            r2 = r2_score(y_va, pred)
            print(f"  {name:28s} | {time.time()-t0:5.1f}s | MAE={mae:5.2f}h | RMSE={rmse:5.2f}h | R2={r2:7.4f}", flush=True)


if __name__ == "__main__":
    main()
