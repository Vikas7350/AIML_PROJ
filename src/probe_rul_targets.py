"""Probe RUL regression target formulations on Train (Cycles 1-2) -> Val (Cycle 3) only."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.features import FAILURE_WINDOWS, MODEL_FEATURE_COLS


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "processed" / "metroguard_processed.parquet")

    # Identify clean chronological cycles (no cycle split across train/val!)
    # Cycle 1: 0 .. F1 end (2020-04-18 23:59:00)
    # Cycle 2: after F1 end .. F2 end (2020-05-30 06:00:00)
    # Cycle 3: after F2 end .. F3 end (2020-06-07 14:30:00)
    # Cycle 4: after F3 end .. F4 end (2020-07-15 19:00:00)
    f2_end = pd.to_datetime(FAILURE_WINDOWS[1][2])
    f3_end = pd.to_datetime(FAILURE_WINDOWS[2][2])
    f4_end = pd.to_datetime(FAILURE_WINDOWS[3][2])

    tr = df[df["timestamp"] <= f2_end].copy()
    va = df[(df["timestamp"] > f2_end) & (df["timestamp"] <= f3_end)].copy()
    te = df[(df["timestamp"] > f3_end) & (df["timestamp"] <= f4_end)].copy()

    print(f"Cycles 1-2 (Train): {len(tr):,} rows | RUL range=[{tr['RUL_hours_corrected'].min():.2f}, {tr['RUL_hours_corrected'].max():.2f}]")
    print(f"Cycle 3    (Val)  : {len(va):,} rows | RUL range=[{va['RUL_hours_corrected'].min():.2f}, {va['RUL_hours_corrected'].max():.2f}]")
    print(f"Cycle 4    (Test) : {len(te):,} rows | RUL range=[{te['RUL_hours_corrected'].min():.2f}, {te['RUL_hours_corrected'].max():.2f}]")

    X_tr = tr[MODEL_FEATURE_COLS]
    X_va = va[MODEL_FEATURE_COLS]

    # Subsample normal high-RUL rows for fast exploration while keeping all near-failure rows
    for cap in [None, 120.0, 72.0, 48.0, 24.0, 12.0]:
        y_tr = tr["RUL_hours_corrected"].copy()
        y_va = va["RUL_hours_corrected"].copy()
        if cap is not None:
            y_tr = y_tr.clip(upper=cap)
            y_va = y_va.clip(upper=cap)

        print(f"\n=== Target: RUL_cap={cap} ===")
        for name, model in [
            ("LinearRegression", Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])),
            ("Ridge(alpha=100)", Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=100.0))])),
            ("DecisionTree(d=5)", DecisionTreeRegressor(max_depth=5, min_samples_leaf=200, random_state=42)),
            ("HistGB(d=4)", HistGradientBoostingRegressor(max_iter=150, max_depth=4, learning_rate=0.05, l2_regularization=20.0, random_state=42)),
        ]:
            model.fit(X_tr, y_tr)
            pred = np.clip(model.predict(X_va), 0.0, cap if cap else 5000.0)
            mae = mean_absolute_error(y_va, pred)
            rmse = float(np.sqrt(mean_squared_error(y_va, pred)))
            r2 = r2_score(y_va, pred)
            print(f"  {name:20s} | Val MAE={mae:6.2f}h | RMSE={rmse:6.2f}h | R2={r2:7.4f}")

    # Also check: Cycle 3 windowed evaluation on the last 48h/72h/24h before F3 end (where degradation actually exists!)
    print("\n=== Evaluating RUL_cap=48h on Val window [last 96h -> F3] vs full Cycle 3 ===")
    va_w = va[va["RUL_hours_corrected"] <= 96.0]
    y_tr_48 = tr["RUL_hours_corrected"].clip(upper=48.0)
    y_va_48w = va_w["RUL_hours_corrected"].clip(upper=48.0)
    for name, model in [
        ("Ridge(alpha=100)", Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=100.0))])),
        ("HistGB(d=4)", HistGradientBoostingRegressor(max_iter=150, max_depth=4, learning_rate=0.05, l2_regularization=20.0, random_state=42)),
    ]:
        model.fit(X_tr, y_tr_48)
        pred = np.clip(model.predict(va_w[MODEL_FEATURE_COLS]), 0.0, 48.0)
        print(f"  {name:20s} | 96h-win MAE={mean_absolute_error(y_va_48w, pred):.2f}h | R2={r2_score(y_va_48w, pred):.4f}")


if __name__ == "__main__":
    main()
