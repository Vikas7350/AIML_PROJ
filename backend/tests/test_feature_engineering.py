"""Unit and parity tests for causal gap-aware FeatureEngineeringService."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from app.schemas.sensor import SensorObservation
from app.services.feature_engineering import FeatureEngineeringService

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_COLS = [
    "TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current",
    "COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses",
]


def _load_feature_order() -> list[str]:
    fdefs = json.loads((PROJECT_ROOT / "models" / "feature_definitions.json").read_text(encoding="utf-8"))
    return list(fdefs["feature_order"])


def test_exact_30_feature_ordering_and_insufficient_history():
    feature_order = _load_feature_order()
    fe_svc = FeatureEngineeringService(feature_order=feature_order, window_size=30, min_history_rows=30)

    t0 = datetime(2020, 7, 12, 6, 50, 0)
    for step in range(30):
        obs = SensorObservation(
            timestamp=t0 + timedelta(seconds=10 * step),
            TP2=-0.012, TP3=9.35, H1=9.34, DV_pressure=-0.02, Reservoirs=9.35,
            Oil_temperature=60.0 + 0.05 * step, Motor_current=0.04,
            COMP=1.0, DV_eletric=0.0, Towers=1.0, MPG=1.0, LPS=0.0,
            Pressure_switch=1.0, Oil_level=1.0, Caudal_impulses=1.0,
        )
        res = fe_svc.ingest_and_compute(obs)
        assert list(res.features_df.columns) == feature_order
        assert res.features_df.shape == (1, 30)
        assert res.window_observations == step + 1
        if step < 29:
            assert res.has_sufficient_history is False
        else:
            assert res.has_sufficient_history is True


def test_timestamp_gap_resets_rolling_window_and_prevents_bridging():
    feature_order = _load_feature_order()
    fe_svc = FeatureEngineeringService(feature_order=feature_order, window_size=30, min_history_rows=30, gap_threshold_seconds=60.0)

    t0 = datetime(2020, 7, 12, 7, 0, 0)
    for step in range(10):
        obs = SensorObservation(
            timestamp=t0 + timedelta(seconds=10 * step),
            TP2=8.5, TP3=8.2, H1=0.0, DV_pressure=0.0, Reservoirs=8.2,
            Oil_temperature=75.0, Motor_current=5.5,
            COMP=0.0, DV_eletric=1.0, Towers=0.0, MPG=0.0, LPS=0.0,
            Pressure_switch=1.0, Oil_level=1.0, Caudal_impulses=1.0,
        )
        res = fe_svc.ingest_and_compute(obs)
        assert res.gap_reset_triggered is False

    # Jump 120 seconds (>60s gap threshold) with distinct values
    obs_after_gap = SensorObservation(
        timestamp=t0 + timedelta(seconds=90 + 120),
        TP2=-0.012, TP3=9.5, H1=9.5, DV_pressure=-0.02, Reservoirs=9.5,
        Oil_temperature=50.0, Motor_current=0.04,
        COMP=1.0, DV_eletric=0.0, Towers=1.0, MPG=1.0, LPS=0.0,
        Pressure_switch=1.0, Oil_level=1.0, Caudal_impulses=1.0,
    )
    res_gap = fe_svc.ingest_and_compute(obs_after_gap)
    assert res_gap.gap_reset_triggered is True
    assert res_gap.window_observations == 1
    assert res_gap.has_sufficient_history is False
    # Must NOT leak pre-gap TP2=8.5 or Oil_temp=75.0 into rolling/lag/diff features
    assert res_gap.features_dict["TP2_lag_1"] == pytest.approx(-0.012, abs=1e-5)
    assert res_gap.features_dict["TP2_rolling_mean_5min"] == pytest.approx(-0.012, abs=1e-5)
    assert res_gap.features_dict["TP2_rolling_std_1min"] == pytest.approx(0.0, abs=1e-6)
    assert res_gap.features_dict["temp_change_1min"] == pytest.approx(0.0, abs=1e-6)


def test_feature_and_prediction_parity_against_verified_notebook_samples():
    """Feed a continuous 45-row segment from test split (including Failure #4) and verify exact parity."""
    parquet_path = PROJECT_ROOT / "data" / "processed" / "metroguard_processed.parquet"
    df = pd.read_parquet(parquet_path)
    te = df[df["split"] == "test"].reset_index(drop=True)

    # Pick a 45-row continuous slice inside Failure #4 (where segment_id is constant)
    fail_indices = te.index[te["failure"] == 1].tolist()
    start_idx = fail_indices[100]
    slice_df = te.iloc[start_idx : start_idx + 45].copy()
    assert slice_df["segment_id"].nunique() == 1, "Slice must be a single continuous segment"

    feature_order = _load_feature_order()
    fe_svc = FeatureEngineeringService(feature_order=feature_order, window_size=30, min_history_rows=30)

    cls_model = joblib.load(PROJECT_ROOT / "models" / "metroguard_xgb_model.joblib")
    rul_model = joblib.load(PROJECT_ROOT / "models" / "metroguard_rul_regressor.joblib")

    max_feat_diffs = {}
    for step_i, (_, row) in enumerate(slice_df.iterrows()):
        payload = {"timestamp": row["timestamp"].to_pydatetime()}
        for c in RAW_COLS:
            payload[c] = float(row[c])
        obs = SensorObservation(**payload)
        res = fe_svc.ingest_and_compute(obs)

        # After 30 rows of warm-up, all rolling windows (including 5-min=30 rows) match full-segment parquet!
        if step_i >= 30:
            for col in feature_order:
                diff = abs(res.features_dict[col] - float(row[col]))
                max_feat_diffs[col] = max(max_feat_diffs.get(col, 0.0), diff)

            # Also verify classifier and regressor parity on the exact notebook row
            expected_X = pd.DataFrame([row[feature_order].to_dict()], columns=feature_order).astype(np.float32)
            p_backend = float(cls_model.predict_proba(res.features_df)[0, 1])
            p_notebook = float(cls_model.predict_proba(expected_X)[0, 1])
            assert p_backend == pytest.approx(p_notebook, abs=1e-6)

            r_backend = float(np.clip(rul_model.predict(res.features_df)[0], 0.0, 12.0))
            r_notebook = float(np.clip(rul_model.predict(expected_X)[0], 0.0, 12.0))
            assert r_backend == pytest.approx(r_notebook, abs=1e-6)

    overall_max_diff = max(max_feat_diffs.values())
    # Raw parquet inputs were stored as float32 after float64 round(4), so 1 ULP at 4th decimal (1.001e-4) is expected
    assert overall_max_diff < 2e-4, f"Feature parity diff too large: {overall_max_diff}"
