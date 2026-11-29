"""FastAPI endpoint integration tests for MetroGuard AI backend."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_root_health_and_model_info_endpoints(client: TestClient):
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["models_ready"] is True

    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["classifier_loaded"] is True
    assert h["regressor_loaded"] is True

    r_info = client.get("/api/model-info")
    assert r_info.status_code == 200
    info = r_info.json()
    assert info["feature_count"] == 30
    assert len(info["feature_names"]) == 30
    assert info["classification_threshold"] == pytest.approx(0.008337954059243202, rel=1e-9)
    assert info["rul_cap_hours"] == 12.0
    assert any("failure-state detection" in lim for lim in info["limitations"])


def test_input_validation_errors(client: TestClient, base_observation: dict):
    # Missing sensor value
    missing = dict(base_observation)
    missing.pop("TP2")
    assert client.post("/api/predict", json=missing).status_code == 422

    # Invalid timestamp
    bad_ts = dict(base_observation)
    bad_ts["timestamp"] = "not-a-timestamp"
    assert client.post("/api/predict", json=bad_ts).status_code == 422

    # Non-binary digital sensor
    bad_digital = dict(base_observation)
    bad_digital["COMP"] = 2.0
    assert client.post("/api/predict", json=bad_digital).status_code == 422

    # Non-monotonic backwards timestamp
    assert client.post("/api/predict", json=base_observation).status_code == 200
    backwards = dict(base_observation)
    backwards["timestamp"] = "2020-07-12T06:58:00"
    r_back = client.post("/api/predict", json=backwards)
    assert r_back.status_code == 422
    assert "Non-monotonic timestamp" in r_back.json()["detail"]


def test_sensor_data_ingestion_and_rolling_history_workflow(client: TestClient, base_observation: dict):
    t0 = datetime(2020, 7, 12, 6, 50, 0)
    for i in range(30):
        obs = dict(base_observation)
        obs["timestamp"] = (t0 + timedelta(seconds=10 * i)).isoformat()
        r = client.post("/api/sensor-data", json=obs)
        assert r.status_code == 200
        body = r.json()
        assert body["window_observations"] == i + 1
        assert body["has_sufficient_history"] is (i >= 29)
        assert len(body["engineered_features"]) == 30

    # Now predict on 31st observation (10s later)
    obs31 = dict(base_observation)
    obs31["timestamp"] = (t0 + timedelta(seconds=300)).isoformat()
    r_pred = client.post("/api/predict", json=obs31)
    assert r_pred.status_code == 200
    pred = r_pred.json()
    assert pred["window_observations"] == 30
    assert pred["has_sufficient_history"] is True
    assert pred["predicted_failure_state"] in (0, 1)
    assert 0.0 <= pred["failure_probability"] <= 1.0
    assert 0.0 <= pred["rul_estimate_hours"] <= 12.0
    assert "Experimental advisory" in pred["rul_advisory_disclaimer"]

    # Check history endpoint
    r_hist = client.get("/api/history?limit=10")
    assert r_hist.status_code == 200
    hist = r_hist.json()
    assert hist["count"] == 1
    assert hist["predictions"][0]["timestamp"] == obs31["timestamp"]


def test_real_failure_4_detection_and_rul_never_overrides_classifier(client: TestClient):
    """Feed 32 consecutive Failure #4 observations and verify classifier detects state 1 while RUL stays clipped."""
    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "metroguard_processed.parquet")
    te = df[df["split"] == "test"].reset_index(drop=True)
    fail_rows = te[te["failure"] == 1].iloc[100:132]

    raw_cols = [
        "TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current",
        "COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses",
    ]
    last_pred = None
    for _, row in fail_rows.iterrows():
        payload = {"timestamp": row["timestamp"].isoformat()}
        for c in raw_cols:
            payload[c] = float(row[c])
        r = client.post("/api/predict", json=payload)
        assert r.status_code == 200
        last_pred = r.json()

    assert last_pred is not None
    assert last_pred["has_sufficient_history"] is True
    assert last_pred["failure_probability"] >= last_pred["classification_threshold"]
    assert last_pred["predicted_failure_state"] == 1
    assert last_pred["failure_status"] == "ACTIVE_AIR_LEAK_STRESS"
    # Even if RUL outputs ~11.98h under Cycle 4 shift, classifier state remains 1 (never overridden!)
    assert 0.0 <= last_pred["rul_estimate_hours"] <= 12.0


def test_returns_503_when_models_missing(tmp_path: Path, base_observation: dict):
    bad_settings = Settings(models_dir=tmp_path)
    app_broken = create_app(custom_settings=bad_settings, fail_on_model_error=False)
    with TestClient(app_broken) as tc:
        assert tc.get("/health").json()["models_ready"] is False
        assert tc.get("/api/model-info").status_code == 503
        assert tc.post("/api/predict", json=base_observation).status_code == 503
