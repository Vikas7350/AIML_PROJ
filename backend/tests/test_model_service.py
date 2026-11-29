"""Unit tests for ModelService loading, schema checks, and version/artifact errors."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from app.services.model_service import ModelService

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_model_service_loads_exported_artifacts():
    svc = ModelService(PROJECT_ROOT / "models")
    svc.load()

    assert svc.is_ready is True
    assert len(svc.feature_order) == 30
    assert svc.classification_threshold == pytest.approx(0.008337954059243202, rel=1e-9)
    assert svc.rul_cap_hours == 12.0
    assert svc.version_warnings == []


def test_model_service_raises_clear_error_when_artifacts_missing(tmp_path: Path):
    svc = ModelService(tmp_path)
    with pytest.raises(FileNotFoundError, match="Required metadata file missing"):
        svc.load()


def test_model_service_clips_rul_and_applies_threshold():
    svc = ModelService(PROJECT_ROOT / "models")
    svc.load()

    sample_path = PROJECT_ROOT / "data" / "processed" / "verify_sample.parquet"
    X_sample = pd.read_parquet(sample_path)[svc.feature_order].iloc[[0]]
    out = svc.predict(X_sample)

    assert 0.0 <= out["failure_probability"] <= 1.0
    assert out["predicted_failure_state"] in (0, 1)
    assert 0.0 <= out["rul_estimate_hours"] <= 12.0
