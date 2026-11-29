"""Pytest fixtures and path setup for MetroGuard AI backend tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.main import create_app


@pytest.fixture()
def client() -> TestClient:
    """Create a fresh TestClient with initialized lifespan state per test."""
    test_settings = Settings(models_dir=PROJECT_ROOT / "models")
    app = create_app(custom_settings=test_settings, fail_on_model_error=True)
    with TestClient(app) as tc:
        yield tc


@pytest.fixture()
def base_observation() -> dict:
    """Valid baseline normal sensor observation."""
    return {
        "timestamp": "2020-07-12T06:58:15",
        "TP2": -0.014,
        "TP3": 9.878,
        "H1": 9.868,
        "DV_pressure": -0.018,
        "Reservoirs": 9.88,
        "Oil_temperature": 72.5,
        "Motor_current": 3.81,
        "COMP": 1.0,
        "DV_eletric": 0.0,
        "Towers": 1.0,
        "MPG": 1.0,
        "LPS": 0.0,
        "Pressure_switch": 1.0,
        "Oil_level": 1.0,
        "Caudal_impulses": 1.0,
    }
