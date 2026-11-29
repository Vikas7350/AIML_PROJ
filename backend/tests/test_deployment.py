"""Deployment hardening tests for Render production readiness."""

from __future__ import annotations

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_settings_reads_render_port_and_normalizes_cors(monkeypatch):
    monkeypatch.setenv("PORT", "10000")
    monkeypatch.setenv("METROGUARD_ENVIRONMENT", "production")
    monkeypatch.setenv(
        "METROGUARD_CORS_ORIGINS",
        "https://metroguard.vercel.app/, http://localhost:5173 ",
    )
    cfg = Settings(_env_file=None)
    assert cfg.port == 10000
    assert cfg.host == "0.0.0.0"
    assert cfg.is_production is True
    assert cfg.get_cors_origins_list() == [
        "https://metroguard.vercel.app",
        "http://localhost:5173",
    ]


def test_production_forbids_wildcard_cors():
    cfg = Settings(
        _env_file=None,
        environment="production",
        cors_origins="*",
    )
    with pytest.raises(ValueError, match="Wildcard"):
        cfg.get_cors_origins_list()


def test_app_has_debug_disabled_and_redacts_internal_500(base_observation):
    cfg = Settings(
        _env_file=None,
        environment="production",
        cors_origins="https://metroguard.vercel.app",
    )
    app = create_app(custom_settings=cfg, fail_on_model_error=True)
    assert app.debug is False
    assert Path(cfg.models_dir).exists()

    with TestClient(app) as tc:
        # Force an unexpected internal error to verify no paths/tracebacks leak in HTTP detail
        def _boom(_obs):
            raise RuntimeError("C:\\secret\\local\\path\\boom")

        app.state.prediction_service.predict = _boom
        resp = tc.post("/api/predict", json=base_observation)
        assert resp.status_code == 500
        detail = resp.json()["detail"]
        assert detail == "Internal prediction error."
        assert "C:\\secret" not in detail
