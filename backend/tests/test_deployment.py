"""Deployment hardening tests for Render production readiness."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"


def _parse_pinned_requirements(req_path: Path) -> dict[str, str]:
    pkgs: dict[str, str] = {}
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith("-r"):
            continue
        if "==" in line:
            name, version = line.split("==", 1)
            pkgs[name.strip().lower()] = version.strip()
    return pkgs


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


def test_production_requirements_include_uvicorn_and_exclude_notebooks():
    prod_reqs = _parse_pinned_requirements(BACKEND_DIR / "requirements.txt")
    required_runtime = {
        "fastapi",
        "uvicorn",
        "pydantic",
        "pydantic-settings",
        "python-dotenv",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "xgboost",
        "joblib",
    }
    missing = required_runtime - set(prod_reqs)
    assert not missing, f"Missing production dependencies in backend/requirements.txt: {missing}"
    assert prod_reqs["uvicorn"] == "0.54.0"
    assert prod_reqs["fastapi"] == "0.162.5"

    forbidden_notebook_deps = {
        "ipython",
        "ipykernel",
        "jupyter_client",
        "matplotlib",
        "seaborn",
        "nbformat",
        "lightgbm",
        "pyarrow",
        "pytest",
    }
    present_extra = forbidden_notebook_deps & set(prod_reqs)
    assert not present_extra, f"Unexpected notebook/dev dependencies in backend/requirements.txt: {present_extra}"


def test_uvicorn_module_importable_and_render_yaml_consistent():
    assert importlib.util.find_spec("uvicorn") is not None
    assert importlib.util.find_spec("fastapi") is not None

    ver_proc = subprocess.run(
        [sys.executable, "-m", "uvicorn", "--version"],
        cwd=str(BACKEND_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "uvicorn" in ver_proc.stdout.lower()

    render_yaml = (REPO_ROOT / "render.yaml").read_text(encoding="utf-8")
    assert "rootDir: backend" in render_yaml
    assert "pip install -r requirements.txt" in render_yaml
    assert "python -m uvicorn app.main:app --host 0.0.0.0 --port $PORT" in render_yaml
    assert 'value: "3.10.11"' in render_yaml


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
