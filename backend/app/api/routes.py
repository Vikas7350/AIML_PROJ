"""FastAPI route definitions for MetroGuard AI."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Query, Request, status

from app.schemas.prediction import (
    HealthResponse,
    HistoryResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from app.schemas.sensor import SensorIngestResponse, SensorObservation

logger = logging.getLogger("metroguard.api")
router = APIRouter()


def _get_services(request: Request):
    return (
        request.app.state.settings,
        request.app.state.model_service,
        request.app.state.feature_service,
        request.app.state.history_service,
        request.app.state.prediction_service,
    )


@router.get("/", tags=["General"])
def root(request: Request) -> dict:
    """Basic backend information."""
    settings, model_service, *_ = _get_services(request)
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "status": "running",
        "models_ready": model_service.is_ready,
        "endpoints": {
            "health": "/health",
            "model_info": "/api/model-info",
            "sensor_data": "/api/sensor-data",
            "predict": "/api/predict",
            "history": "/api/history",
            "reset": "/api/reset",
        },
    }


@router.get("/health", response_model=HealthResponse, tags=["General"])
def health(request: Request) -> HealthResponse:
    """API and model readiness check."""
    _, model_service, *_ = _get_services(request)
    cls_loaded = model_service.classifier is not None
    rul_loaded = model_service.regressor is not None
    ready = model_service.is_ready
    return HealthResponse(
        status="ok" if ready else "degraded",
        classifier_loaded=cls_loaded,
        regressor_loaded=rul_loaded,
        models_ready=ready,
        classifier_version=model_service.classifier_meta.get("dependency_versions", {}).get("xgboost"),
        regressor_version=model_service.regressor_meta.get("dependency_versions", {}).get("scikit_learn"),
        version_warnings=model_service.version_warnings,
    )


@router.get("/api/model-info", response_model=ModelInfoResponse, tags=["Model"])
def model_info(request: Request) -> ModelInfoResponse:
    """Return loaded model types, versions, feature order, threshold, and scientific limitations."""
    settings, model_service, *_ = _get_services(request)
    if not model_service.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models are not loaded or failed readiness validation.",
        )

    cls_meta = model_service.classifier_meta
    rul_meta = model_service.regressor_meta
    fdefs = model_service.feature_defs

    return ModelInfoResponse(
        project=cls_meta.get("project", "MetroGuard AI"),
        classifier={
            "model_name": cls_meta.get("model_name"),
            "algorithm": cls_meta.get("model_algorithm"),
            "target_definition": cls_meta.get("target_definition"),
            "library_version": cls_meta.get("dependency_versions", {}).get("xgboost"),
            "training_date_utc": cls_meta.get("training_date_utc"),
            "evaluation_metrics": cls_meta.get("evaluation_metrics"),
        },
        regressor={
            "model_name": rul_meta.get("model_name"),
            "algorithm": rul_meta.get("model_algorithm"),
            "target_definition": rul_meta.get("target_definition"),
            "library_version": rul_meta.get("dependency_versions", {}).get("scikit_learn"),
            "training_date_utc": rul_meta.get("training_date_utc"),
            "evaluation_metrics": rul_meta.get("evaluation_metrics"),
        },
        feature_count=len(model_service.feature_order),
        feature_names=model_service.feature_order,
        analogue_sensors=list(fdefs.get("analogue_sensors", [])),
        digital_sensors=list(fdefs.get("digital_sensors", [])),
        excluded_calendar_features=list(fdefs.get("excluded_calendar_features", [])),
        classification_threshold=model_service.classification_threshold,
        rul_cap_hours=model_service.rul_cap_hours,
        rolling_window_size=settings.rolling_window_size,
        gap_threshold_seconds=settings.gap_threshold_seconds,
        limitations=[
            "Classifier detects active air-leak stress (failure-state detection), not long-horizon future failure prediction.",
            "RUL regressor predicts a bounded 0-12 hour advisory estimate trained on only 4 documented MetroPT-3 failure episodes.",
            "Negative Test R^2 (-0.0165) was observed on Cycle 4 due to covariate shift and >97.7% healthy 12h plateau variance.",
            "RUL output must never override the primary XGBoost classifier or trigger autonomous safety shutdowns.",
        ],
    )


@router.post("/api/sensor-data", response_model=SensorIngestResponse, tags=["Telemetry"])
def ingest_sensor_data(obs: SensorObservation, request: Request) -> SensorIngestResponse:
    """Validate raw sensor observation, update causal rolling window, and return engineered features."""
    _, model_service, _, _, prediction_service = _get_services(request)
    if not model_service.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models and feature schema are not ready.",
        )
    try:
        return prediction_service.ingest_sensor_data(obs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception:
        logger.exception("Unexpected error in /api/sensor-data")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal telemetry ingestion error.",
        )


@router.post("/api/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(obs: SensorObservation, request: Request) -> PredictionResponse:
    """Ingest raw sensor reading, compute 30 causal features, and return classification + advisory RUL."""
    _, model_service, _, _, prediction_service = _get_services(request)
    if not model_service.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models are not loaded.",
        )
    try:
        return prediction_service.predict(obs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception:
        logger.exception("Unexpected prediction error in /api/predict")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal prediction error.",
        )


@router.get("/api/history", response_model=HistoryResponse, tags=["Prediction"])
def get_history(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500, description="Number of most recent predictions to return"),
) -> HistoryResponse:
    """Return recent predictions stored in memory (newest first)."""
    settings, _, _, history_service, _ = _get_services(request)
    items = history_service.list_recent(limit=limit)
    return HistoryResponse(count=len(items), max_items=settings.history_max_items, predictions=items)


@router.post("/api/reset", tags=["Telemetry"])
def reset_state(request: Request) -> dict:
    """Reset the rolling sensor window and in-memory prediction history (for replay/testing)."""
    _, _, feature_service, history_service, _ = _get_services(request)
    feature_service.reset()
    history_service.clear()
    return {"status": "reset", "window_observations": 0, "history_count": 0}
