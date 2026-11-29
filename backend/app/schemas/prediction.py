"""Pydantic schemas for prediction, model metadata, and history responses."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict


class PredictionResponse(BaseModel):
    """Structured prediction response combining primary classifier and advisory RUL regressor."""

    timestamp: datetime
    failure_probability: float
    predicted_failure_state: int
    failure_status: str
    classification_threshold: float
    rul_estimate_hours: float
    rul_cap_hours: float
    rul_advisory_disclaimer: str
    window_observations: int
    min_history_required: int
    has_sufficient_history: bool
    gap_reset_triggered: bool
    history_note: str


class HealthResponse(BaseModel):
    """Readiness check response."""

    status: str
    classifier_loaded: bool
    regressor_loaded: bool
    models_ready: bool
    classifier_version: Optional[str] = None
    regressor_version: Optional[str] = None
    version_warnings: List[str] = []


class ModelInfoResponse(BaseModel):
    """Detailed metadata about loaded classifier, RUL regressor, features, and limitations."""

    model_config = ConfigDict(protected_namespaces=())

    project: str
    classifier: Dict[str, Any]
    regressor: Dict[str, Any]
    feature_count: int
    feature_names: List[str]
    analogue_sensors: List[str]
    digital_sensors: List[str]
    excluded_calendar_features: List[str]
    classification_threshold: float
    rul_cap_hours: float
    rolling_window_size: int
    gap_threshold_seconds: float
    limitations: List[str]


class HistoryResponse(BaseModel):
    """Recent predictions recorded by the backend."""

    count: int
    max_items: int
    predictions: List[PredictionResponse]
