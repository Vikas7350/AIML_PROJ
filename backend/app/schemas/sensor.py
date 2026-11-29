"""Pydantic schemas for raw sensor telemetry ingestion."""

from __future__ import annotations

from datetime import datetime
from typing import Dict
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.utils.validators import (
    normalize_timestamp,
    validate_binary_signal,
    validate_finite_number,
)

ANALOGUE_SENSOR_NAMES = (
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
)

DIGITAL_SENSOR_NAMES = (
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
)


class SensorObservation(BaseModel):
    """Single timestamped MetroPT-3 telemetry observation (15 raw sensors + timestamp)."""

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime = Field(..., description="Observation timestamp (ISO-8601 format)")

    # 7 Analogue sensors
    TP2: float = Field(..., description="Compressor head pressure (bar)")
    TP3: float = Field(..., description="Pneumatic control panel pressure (bar)")
    H1: float = Field(..., description="Cyclonic separator pressure drop (bar)")
    DV_pressure: float = Field(..., description="Air dryer discharge pressure drop (bar)")
    Reservoirs: float = Field(..., description="Downstream air reservoir pressure (bar)")
    Oil_temperature: float = Field(..., description="Compressor oil temperature (deg C)")
    Motor_current: float = Field(..., description="Compressor drive motor current (A)")

    # 8 Digital binary sensors
    COMP: float = Field(..., description="Air intake valve electrical signal (0/1)")
    DV_eletric: float = Field(..., description="Compressor outlet discharge valve signal (0/1)")
    Towers: float = Field(..., description="Active drying tower selector (0/1)")
    MPG: float = Field(..., description="Pressure governor start signal (0/1)")
    LPS: float = Field(..., description="Low pressure switch alarm (0/1)")
    Pressure_switch: float = Field(..., description="Air drying tower discharge switch (0/1)")
    Oil_level: float = Field(..., description="Compressor oil level switch (0/1)")
    Caudal_impulses: float = Field(..., description="Air flowmeter pulse signal (0/1)")

    @field_validator("timestamp", mode="before")
    @classmethod
    def _parse_timestamp(cls, v: datetime | str) -> datetime:
        return normalize_timestamp(v)

    @field_validator(*ANALOGUE_SENSOR_NAMES)
    @classmethod
    def _check_analogue(cls, v: float, info) -> float:
        return validate_finite_number(v, info.field_name)

    @field_validator(*DIGITAL_SENSOR_NAMES)
    @classmethod
    def _check_digital(cls, v: float, info) -> float:
        return validate_binary_signal(v, info.field_name)


class SensorIngestResponse(BaseModel):
    """Response returned by POST /api/sensor-data after causal feature calculation."""

    timestamp: datetime
    window_observations: int
    min_history_required: int
    has_sufficient_history: bool
    gap_reset_triggered: bool
    dt_seconds: float
    engineered_features: Dict[str, float]
