"""Input validation helpers for telemetry timestamps and sensor readings."""

from __future__ import annotations

import math
from datetime import datetime, timezone


def validate_finite_number(value: float, field_name: str) -> float:
    """Ensure numeric sensor readings are finite floats (not NaN or Inf)."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a numeric value, not boolean.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{field_name} must be a finite number (got {value}).")
    return fval


def validate_binary_signal(value: float, field_name: str) -> float:
    """Ensure digital sensor readings are binary 0 or 1."""
    fval = validate_finite_number(value, field_name)
    if fval not in (0.0, 1.0):
        raise ValueError(f"{field_name} must be binary (0 or 1), got {value}.")
    return fval


def normalize_timestamp(ts: datetime | str) -> datetime:
    """Parse and normalize timestamp to naive UTC/wall-clock datetime for consistent diffing."""
    if isinstance(ts, str):
        ts_str = ts.strip()
        if not ts_str:
            raise ValueError("timestamp cannot be empty.")
        try:
            parsed = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"Invalid ISO timestamp '{ts}': {exc}") from exc
    elif isinstance(ts, datetime):
        parsed = ts
    else:
        raise ValueError(f"Unsupported timestamp type: {type(ts).__name__}")

    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed
