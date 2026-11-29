"""Causal, gap-aware rolling feature engineering matching notebooks 03-09."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from threading import Lock
from typing import Deque, Dict, List, Optional

import numpy as np
import pandas as pd

from app.schemas.sensor import SensorObservation


@dataclass
class _BufferedRow:
    timestamp: datetime
    TP2: float
    TP3: float
    H1: float
    DV_pressure: float
    Reservoirs: float
    Oil_temperature: float
    Motor_current: float
    COMP: float
    DV_eletric: float
    Towers: float
    MPG: float
    LPS: float
    Pressure_switch: float
    Oil_level: float
    Caudal_impulses: float
    motor_active: int


@dataclass
class FeatureEngineeringResult:
    features_df: pd.DataFrame
    features_dict: Dict[str, float]
    window_observations: int
    min_history_required: int
    has_sufficient_history: bool
    gap_reset_triggered: bool
    dt_seconds: float


class FeatureEngineeringService:
    """Maintains a trailing 30-row chronological buffer with >60s gap resets."""

    def __init__(
        self,
        feature_order: List[str],
        window_size: int = 30,
        min_history_rows: int = 30,
        gap_threshold_seconds: float = 60.0,
    ) -> None:
        self.feature_order = list(feature_order)
        self.window_size = int(window_size)
        self.min_history_rows = int(min_history_rows)
        self.gap_threshold_seconds = float(gap_threshold_seconds)
        self._buffer: Deque[_BufferedRow] = deque(maxlen=self.window_size)
        self._last_timestamp: Optional[datetime] = None
        self._lock = Lock()

    def reset(self) -> None:
        with self._lock:
            self._buffer.clear()
            self._last_timestamp = None

    @property
    def current_window_size(self) -> int:
        with self._lock:
            return len(self._buffer)

    @staticmethod
    def _sample_std(values: List[float]) -> float:
        """Sample standard deviation (ddof=1) matching pandas.Series.rolling.std()."""
        n = len(values)
        if n < 2:
            return 0.0
        mean_v = sum(values) / n
        var_v = sum((x - mean_v) ** 2 for x in values) / (n - 1)
        return math.sqrt(max(0.0, var_v))

    def ingest_and_compute(self, obs: SensorObservation) -> FeatureEngineeringResult:
        """Validate monotonic timestamp, reset on >60s gap, append observation, and compute 30 causal features."""
        with self._lock:
            gap_reset = False
            if self._last_timestamp is None:
                dt_seconds = 10.0
            else:
                dt_seconds = (obs.timestamp - self._last_timestamp).total_seconds()
                if dt_seconds < 0.0:
                    raise ValueError(
                        f"Non-monotonic timestamp: {obs.timestamp.isoformat()} precedes "
                        f"last observation {self._last_timestamp.isoformat()}."
                    )
                if dt_seconds > self.gap_threshold_seconds:
                    self._buffer.clear()
                    gap_reset = True

            motor_active = 1 if obs.Motor_current > 1.0 else 0
            row = _BufferedRow(
                timestamp=obs.timestamp,
                TP2=float(obs.TP2),
                TP3=float(obs.TP3),
                H1=float(obs.H1),
                DV_pressure=float(obs.DV_pressure),
                Reservoirs=float(obs.Reservoirs),
                Oil_temperature=float(obs.Oil_temperature),
                Motor_current=float(obs.Motor_current),
                COMP=float(obs.COMP),
                DV_eletric=float(obs.DV_eletric),
                Towers=float(obs.Towers),
                MPG=float(obs.MPG),
                LPS=float(obs.LPS),
                Pressure_switch=float(obs.Pressure_switch),
                Oil_level=float(obs.Oil_level),
                Caudal_impulses=float(obs.Caudal_impulses),
                motor_active=motor_active,
            )
            self._buffer.append(row)
            self._last_timestamp = obs.timestamp

            rows = list(self._buffer)
            n = len(rows)

            tp2_all = [r.TP2 for r in rows]
            mc_all = [r.Motor_current for r in rows]
            oil_all = [r.Oil_temperature for r in rows]
            act_all = [float(r.motor_active) for r in rows]

            tp2_6 = tp2_all[-6:]
            mc_6 = mc_all[-6:]
            oil_6 = oil_all[-6:]

            # Exact causal formulas matching src/features.py
            pressure_diff = round(row.TP3 - row.Reservoirs, 4)
            pressure_ratio = round(row.TP2 / (row.TP3 + 0.1), 4)
            motor_power = round(row.Motor_current * row.TP2, 4)

            temp_change_1min = round(oil_all[-1] - oil_all[-7], 3) if n >= 7 else 0.0
            tp2_lag_1 = round(tp2_all[-2], 4) if n >= 2 else round(tp2_all[-1], 4)
            mc_lag_1 = round(mc_all[-2], 4) if n >= 2 else round(mc_all[-1], 4)

            raw_dict: Dict[str, float] = {
                "TP2": row.TP2,
                "TP3": row.TP3,
                "H1": row.H1,
                "DV_pressure": row.DV_pressure,
                "Reservoirs": row.Reservoirs,
                "Oil_temperature": row.Oil_temperature,
                "Motor_current": row.Motor_current,
                "COMP": row.COMP,
                "DV_eletric": row.DV_eletric,
                "Towers": row.Towers,
                "MPG": row.MPG,
                "LPS": row.LPS,
                "Pressure_switch": row.Pressure_switch,
                "Oil_level": row.Oil_level,
                "Caudal_impulses": row.Caudal_impulses,
                "pressure_diff_TP3_Reservoirs": pressure_diff,
                "pressure_ratio_TP2_TP3": pressure_ratio,
                "motor_power_proxy": motor_power,
                "temp_change_1min": temp_change_1min,
                "motor_active": float(motor_active),
                "TP2_rolling_mean_1min": round(sum(tp2_6) / len(tp2_6), 4),
                "TP2_rolling_std_1min": round(self._sample_std(tp2_6), 4),
                "Motor_current_rolling_mean_1min": round(sum(mc_6) / len(mc_6), 4),
                "Motor_current_rolling_std_1min": round(self._sample_std(mc_6), 4),
                "Oil_temp_rolling_mean_1min": round(sum(oil_6) / len(oil_6), 4),
                "TP2_lag_1": tp2_lag_1,
                "Motor_current_lag_1": mc_lag_1,
                "TP2_rolling_mean_5min": round(sum(tp2_all) / n, 4),
                "Oil_temp_rolling_mean_5min": round(sum(oil_all) / n, 4),
                "motor_duty_5min": round(sum(act_all) / n, 4),
            }

            ordered_dict = {k: float(np.float32(raw_dict[k])) for k in self.feature_order}
            features_df = pd.DataFrame([ordered_dict], columns=self.feature_order).astype(np.float32)

            return FeatureEngineeringResult(
                features_df=features_df,
                features_dict=ordered_dict,
                window_observations=n,
                min_history_required=self.min_history_rows,
                has_sufficient_history=(n >= self.min_history_rows),
                gap_reset_triggered=gap_reset,
                dt_seconds=float(dt_seconds),
            )
