"""Leakage-free, gap-aware feature engineering and labeling utilities for MetroPT-3."""

from __future__ import annotations

import numpy as np
import pandas as pd

ANALOGUE_COLS = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
]

DIGITAL_COLS = [
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
]

FAILURE_WINDOWS = [
    ("Failure 1 (Air Leak)", "2020-04-18 00:00:00", "2020-04-18 23:59:00"),
    ("Failure 2 (Air Leak)", "2020-05-29 23:30:00", "2020-05-30 06:00:00"),
    ("Failure 3 (Air Leak)", "2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    ("Failure 4 (Air Leak)", "2020-07-15 14:30:00", "2020-07-15 19:00:00"),
]

# Chronological split boundaries
# Validation starts 2020-06-02 00:00:00 (3.4 days before Failure 3, giving pre-failure context)
# Test starts at index 1,150,000 (2020-07-12 06:41:43), matching Person 1's exact test boundary
VAL_START_TIMESTAMP = "2020-06-02 00:00:00"
TEST_SPLIT_IDX = 1_150_000

CALENDAR_COLS = ["dayofweek", "hour_sin", "hour_cos"]

ENGINEERED_SENSOR_COLS = [
    "pressure_diff_TP3_Reservoirs",
    "pressure_ratio_TP2_TP3",
    "motor_power_proxy",
    "temp_change_1min",
    "motor_active",
    "TP2_rolling_mean_1min",
    "TP2_rolling_std_1min",
    "Motor_current_rolling_mean_1min",
    "Motor_current_rolling_std_1min",
    "Oil_temp_rolling_mean_1min",
    "TP2_lag_1",
    "Motor_current_lag_1",
    "TP2_rolling_mean_5min",
    "Oil_temp_rolling_mean_5min",
    "motor_duty_5min",
]

MODEL_FEATURE_COLS = ANALOGUE_COLS + DIGITAL_COLS + ENGINEERED_SENSOR_COLS
MODEL_CONTINUOUS_COLS = [
    c for c in MODEL_FEATURE_COLS if c not in (DIGITAL_COLS + ["motor_active"])
]
MODEL_BINARY_COLS = DIGITAL_COLS + ["motor_active"]


def load_raw_metropt3(csv_path: str) -> pd.DataFrame:
    """Load raw MetroPT-3 CSV, parse timestamps, sort chronologically, and drop Unnamed: 0."""
    df = pd.read_csv(csv_path)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def assign_failure_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Assign binary failure labels and audit-preserved + corrected RUL columns."""
    out = df.copy()
    ts = out["timestamp"]
    is_failure = pd.Series(False, index=out.index)
    event_id = np.zeros(len(out), dtype=np.int8)

    for idx, (_, start, end) in enumerate(FAILURE_WINDOWS, start=1):
        mask = (ts >= start) & (ts <= end)
        is_failure |= mask
        event_id[mask.values] = idx

    out["failure"] = is_failure.astype(np.int8)
    out["failure_event_id"] = event_id

    # Reproduce original buggy RUL_hours solely for audit comparison
    failure_starts = [pd.to_datetime(w[1]) for w in FAILURE_WINDOWS]
    failure_ends = [pd.to_datetime(w[2]) for w in FAILURE_WINDOWS]
    rul_orig = np.zeros(len(out), dtype=np.float32)
    for f_idx, f_start in enumerate(failure_starts):
        prev_start = failure_starts[f_idx - 1] if f_idx > 0 else ts.iloc[0]
        m = (ts <= f_start) & (ts >= prev_start)
        rul_orig[m.values] = ((f_start - ts[m]).dt.total_seconds() / 3600.0).values
    out["RUL_hours_original_audit"] = np.round(rul_orig, 2)

    # Corrected RUL:
    # - During active failure (failure == 1): RUL = 0.0
    # - Before first failure or between prev_end and next_start: hours to next_start
    # - After last failure end: right-censored (NaN, is_censored = 1)
    rul_corr = np.full(len(out), np.nan, dtype=np.float32)
    is_censored = np.zeros(len(out), dtype=np.int8)

    for f_idx, (f_start, f_end) in enumerate(zip(failure_starts, failure_ends)):
        prev_end = failure_ends[f_idx - 1] if f_idx > 0 else ts.iloc[0]
        if f_idx == 0:
            pre_mask = (ts >= prev_end) & (ts < f_start)
        else:
            pre_mask = (ts > prev_end) & (ts < f_start)
        rul_corr[pre_mask.values] = (
            (f_start - ts[pre_mask]).dt.total_seconds() / 3600.0
        ).values
        active_mask = (ts >= f_start) & (ts <= f_end)
        rul_corr[active_mask.values] = 0.0

    post_last_mask = ts > failure_ends[-1]
    is_censored[post_last_mask.values] = 1

    out["RUL_hours_corrected"] = np.round(rul_corr, 3)
    out["RUL_is_censored"] = is_censored
    return out


def assign_chronological_splits(df: pd.DataFrame) -> pd.Series:
    """Assign 'train', 'val', or 'test' strictly chronologically without overlap."""
    split = pd.Series("train", index=df.index, dtype="object")
    val_start_dt = pd.to_datetime(VAL_START_TIMESTAMP)
    val_mask = (df["timestamp"] >= val_start_dt) & (df.index < TEST_SPLIT_IDX)
    test_mask = df.index >= TEST_SPLIT_IDX
    split.loc[val_mask] = "val"
    split.loc[test_mask] = "test"
    return split


def compute_gap_aware_features(
    df: pd.DataFrame,
    split_col: pd.Series | None = None,
    gap_threshold_sec: float = 60.0,
) -> pd.DataFrame:
    """Compute strictly causal physical and rolling features without bridging gaps > 60s or splits.

    Grouping by (split_id, segment_id) guarantees that rolling/lag/diff operations
    never cross >60s telemetry shutdown gaps AND never cross train/val/test boundaries.
    """
    out = df.copy()
    dt = out["timestamp"].diff().dt.total_seconds().fillna(10.0)
    out["dt_seconds"] = dt
    segment_id = (dt > gap_threshold_sec).cumsum()
    out["segment_id"] = segment_id

    if split_col is not None:
        group_key = split_col.astype(str) + "_" + segment_id.astype(str)
    else:
        group_key = segment_id

    # Instantaneous physical features (row-local, zero temporal leakage)
    out["pressure_diff_TP3_Reservoirs"] = (out["TP3"] - out["Reservoirs"]).round(4)
    out["pressure_ratio_TP2_TP3"] = (out["TP2"] / (out["TP3"] + 0.1)).round(4)
    out["motor_power_proxy"] = (out["Motor_current"] * out["TP2"]).round(4)
    out["motor_active"] = (out["Motor_current"] > 1.0).astype(np.int8)

    # Strictly causal segment-bounded lags, diffs, and rolling statistics
    grp_tp2 = out.groupby(group_key, sort=False)["TP2"]
    grp_mc = out.groupby(group_key, sort=False)["Motor_current"]
    grp_oil = out.groupby(group_key, sort=False)["Oil_temperature"]
    grp_act = out.groupby(group_key, sort=False)["motor_active"]

    out["temp_change_1min"] = grp_oil.diff(periods=6).fillna(0.0).round(3)

    out["TP2_rolling_mean_1min"] = (
        grp_tp2.rolling(window=6, min_periods=1).mean().reset_index(level=0, drop=True).round(4)
    )
    out["TP2_rolling_std_1min"] = (
        grp_tp2.rolling(window=6, min_periods=1).std().reset_index(level=0, drop=True).fillna(0.0).round(4)
    )
    out["Motor_current_rolling_mean_1min"] = (
        grp_mc.rolling(window=6, min_periods=1).mean().reset_index(level=0, drop=True).round(4)
    )
    out["Motor_current_rolling_std_1min"] = (
        grp_mc.rolling(window=6, min_periods=1).std().reset_index(level=0, drop=True).fillna(0.0).round(4)
    )
    out["Oil_temp_rolling_mean_1min"] = (
        grp_oil.rolling(window=6, min_periods=1).mean().reset_index(level=0, drop=True).round(4)
    )

    out["TP2_lag_1"] = grp_tp2.shift(1).fillna(out["TP2"]).round(4)
    out["Motor_current_lag_1"] = grp_mc.shift(1).fillna(out["Motor_current"]).round(4)

    # 5-minute causal windows (30 x ~10s steps) capturing sustained compressor stress
    out["TP2_rolling_mean_5min"] = (
        grp_tp2.rolling(window=30, min_periods=1).mean().reset_index(level=0, drop=True).round(4)
    )
    out["Oil_temp_rolling_mean_5min"] = (
        grp_oil.rolling(window=30, min_periods=1).mean().reset_index(level=0, drop=True).round(4)
    )
    out["motor_duty_5min"] = (
        grp_act.rolling(window=30, min_periods=1).mean().reset_index(level=0, drop=True).round(4)
    )

    return out


def assign_early_warning_targets(
    df: pd.DataFrame,
    horizons_minutes: tuple[int, ...] = (15, 30, 60),
    recovery_hours: float = 2.0,
) -> pd.DataFrame:
    """Create Failure_Upcoming_<H>m targets excluding active failure and post-failure recovery rows.

    Returns a DataFrame with:
    - ew_valid_mask: True for strictly pre-failure / normal operational rows outside active failure & recovery
    - Failure_Upcoming_<H>m: 1 if a documented failure starts within (0, H] minutes ahead
    """
    out = pd.DataFrame(index=df.index)
    ts = df["timestamp"]
    valid = df["failure"] == 0

    for _, _, end in FAILURE_WINDOWS:
        end_dt = pd.to_datetime(end)
        rec_mask = (ts > end_dt) & (ts <= end_dt + pd.Timedelta(hours=recovery_hours))
        valid &= ~rec_mask

    out["ew_valid_mask"] = valid.astype(bool)

    failure_starts = [pd.to_datetime(w[1]) for w in FAILURE_WINDOWS]
    for h in horizons_minutes:
        lbl = np.zeros(len(df), dtype=np.int8)
        for s_dt in failure_starts:
            win = (ts >= s_dt - pd.Timedelta(minutes=h)) & (ts < s_dt)
            lbl[win.values] = 1
        out[f"Failure_Upcoming_{h}m"] = lbl

    return out
