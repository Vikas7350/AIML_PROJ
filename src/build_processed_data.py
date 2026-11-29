"""Build gap-aware, leakage-free processed dataset in data/processed/ without modifying original files."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.features import (
    MODEL_FEATURE_COLS,
    assign_chronological_splits,
    assign_early_warning_targets,
    assign_failure_labels,
    compute_gap_aware_features,
    load_raw_metropt3,
)


def main() -> None:
    t0 = time.time()
    raw_path = ROOT / "metroguard_ai" / "data" / "MetroPT3(AirCompressor).csv"
    out_dir = ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw CSV: {raw_path}")
    df = load_raw_metropt3(str(raw_path))
    df = assign_failure_labels(df)
    df["split"] = assign_chronological_splits(df)
    df = compute_gap_aware_features(df, split_col=df["split"], gap_threshold_sec=60.0)

    ew_df = assign_early_warning_targets(df, horizons_minutes=(15, 30, 60), recovery_hours=2.0)
    df = pd.concat([df, ew_df], axis=1)

    # Optimize dtypes for fast CPU loading
    for col in MODEL_FEATURE_COLS:
        if df[col].dtype == np.float64:
            df[col] = df[col].astype(np.float32)

    out_path = out_dir / "metroguard_processed.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Saved {out_path} ({out_path.stat().st_size / (1024**2):.2f} MB) in {time.time() - t0:.2f}s")

    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp]
        print(
            f"Split={sp:5s} | rows={len(sub):>9,} | "
            f"date=[{sub['timestamp'].min()} .. {sub['timestamp'].max()}] | "
            f"failures={int(sub['failure'].sum()):>6,} ({sub['failure'].mean()*100:.3f}%) | "
            f"events={sorted(sub.loc[sub['failure_event_id']>0, 'failure_event_id'].unique().tolist())}"
        )


if __name__ == "__main__":
    main()
