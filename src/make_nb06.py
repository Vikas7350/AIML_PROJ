"""Build and execute notebooks/06_anomaly_detection.ipynb."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.nb_runner import build_and_run_notebook, code_cell, md_cell

cells = [
    md_cell(
        """# MetroGuard AI — Stage 2: Unsupervised Anomaly Detection (Isolation Forest)

**Scientific Motivation:** Because MetroPT-3 contains only 4 failure episodes—and Test Failure #4 differs markedly in `DV_pressure` and summer `Oil_temperature` from Failures #1–#3—an unsupervised anomaly detector trained **strictly on normal baseline operation** (`split == "train"` and `failure == 0`) tests whether mechanical deviations can be flagged without memorizing past failure signatures.

### Workflow
1. Fit `StandardScaler` + `IsolationForest` strictly on **normal training data** (`failure == 0` in `train`).
2. Compute continuous anomaly scores `anomaly_score = -decision_function(X)` across `train`, `val` (Failure #3), and `test` (Failure #4).
3. Select a defensible anomaly threshold on `val`, evaluate all classification metrics on `val` and untouched `test`, and analyze false positives during normal operating transitions."""
    ),
    code_cell(
        """import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from src.features import MODEL_FEATURE_COLS
from src.metrics_utils import (
    compute_classification_metrics,
    compute_episode_metrics,
    select_threshold_from_val,
)

plt.style.use("seaborn-v0_8-whitegrid")
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)"""
    ),
    md_cell("## 1. Train Isolation Forest Strictly on Normal Training Telemetry"),
    code_cell(
        """df = pd.read_parquet(ROOT / "data" / "processed" / "metroguard_processed.parquet")
tr_norm = df[(df["split"] == "train") & (df["failure"] == 0)]
va_df = df[df["split"] == "val"]
te_df = df[df["split"] == "test"]

print(f"Normal training rows: {len(tr_norm):,}")
print(f"Val rows: {len(va_df):,} (failures={int(va_df['failure'].sum()):,})")
print(f"Test rows: {len(te_df):,} (failures={int(te_df['failure'].sum()):,})")

scaler = StandardScaler()
X_tr_norm_std = scaler.fit_transform(tr_norm[MODEL_FEATURE_COLS])
X_va_std = scaler.transform(va_df[MODEL_FEATURE_COLS])
X_te_std = scaler.transform(te_df[MODEL_FEATURE_COLS])

t0 = time.time()
iso = IsolationForest(
    n_estimators=200,
    max_samples=50000,
    contamination="auto",
    random_state=42,
    n_jobs=-1,
)
iso.fit(X_tr_norm_std)
fit_time = time.time() - t0
print(f"IsolationForest fit complete in {fit_time:.2f}s")

# Higher score = more anomalous
t1 = time.time()
val_scores = -iso.decision_function(X_va_std)
val_inf_time = time.time() - t1
test_scores = -iso.decision_function(X_te_std)
print(f"Validation inference time: {val_inf_time:.2f}s")"""
    ),
    md_cell(
        """## 2. Anomaly Score Analysis & Threshold Selection on `val`
We compare anomaly score distributions between normal and failure intervals, tune an operating threshold on `val`, and evaluate on both `val` (Failure #3) and untouched `test` (Failure #4)."""
    ),
    code_cell(
        """def summarize_scores(name, y, scores):
    y_arr = np.asarray(y)
    rows = []
    for cls, label in [(0, "Normal"), (1, "Failure")]:
        s = scores[y_arr == cls]
        rows.append({
            "split": name, "class": label, "count": len(s),
            "mean": s.mean(), "median": np.median(s),
            "p90": np.percentile(s, 90), "p95": np.percentile(s, 95), "max": s.max()
        })
    return pd.DataFrame(rows)

score_summary = pd.concat([
    summarize_scores("Val", va_df["failure"], val_scores),
    summarize_scores("Test", te_df["failure"], test_scores),
], ignore_index=True)
display(score_summary.round(4))

# Tune threshold on Val (maximizing F1 on Val PR curve)
val_th_f1 = select_threshold_from_val(va_df["failure"], val_scores, strategy="max_f1")
# Also inspect default IsolationForest threshold (decision_function < 0 => score > 0)
eval_rows = []
for label, y_true, scores, th in [
    ("Val (Max-F1 Thresh)", va_df["failure"], val_scores, val_th_f1),
    ("Val (Default Thresh=0.0)", va_df["failure"], val_scores, 0.0),
    ("Test (Val Max-F1 Thresh)", te_df["failure"], test_scores, val_th_f1),
    ("Test (Default Thresh=0.0)", te_df["failure"], test_scores, 0.0),
]:
    m = compute_classification_metrics(y_true, scores, threshold=th)
    m["evaluation"] = label
    eval_rows.append(m)

eval_df = pd.DataFrame(eval_rows)[[
    "evaluation", "threshold", "prevalence", "accuracy", "precision", "recall",
    "f1_score", "roc_auc", "pr_auc", "specificity", "fpr", "fnr", "tn", "fp", "fn", "tp"
]]
display(eval_df.round(4))

# Event/episode metrics on Test
te_ep = compute_episode_metrics(te_df["failure"], (test_scores >= val_th_f1).astype(int), te_df["timestamp"])
print("Test episode metrics (Val Max-F1 threshold):", te_ep)"""
    ),
    md_cell(
        """## 3. Anomaly Score Visualization & False Positive Analysis
We plot the anomaly score distributions and temporal profile around Failure #3 (`val`) and Failure #4 (`test`), and examine what causes false positives during normal operation."""
    ),
    code_cell(
        """fig, axes = plt.subplots(2, 2, figsize=(15, 9))

# 1. Val score histogram
axes[0, 0].hist(val_scores[va_df["failure"].values == 0], bins=60, density=True, alpha=0.6, label="Normal", color="#2b5c8f")
axes[0, 0].hist(val_scores[va_df["failure"].values == 1], bins=60, density=True, alpha=0.6, label="Failure #3", color="#d9534f")
axes[0, 0].axvline(val_th_f1, color="black", linestyle="--", label=f"Val Thresh ({val_th_f1:.3f})")
axes[0, 0].set_title("Validation Anomaly Score Distribution")
axes[0, 0].set_xlabel("Anomaly Score (-decision_function)")
axes[0, 0].legend()

# 2. Test score histogram
axes[0, 1].hist(test_scores[te_df["failure"].values == 0], bins=60, density=True, alpha=0.6, label="Normal", color="#2b5c8f")
axes[0, 1].hist(test_scores[te_df["failure"].values == 1], bins=60, density=True, alpha=0.6, label="Failure #4", color="#d9534f")
axes[0, 1].axvline(val_th_f1, color="black", linestyle="--", label=f"Val Thresh ({val_th_f1:.3f})")
axes[0, 1].set_title("Test Anomaly Score Distribution (Failure #4)")
axes[0, 1].set_xlabel("Anomaly Score (-decision_function)")
axes[0, 1].legend()

# 3. Zoom around Failure #4 in Test
f4_start = int(np.where(te_df["failure"].values == 1)[0][0])
f4_end = int(np.where(te_df["failure"].values == 1)[0][-1])
w_s, w_e = max(0, f4_start - 1000), min(len(te_df), f4_end + 1000)
axes[1, 0].plot(te_df["timestamp"].iloc[w_s:w_e], test_scores[w_s:w_e], lw=0.8, color="#1f77b4", label="Anomaly Score")
axes[1, 0].axvspan(te_df["timestamp"].iloc[f4_start], te_df["timestamp"].iloc[f4_end], color="red", alpha=0.25, label="Failure #4")
axes[1, 0].axhline(val_th_f1, color="black", linestyle="--", lw=1, label="Threshold")
axes[1, 0].set_title("Test Failure #4 Anomaly Score Timeline")
axes[1, 0].set_ylabel("Anomaly Score")
axes[1, 0].legend()

# 4. Feature comparison of Test False Positives vs True Negatives
fp_mask = (te_df["failure"].values == 0) & (test_scores >= val_th_f1)
tn_mask = (te_df["failure"].values == 0) & (test_scores < val_th_f1)
key_cols = ["TP2", "DV_pressure", "Oil_temperature", "Motor_current", "LPS", "Oil_level"]
fp_cmp = pd.DataFrame({
    "Test_TN_mean": te_df.loc[tn_mask, key_cols].mean(),
    "Test_FP_mean": te_df.loc[fp_mask, key_cols].mean() if fp_mask.sum() > 0 else np.nan,
})
fp_cmp.plot(kind="bar", ax=axes[1, 1], color=["#2b5c8f", "#ff7f0e"])
axes[1, 1].set_title(f"Test Normal (TN={tn_mask.sum():,}) vs False Positives (FP={fp_mask.sum():,})")
axes[1, 1].tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.savefig(FIG_DIR / "06_anomaly_detection.png", dpi=130)
plt.show()
display(fp_cmp.round(4))"""
    ),
    md_cell(
        """### Anomaly Detection Discussion & Limitations
- **Strength:** Trained *without any failure labels*, Isolation Forest assigns substantially higher median anomaly scores to both Failure #3 and Failure #4 than to baseline normal operation.
- **False Positives & Why Not Every Anomaly Is a Failure:** In operational railway telemetry, rare benign regimes—such as cold depot startups, air-dryer tower transitions (`Pressure_switch`, `DV_pressure` spikes), low-oil-level sensor fluctuations (`Oil_level = 0` in July/August), or high summer ambient temperatures—produce high Isolation Forest anomaly scores without constituting an air leak.
- **Role in Architecture:** Unsupervised anomaly scoring is valuable as an auxiliary health/novelty indicator (detecting unprecedented fault modes), while precision-controlled fault alarming requires supervised verification or persistent temporal episode filtering."""
    ),
]

if __name__ == "__main__":
    build_and_run_notebook(
        cells=cells,
        out_path=ROOT / "notebooks" / "06_anomaly_detection.ipynb",
        workdir=ROOT,
        timeout=600,
    )
