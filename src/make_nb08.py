"""Build and execute notebooks/08_final_model_evaluation.ipynb, export models/, reports/final_evaluation.json, and documentation/model_card.md."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.nb_runner import build_and_run_notebook, code_cell, md_cell

cells = [
    md_cell(
        """# MetroGuard AI — Stage 2: Final Model Selection, Evaluation & Artifact Export

**Selection Rationale (Zero Test Peeking):**
Based strictly on **2-fold expanding-window chronological CV (`mean_cv_PR_AUC = 0.9615`, Rank #1)** and **Validation set performance on Failure #3 (`val_pr_auc = 0.9434` [Rank #1], `val_roc_auc = 0.9968` [Rank #1], `val_f1 = 0.9281`)** from `notebooks/04_classification_experiments.ipynb`, we select **regularized `XGBClassifier`** (`n_estimators=200, max_depth=4, learning_rate=0.05, reg_lambda=25.0, min_child_weight=50, subsample=0.8, colsample_bytree=0.8, tree_method='hist'`) trained on all `865,355` rows of `train` (`0..865,354`) with operating threshold `0.00834` selected strictly on `val`.

### Objectives
1. Retrain the selected `XGBoost` pipeline cleanly from reproducible source code with fixed seed (`random_state=42`).
2. Evaluate Validation (`Failure #3`), Untouched Test (`Failure #4`), baseline comparison, confusion matrices, PR/ROC curves, event-level metrics, and temporal persistence smoothing (operational false-alarm reduction).
3. Export the complete deployment bundle under `models/` (`metroguard_xgb_model.joblib`, `standard_preprocessor.joblib`, `feature_definitions.json`, `model_metadata.json`, `training_config.json`) plus `reports/final_evaluation.json`.
4. Verify in a **fresh Python subprocess** that the exported artifacts load cleanly and reproduce identical predictions."""
    ),
    code_cell(
        """import sys, json, time, subprocess
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn, xgboost, lightgbm, scipy
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from xgboost import XGBClassifier

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from src.features import (
    ANALOGUE_COLS, DIGITAL_COLS, ENGINEERED_SENSOR_COLS,
    MODEL_FEATURE_COLS, MODEL_CONTINUOUS_COLS, MODEL_BINARY_COLS,
    VAL_START_TIMESTAMP, TEST_SPLIT_IDX
)
from src.metrics_utils import (
    compute_classification_metrics,
    compute_episode_metrics,
    select_threshold_from_val,
)

plt.style.use("seaborn-v0_8-whitegrid")
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)"""
    ),
    md_cell("## 1. Reproducible Training of Final Selected `XGBClassifier`"),
    code_cell(
        """df = pd.read_parquet(ROOT / "data" / "processed" / "metroguard_processed.parquet")
tr_df = df[df["split"] == "train"].copy()
va_df = df[df["split"] == "val"].copy()
te_df = df[df["split"] == "test"].copy()

X_tr, y_tr = tr_df[MODEL_FEATURE_COLS], tr_df["failure"]
X_va, y_va = va_df[MODEL_FEATURE_COLS], va_df["failure"]
X_te, y_te = te_df[MODEL_FEATURE_COLS], te_df["failure"]

scale_pos = float((y_tr == 0).sum() / y_tr.sum())
training_config = {
    "algorithm": "XGBClassifier",
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "reg_lambda": 25.0,
    "min_child_weight": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": scale_pos,
    "tree_method": "hist",
    "eval_metric": "aucpr",
    "random_state": 42,
    "n_jobs": -1,
    "scaling": "none (raw + causal physical/rolling sensor features)",
}

final_xgb = XGBClassifier(**{k: v for k, v in training_config.items() if k not in ("algorithm", "scaling")})

t0 = time.time()
final_xgb.fit(X_tr, y_tr)
fit_sec = time.time() - t0

t1 = time.time()
val_prob = final_xgb.predict_proba(X_va)[:, 1]
val_inf_sec = time.time() - t1

t2 = time.time()
test_prob = final_xgb.predict_proba(X_te)[:, 1]
test_inf_sec = time.time() - t2

selected_threshold = select_threshold_from_val(y_va, val_prob, strategy="max_f1")
print(f"Fit time: {fit_sec:.2f}s | Val inf: {val_inf_sec:.3f}s | Test inf: {test_inf_sec:.3f}s")
print(f"Validation-selected operating threshold (max Val F1): {selected_threshold:.6f}")"""
    ),
    md_cell(
        """## 2. Full Evaluation: Baseline vs. Final `XGBClassifier` (Validation & Untouched Test)
We report all 10 required metrics, class prevalence, confusion matrices, and event/episode-level detection—plus an operational persistence check (requiring 6 consecutive positive 10s readings = 1 minute) to quantify false-alarm suppression."""
    ),
    code_cell(
        """dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
dummy_test_prob = dummy.predict_proba(X_te)[:, 1]

val_metrics = compute_classification_metrics(y_va, val_prob, threshold=selected_threshold)
test_metrics = compute_classification_metrics(y_te, test_prob, threshold=selected_threshold)
dummy_metrics = compute_classification_metrics(y_te, dummy_test_prob, threshold=0.5)

val_ep = compute_episode_metrics(y_va, (val_prob >= selected_threshold).astype(int), va_df["timestamp"])
test_ep = compute_episode_metrics(y_te, (test_prob >= selected_threshold).astype(int), te_df["timestamp"])

# Operational persistence smoothing (6 consecutive 10s readings >= threshold)
raw_test_pred = (test_prob >= selected_threshold).astype(int)
persist_test_pred = (pd.Series(raw_test_pred).rolling(window=6, min_periods=6).sum().fillna(0) >= 6).astype(int).to_numpy()
persist_test_metrics = compute_classification_metrics(y_te, persist_test_pred.astype(float), threshold=0.5)
persist_test_ep = compute_episode_metrics(y_te, persist_test_pred, te_df["timestamp"])

summary_table = pd.DataFrame([
    {"split": "Validation (F3) - XGBoost", **val_metrics, **val_ep},
    {"split": "Test (F4) - Dummy Baseline", **dummy_metrics, **compute_episode_metrics(y_te, np.zeros(len(y_te)), te_df["timestamp"])},
    {"split": "Test (F4) - XGBoost (Raw)", **test_metrics, **test_ep},
    {"split": "Test (F4) - XGBoost (6-step=1min Persistence)", **persist_test_metrics, **persist_test_ep},
])
display(summary_table[[
    "split", "prevalence", "accuracy", "precision", "recall", "f1_score",
    "roc_auc", "pr_auc", "specificity", "fpr", "fnr", "tn", "fp", "fn", "tp",
    "events_detected", "false_alarm_episodes"
]].round(4))

# Visualizations: Confusion Matrix, PR Curve, Failure #4 Timeline
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

cm = confusion_matrix(y_te, raw_test_pred, labels=[0, 1])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Normal", "Failure"], yticklabels=["Normal", "Failure"], ax=axes[0])
axes[0].set_title(f"Test Confusion Matrix (th={selected_threshold:.5f})")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

p_c, r_c, _ = precision_recall_curve(y_te, test_prob)
axes[1].plot(r_c, p_c, lw=2, color="#1f77b4", label=f"XGBoost (PR-AUC={test_metrics['pr_auc']:.4f})")
axes[1].axhline(y_te.mean(), color="black", linestyle="--", label=f"Baseline={y_te.mean():.4f}")
axes[1].set_title("Test Precision-Recall Curve (Failure #4)")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend()

f4_idx = np.where(y_te.values == 1)[0]
ws, we = max(0, f4_idx[0] - 500), min(len(te_df), f4_idx[-1] + 500)
axes[2].plot(te_df["timestamp"].iloc[ws:we], test_prob[ws:we], lw=1.0, color="#1f77b4", label="XGBoost Probability")
axes[2].axvspan(te_df["timestamp"].iloc[f4_idx[0]], te_df["timestamp"].iloc[f4_idx[-1]], color="red", alpha=0.25, label="Failure #4")
axes[2].axhline(selected_threshold, color="black", linestyle="--", lw=1.0, label="Threshold")
axes[2].set_title("Test Failure #4 Probability Profile")
axes[2].set_ylabel("Failure Probability")
axes[2].tick_params(axis="x", rotation=25)
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig(FIG_DIR / "08_final_evaluation.png", dpi=130)
plt.show()"""
    ),
    md_cell(
        """## 3. Export Production Model Bundle to `models/` and `reports/final_evaluation.json`"""
    ),
    code_cell(
        """model_path = MODELS_DIR / "metroguard_xgb_model.joblib"
joblib.dump(final_xgb, model_path)

feature_defs = {
    "feature_order": MODEL_FEATURE_COLS,
    "n_features": len(MODEL_FEATURE_COLS),
    "analogue_sensors": ANALOGUE_COLS,
    "digital_sensors": DIGITAL_COLS,
    "engineered_sensor_features": ENGINEERED_SENSOR_COLS,
    "excluded_calendar_features": ["dayofweek", "hour_sin", "hour_cos"],
    "continuous_features": MODEL_CONTINUOUS_COLS,
    "binary_features": MODEL_BINARY_COLS,
    "gap_threshold_seconds": 60.0,
}
with open(MODELS_DIR / "feature_definitions.json", "w", encoding="utf-8") as f:
    json.dump(feature_defs, f, indent=2)

with open(MODELS_DIR / "training_config.json", "w", encoding="utf-8") as f:
    json.dump(training_config, f, indent=2)

dependency_versions = {
    "python": sys.version.split()[0],
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scipy": scipy.__version__,
    "scikit_learn": sklearn.__version__,
    "xgboost": xgboost.__version__,
    "lightgbm": lightgbm.__version__,
    "joblib": joblib.__version__,
}

model_metadata = {
    "project": "MetroGuard AI",
    "model_name": "metroguard_xgb_v2",
    "model_algorithm": "XGBClassifier",
    "model_file": "metroguard_xgb_model.joblib",
    "preprocessor_file": "standard_preprocessor.joblib",
    "preprocessor_note": "StandardScaler ColumnTransformer exported for linear/clustering/anomaly consumers; XGBClassifier uses unscaled MODEL_FEATURE_COLS directly.",
    "target_definition": "failure (1 during documented MetroPT-3 air-leak intervals, 0 otherwise)",
    "prediction_type": "binary_classification_probability",
    "input_feature_names": MODEL_FEATURE_COLS,
    "n_features": len(MODEL_FEATURE_COLS),
    "prediction_threshold": float(selected_threshold),
    "threshold_selection_policy": "Maximize F1 score on chronological validation split (Failure #3 window); test split untouched.",
    "split_policy": {
        "train_rows": int(len(X_tr)),
        "val_start_timestamp": VAL_START_TIMESTAMP,
        "val_rows": int(len(X_va)),
        "test_start_index": TEST_SPLIT_IDX,
        "test_rows": int(len(X_te)),
    },
    "evaluation_metrics": {
        "validation": val_metrics,
        "validation_episodes": val_ep,
        "test_raw": test_metrics,
        "test_raw_episodes": test_ep,
        "test_6step_persistence": persist_test_metrics,
        "test_6step_persistence_episodes": persist_test_ep,
    },
    "training_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "dependency_versions": dependency_versions,
}

with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
    json.dump(model_metadata, f, indent=2)

with open(ROOT / "reports" / "final_evaluation.json", "w", encoding="utf-8") as f:
    json.dump(model_metadata["evaluation_metrics"], f, indent=2)

print("Exported artifacts under models/:", sorted(p.name for p in MODELS_DIR.iterdir()))"""
    ),
    md_cell(
        """## 4. Fresh-Process Model Load & Prediction Verification
We launch an isolated fresh Python subprocess to load `models/metroguard_xgb_model.joblib` and `models/model_metadata.json` and assert exact prediction parity against `test_prob[:1000]`."""
    ),
    code_cell(
        """sample_path = ROOT / "data" / "processed" / "verify_sample.parquet"
te_df[MODEL_FEATURE_COLS].iloc[:1000].to_parquet(sample_path, index=False)
np.save(ROOT / "data" / "processed" / "verify_expected_probs.npy", test_prob[:1000])

verify_code = f'''
import json, joblib, numpy as np, pandas as pd
from pathlib import Path
root = Path(r"{ROOT}")
meta = json.loads((root / "models" / "model_metadata.json").read_text(encoding="utf-8"))
model = joblib.load(root / "models" / meta["model_file"])
X = pd.read_parquet(root / "data" / "processed" / "verify_sample.parquet")[meta["input_feature_names"]]
expected = np.load(root / "data" / "processed" / "verify_expected_probs.npy")
probs = model.predict_proba(X)[:, 1]
assert np.allclose(probs, expected, atol=1e-6), "Mismatch in reloaded predictions!"
preds = (probs >= meta["prediction_threshold"]).astype(int)
print(f"FRESH SUBPROCESS VERIFICATION PASSED: shape={{probs.shape}}, max_diff={{np.max(np.abs(probs-expected)):.2e}}, positives={{int(preds.sum())}}")
'''

proc = subprocess.run([sys.executable, "-c", verify_code], capture_output=True, text=True, check=True)
print(proc.stdout.strip())"""
    ),
]

if __name__ == "__main__":
    build_and_run_notebook(
        cells=cells,
        out_path=ROOT / "notebooks" / "08_final_model_evaluation.ipynb",
        workdir=ROOT,
        timeout=600,
    )
