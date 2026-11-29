"""Build and execute notebooks/04_classification_experiments.ipynb and export reports/model_comparison.csv."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.nb_runner import build_and_run_notebook, code_cell, md_cell

cells = [
    md_cell(
        """# MetroGuard AI — Stage 2: Classification Experiments, Time-Aware Tuning & Early-Warning Feasibility

**Objective:**
1. Fairly compare **Logistic Regression, Decision Tree, Random Forest, HistGradientBoosting, Gradient Boosting (subsampled), XGBoost, LightGBM, KNN (subsampled), LinearSVC (subsampled), and RBF SVC (subsampled)** against a `DummyClassifier` baseline on identical chronological splits (`train`, `val`, `test`).
2. Tune hyperparameters strictly inside `train + val` using a **2-fold chronological expanding-window event CV** (Fold 1 validates on Failure #2; Fold 2 validates on Failure #3) — keeping `test` (Failure #4) **strictly untouched** until final evaluation.
3. Compute all 10 required metrics (`Accuracy`, `Precision`, `Recall`, `F1`, `Confusion Matrix`, `ROC-AUC`, `PR-AUC`, `Specificity`, `FPR`, `FNR`), positive-class prevalence, training/inference times, and event-level detection metrics.
4. Run a dedicated **Early Warning Experiment** (`Failure_Upcoming` at 15, 30, and 60-minute horizons), strictly excluding active failure and 2-hour post-failure recovery periods."""
    ),
    code_cell(
        """import sys, time, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_recall_curve, roc_curve
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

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
FIG_DIR.mkdir(parents=True, exist_ok=True)
(ROOT / "reports").mkdir(parents=True, exist_ok=True)"""
    ),
    md_cell(
        """## 1. Chronological Splits & Expanding-Window Event CV Setup
- `train`: `0..865,354` (Failures #1 & #2)
- `val`: `865,355..1,149,999` (Pre-Failure #3, Failure #3, Post-Failure #3)
- `test`: `1,150,000..1,516,947` (Pre-Failure #4, Failure #4, Post-Failure #4) — **untouched during tuning and threshold selection**
- Inside `train + val`, we construct 2 strict causal expanding-window event folds for tuning:
  - **CV Fold 1:** Train `0..799,999` (Failure #1) -> Validate `800,000..865,354` (Failure #2)
  - **CV Fold 2:** Train `0..865,354` (Failures #1–#2) -> Validate `865,355..1,149,999` (Failure #3)"""
    ),
    code_cell(
        """df = pd.read_parquet(ROOT / "data" / "processed" / "metroguard_processed.parquet")
tr_df = df[df["split"] == "train"].copy()
va_df = df[df["split"] == "val"].copy()
te_df = df[df["split"] == "test"].copy()

X_tr, y_tr = tr_df[MODEL_FEATURE_COLS], tr_df["failure"]
X_va, y_va = va_df[MODEL_FEATURE_COLS], va_df["failure"]
X_te, y_te = te_df[MODEL_FEATURE_COLS], te_df["failure"]

# Expanding-window folds inside train+val (no test leakage)
f1_tr_end = 800_000
cv_folds = [
    ("Fold1_ValF2", tr_df.iloc[:f1_tr_end][MODEL_FEATURE_COLS], tr_df.iloc[:f1_tr_end]["failure"],
                    tr_df.iloc[f1_tr_end:][MODEL_FEATURE_COLS], tr_df.iloc[f1_tr_end:]["failure"]),
    ("Fold2_ValF3", X_tr, y_tr, X_va, y_va),
]

for fname, xf_tr, yf_tr, xf_va, yf_va in cv_folds:
    print(f"{fname}: train={len(xf_tr):,} (pos={int(yf_tr.sum()):,}), val={len(xf_va):,} (pos={int(yf_va.sum()):,})")
print(f"Untouched Test: {len(X_te):,} (pos={int(y_te.sum()):,}, prevalence={y_te.mean()*100:.3f}%)")

def make_temporal_subsample(X, y, normal_step=15, fail_step=1):
    fail_idx = y.index[y == 1][::fail_step]
    norm_idx = y.index[y == 0][::normal_step]
    keep_idx = np.sort(np.concatenate([fail_idx.to_numpy(), norm_idx.to_numpy()]))
    return X.loc[keep_idx], y.loc[keep_idx]

def score_model(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    raw = clf.decision_function(X)
    return 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))"""
    ),
    md_cell(
        """## 2. Time-Aware Hyperparameter Tuning (Expanding-Window CV)
We tune suitable hyperparameters for each algorithm using the 2 causal expanding-window event folds above, selecting configurations by **mean validation PR-AUC** (with `train`-only scaling inside `Pipeline` where required)."""
    ),
    code_cell(
        """tuning_records = []

def run_cv_tuning(model_name, param_grid, build_fn, subsample_norm=None, subsample_fail=1):
    best_score = -1.0
    best_params = None
    for params in param_grid:
        fold_praucs, fold_rocs, fold_times = [], [], []
        for fname, xf_tr, yf_tr, xf_va, yf_va in cv_folds:
            if subsample_norm is not None:
                xf_fit, yf_fit = make_temporal_subsample(xf_tr, yf_tr, normal_step=subsample_norm, fail_step=subsample_fail)
            else:
                xf_fit, yf_fit = xf_tr, yf_tr
            scale_pos = float((yf_fit == 0).sum() / max(1, (yf_fit == 1).sum()))
            clf = build_fn(params, scale_pos)
            t0 = time.time()
            clf.fit(xf_fit, yf_fit)
            fold_times.append(time.time() - t0)
            sc = score_model(clf, xf_va)
            m = compute_classification_metrics(yf_va, sc, threshold=0.5)
            fold_praucs.append(m["pr_auc"])
            fold_rocs.append(m["roc_auc"])
        mean_pr = float(np.mean(fold_praucs))
        mean_roc = float(np.mean(fold_rocs))
        tuning_records.append({
            "model": model_name,
            "params": json.dumps(params),
            "fold1_pr_auc": round(fold_praucs[0], 4),
            "fold2_pr_auc": round(fold_praucs[1], 4),
            "mean_cv_pr_auc": round(mean_pr, 4),
            "mean_cv_roc_auc": round(mean_roc, 4),
            "mean_fit_sec": round(float(np.mean(fold_times)), 2),
        })
        if mean_pr > best_score:
            best_score = mean_pr
            best_params = params
    print(f"Best {model_name:22s}: mean_cv_PR_AUC={best_score:.4f} | params={best_params}")
    return best_params

best_lr = run_cv_tuning(
    "LogisticRegression",
    [{"C": 0.05}, {"C": 0.25}, {"C": 1.0}, {"C": 2.0}],
    lambda p, sp: Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, C=p["C"], random_state=42))]),
    subsample_norm=10,
)

best_dt = run_cv_tuning(
    "DecisionTree",
    [{"max_depth": 4, "min_samples_leaf": 200}, {"max_depth": 6, "min_samples_leaf": 200}, {"max_depth": 8, "min_samples_leaf": 300}],
    lambda p, sp: DecisionTreeClassifier(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"], class_weight="balanced", random_state=42),
)

best_rf = run_cv_tuning(
    "RandomForest",
    [{"max_depth": 6, "min_samples_leaf": 100}, {"max_depth": 10, "min_samples_leaf": 150}],
    lambda p, sp: RandomForestClassifier(n_estimators=50, max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"], class_weight="balanced_subsample", max_samples=0.25, random_state=42, n_jobs=6),
)

best_hgb = run_cv_tuning(
    "HistGradientBoosting",
    [{"max_depth": 3, "l2_regularization": 10.0}, {"max_depth": 5, "l2_regularization": 20.0}],
    lambda p, sp: HistGradientBoostingClassifier(max_iter=120, max_depth=p["max_depth"], learning_rate=0.05, l2_regularization=p["l2_regularization"], min_samples_leaf=200, class_weight="balanced", random_state=42),
)

best_xgb = run_cv_tuning(
    "XGBoost",
    [{"max_depth": 3, "reg_lambda": 10.0}, {"max_depth": 4, "reg_lambda": 25.0}],
    lambda p, sp: XGBClassifier(n_estimators=150, max_depth=p["max_depth"], learning_rate=0.05, reg_lambda=p["reg_lambda"], min_child_weight=50, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=sp, tree_method="hist", eval_metric="aucpr", random_state=42, n_jobs=6),
)

best_lgb = run_cv_tuning(
    "LightGBM",
    [{"max_depth": 3, "num_leaves": 7, "reg_lambda": 10.0}, {"max_depth": 4, "num_leaves": 15, "reg_lambda": 25.0}],
    lambda p, sp: LGBMClassifier(n_estimators=150, max_depth=p["max_depth"], num_leaves=p["num_leaves"], reg_lambda=p["reg_lambda"], learning_rate=0.05, min_child_samples=250, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=sp, random_state=42, n_jobs=6, verbosity=-1),
)

best_lsvc = run_cv_tuning(
    "LinearSVC_Sub",
    [{"C": 0.05}, {"C": 0.25}, {"C": 1.0}],
    lambda p, sp: Pipeline([("scaler", StandardScaler()), ("clf", LinearSVC(class_weight="balanced", C=p["C"], max_iter=3000, random_state=42))]),
    subsample_norm=18,
)

best_knn = run_cv_tuning(
    "KNN_Sub",
    [{"n_neighbors": 7}, {"n_neighbors": 15}],
    lambda p, sp: Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=p["n_neighbors"], n_jobs=6))]),
    subsample_norm=120, subsample_fail=8,
)

tuning_df = pd.DataFrame(tuning_records)
display(tuning_df.sort_values(["model", "mean_cv_pr_auc"], ascending=[True, False]))"""
    ),
    md_cell(
        """## 3. Fair Final Training on `train`, Threshold Tuning on `val`, and Untouched `test` Evaluation
Each tuned model is fitted on `train` (`0..865,354`), its operating threshold is selected **strictly on `val`** (maximizing F1 on the validation PR curve—balancing missed failures against false-alarm burden), and all metrics are evaluated once on untouched `test` (`Failure #4`)."""
    ),
    code_cell(
        """scale_pos_full = float((y_tr == 0).sum() / y_tr.sum())
X_tr_60k, y_tr_60k = make_temporal_subsample(X_tr, y_tr, normal_step=18, fail_step=1)
X_tr_12k, y_tr_12k = make_temporal_subsample(X_tr, y_tr, normal_step=120, fail_step=8)

final_specs = {
    "DummyMostFreq": (DummyClassifier(strategy="most_frequent"), X_tr, y_tr, "none"),
    "LogisticRegression": (
        Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, C=best_lr["C"], random_state=42))]),
        X_tr, y_tr, json.dumps(best_lr),
    ),
    "DecisionTree": (
        DecisionTreeClassifier(max_depth=best_dt["max_depth"], min_samples_leaf=best_dt["min_samples_leaf"], class_weight="balanced", random_state=42),
        X_tr, y_tr, json.dumps(best_dt),
    ),
    "RandomForest": (
        RandomForestClassifier(n_estimators=120, max_depth=best_rf["max_depth"], min_samples_leaf=best_rf["min_samples_leaf"], class_weight="balanced_subsample", max_samples=0.4, random_state=42, n_jobs=-1),
        X_tr, y_tr, json.dumps(best_rf),
    ),
    "HistGradientBoosting": (
        HistGradientBoostingClassifier(max_iter=150, max_depth=best_hgb["max_depth"], learning_rate=0.05, l2_regularization=best_hgb["l2_regularization"], min_samples_leaf=200, class_weight="balanced", random_state=42),
        X_tr, y_tr, json.dumps(best_hgb),
    ),
    "GradientBoosting_Sub": (
        GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42),
        X_tr_60k, y_tr_60k, '{"n_estimators":100,"max_depth":3,"subsample":"60k"}',
    ),
    "XGBoost": (
        XGBClassifier(n_estimators=200, max_depth=best_xgb["max_depth"], learning_rate=0.05, reg_lambda=best_xgb["reg_lambda"], min_child_weight=50, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_pos_full, tree_method="hist", eval_metric="aucpr", random_state=42, n_jobs=-1),
        X_tr, y_tr, json.dumps(best_xgb),
    ),
    "LightGBM": (
        LGBMClassifier(n_estimators=200, max_depth=best_lgb["max_depth"], num_leaves=best_lgb["num_leaves"], reg_lambda=best_lgb["reg_lambda"], learning_rate=0.05, min_child_samples=250, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_pos_full, random_state=42, n_jobs=-1, verbosity=-1),
        X_tr, y_tr, json.dumps(best_lgb),
    ),
    "LinearSVC_Sub": (
        Pipeline([("scaler", StandardScaler()), ("clf", LinearSVC(class_weight="balanced", C=best_lsvc["C"], max_iter=3000, random_state=42))]),
        X_tr_60k, y_tr_60k, json.dumps(best_lsvc),
    ),
    "KNN_Sub": (
        Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=best_knn["n_neighbors"], n_jobs=-1))]),
        X_tr_12k, y_tr_12k, json.dumps(best_knn),
    ),
    "RBF_SVC_Sub": (
        Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", class_weight="balanced", C=1.0, random_state=42))]),
        X_tr_12k, y_tr_12k, '{"C":1.0,"kernel":"rbf","subsample":"12k"}',
    ),
}

comparison_rows = []
val_score_store = {}
test_score_store = {}

for name, (clf, X_fit, y_fit, param_str) in final_specs.items():
    t0 = time.time()
    clf.fit(X_fit, y_fit)
    fit_sec = time.time() - t0

    t1 = time.time()
    v_sc = score_model(clf, X_va)
    val_inf_sec = time.time() - t1

    t2 = time.time()
    t_sc = score_model(clf, X_te)
    test_inf_sec = time.time() - t2

    th = 0.5 if name == "DummyMostFreq" else select_threshold_from_val(y_va, v_sc, strategy="max_f1")
    vm = compute_classification_metrics(y_va, v_sc, threshold=th)
    tm = compute_classification_metrics(y_te, t_sc, threshold=th)
    ep = compute_episode_metrics(y_te, (t_sc >= th).astype(int), te_df["timestamp"])

    val_score_store[name] = v_sc
    test_score_store[name] = t_sc

    comparison_rows.append({
        "model": name,
        "best_params": param_str,
        "train_rows": len(X_fit),
        "fit_sec": round(fit_sec, 2),
        "val_inf_sec": round(val_inf_sec, 3),
        "test_inf_sec": round(test_inf_sec, 3),
        "val_threshold": round(th, 5),
        "val_prevalence": round(vm["prevalence"], 5),
        "val_accuracy": round(vm["accuracy"], 4),
        "val_precision": round(vm["precision"], 4),
        "val_recall": round(vm["recall"], 4),
        "val_f1": round(vm["f1_score"], 4),
        "val_roc_auc": round(vm["roc_auc"], 4),
        "val_pr_auc": round(vm["pr_auc"], 4),
        "test_prevalence": round(tm["prevalence"], 5),
        "test_accuracy": round(tm["accuracy"], 4),
        "test_precision": round(tm["precision"], 4),
        "test_recall": round(tm["recall"], 4),
        "test_f1": round(tm["f1_score"], 4),
        "test_roc_auc": round(tm["roc_auc"], 4),
        "test_pr_auc": round(tm["pr_auc"], 4),
        "test_specificity": round(tm["specificity"], 4),
        "test_fpr": round(tm["fpr"], 5),
        "test_fnr": round(tm["fnr"], 4),
        "test_tn": tm["tn"],
        "test_fp": tm["fp"],
        "test_fn": tm["fn"],
        "test_tp": tm["tp"],
        "test_events_detected": ep["events_detected"],
        "test_false_alarm_episodes": ep["false_alarm_episodes"],
    })

comp_df = pd.DataFrame(comparison_rows).sort_values("test_pr_auc", ascending=False).reset_index(drop=True)
comp_df.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
print("Saved reports/model_comparison.csv")
display(comp_df[[
    "model", "fit_sec", "val_threshold", "val_pr_auc", "val_f1",
    "test_pr_auc", "test_roc_auc", "test_precision", "test_recall", "test_f1",
    "test_specificity", "test_fpr", "test_fnr", "test_fp", "test_tp", "test_fn"
]])"""
    ),
    md_cell(
        """### Validation & Untouched Test Comparison Plot
We plot Precision-Recall curves and ROC curves for the leading candidate models on `test` alongside the positive-class prevalence baseline (`0.442%`)."""
    ),
    code_cell(
        """top_models = [m for m in comp_df["model"].tolist() if m != "DummyMostFreq"][:6]
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

for name in top_models:
    p, r, _ = precision_recall_curve(y_te, test_score_store[name])
    pr_auc = comp_df.loc[comp_df["model"] == name, "test_pr_auc"].values[0]
    axes[0].plot(r, p, lw=1.8, label=f"{name} (PR-AUC={pr_auc:.3f})")
    fpr_c, tpr_c, _ = roc_curve(y_te, test_score_store[name])
    roc_auc = comp_df.loc[comp_df["model"] == name, "test_roc_auc"].values[0]
    axes[1].plot(fpr_c, tpr_c, lw=1.8, label=f"{name} (ROC-AUC={roc_auc:.3f})")

axes[0].axhline(y_te.mean(), color="black", linestyle="--", label=f"Baseline prevalence ({y_te.mean():.4f})")
axes[0].set_title("Test Set Precision-Recall Curves (Untouched Failure #4)")
axes[0].set_xlabel("Recall")
axes[0].set_ylabel("Precision")
axes[0].legend(fontsize=8)

axes[1].plot([0, 1], [0, 1], color="black", linestyle="--")
axes[1].set_title("Test Set ROC Curves (Untouched Failure #4)")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(FIG_DIR / "04_model_comparison_curves.png", dpi=130)
plt.show()"""
    ),
    md_cell(
        """## 4. Early-Warning Experiment (`Failure_Upcoming`: 15, 30, and 60 Minutes)
We now evaluate a **strictly distinct** future prediction target: `Failure_Upcoming_<H>m` (`H in {15, 30, 60}` minutes).
- Documented failure intervals (`failure == 1`) and 2-hour post-failure recovery periods are **strictly excluded** (`ew_valid_mask == True`) so the classifier only sees normal/pre-failure telemetry.
- We test Logistic Regression (`StandardScaler`) and regularized LightGBM trained on `train` (pre-Failure #1 & #2) -> validated on `val` (pre-Failure #3) -> tested on `test` (pre-Failure #4)."""
    ),
    code_cell(
        """ew_rows = []
ew_mask = df["ew_valid_mask"].values
tr_ew = df[(df["split"] == "train") & ew_mask]
va_ew = df[(df["split"] == "val") & ew_mask]
te_ew = df[(df["split"] == "test") & ew_mask]

for h in (15, 30, 60):
    col = f"Failure_Upcoming_{h}m"
    ytr_h, yva_h, yte_h = tr_ew[col], va_ew[col], te_ew[col]
    sp_h = float((ytr_h == 0).sum() / max(1, ytr_h.sum()))

    for mname, clf in [
        ("LogisticRegression", Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, C=0.5, random_state=42))])),
        ("LightGBM_Reg", LGBMClassifier(n_estimators=150, max_depth=3, num_leaves=7, reg_lambda=20.0, learning_rate=0.05, min_child_samples=100, scale_pos_weight=sp_h, random_state=42, n_jobs=-1, verbosity=-1)),
    ]:
        clf.fit(tr_ew[MODEL_FEATURE_COLS], ytr_h)
        v_sc = clf.predict_proba(va_ew[MODEL_FEATURE_COLS])[:, 1]
        t_sc = clf.predict_proba(te_ew[MODEL_FEATURE_COLS])[:, 1]
        th = select_threshold_from_val(yva_h, v_sc, strategy="max_f1")
        vm = compute_classification_metrics(yva_h, v_sc, threshold=th)
        tm = compute_classification_metrics(yte_h, t_sc, threshold=th)
        ew_rows.append({
            "horizon_min": h,
            "model": mname,
            "train_pos": int(ytr_h.sum()),
            "val_pos": int(yva_h.sum()),
            "test_pos": int(yte_h.sum()),
            "val_pr_auc": round(vm["pr_auc"], 4),
            "val_roc_auc": round(vm["roc_auc"], 4),
            "test_pr_auc": round(tm["pr_auc"], 4),
            "test_roc_auc": round(tm["roc_auc"], 4),
            "test_precision": round(tm["precision"], 4),
            "test_recall": round(tm["recall"], 4),
            "test_f1": round(tm["f1_score"], 4),
            "test_fp": tm["fp"],
            "test_tp": tm["tp"],
        })

ew_df = pd.DataFrame(ew_rows)
ew_df.to_csv(ROOT / "reports" / "early_warning_results.csv", index=False)
display(ew_df)"""
    ),
    md_cell(
        """### Key Takeaways from Classification & Early-Warning Experiments
- **Evaluation Context:** On `test`, failure prevalence is `0.442%` (`1,622 / 366,948`), so a naive majority classifier gets `99.56%` accuracy and `PR-AUC = 0.0044`. Accuracy is therefore misleading; **Recall** governs missed safety-critical pneumatic leaks, **Precision** governs maintenance alert fatigue, and **PR-AUC** summarizes precision-recall trade-off under extreme imbalance.
- **Early Warning:** Only 2 pre-failure events exist in `train`, 1 in `val`, and 1 in `test` (~90–363 positive rows per event). Full scientific assessment of early-warning reliability is documented in `reports/early_warning_feasibility.md`."""
    ),
]

if __name__ == "__main__":
    build_and_run_notebook(
        cells=cells,
        out_path=ROOT / "notebooks" / "04_classification_experiments.ipynb",
        workdir=ROOT,
        timeout=900,
    )
