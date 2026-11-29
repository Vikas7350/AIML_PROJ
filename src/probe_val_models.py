"""Benchmark scalers, classifiers, and time-aware validation on MetroPT-3 (Train & Val only)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.features import MODEL_FEATURE_COLS
from src.metrics_utils import compute_classification_metrics, select_threshold_from_val


def make_temporal_subsample(
    X: pd.DataFrame, y: pd.Series, normal_step: int = 20, fail_step: int = 1
) -> tuple[pd.DataFrame, pd.Series]:
    """Preserve failure events and chronologically subsample normal (and optionally failure) rows."""
    fail_idx = y.index[y == 1][::fail_step]
    norm_idx = y.index[y == 0][::normal_step]
    keep_idx = np.sort(np.concatenate([fail_idx.to_numpy(), norm_idx.to_numpy()]))
    return X.loc[keep_idx], y.loc[keep_idx]


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "processed" / "metroguard_processed.parquet")
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]

    X_tr, y_tr = tr[MODEL_FEATURE_COLS], tr["failure"]
    X_va, y_va = va[MODEL_FEATURE_COLS], va["failure"]

    print(f"Train: {X_tr.shape}, pos={int(y_tr.sum())} ({y_tr.mean()*100:.3f}%)", flush=True)
    print(f"Val  : {X_va.shape}, pos={int(y_va.sum())} ({y_va.mean()*100:.3f}%)", flush=True)

    # 1. Scaling comparison on LogisticRegression
    print("\n=== SCALING COMPARISON (LogisticRegression on Val) ===", flush=True)
    for name, scaler in [("Unscaled", None), ("RobustScaler", RobustScaler()), ("StandardScaler", StandardScaler())]:
        t0 = time.time()
        steps = []
        if scaler is not None:
            steps.append(("scaler", scaler))
        steps.append(("clf", LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)))
        pipe = Pipeline(steps)
        pipe.fit(X_tr, y_tr)
        prob = pipe.predict_proba(X_va)[:, 1]
        th = select_threshold_from_val(y_va, prob, strategy="max_f1")
        m = compute_classification_metrics(y_va, prob, threshold=th)
        print(f"LR ({name:14s}) | time={time.time()-t0:5.1f}s | Val PR-AUC={m['pr_auc']:.4f} | ROC-AUC={m['roc_auc']:.4f} | F1={m['f1_score']:.4f} (th={th:.3f})", flush=True)

    # 2. Candidate models on Train -> Val
    print("\n=== MODEL COMPARISON ON VAL ===", flush=True)
    scale_pos = float((y_tr == 0).sum() / (y_tr == 1).sum())
    X_tr_60k, y_tr_60k = make_temporal_subsample(X_tr, y_tr, normal_step=18, fail_step=1)
    X_tr_12k, y_tr_12k = make_temporal_subsample(X_tr, y_tr, normal_step=80, fail_step=5)
    print(f"Subsample 60k: {X_tr_60k.shape}, pos={int(y_tr_60k.sum())}", flush=True)
    print(f"Subsample 12k: {X_tr_12k.shape}, pos={int(y_tr_12k.sum())}", flush=True)

    models = {
        "DummyMostFreq": (DummyClassifier(strategy="most_frequent"), X_tr, y_tr),
        "LogisticRegression": (
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, C=0.1, random_state=42))]),
            X_tr, y_tr,
        ),
        "DecisionTree": (
            DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, class_weight="balanced", random_state=42),
            X_tr, y_tr,
        ),
        "RandomForest": (
            RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=20, class_weight="balanced_subsample", max_samples=0.5, random_state=42, n_jobs=-1),
            X_tr, y_tr,
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.05, class_weight="balanced", random_state=42),
            X_tr, y_tr,
        ),
        "GradientBoosting_Sub": (
            GradientBoostingClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42),
            X_tr_60k, y_tr_60k,
        ),
        "XGBoost": (
            XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_pos, tree_method="hist", eval_metric="aucpr", random_state=42, n_jobs=-1),
            X_tr, y_tr,
        ),
        "LightGBM": (
            LGBMClassifier(n_estimators=300, max_depth=5, num_leaves=23, learning_rate=0.05, min_child_samples=100, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_pos, random_state=42, n_jobs=-1, verbosity=-1),
            X_tr, y_tr,
        ),
        "KNN_Sub12k": (
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=15, n_jobs=-1))]),
            X_tr_12k, y_tr_12k,
        ),
        "LinearSVC_Sub60k": (
            Pipeline([("scaler", StandardScaler()), ("clf", LinearSVC(class_weight="balanced", C=0.1, max_iter=3000, random_state=42))]),
            X_tr_60k, y_tr_60k,
        ),
        "RBF_SVC_Sub12k": (
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", class_weight="balanced", C=1.0, probability=False, random_state=42))]),
            X_tr_12k, y_tr_12k,
        ),
    }

    for name, (clf, X_fit, y_fit) in models.items():
        t0 = time.time()
        clf.fit(X_fit, y_fit)
        fit_t = time.time() - t0
        t1 = time.time()
        if hasattr(clf, "predict_proba"):
            scores = clf.predict_proba(X_va)[:, 1]
        else:
            raw = clf.decision_function(X_va)
            scores = 1.0 / (1.0 + np.exp(-np.clip(raw, -30, 30)))
        inf_t = time.time() - t1
        th = select_threshold_from_val(y_va, scores, strategy="max_f1") if name != "DummyMostFreq" else 0.5
        m = compute_classification_metrics(y_va, scores, threshold=th)
        print(
            f"{name:22s} | fit={fit_t:5.1f}s | inf={inf_t:4.2f}s | "
            f"PR-AUC={m['pr_auc']:.4f} | ROC-AUC={m['roc_auc']:.4f} | "
            f"F1={m['f1_score']:.4f} | P={m['precision']:.4f} | R={m['recall']:.4f} (th={th:.3f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
