"""Evaluation metrics and threshold-tuning helpers for MetroGuard AI."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Compute full binary classification metrics including specificity, FPR, FNR, ROC-AUC, PR-AUC."""
    y_t = np.asarray(y_true).astype(int)
    y_s = np.asarray(y_score, dtype=float)
    y_p = (y_s >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    roc_auc = float(roc_auc_score(y_t, y_s)) if len(np.unique(y_t)) == 2 else float("nan")
    pr_auc = float(average_precision_score(y_t, y_s)) if len(np.unique(y_t)) == 2 else float("nan")

    return {
        "threshold": float(threshold),
        "prevalence": float(y_t.mean()),
        "accuracy": float(accuracy_score(y_t, y_p)),
        "precision": float(precision_score(y_t, y_p, zero_division=0)),
        "recall": float(recall_score(y_t, y_p, zero_division=0)),
        "f1_score": float(f1_score(y_t, y_p, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "specificity": float(specificity),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def select_threshold_from_val(
    y_val: np.ndarray | pd.Series,
    val_scores: np.ndarray,
    min_recall: float = 0.90,
    strategy: str = "max_f1",
) -> float:
    """Select an operating threshold strictly on validation probabilities."""
    p, r, t = precision_recall_curve(np.asarray(y_val).astype(int), np.asarray(val_scores))
    if len(t) == 0:
        return 0.5

    p_t = p[:-1]
    r_t = r[:-1]
    if strategy == "min_recall_max_precision":
        eligible = np.where(r_t >= min_recall)[0]
        if len(eligible) > 0:
            best_idx = eligible[np.argmax(p_t[eligible])]
            return float(t[best_idx])

    # Default or fallback: maximize F1 (or F2 if needed) on validation PR curve
    f1_vals = (2.0 * p_t * r_t) / (p_t + r_t + 1e-12)
    best_idx = int(np.argmax(f1_vals))
    return float(t[best_idx])


def compute_episode_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    timestamps: pd.Series | None = None,
) -> dict:
    """Evaluate event-level failure episode capture and false-alarm episodes."""
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)

    # True failure episodes
    changes = np.diff(np.r_[0, yt, 0])
    f_starts = np.where(changes == 1)[0]
    f_ends = np.where(changes == -1)[0]

    events_detected = 0
    event_recalls = []
    for s, e in zip(f_starts, f_ends):
        rec = float(yp[s:e].mean())
        event_recalls.append(rec)
        if yp[s:e].sum() > 0:
            events_detected += 1

    # False-positive episodes outside true failure windows
    fp_mask = ((yp == 1) & (yt == 0)).astype(int)
    fp_changes = np.diff(np.r_[0, fp_mask, 0])
    fp_starts = np.where(fp_changes == 1)[0]
    fp_ends = np.where(fp_changes == -1)[0]

    total_days = None
    if timestamps is not None and len(timestamps) > 1:
        total_days = (pd.to_datetime(timestamps.iloc[-1]) - pd.to_datetime(timestamps.iloc[0])).total_seconds() / 86400.0

    return {
        "total_failure_events": int(len(f_starts)),
        "events_detected": int(events_detected),
        "mean_event_recall": float(np.mean(event_recalls)) if event_recalls else 0.0,
        "false_alarm_episodes": int(len(fp_starts)),
        "false_alarm_rows": int(fp_mask.sum()),
        "false_alarms_per_day": float(len(fp_starts) / total_days) if total_days else None,
    }
