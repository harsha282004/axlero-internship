"""Evaluation metrics and the (validation-only) threshold rule.

A row is predicted positive when score >= threshold. All metrics are computed from the
scores and labels passed in; nothing is cached or hard-coded.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

METRIC_KEYS = ("accuracy", "precision", "recall", "f1", "fpr", "pr_auc")


def compute_metrics(y_true, scores, threshold: float) -> dict:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype="float64")
    if y.shape != s.shape:
        raise ValueError(f"y_true and scores must have the same shape, got {y.shape} and {s.shape}")
    if not ((y == 0) | (y == 1)).all():
        raise ValueError("y_true must contain only 0 and 1")
    if len(y) == 0:
        raise ValueError("cannot compute metrics on an empty set")
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "n": int(len(y)), "n_positive": int(y.sum()), "n_predicted_positive": int(pred.sum()),
        "accuracy": (tp + tn) / len(y), "precision": precision, "recall": recall, "f1": f1,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "pr_auc": float(average_precision_score(y, s)) if y.sum() > 0 else float("nan"),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "confusion_matrix": [[tn, fp], [fn, tp]],       # rows = actual (0, 1), columns = predicted (0, 1)
    }


def select_threshold_max_f1(y_true, scores) -> tuple[float, float]:
    """Threshold maximising F1 for the positive class; returns (threshold, f1).

    Intended for validation data only. Ties go to the highest threshold (fewest alerts).
    """
    y = np.asarray(y_true).astype(int)
    if y.sum() == 0:
        raise ValueError("cannot select a threshold without positive examples")
    precision, recall, thresholds = precision_recall_curve(y, np.asarray(scores, dtype="float64"))
    p, r = precision[:-1], recall[:-1]
    denom = p + r
    f1 = np.divide(2 * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    best = f1.max()
    idx = np.flatnonzero(f1 >= best - 1e-12)[-1]
    return float(thresholds[idx]), float(f1[idx])
