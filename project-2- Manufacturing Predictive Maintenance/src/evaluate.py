import json
from pathlib import Path
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_best_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """Return threshold maximizing F1 score across candidate thresholds."""
    best_thresh = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.05, 0.95, 19):
        preds = (probs >= t).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(t)
    return best_thresh, float(best_f1)


def compute_and_save_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    out_path: str | Path = "outputs/metrics.json",
) -> dict[str, float]:
    """Compute classification metrics at default (0.5) and tuned thresholds and save JSON."""
    thresh, tuned_f1 = find_best_threshold(y_true, probs)
    default_preds = (probs >= 0.5).astype(int)
    tuned_preds = (probs >= thresh).astype(int)

    roc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else float("nan")
    pr = float(average_precision_score(y_true, probs)) if np.sum(y_true) > 0 else 0.0

    metrics = {
        "roc_auc": roc,
        "pr_auc": pr,
        "precision_at_0_5": float(precision_score(y_true, default_preds, zero_division=0)),
        "recall_at_0_5": float(recall_score(y_true, default_preds, zero_division=0)),
        "f1_at_0_5": float(f1_score(y_true, default_preds, zero_division=0)),
        "best_threshold": thresh,
        "f1_at_best_threshold": tuned_f1,
    }

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
