import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from compare_models import build_model_registry, find_best_threshold
from data_prep import build_features, create_24h_failure_labels, load_azure_pdm_data


def parse_args():
    parser = argparse.ArgumentParser(description="Generate evaluation plots for Azure PdM models.")
    parser.add_argument("--data-dir", required=True, help="Directory with PdM_*.csv files")
    parser.add_argument(
        "--val-start",
        default="2015-01-03 00:00:00",
        help="Timestamp where validation split begins",
    )
    parser.add_argument(
        "--horizon-hours",
        type=int,
        default=24,
        help="Forward failure prediction horizon in hours",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/day2/plots",
        help="Directory to save generated PNG plots",
    )
    return parser.parse_args()


def load_train_val(data_dir: str, val_start_str: str, horizon_hours: int):
    tables = load_azure_pdm_data(data_dir)
    features_df = build_features(tables)
    df = create_24h_failure_labels(
        features_df,
        tables["failures"],
        horizon_hours=horizon_hours,
    )
    val_start = pd.Timestamp(val_start_str)
    train_df = df[df["datetime"] < val_start].copy()
    val_df = df[df["datetime"] >= val_start].copy()
    return train_df, val_df


def plot_roc_curves(y_val, model_probs: dict, out_path: Path):
    plt.figure(figsize=(7, 5))
    for name, probs in model_probs.items():
        if len(np.unique(y_val)) > 1:
            fpr, tpr, _ = roc_curve(y_val, probs)
            auc = roc_auc_score(y_val, probs)
            plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison (24h Failure Prediction)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_pr_curves(y_val, model_probs: dict, out_path: Path):
    plt.figure(figsize=(7, 5))
    for name, probs in model_probs.items():
        if len(np.unique(y_val)) > 1:
            precision, recall, _ = precision_recall_curve(y_val, probs)
            ap = average_precision_score(y_val, probs)
            plt.plot(recall, precision, label=f"{name} (AP={ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve Comparison (24h Failure Prediction)")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_confusion_matrices(y_val, model_probs: dict, out_path: Path):
    names = list(model_probs.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4))
    if len(names) == 1:
        axes = [axes]
    for ax, name in zip(axes, names):
        probs = model_probs[name]
        best_t, best_f1 = find_best_threshold(y_val, probs)
        preds = (probs >= best_t).astype(int)
        cm = confusion_matrix(y_val, preds, labels=[0, 1])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
        disp.plot(ax=ax, colorbar=False)
        ax.set_title(f"{name}\nt={best_t:.2f} | F1={best_f1:.3f}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df, val_df = load_train_val(args.data_dir, args.val_start, args.horizon_hours)

    target_col = "target_fail_24h"
    drop_cols = {"datetime", "machineID", target_col, "model"}
    feature_cols = [
        c for c in train_df.columns
        if c not in drop_cols and pd.api.types.is_numeric_dtype(train_df[c])
    ]
    X_train, y_train = train_df[feature_cols].fillna(0.0), train_df[target_col]
    X_val, y_val = val_df[feature_cols].fillna(0.0), val_df[target_col]

    registry = build_model_registry()
    model_probs = {}
    for name, clf in registry.items():
        clf.fit(X_train, y_train)
        model_probs[name] = clf.predict_proba(X_val)[:, 1] if len(X_val) > 0 else np.array([])

    plot_roc_curves(y_val, model_probs, out_dir / "roc_curve.png")
    plot_pr_curves(y_val, model_probs, out_dir / "pr_curve.png")
    plot_confusion_matrices(y_val, model_probs, out_dir / "confusion_matrices.png")
    print(f"Saved ROC, PR, and confusion matrix plots to {out_dir}")


if __name__ == "__main__":
    main()
