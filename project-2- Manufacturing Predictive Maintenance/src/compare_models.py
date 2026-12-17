import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import build_features, create_24h_failure_labels, load_azure_pdm_data

MODEL_CHOICES = ["logistic_regression", "random_forest", "hist_gradient_boosting"]


def parse_args():
    parser = argparse.ArgumentParser(description="Compare baseline and gradient-boosted PdM models.")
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
        "--models",
        nargs="+",
        default=MODEL_CHOICES,
        choices=MODEL_CHOICES,
        help="Subset of model names to train and evaluate",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/day2",
        help="Directory for model comparison exports",
    )
    return parser.parse_args()


def find_best_threshold(y_true, y_probs):
    thresholds = np.linspace(0.10, 0.90, 17)
    best_t = 0.50
    best_f1 = -1.0
    for t in thresholds:
        preds = (y_probs >= t).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return best_t, best_f1


def evaluate_model(y_val, val_probs):
    default_preds = (val_probs >= 0.50).astype(int)
    best_t, best_f1 = find_best_threshold(y_val, val_probs)
    return {
        "roc_auc": float(roc_auc_score(y_val, val_probs)) if len(np.unique(y_val)) > 1 else 0.0,
        "pr_auc": float(average_precision_score(y_val, val_probs)) if len(np.unique(y_val)) > 1 else 0.0,
        "precision_at_0_5": float(precision_score(y_val, default_preds, zero_division=0)),
        "recall_at_0_5": float(recall_score(y_val, default_preds, zero_division=0)),
        "f1_at_0_5": float(f1_score(y_val, default_preds, zero_division=0)),
        "best_threshold": best_t,
        "f1_at_best_threshold": best_f1,
    }


def build_model_registry():
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500, random_state=42),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            random_state=42,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            random_state=42,
        ),
    }


def main():
    args = parse_args()
    tables = load_azure_pdm_data(args.data_dir)
    features_df = build_features(tables)
    df = create_24h_failure_labels(
        features_df,
        tables["failures"],
        horizon_hours=args.horizon_hours,
    )

    val_start = pd.Timestamp(args.val_start)
    train_df = df[df["datetime"] < val_start].copy()
    val_df = df[df["datetime"] >= val_start].copy()

    target_col = "target_fail_24h"
    drop_cols = {"datetime", "machineID", target_col, "model"}
    feature_cols = [
        c for c in train_df.columns
        if c not in drop_cols and pd.api.types.is_numeric_dtype(train_df[c])
    ]

    X_train, y_train = train_df[feature_cols].fillna(0.0), train_df[target_col]
    X_val, y_val = val_df[feature_cols].fillna(0.0), val_df[target_col]

    registry = build_model_registry()
    results = {}
    for name in args.models:
        clf = registry[name]
        clf.fit(X_train, y_train)
        val_probs = clf.predict_proba(X_val)[:, 1] if len(X_val) > 0 else np.array([])
        results[name] = evaluate_model(y_val, val_probs)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    comparison_df = (
        pd.DataFrame.from_dict(results, orient="index")
        .reset_index()
        .rename(columns={"index": "model"})
    )
    comparison_df.to_csv(out_dir / "model_comparison.csv", index=False)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
