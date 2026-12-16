import argparse
import json
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from data_prep import load_azure_pdm_data, build_features, create_24h_failure_labels
from evaluate import compute_and_save_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Train baseline Azure PdM model.")
    parser.add_argument("--data-dir", required=True, help="Directory with PdM_*.csv files")
    parser.add_argument(
        "--val-start",
        default="2015-10-01 00:00:00",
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
        default="outputs",
        help="Directory for metrics and feature importance exports",
    )
    return parser.parse_args()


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

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    val_probs = model.predict_proba(X_val)[:, 1] if len(X_val) > 0 else []
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = compute_and_save_metrics(y_val, val_probs, str(out_dir / "metrics.json"))

    importances = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    importances.to_csv(out_dir / "feature_importance.csv", index=False)

    print(f"Train rows: {len(train_df)} | Val rows: {len(val_df)}")
    print(
        f"Val positive rate ({args.horizon_hours}h failure): {y_val.mean():.6f}"
        if len(y_val)
        else "Val positive rate: 0.0"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
