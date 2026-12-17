import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_models import build_model_registry, find_best_threshold
from data_prep import build_features, create_24h_failure_labels, load_azure_pdm_data


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze false positives and false negatives for PdM models.")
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
        default="outputs/day2",
        help="Directory to save error analysis exports",
    )
    return parser.parse_args()


def summarize_errors(val_df: pd.DataFrame, model_name: str, probs: np.ndarray, threshold: float) -> pd.DataFrame:
    y_true = val_df["target_fail_24h"].to_numpy(dtype=int)
    preds = (probs >= threshold).astype(int)

    work = pd.DataFrame({
        "model": model_name,
        "machineID": val_df["machineID"].to_numpy(),
        "y_true": y_true,
        "y_pred": preds,
        "prob": probs,
    })
    work["fp"] = ((work["y_true"] == 0) & (work["y_pred"] == 1)).astype(int)
    work["fn"] = ((work["y_true"] == 1) & (work["y_pred"] == 0)).astype(int)
    work["tp"] = ((work["y_true"] == 1) & (work["y_pred"] == 1)).astype(int)
    work["tn"] = ((work["y_true"] == 0) & (work["y_pred"] == 0)).astype(int)

    grouped = (
        work.groupby(["model", "machineID"], as_index=False)[["tp", "fp", "tn", "fn"]]
        .sum()
        .sort_values(["fn", "fp", "machineID"], ascending=[False, False, True])
    )
    grouped["threshold"] = threshold
    return grouped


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
    all_rows = []
    summary = {}

    for name, clf in registry.items():
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_val)[:, 1] if len(X_val) > 0 else np.array([])
        best_t, _ = find_best_threshold(y_val, probs)
        per_machine = summarize_errors(val_df, name, probs, best_t)
        all_rows.append(per_machine)
        summary[name] = {
            "threshold": best_t,
            "total_fp": int(per_machine["fp"].sum()),
            "total_fn": int(per_machine["fn"].sum()),
            "total_tp": int(per_machine["tp"].sum()),
            "total_tn": int(per_machine["tn"].sum()),
        }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    error_df = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    error_df.to_csv(out_dir / "error_analysis_by_machine.csv", index=False)

    with open(out_dir / "error_analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
