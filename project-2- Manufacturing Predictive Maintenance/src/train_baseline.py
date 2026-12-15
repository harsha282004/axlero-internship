import argparse
from pathlib import Path
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from data_prep import build_features, load_azure_pdm_data


def time_based_split(df: pd.DataFrame, train_frac: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologically by timestamp, adjusting cutoff if validation has no positives."""
    df_sorted = df.sort_values("datetime").reset_index(drop=True)
    frac = train_frac
    while frac > 0.2:
        cutoff_idx = int(len(df_sorted) * frac)
        cutoff_time = df_sorted.loc[cutoff_idx, "datetime"]
        train_df = df_sorted[df_sorted["datetime"] < cutoff_time].copy()
        val_df = df_sorted[df_sorted["datetime"] >= cutoff_time].copy()
        if train_df["target_fail_24h"].sum() > 0 and val_df["target_fail_24h"].sum() > 0:
            return train_df, val_df
        frac -= 0.1
    return train_df, val_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline 24h PdM failure model")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory with Azure PdM CSVs")
    args = parser.parse_args()

    tables = load_azure_pdm_data(args.data_dir)
    dataset = build_features(tables)

    drop_cols = {"datetime", "machineID", "target_fail_24h"}
    feature_cols = [c for c in dataset.columns if c not in drop_cols]

    train_df, val_df = time_based_split(dataset, train_frac=0.8)
    X_train, y_train = train_df[feature_cols], train_df["target_fail_24h"]
    X_val, y_val = val_df[feature_cols], val_df["target_fail_24h"]

    model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
    )
    model.fit(X_train, y_train)

    val_probs = model.predict_proba(X_val)[:, 1]
    val_preds = (val_probs >= 0.5).astype(int)

    print(f"Train rows: {len(X_train)} | Val rows: {len(X_val)}")
    print(f"Val positive rate (24h failure): {y_val.mean():.4%}")
    print(f"ROC-AUC:   {roc_auc_score(y_val, val_probs):.4f}")
    print(f"PR-AUC:    {average_precision_score(y_val, val_probs):.4f}")
    print(f"Precision: {precision_score(y_val, val_preds, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_val, val_preds, zero_division=0):.4f}")
    print(f"F1-Score:  {f1_score(y_val, val_preds, zero_division=0):.4f}")


if __name__ == "__main__":
    main()
