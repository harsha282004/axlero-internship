import argparse
from pathlib import Path

import pandas as pd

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


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df, val_df = load_train_val(args.data_dir, args.val_start, args.horizon_hours)
    print(f"Prepared plots workspace at {out_dir} (train={len(train_df)}, val={len(val_df)})")


if __name__ == "__main__":
    main()
