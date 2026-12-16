import argparse
from pathlib import Path
import pandas as pd


def sort_feature_importances(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Display sorted feature importances.")
    parser.add_argument("--input", default="outputs/feature_importance.csv")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    path = Path(args.input)
    if not path.exists():
        raise FileNotFoundError(f"Feature importance file not found: {path}")
    ranked = sort_feature_importances(str(path))
    print(ranked.head(args.top_k).to_string(index=False))


if __name__ == "__main__":
    main()
