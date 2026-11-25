"""Build the processed development-subset datasets (Parquet).

Usage (from anywhere):  python scripts/prepare_data.py            # 100-machine dev subset
Writes: data/interim/subset_machine_ids.json, data/interim/subset_telemetry_clean.parquet,
        data/processed/subset_{train,val,test}.parquet, subset_scaler.json, subset_manifest.json
Subset output is for development only: never quote it as final model performance.
Full-data mode is not implemented yet.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow  # noqa: E402

from src.dataset import load_raw  # noqa: E402
from src.features import NO_RECORD_HOURS, feature_definitions, feature_names  # noqa: E402
from src.pipeline import build_examples  # noqa: E402
from src.preprocessing import FeatureScaler  # noqa: E402
from src.splits import DEFAULT_SPLIT  # noqa: E402
from src.subset import dev_subset_ids, write_subset_manifest  # noqa: E402


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="not implemented yet")
    args = ap.parse_args()
    if args.full:
        print("FAIL: full-data mode is not implemented yet (development subset only)")
        return 1

    interim, processed = ROOT / "data" / "interim", ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    ids = dev_subset_ids()
    write_subset_manifest(interim / "subset_machine_ids.json")

    raw = load_raw(machine_ids=ids)
    raw.telemetry.to_parquet(interim / "subset_telemetry_clean.parquet", index=False)
    examples, summary = build_examples(raw)

    scaler_cols = [c for c in feature_names() if not c.startswith("is_")]
    scaler = FeatureScaler(scaler_cols).fit(examples)       # train rows only
    scaler.to_json(processed / "subset_scaler.json")

    files = {}
    for part in ("train", "val", "test"):
        path = processed / f"subset_{part}.parquet"
        examples[examples["partition"] == part].drop(columns="partition").to_parquet(path, index=False)
        files[path.name] = sha256_of(path)

    manifest = {
        "scope": "DEVELOPMENT SUBSET ONLY (100 machines); not valid for final performance claims",
        "data_note": "simulated data; see data/README.md for licence status",
        "target": "y = 1 if the machine has a failure with t < failure_time <= t + 24h (provisional)",
        "split": {k: str(v) for k, v in DEFAULT_SPLIT.__dict__.items()},
        "summary": summary,
        "features": feature_definitions(),
        "feature_order": feature_names(),
        "scaler_columns": scaler_cols,
        "no_maintenance_record_value_hours": NO_RECORD_HOURS,
        "columns_not_features": ["machineID", "datetime", "y", "failure_at_t"],
        "file_sha256": files,
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pyarrow.__version__},
    }
    (processed / "subset_manifest.json").write_text(json.dumps(manifest, indent=2))
    for part, v in summary["partitions"].items():
        print(f"{part:5s} rows={v['rows']:>8,} positive={v['positive']:>6,} negative={v['negative']:>8,} machines={v['machines']}")
    print("excluded: warm-up", summary["rows_excluded_warmup"], "| unlabelable", summary["rows_excluded_unlabelable_future_window"],
          "| gap", summary["rows_excluded_gap"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
