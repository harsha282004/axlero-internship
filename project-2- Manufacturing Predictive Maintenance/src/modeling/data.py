"""Load the processed, partitioned examples written by scripts/prepare_data.py.

The processed files hold one split each (no partition column), so this module:
- verifies each file against the SHA-256 recorded in subset_manifest.json,
- checks that the required columns exist (clear MissingFeatureError otherwise),
- re-checks chronological order and the 24-hour label-window gaps between splits,
- loads splits lazily and records the access order, so training code can be shown to
  touch the test split only after model selection.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..features import feature_names
from ..splits import DEFAULT_SPLIT, verify_partition_integrity

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LABEL_COL = "y"
META_COLS = ["machineID", "datetime", "failure_at_t"]
SPLIT_NAMES = ("train", "val", "test")

ALL_FEATURES = feature_names()
# Sensor-derived features only: no error counts, no maintenance history, no static attributes.
SENSOR_ONLY_FEATURES = [f for f in ALL_FEATURES
                        if not (f.startswith("errors_24h_") or f.startswith("hours_since_maint_")
                                or f == "machine_age" or f.startswith("is_model"))]
FEATURE_SETS = {"all": ALL_FEATURES, "sensor_only": SENSOR_ONLY_FEATURES}


class MissingFeatureError(ValueError):
    """Raised when required feature or label columns are absent."""


class DataIntegrityError(ValueError):
    """Raised when a processed file does not match its manifest or the split rules."""


@dataclass
class SplitData:
    name: str
    X: pd.DataFrame            # all 83 feature columns, float64
    y: np.ndarray              # int8, 1 = failure within the next 24 hours
    meta: pd.DataFrame         # machineID, datetime, failure_at_t (not features)
    sha256: str

    def __len__(self):
        return len(self.y)


def require_columns(df: pd.DataFrame, columns, what: str = "frame") -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise MissingFeatureError(f"{what}: missing required column(s): {missing}")


def check_features(df: pd.DataFrame, columns, what: str = "frame") -> pd.DataFrame:
    """Return df[columns] (in that order) after checking presence and absence of NaN/inf."""
    require_columns(df, columns, what)
    sub = df[list(columns)]
    values = sub.to_numpy(dtype="float64", na_value=np.nan)
    if not np.isfinite(values).all():
        bad = [c for c in columns if not np.isfinite(sub[c].to_numpy(dtype="float64", na_value=np.nan)).all()]
        raise ValueError(f"{what}: NaN or infinite values in feature column(s): {bad[:5]}")
    return sub


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(processed_dir: Path) -> dict:
    path = Path(processed_dir) / "subset_manifest.json"
    if not path.is_file():
        raise DataIntegrityError(f"{path} not found; run scripts/prepare_data.py first")
    return json.loads(path.read_text())


def load_split(name: str, processed_dir: Path | str = PROCESSED_DIR, verify_hash: bool = True) -> SplitData:
    if name not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES}, got {name!r}")
    processed_dir = Path(processed_dir)
    path = processed_dir / f"subset_{name}.parquet"
    if not path.is_file():
        raise DataIntegrityError(f"{path} not found; run scripts/prepare_data.py first")
    digest = _sha256(path)
    if verify_hash:
        expected = read_manifest(processed_dir)["file_sha256"].get(path.name)
        if expected != digest:
            raise DataIntegrityError(f"{path.name}: SHA-256 {digest[:12]}... does not match the manifest "
                                     f"({str(expected)[:12]}...); regenerate with scripts/prepare_data.py")
    df = pd.read_parquet(path)
    require_columns(df, [LABEL_COL, *META_COLS, *ALL_FEATURES], path.name)
    X = check_features(df, ALL_FEATURES, path.name).astype("float64")
    y = df[LABEL_COL].to_numpy()
    if not np.isin(y, (0, 1)).all():
        raise DataIntegrityError(f"{path.name}: label column must contain only 0 and 1")
    return SplitData(name, X.reset_index(drop=True), y.astype("int8"), df[META_COLS].reset_index(drop=True), digest)


def check_split_order(splits: dict[str, SplitData]) -> dict:
    """Chronological order and label-window clearance across the splits loaded so far."""
    frames = [pd.DataFrame({"datetime": s.meta["datetime"], "partition": s.name}) for s in splits.values()]
    df = pd.concat(frames, ignore_index=True)
    df["partition"] = df["partition"].astype(pd.CategoricalDtype(list(SPLIT_NAMES)))
    try:
        return verify_partition_integrity(df, DEFAULT_SPLIT)
    except ValueError as exc:
        raise DataIntegrityError(f"processed splits violate the temporal rules: {exc}") from exc


class SplitStore:
    """Lazy access to the splits; access_log shows the order in which they were first read."""

    def __init__(self, processed_dir: Path | str = PROCESSED_DIR, verify_hash: bool = True):
        self.processed_dir, self.verify_hash = Path(processed_dir), verify_hash
        self._loaded: dict[str, SplitData] = {}
        self.access_log: list[str] = []

    def get(self, name: str) -> SplitData:
        if name not in self._loaded:
            self._loaded[name] = load_split(name, self.processed_dir, self.verify_hash)
            self.access_log.append(name)
            check_split_order(self._loaded)
        return self._loaded[name]
