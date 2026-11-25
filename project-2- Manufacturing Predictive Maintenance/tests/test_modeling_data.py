import json

import pandas as pd
import pytest

from src.modeling.data import (ALL_FEATURES, DataIntegrityError, MissingFeatureError, SplitStore, load_split)
from conftest import write_processed_dir


def test_load_split_returns_features_labels_and_meta(tmp_path):
    d = write_processed_dir(tmp_path)
    s = load_split("train", d)
    assert list(s.X.columns) == ALL_FEATURES and len(s) == len(s.X) == len(s.meta) == 600
    assert set(s.y.tolist()) <= {0, 1} and s.y.dtype == "int8"
    assert list(s.meta.columns) == ["machineID", "datetime", "failure_at_t"]


def test_tampered_file_is_detected_by_the_manifest_hash(tmp_path):
    d = write_processed_dir(tmp_path)
    df = pd.read_parquet(d / "subset_val.parquet")
    df.loc[0, "volt_mean_3h"] += 1.0
    df.to_parquet(d / "subset_val.parquet", index=False)
    with pytest.raises(DataIntegrityError, match="does not match the manifest"):
        load_split("val", d)
    assert len(load_split("val", d, verify_hash=False)) == 600


def test_missing_manifest_missing_file_and_unknown_split(tmp_path):
    d = write_processed_dir(tmp_path)
    (d / "subset_manifest.json").unlink()
    with pytest.raises(DataIntegrityError, match="prepare_data.py"):
        load_split("train", d)
    with pytest.raises(DataIntegrityError, match="not found"):
        load_split("test", tmp_path / "empty")
    with pytest.raises(ValueError, match="split must be one of"):
        load_split("holdout", d)


def test_missing_feature_column_is_named(tmp_path):
    def drop(name, df):
        return df.drop(columns=["errors_24h_total"]) if name == "train" else df
    d = write_processed_dir(tmp_path, mutate=drop)
    with pytest.raises(MissingFeatureError, match="errors_24h_total"):
        load_split("train", d)


def test_nan_features_and_bad_labels_are_rejected(tmp_path):
    def nan(name, df):
        if name == "train":
            df.loc[3, "volt_mean_3h"] = float("nan")
        return df
    with pytest.raises(ValueError, match="NaN or infinite"):
        load_split("train", write_processed_dir(tmp_path / "a", mutate=nan))

    def bad(name, df):
        if name == "val":
            df.loc[0, "y"] = 2
        return df
    with pytest.raises(DataIntegrityError, match="only 0 and 1"):
        load_split("val", write_processed_dir(tmp_path / "b", mutate=bad))


def test_split_store_logs_access_order_and_checks_chronology(tmp_path):
    store = SplitStore(write_processed_dir(tmp_path))
    store.get("train"); store.get("val"); store.get("train")
    assert store.access_log == ["train", "val"]            # each split is read once

    def overlap(name, df):                                  # validation placed before train: must be rejected
        if name == "val":
            df["datetime"] = df["datetime"] - pd.Timedelta(days=200)
        return df
    bad = SplitStore(write_processed_dir(tmp_path / "bad", mutate=overlap))
    bad.get("train")
    with pytest.raises(DataIntegrityError, match="temporal rules"):
        bad.get("val")

    def close(name, df):                    # train ends 2015-03-09 07:00; val starts 5 h later (< 24 h label window)
        if name == "val":
            df["datetime"] = df["datetime"] + (pd.Timestamp("2015-03-09 12:00") - pd.Timestamp("2015-09-15 00:00"))
        return df
    tight = SplitStore(write_processed_dir(tmp_path / "tight", mutate=close))
    tight.get("train")
    with pytest.raises(DataIntegrityError):
        tight.get("val")
