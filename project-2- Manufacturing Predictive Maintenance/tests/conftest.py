"""Small synthetic datasets so unit tests need no raw data."""
import numpy as np
import pandas as pd
import pytest

from src.dataset import RawData

T0 = pd.Timestamp("2015-01-01 00:00")


def make_machines(ids=(1, 2), model="model2", age=5):
    return pd.DataFrame({"machineID": list(ids), "model": model, "age": age})


def make_telemetry(ids=(1, 2), hours=100, start=T0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for mid in ids:
        t = pd.date_range(start, periods=hours, freq="h")
        rows.append(pd.DataFrame({
            "datetime": t, "machineID": mid,
            "volt": rng.normal(170, 15, hours), "rotate": rng.normal(445, 50, hours),
            "pressure": rng.normal(100, 10, hours), "vibration": rng.normal(40, 5, hours)}))
    return pd.concat(rows, ignore_index=True)


def ev(rows, kind_col):
    """rows: (machineID, 'YYYY-mm-dd HH:MM', kind) -> events frame."""
    return pd.DataFrame({"datetime": pd.to_datetime([r[1] for r in rows]),
                         "machineID": pd.Series([r[0] for r in rows], dtype="int64"),
                         kind_col: pd.Series([r[2] for r in rows], dtype="object")},
                        columns=["datetime", "machineID", kind_col])


def empty_events(kind_col):
    return ev([], kind_col)


@pytest.fixture
def raw_small():
    return RawData(telemetry=make_telemetry(), failures=empty_events("failure"),
                   maint=empty_events("comp"), errors=empty_events("errorID"),
                   machines=make_machines())


# ---------------------------------------------------------------------------------------------
# Synthetic *processed* data (same schema as data/processed/subset_*.parquet) for modeling tests
import hashlib
import json

from src.features import feature_names

SPLIT_START = {"train": "2015-03-01", "val": "2015-09-15", "test": "2015-12-01"}


def make_split_frame(name, n=600, seed=0, prevalence=0.12, machines=3):
    """Rows with a learnable signal: failures raise errors_24h_total and lower rotate_mean_24h."""
    rng = np.random.default_rng({"train": 1, "val": 2, "test": 3}[name] + 100 * seed)
    y = (rng.random(n) < prevalence).astype("int8")
    df = pd.DataFrame(rng.normal(size=(n, len(feature_names()))), columns=feature_names())
    df["errors_24h_total"] = np.where(y == 1, rng.poisson(2.0, n), (rng.random(n) < 0.03).astype(int)).astype(float)
    df["rotate_mean_24h"] = 445 - 30 * y.astype(float) + rng.normal(0, 25, n)
    df["volt_mean_24h"] = 170 + 4 * y.astype(float) + rng.normal(0, 15, n)
    for c in ("is_model1", "is_model2", "is_model3", "is_model4"):
        df[c] = 0.0
    df["is_model2"] = 1.0
    df["machine_age"] = 5.0
    t = pd.date_range(SPLIT_START[name], periods=n // machines, freq="h")
    meta = pd.DataFrame({"machineID": np.repeat(np.arange(1, machines + 1), len(t)),
                         "datetime": np.tile(t, machines)})[:n]
    meta = pd.concat([meta] * 1, ignore_index=True)
    out = pd.concat([meta, pd.DataFrame({"y": y[: len(meta)], "failure_at_t": False}), df.iloc[: len(meta)]], axis=1)
    return out


def write_processed_dir(directory, seed=0, n=600, mutate=None):
    """Write train/val/test parquet files plus a manifest with their real SHA-256 values."""
    from pathlib import Path
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in ("train", "val", "test"):
        df = make_split_frame(name, n=n, seed=seed)
        if mutate is not None:
            df = mutate(name, df)
        path = directory / f"subset_{name}.parquet"
        df.to_parquet(path, index=False)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory / "subset_manifest.json").write_text(json.dumps(
        {"scope": "SYNTHETIC TEST DATA", "target": "synthetic", "file_sha256": hashes}))
    return directory
