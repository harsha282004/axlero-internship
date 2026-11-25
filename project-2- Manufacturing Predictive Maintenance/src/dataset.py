"""Load and validate the raw Project 2 data (Azure simulated predictive-maintenance set).

Policy, stated explicitly (see reports/data_preparation_plan.md, section 5):
- Missing values are never imputed here: any missing value raises DatasetError.
- Duplicate (machineID, datetime) telemetry rows raise by default. With
  duplicates="drop_exact", rows identical in every column are collapsed; rows that
  share a key but differ in value always raise.
- Telemetry must be a complete hourly grid per machine (no gaps), so resampling to
  hourly is a verified no-op rather than an interpolation.
- Everything is sorted by (machineID, datetime) with a stable sort.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

SENSORS = ("volt", "rotate", "pressure", "vibration")
COMPONENTS = ("comp1", "comp2", "comp3", "comp4")
ERROR_IDS = ("error1", "error2", "error3", "error4", "error5")
DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
HOUR = pd.Timedelta(hours=1)

FILES = {
    "telemetry": "telemetry.csv.gz",
    "failures": "failures.csv.gz",
    "maint": "maint.csv.gz",
    "errors": "errors.csv.gz",
    "machines": "machines.csv.gz",
}
SCHEMAS = {
    "telemetry": ["datetime", "machineID", *SENSORS],
    "failures": ["datetime", "machineID", "failure"],
    "maint": ["datetime", "machineID", "comp"],
    "errors": ["datetime", "machineID", "errorID"],
    "machines": ["machineID", "model", "age"],
}
_DUPLICATE_POLICIES = ("raise", "drop_exact")


class DatasetError(ValueError):
    """Raised when raw data does not match the documented schema or invariants."""


@dataclass
class RawData:
    telemetry: pd.DataFrame
    failures: pd.DataFrame
    maint: pd.DataFrame
    errors: pd.DataFrame
    machines: pd.DataFrame

    @property
    def last_observation(self) -> pd.Timestamp:
        return self.telemetry["datetime"].max()


# --------------------------------------------------------------------------- helpers
def _require_columns(df: pd.DataFrame, name: str) -> None:
    expected = SCHEMAS[name]
    missing = [c for c in expected if c not in df.columns]
    extra = [c for c in df.columns if c not in expected]
    if missing or extra:
        raise DatasetError(f"{name}: expected columns {expected}; "
                           f"missing={missing}, unexpected={extra}")


def _require_no_missing(df: pd.DataFrame, name: str) -> None:
    nulls = df.isna().sum()
    nulls = nulls[nulls > 0]
    if len(nulls):
        raise DatasetError(f"{name}: missing values are not imputed; found "
                           f"{ {k: int(v) for k, v in nulls.items()} }")


def _parse_datetime(series: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        if getattr(series.dt, "tz", None) is not None:
            raise DatasetError(f"{name}: datetime must be timezone-naive")
        return series.astype("datetime64[ns]")
    try:
        return pd.to_datetime(series, format=DATETIME_FORMAT, errors="raise").astype("datetime64[ns]")
    except (ValueError, TypeError) as exc:
        raise DatasetError(f"{name}: datetime does not match {DATETIME_FORMAT!r}: {exc}") from exc


def _require_integer_ids(df: pd.DataFrame, name: str) -> None:
    if not pd.api.types.is_integer_dtype(df["machineID"]):
        raise DatasetError(f"{name}: machineID must be an integer column, got dtype {df['machineID'].dtype}")


def _require_known_machines(df: pd.DataFrame, name: str, machines: pd.DataFrame) -> None:
    unknown = sorted(set(df["machineID"]) - set(machines["machineID"]))
    if unknown:
        raise DatasetError(f"{name}: {len(unknown)} machineID value(s) not in machines, e.g. {unknown[:5]}")


def _handle_duplicates(df: pd.DataFrame, key: list[str], name: str, policy: str) -> pd.DataFrame:
    if policy not in _DUPLICATE_POLICIES:
        raise DatasetError(f"duplicates must be one of {_DUPLICATE_POLICIES}, got {policy!r}")
    shared_key = df.duplicated(key, keep=False)
    if not shared_key.any():
        return df
    exact = df.duplicated(keep="first")
    n_conflict = int((df[shared_key].drop_duplicates().duplicated(key, keep=False)).sum())
    if n_conflict:
        raise DatasetError(f"{name}: {n_conflict} rows share {key} but differ in value (never auto-resolved)")
    if policy == "raise":
        raise DatasetError(f"{name}: {int(exact.sum())} exact duplicate row(s) on {key}; "
                           f"pass duplicates='drop_exact' to collapse them")
    return df[~exact]


def assert_sorted(df: pd.DataFrame, name: str = "frame") -> None:
    """Require rows ordered by machineID, then strictly increasing datetime per machine."""
    ids = df["machineID"].to_numpy()
    t = df["datetime"].to_numpy("datetime64[ns]")
    if len(df) < 2:
        return
    same = ids[1:] == ids[:-1]
    if (ids[1:] < ids[:-1]).any() or (same & (t[1:] <= t[:-1])).any():
        raise DatasetError(f"{name}: rows must be sorted by (machineID, datetime) with unique timestamps")


# --------------------------------------------------------------------------- cleaners
def clean_machines(df: pd.DataFrame) -> pd.DataFrame:
    _require_columns(df, "machines")
    _require_no_missing(df, "machines")
    _require_integer_ids(df, "machines")
    if not df["machineID"].is_unique:
        raise DatasetError("machines: machineID must be unique")
    if not pd.api.types.is_integer_dtype(df["age"]) or (df["age"] < 0).any():
        raise DatasetError("machines: age must be a non-negative integer")
    out = df[SCHEMAS["machines"]].sort_values("machineID", kind="stable").reset_index(drop=True)
    out["model"] = out["model"].astype(str)
    return out


def clean_telemetry(df: pd.DataFrame, machines: pd.DataFrame, duplicates: str = "raise",
                    require_hourly_grid: bool = True) -> pd.DataFrame:
    _require_columns(df, "telemetry")
    _require_no_missing(df, "telemetry")
    _require_integer_ids(df, "telemetry")
    df = df[SCHEMAS["telemetry"]].copy()
    df["datetime"] = _parse_datetime(df["datetime"], "telemetry")
    for col in SENSORS:
        if not pd.api.types.is_float_dtype(df[col]) and not pd.api.types.is_integer_dtype(df[col]):
            raise DatasetError(f"telemetry: sensor column {col!r} must be numeric, got dtype {df[col].dtype}")
        df[col] = df[col].astype("float64")
    if not np.isfinite(df[list(SENSORS)].to_numpy()).all():
        raise DatasetError("telemetry: sensor values must be finite")
    _require_known_machines(df, "telemetry", machines)
    if (df["datetime"] != df["datetime"].dt.floor("h")).any():
        raise DatasetError("telemetry: timestamps must fall on whole hours")
    df = _handle_duplicates(df, ["machineID", "datetime"], "telemetry", duplicates)
    df = df.sort_values(["machineID", "datetime"], kind="stable").reset_index(drop=True)
    if require_hourly_grid:
        steps = df.groupby("machineID", sort=False)["datetime"].diff().dropna()
        bad = steps[steps != HOUR]
        if len(bad):
            first = df.loc[bad.index[0]]
            raise DatasetError(f"telemetry: {len(bad)} step(s) are not exactly 1 hour (no gaps allowed); "
                               f"first at machineID={int(first['machineID'])}, {first['datetime']}")
    return df


def clean_events(df: pd.DataFrame, name: str, kind_col: str, allowed: tuple[str, ...],
                 machines: pd.DataFrame, duplicates: str = "raise") -> pd.DataFrame:
    _require_columns(df, name)
    _require_no_missing(df, name)
    _require_integer_ids(df, name)
    df = df[SCHEMAS[name]].copy()
    df["datetime"] = _parse_datetime(df["datetime"], name)
    df[kind_col] = df[kind_col].astype(str)
    unknown = sorted(set(df[kind_col]) - set(allowed))
    if unknown:
        raise DatasetError(f"{name}: unexpected {kind_col} value(s) {unknown}; allowed {list(allowed)}")
    _require_known_machines(df, name, machines)
    df = _handle_duplicates(df, ["machineID", "datetime", kind_col], name, duplicates)
    return df.sort_values(["machineID", "datetime", kind_col], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- loading
def load_raw(raw_dir: Path | str | None = None, machine_ids=None, duplicates: str = "raise") -> RawData:
    """Read the five raw files, validate them and return cleaned frames.

    machine_ids: optional iterable. Frames are filtered to these machines (all rows of
    each chosen machine are kept) before validation, so full-fleet checks are left to
    scripts/download_dataset.py. Unknown IDs raise.
    """
    raw_dir = Path(raw_dir) if raw_dir is not None else RAW_DIR
    frames = {}
    for key, fname in FILES.items():
        path = raw_dir / fname
        if not path.is_file():
            raise DatasetError(f"{path} not found; run scripts/download_dataset.py first")
        frames[key] = pd.read_csv(path)

    machines = clean_machines(frames["machines"])
    if machine_ids is not None:
        ids = sorted(set(int(i) for i in machine_ids))
        unknown = sorted(set(ids) - set(machines["machineID"]))
        if unknown:
            raise DatasetError(f"machine_ids not in machines: {unknown[:5]}")
        machines = machines[machines["machineID"].isin(ids)].reset_index(drop=True)
        for key in ("telemetry", "failures", "maint", "errors"):
            frames[key] = frames[key][frames[key]["machineID"].isin(ids)]

    return RawData(
        telemetry=clean_telemetry(frames["telemetry"], machines, duplicates),
        failures=clean_events(frames["failures"], "failures", "failure", COMPONENTS, machines, duplicates),
        maint=clean_events(frames["maint"], "maint", "comp", COMPONENTS, machines, duplicates),
        errors=clean_events(frames["errors"], "errors", "errorID", ERROR_IDS, machines, duplicates),
        machines=machines,
    )
