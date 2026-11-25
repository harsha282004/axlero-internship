"""Causal, per-machine features for the 24-hour failure target (Version 1).

Every feature for machine m at prediction time t uses only:
- telemetry of m at timestamps <= t           (rolling windows end at t, lags look backwards)
- error records of m with timestamp in [t - 24h, t)    (strictly before t)
- maintenance records of m with timestamp < t           (strictly before t)
- static machine attributes (age, model)
Never used: failure records (no failure-history features in Version 1), any record at or
after t, any other machine's data, FFT/spectral features.

Rows with fewer than 24 hourly observations (the first 23 per machine) have incomplete
rolling windows: features_ok is False and the pipeline excludes them (never zero-filled).

compute_features() is the vectorised batch version; StreamingFeatureComputer produces the
same values one row at a time and is checked against it in the tests.
"""
from __future__ import annotations

from bisect import bisect_left, insort

import numpy as np
import pandas as pd

from .dataset import COMPONENTS, ERROR_IDS, HOUR, SENSORS, DatasetError, assert_sorted

WINDOWS = (3, 12, 24)                  # rolling windows in hours, including the current hour t
STATS = ("mean", "std", "min", "max")  # std uses ddof=1
LAGS = (1, 3, 6, 12)                   # hours back
ERROR_WINDOW_HOURS = 24
NO_RECORD_HOURS = 24 * 365 * 2         # fixed cap: no maintenance record before t (not data-fitted)
MODEL_NAMES = ("model1", "model2", "model3", "model4")
WARMUP_ROWS = max(WINDOWS) - 1         # rows before the first full 24-hour window
_H_NS = 3600 * 10**9


def feature_names() -> list[str]:
    names = [f"{c}_{s}_{w}h" for c in SENSORS for w in WINDOWS for s in STATS]
    names += [f"{c}_lag_{k}h" for c in SENSORS for k in LAGS]
    names += [f"{c}_minus_mean_24h" for c in SENSORS]
    names += [f"errors_24h_{e}" for e in ERROR_IDS] + ["errors_24h_total"]
    names += [f"hours_since_maint_{c}" for c in COMPONENTS]
    names += ["machine_age"] + [f"is_{m}" for m in MODEL_NAMES]
    return names


def feature_definitions() -> dict[str, str]:
    """Human-readable definition of every feature (written to the processed manifest)."""
    d = {}
    for c in SENSORS:
        for w in WINDOWS:
            for s in STATS:
                d[f"{c}_{s}_{w}h"] = (f"{s} of {c} over the last {w} hourly observations ending at t"
                                      + (" (sample std, ddof=1)" if s == "std" else ""))
        for k in LAGS:
            d[f"{c}_lag_{k}h"] = f"{c} at t - {k}h"
        d[f"{c}_minus_mean_24h"] = f"{c} at t minus its 24-hour rolling mean ending at t"
    for e in ERROR_IDS:
        d[f"errors_24h_{e}"] = f"count of {e} records with t-24h <= timestamp < t"
    d["errors_24h_total"] = "count of all error records with t-24h <= timestamp < t"
    for c in COMPONENTS:
        d[f"hours_since_maint_{c}"] = (f"hours from the latest {c} maintenance record with timestamp < t to t; "
                                       f"{NO_RECORD_HOURS} if none, and capped at {NO_RECORD_HOURS}")
    d["machine_age"] = "machine age attribute (unit not documented in the source)"
    for m in MODEL_NAMES:
        d[f"is_{m}"] = f"1 if the machine model is {m}"
    return d


def _ns(series: pd.Series) -> np.ndarray:
    return series.to_numpy("datetime64[ns]").astype("int64")


def _require_hourly(telemetry: pd.DataFrame) -> None:
    steps = telemetry.groupby("machineID", sort=False)["datetime"].diff().dropna()
    if (steps != HOUR).any():
        raise DatasetError("features need a complete hourly grid per machine (gap or irregular step found)")


def _static(machines: pd.DataFrame, machine_id: int) -> tuple[float, str]:
    row = machines.loc[machines["machineID"] == machine_id]
    if row.empty:
        raise DatasetError(f"machineID {machine_id} missing from machines")
    model = str(row["model"].iloc[0])
    if model not in MODEL_NAMES:
        raise DatasetError(f"unknown machine model {model!r}; expected one of {MODEL_NAMES}")
    return float(row["age"].iloc[0]), model


# --------------------------------------------------------------------------- batch
def compute_features(telemetry: pd.DataFrame, errors: pd.DataFrame, maint: pd.DataFrame,
                     machines: pd.DataFrame) -> pd.DataFrame:
    """Vectorised causal features, aligned to telemetry's index, plus a features_ok flag."""
    assert_sorted(telemetry, "telemetry")
    _require_hourly(telemetry)
    names = feature_names()
    col = {n: i for i, n in enumerate(names)}
    n = len(telemetry)
    out = np.full((n, len(names)), np.nan)
    ok = np.zeros(n, dtype=bool)

    ids = telemetry["machineID"].to_numpy()
    t_ns = _ns(telemetry["datetime"])
    values = telemetry[list(SENSORS)].to_numpy("float64")
    err_ts = {(int(m), e): np.sort(_ns(g["datetime"])) for (m, e), g in errors.groupby(["machineID", "errorID"])}
    maint_ts = {(int(m), c): np.sort(_ns(g["datetime"])) for (m, c), g in maint.groupby(["machineID", "comp"])}

    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, n]
    for a, b in zip(starts[:-1], starts[1:]):
        mid = int(ids[a])
        t = t_ns[a:b]
        sensors = pd.DataFrame(values[a:b], columns=list(SENSORS))
        for c in SENSORS:
            for w in WINDOWS:
                r = sensors[c].rolling(w, min_periods=w)
                out[a:b, col[f"{c}_mean_{w}h"]] = r.mean().to_numpy()
                out[a:b, col[f"{c}_std_{w}h"]] = r.std().to_numpy()
                out[a:b, col[f"{c}_min_{w}h"]] = r.min().to_numpy()
                out[a:b, col[f"{c}_max_{w}h"]] = r.max().to_numpy()
            for k in LAGS:
                out[a:b, col[f"{c}_lag_{k}h"]] = sensors[c].shift(k).to_numpy()
            out[a:b, col[f"{c}_minus_mean_24h"]] = (sensors[c] - sensors[c].rolling(24, min_periods=24).mean()).to_numpy()

        total = np.zeros(b - a)
        for e in ERROR_IDS:
            arr = err_ts.get((mid, e))
            cnt = (np.zeros(b - a) if arr is None else
                   np.searchsorted(arr, t, side="left") - np.searchsorted(arr, t - ERROR_WINDOW_HOURS * _H_NS, side="left"))
            out[a:b, col[f"errors_24h_{e}"]] = cnt
            total += cnt
        out[a:b, col["errors_24h_total"]] = total

        for comp in COMPONENTS:
            arr = maint_ts.get((mid, comp))
            if arr is None:
                hours = np.full(b - a, float(NO_RECORD_HOURS))
            else:
                i = np.searchsorted(arr, t, side="left") - 1          # latest record strictly before t
                hours = np.where(i >= 0, (t - arr[np.maximum(i, 0)]) / _H_NS, float(NO_RECORD_HOURS))
            out[a:b, col[f"hours_since_maint_{comp}"]] = np.minimum(hours, NO_RECORD_HOURS)

        age, model = _static(machines, mid)
        out[a:b, col["machine_age"]] = age
        for m in MODEL_NAMES:
            out[a:b, col[f"is_{m}"]] = float(model == m)
        ok[a:b] = np.arange(b - a) >= WARMUP_ROWS

    feats = pd.DataFrame(out, columns=names, index=telemetry.index)
    feats["features_ok"] = ok
    return feats


# --------------------------------------------------------------------------- streaming
class StreamingFeatureComputer:
    """Row-by-row feature computation for one machine (same values as compute_features).

    Events may be added at any time, but only error records with t-24h <= ts < t and
    maintenance records with ts < t influence the features at t, so an event that is
    fed early (ts >= t) is ignored for t.
    """

    def __init__(self, machine_id: int, age: float, model: str):
        if model not in MODEL_NAMES:
            raise DatasetError(f"unknown machine model {model!r}")
        self.machine_id, self.age, self.model = machine_id, float(age), model
        self._buf: list[np.ndarray] = []
        self._last_ns: int | None = None
        self._errors = {e: [] for e in ERROR_IDS}
        self._maint = {c: [] for c in COMPONENTS}

    def add_error(self, ts, error_id: str) -> None:
        insort(self._errors[error_id], int(pd.Timestamp(ts).value))

    def add_maint(self, ts, comp: str) -> None:
        insort(self._maint[comp], int(pd.Timestamp(ts).value))

    def update(self, ts, volt: float, rotate: float, pressure: float, vibration: float) -> dict | None:
        t = int(pd.Timestamp(ts).value)
        if self._last_ns is not None and t != self._last_ns + _H_NS:
            raise DatasetError("streaming input must advance by exactly one hour per row")
        self._last_ns = t
        self._buf.append(np.array([volt, rotate, pressure, vibration], dtype="float64"))
        self._buf = self._buf[-max(WINDOWS):]
        if len(self._buf) < max(WINDOWS):
            return None
        arr = np.vstack(self._buf)                       # oldest ... newest (= t)
        f: dict[str, float] = {}
        for j, c in enumerate(SENSORS):
            for w in WINDOWS:
                win = arr[-w:, j]
                f[f"{c}_mean_{w}h"] = float(win.mean())
                f[f"{c}_std_{w}h"] = float(win.std(ddof=1))
                f[f"{c}_min_{w}h"] = float(win.min())
                f[f"{c}_max_{w}h"] = float(win.max())
            for k in LAGS:
                f[f"{c}_lag_{k}h"] = float(arr[-1 - k, j])
            f[f"{c}_minus_mean_24h"] = float(arr[-1, j] - arr[:, j].mean())
        total = 0
        for e in ERROR_IDS:
            lst = self._errors[e]
            cnt = bisect_left(lst, t) - bisect_left(lst, t - ERROR_WINDOW_HOURS * _H_NS)
            f[f"errors_24h_{e}"] = float(cnt)
            total += cnt
        f["errors_24h_total"] = float(total)
        for c in COMPONENTS:
            lst = self._maint[c]
            i = bisect_left(lst, t) - 1
            hours = (t - lst[i]) / _H_NS if i >= 0 else float(NO_RECORD_HOURS)
            f[f"hours_since_maint_{c}"] = float(min(hours, NO_RECORD_HOURS))
        f["machine_age"] = self.age
        for m in MODEL_NAMES:
            f[f"is_{m}"] = float(self.model == m)
        return {name: f[name] for name in feature_names()}
