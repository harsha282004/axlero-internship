"""Provisional machine-level target: will this machine fail in the next 24 hours?

For machine m at prediction time t:

    y = 1  if  m has a failure with   t < failure_time <= t + horizon
    y = 0  otherwise

- A failure at exactly t is NOT a future failure (strict lower bound); t + horizon is included.
- Only the same machine's failures are considered.
- If t + horizon is after the last observation of the machine, the future window is
  incomplete: y is <NA> and window_complete is False. Such rows are never labelled 0.
- failure_at_t flags rows where a failure is logged at exactly t (audit only; not a feature).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dataset import DatasetError, assert_sorted

HORIZON_HOURS = 24
_NS_PER_HOUR = 3600 * 10**9


def _ns(series: pd.Series) -> np.ndarray:
    return series.to_numpy("datetime64[ns]").astype("int64")


def make_labels(telemetry: pd.DataFrame, failures: pd.DataFrame, horizon_hours: int = HORIZON_HOURS,
                last_observation: pd.Timestamp | None = None, component: str | None = None) -> pd.DataFrame:
    """Return a frame aligned to telemetry's index with y (Int8), window_complete, failure_at_t.

    component: if given, only failures of that component count (analysis variant).
    last_observation: end of observed data; defaults to each machine's last telemetry time.
    """
    if horizon_hours <= 0:
        raise DatasetError("horizon_hours must be positive")
    assert_sorted(telemetry, "telemetry")
    if component is not None:
        failures = failures[failures["failure"] == component]

    fail_ns = {int(mid): np.sort(_ns(g["datetime"])) for mid, g in failures.groupby("machineID")}
    ids = telemetry["machineID"].to_numpy()
    t_ns = _ns(telemetry["datetime"])
    horizon = int(horizon_hours) * _NS_PER_HOUR
    override = None if last_observation is None else int(pd.Timestamp(last_observation).value)

    n = len(telemetry)
    y = np.zeros(n, dtype=bool)
    complete = np.zeros(n, dtype=bool)
    at_t = np.zeros(n, dtype=bool)
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, n]
    empty = np.array([], dtype="int64")
    for a, b in zip(starts[:-1], starts[1:]):
        t = t_ns[a:b]
        f = fail_ns.get(int(ids[a]), empty)
        lo = np.searchsorted(f, t, side="right")             # first failure strictly after t
        hi = np.searchsorted(f, t + horizon, side="right")   # failures at or before t + horizon
        end = override if override is not None else t[-1]
        complete[a:b] = t + horizon <= end
        y[a:b] = hi > lo
        at_t[a:b] = np.searchsorted(f, t, side="right") > np.searchsorted(f, t, side="left")

    label = pd.Series(y.astype("int8"), index=telemetry.index).astype("Int8")
    label[~complete] = pd.NA
    return pd.DataFrame({"y": label, "window_complete": complete, "failure_at_t": at_t}, index=telemetry.index)
