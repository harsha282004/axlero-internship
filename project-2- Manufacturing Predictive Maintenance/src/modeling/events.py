"""Event-level evaluation: failure events and alert episodes instead of independent hourly rows.

One failure makes about 24 consecutive hourly rows positive, so row-level metrics count the
same event many times. This module scores what an operator would experience.

Definitions (assumptions, all documented in reports/advanced_comparison.md):

failure event
    A distinct (machineID, failure timestamp) in the failure log. Components failing at the
    same timestamp on one machine are ONE machine-level event. Events are not merged or
    dropped otherwise.
warning window of an event at time f
    The prediction times t with f - horizon <= t < f, i.e. exactly the rows whose label is
    positive because of f.
eligible event
    An event whose whole warning window (24 hourly rows) lies inside the evaluated split.
    Events that straddle a split boundary (partial windows) are counted separately and
    excluded from event recall; they are not silently treated as detected or missed.
detected event
    An eligible event with at least one alert row (score >= threshold) in its warning
    window. Lead time = f - time of the first alert in the window.
alert episode
    A maximal group of one machine's alert rows in which consecutive alert rows are at
    most merge_gap_hours apart (default 24, equal to the horizon). Many hourly alerts in a
    row are one episode.
true / false episode
    True if some failure event f (any event, eligible or not) lies in (episode start,
    episode end + horizon], i.e. the alerts correspond to at least one real failure within
    24 hours of an alert. Otherwise a false alarm episode.

Limits: the data is simulated, events are rare per machine, and the detected-event rate
depends on the threshold. Event metrics are not independent samples either (machines are
repeated), but they no longer count one failure 24 times.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_NS_HOUR = 3600 * 10**9


def failure_events(failures: pd.DataFrame, machine_ids=None) -> pd.DataFrame:
    """Distinct (machineID, datetime) failure events, sorted."""
    missing = [c for c in ("machineID", "datetime") if c not in failures.columns]
    if missing:
        raise ValueError(f"failures is missing column(s): {missing}")
    ev = failures[["machineID", "datetime"]].drop_duplicates()
    if machine_ids is not None:
        ev = ev[ev["machineID"].isin(list(machine_ids))]
    return ev.sort_values(["machineID", "datetime"], kind="stable").reset_index(drop=True)


def _ns(series: pd.Series) -> np.ndarray:
    return series.to_numpy("datetime64[ns]").astype("int64")


def evaluate_events(meta: pd.DataFrame, scores, threshold: float, events: pd.DataFrame,
                    horizon_hours: int = 24, merge_gap_hours: int = 24) -> dict:
    """Event-level metrics for one split. meta needs machineID and datetime (sorted, hourly)."""
    if merge_gap_hours > horizon_hours:
        raise ValueError("merge_gap_hours must not exceed horizon_hours (episode truth relies on it)")
    scores = np.asarray(scores, dtype="float64")
    if len(scores) != len(meta):
        raise ValueError("scores and meta must have the same length")
    ids = meta["machineID"].to_numpy()
    times = _ns(meta["datetime"])
    if len(ids) > 1:
        same = ids[1:] == ids[:-1]
        if (ids[1:] < ids[:-1]).any() or (same & (np.diff(times) != _NS_HOUR)).any():
            raise ValueError("meta must be sorted by machine with consecutive hourly rows per machine")
    alert = scores >= threshold
    horizon = int(horizon_hours) * _NS_HOUR
    gap = int(merge_gap_hours) * _NS_HOUR
    ev_by_machine = {int(m): np.sort(_ns(g["datetime"])) for m, g in events.groupby("machineID")}

    eligible = detected = partial = 0
    leads: list[float] = []
    episodes = true_ep = 0
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    empty = np.array([], dtype="int64")
    for a, b in zip(starts[:-1], starts[1:]):
        t = times[a:b]
        alert_t = t[alert[a:b]]
        ev_t = ev_by_machine.get(int(ids[a]), empty)
        for f in ev_t:
            n_rows = np.searchsorted(t, f, side="left") - np.searchsorted(t, f - horizon, side="left")
            if n_rows == 0:
                continue                                     # event outside this split's rows
            if n_rows < horizon_hours:
                partial += 1
                continue
            eligible += 1
            i = np.searchsorted(alert_t, f - horizon, side="left")
            j = np.searchsorted(alert_t, f, side="left")
            if j > i:
                detected += 1
                leads.append((f - alert_t[i]) / _NS_HOUR)
        if len(alert_t):
            cuts = np.flatnonzero(np.diff(alert_t) > gap) + 1
            first = np.r_[0, cuts]
            last = np.r_[cuts - 1, len(alert_t) - 1]
            for s_idx, e_idx in zip(first, last):
                episodes += 1
                s, e = alert_t[s_idx], alert_t[e_idx]
                if np.searchsorted(ev_t, s, side="right") < np.searchsorted(ev_t, e + horizon, side="right"):
                    true_ep += 1
    machine_weeks = len(ids) / 168.0
    nan = float("nan")
    return {
        "events_eligible": eligible, "events_detected": detected, "events_missed": eligible - detected,
        "events_partial_excluded": partial,
        "event_recall": detected / eligible if eligible else nan,
        "lead_time_median_h": float(np.median(leads)) if leads else nan,
        "lead_time_mean_h": float(np.mean(leads)) if leads else nan,
        "lead_time_min_h": float(np.min(leads)) if leads else nan,
        "alert_rows": int(alert.sum()), "alert_episodes": episodes,
        "true_alert_episodes": true_ep, "false_alert_episodes": episodes - true_ep,
        "episode_precision": true_ep / episodes if episodes else nan,
        "false_alert_episodes_per_machine_week": (episodes - true_ep) / machine_weeks if machine_weeks else nan,
        "machine_weeks": machine_weeks, "threshold": float(threshold),
    }


def flat_event_metrics(prefix: str, ev: dict) -> dict[str, float]:
    """Finite numeric event metrics as 'prefix_name' -> float for mlflow.log_metrics (e.g. val_event_recall)."""
    return {f"{prefix}_{k}": float(v) for k, v in ev.items()
            if k != "threshold" and isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v)}


def check_events_match_labels(meta: pd.DataFrame, y, events: pd.DataFrame, horizon_hours: int = 24) -> int:
    """Number of rows whose label disagrees with the failure log (0 means the log and labels agree).

    A row is positive when some event f satisfies t < f <= t + horizon. Used to confirm that
    the failure log used for event metrics is the one the processed labels were built from.
    """
    y = np.asarray(y).astype(int)
    ids, times = meta["machineID"].to_numpy(), _ns(meta["datetime"])
    horizon = int(horizon_hours) * _NS_HOUR
    ev_by_machine = {int(m): np.sort(_ns(g["datetime"])) for m, g in events.groupby("machineID")}
    expected = np.zeros(len(y), dtype=int)
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    empty = np.array([], dtype="int64")
    for a, b in zip(starts[:-1], starts[1:]):
        ev_t = ev_by_machine.get(int(ids[a]), empty)
        t = times[a:b]
        expected[a:b] = np.searchsorted(ev_t, t + horizon, side="right") > np.searchsorted(ev_t, t, side="right")
    return int((expected != y).sum())


def error_timing_audit(errors: pd.DataFrame, events: pd.DataFrame, horizon_hours: int = 24) -> dict:
    """How the error log lines up with failure events (a data audit, not a model metric).

    Counts errors that occur exactly horizon_hours before some failure event of the same
    machine and the failure events that have such an error. A share near 100% means the
    error log reproduces the failure log shifted by the prediction horizon.
    """
    h = pd.Timedelta(hours=horizon_hours)
    err = errors[["machineID", "datetime"]].drop_duplicates()
    ev = events[["machineID", "datetime"]].drop_duplicates()
    ahead = err.assign(datetime=err["datetime"] + h)
    errors_at_horizon = int(len(ahead.merge(ev, on=["machineID", "datetime"])))
    behind = ev.assign(datetime=ev["datetime"] - h)
    events_with_precursor = int(len(behind.merge(err, on=["machineID", "datetime"])))
    return {"horizon_hours": horizon_hours, "n_error_records": int(len(err)), "n_failure_events": int(len(ev)),
            "errors_exactly_horizon_before_a_failure": errors_at_horizon,
            "share_of_errors": errors_at_horizon / len(err) if len(err) else float("nan"),
            "events_with_error_exactly_horizon_before": events_with_precursor,
            "share_of_events": events_with_precursor / len(ev) if len(ev) else float("nan")}
