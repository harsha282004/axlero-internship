import numpy as np
import pandas as pd
import pytest

from src.labels import make_labels
from src.modeling.events import (check_events_match_labels, error_timing_audit, evaluate_events, failure_events,
                                 flat_event_metrics)
from conftest import ev

T0 = pd.Timestamp("2015-11-01 00:00")
H = pd.Timedelta(hours=1)


def meta_for(machines=(1,), hours=100):
    rows = [(m, T0 + i * H) for m in machines for i in range(hours)]
    return pd.DataFrame(rows, columns=["machineID", "datetime"])


def events_at(*items):
    """items: (machineID, hours after T0)"""
    return pd.DataFrame({"machineID": [m for m, _ in items], "datetime": [T0 + h * H for _, h in items]})


def alerts_at(meta, *items, threshold=0.5):
    """scores >= threshold exactly at the given (machineID, hour offset) rows."""
    s = np.zeros(len(meta))
    for m, h in items:
        s[((meta["machineID"] == m) & (meta["datetime"] == T0 + h * H)).to_numpy()] = 1.0
    return s


def run(meta, scores, events, **kw):
    return evaluate_events(meta, scores, 0.5, events, **kw)


def test_failure_events_collapse_simultaneous_components_and_sort():
    f = ev([(2, "2015-01-01 06:00", "comp1"), (1, "2015-01-02 06:00", "comp2"), (1, "2015-01-02 06:00", "comp4")], "failure")
    out = failure_events(f)
    assert len(out) == 2 and list(out["machineID"]) == [1, 2]
    assert len(failure_events(f, machine_ids=[2])) == 1
    with pytest.raises(ValueError, match="missing column"):
        failure_events(pd.DataFrame({"machineID": [1]}))


def test_warning_window_boundaries_and_lead_time():
    meta, events = meta_for(), events_at((1, 50))                      # failure at hour 50: window rows 26..49
    assert run(meta, alerts_at(meta, (1, 26)), events)["events_detected"] == 1          # f - 24h: inside
    assert run(meta, alerts_at(meta, (1, 26)), events)["lead_time_median_h"] == 24
    assert run(meta, alerts_at(meta, (1, 49)), events)["lead_time_median_h"] == 1       # f - 1h: inside
    assert run(meta, alerts_at(meta, (1, 25)), events)["events_detected"] == 0          # f - 25h: too early
    assert run(meta, alerts_at(meta, (1, 50)), events)["events_detected"] == 0          # alert at f is not a warning
    r = run(meta, alerts_at(meta, (1, 40), (1, 45)), events)
    assert r["lead_time_median_h"] == 10 and r["events_detected"] == 1 and r["events_missed"] == 0   # first alert counts
    assert r["event_recall"] == 1.0


def test_missed_events_and_event_recall():
    meta = meta_for(hours=200)
    events = events_at((1, 50), (1, 120), (1, 180))
    r = run(meta, alerts_at(meta, (1, 49), (1, 119)), events)
    assert (r["events_eligible"], r["events_detected"], r["events_missed"]) == (3, 2, 1)
    assert r["event_recall"] == pytest.approx(2 / 3)


def test_alerts_on_other_machines_never_detect_an_event():
    meta = meta_for(machines=(1, 2))
    r = run(meta, alerts_at(meta, (2, 40)), events_at((1, 50)))
    assert r["events_detected"] == 0 and r["alert_episodes"] == 1 and r["false_alert_episodes"] == 1


def test_events_with_partial_windows_are_excluded_not_counted_as_missed():
    meta = meta_for()
    r = run(meta, np.zeros(len(meta)), events_at((1, 10), (1, 60)))      # hour 10: only 10 rows of its window exist
    assert (r["events_eligible"], r["events_partial_excluded"], r["events_missed"]) == (1, 1, 1)
    only_partial = run(meta, np.zeros(len(meta)), events_at((1, 10)))
    assert only_partial["events_eligible"] == 0 and np.isnan(only_partial["event_recall"])
    outside = run(meta, np.zeros(len(meta)), events_at((1, 500)))
    assert outside["events_eligible"] == 0 and outside["events_partial_excluded"] == 0


def test_alert_episode_grouping():
    meta = meta_for(hours=200)
    none = events_at((1, 190))
    assert run(meta, alerts_at(meta, *[(1, h) for h in range(10, 16)]), none)["alert_episodes"] == 1     # consecutive hours
    assert run(meta, alerts_at(meta, (1, 10), (1, 34)), none)["alert_episodes"] == 1                    # 24 h apart: merged
    assert run(meta, alerts_at(meta, (1, 10), (1, 35)), none)["alert_episodes"] == 2                    # 25 h apart: split
    r = run(meta, alerts_at(meta, (1, 10), (1, 11), (1, 100)), none)
    assert r["alert_rows"] == 3 and r["alert_episodes"] == 2
    assert run(meta, np.zeros(len(meta)), none)["alert_episodes"] == 0


def test_true_and_false_episodes_and_false_alarm_rate():
    meta = meta_for(hours=200)
    events = events_at((1, 60))
    r = run(meta, alerts_at(meta, (1, 40), (1, 41), (1, 150)), events)
    assert (r["alert_episodes"], r["true_alert_episodes"], r["false_alert_episodes"]) == (2, 1, 1)
    assert r["episode_precision"] == 0.5
    assert r["machine_weeks"] == pytest.approx(200 / 168)
    assert r["false_alert_episodes_per_machine_week"] == pytest.approx(1 / (200 / 168))
    after = run(meta, alerts_at(meta, (1, 60)), events)                   # alert at the failure hour: nothing left to warn of
    assert after["false_alert_episodes"] == 1


def test_episode_truth_uses_all_events_even_partial_ones():
    meta = meta_for()
    r = run(meta, alerts_at(meta, (1, 5)), events_at((1, 10)))            # event is partial (excluded from recall) ...
    assert r["events_eligible"] == 0 and r["true_alert_episodes"] == 1    # ... but the alert is still a real warning


def test_thresholding_is_inclusive_and_empty_events_are_handled():
    meta = meta_for()
    scores = np.full(len(meta), 0.5)
    r = evaluate_events(meta, scores, 0.5, events_at((1, 60)))
    assert r["alert_rows"] == len(meta) and r["events_detected"] == 1
    empty = evaluate_events(meta, scores, 0.5, events_at().iloc[0:0])
    assert empty["events_eligible"] == 0 and empty["true_alert_episodes"] == 0 and empty["alert_episodes"] == 1


def test_event_detection_agrees_with_row_labels_on_random_alerts():
    """Brute force: an eligible event is detected iff some alert row t has the event in (t, t+24h]."""
    rng = np.random.default_rng(3)
    meta = meta_for(machines=(1, 2, 3), hours=400)
    events = events_at((1, 90), (1, 200), (2, 30), (2, 300), (3, 150), (3, 151), (3, 380))
    scores = rng.random(len(meta))
    thr = 0.97
    r = evaluate_events(meta, scores, thr, events)
    detected = eligible = 0
    for m, g in meta.assign(s=scores).groupby("machineID"):
        for f in events.loc[events["machineID"] == m, "datetime"]:
            w = g[(g["datetime"] >= f - 24 * H) & (g["datetime"] < f)]
            if len(w) == 24:
                eligible += 1
                detected += int((w["s"] >= thr).any())
    assert (r["events_eligible"], r["events_detected"]) == (eligible, detected)


def test_event_log_matches_labels_produced_by_make_labels():
    meta = meta_for(machines=(1, 2), hours=120)
    failures = ev([(1, str(T0 + 60 * H), "comp1"), (1, str(T0 + 60 * H), "comp3"), (2, str(T0 + 100 * H), "comp2")], "failure")
    labels = make_labels(meta, failures)
    complete = labels["window_complete"].to_numpy()
    sub, y = meta[complete].reset_index(drop=True), labels.loc[complete, "y"].astype(int).to_numpy()
    events = failure_events(failures)
    assert check_events_match_labels(sub, y, events) == 0
    wrong = y.copy(); wrong[5] = 1 - wrong[5]
    assert check_events_match_labels(sub, wrong, events) == 1


def test_input_validation():
    meta, events = meta_for(), events_at((1, 60))
    with pytest.raises(ValueError, match="merge_gap_hours"):
        run(meta, np.zeros(len(meta)), events, merge_gap_hours=48)
    with pytest.raises(ValueError, match="same length"):
        run(meta, np.zeros(3), events)
    with pytest.raises(ValueError, match="consecutive hourly"):
        run(meta.iloc[::2].reset_index(drop=True), np.zeros(50), events)
    with pytest.raises(ValueError, match="consecutive hourly"):
        run(meta.iloc[::-1].reset_index(drop=True), np.zeros(len(meta)), events)


def test_error_timing_audit_counts_errors_aligned_to_the_horizon():
    events = events_at((1, 60), (1, 100), (2, 80))
    errors = pd.DataFrame({"machineID": [1, 1, 2, 1],
                           "datetime": [T0 + 36 * H,        # exactly 24 h before the event at hour 60: aligned
                                        T0 + 76 * H,        # exactly 24 h before the event at hour 100: aligned
                                        T0 + 40 * H,        # machine 2, event is at hour 80 (40 h later): not aligned
                                        T0 + 10 * H]})      # not aligned
    a = error_timing_audit(errors, events)
    assert a["errors_exactly_horizon_before_a_failure"] == 2 and a["share_of_errors"] == 0.5
    assert a["events_with_error_exactly_horizon_before"] == 2 and a["share_of_events"] == pytest.approx(2 / 3)
    assert a["n_failure_events"] == 3 and a["n_error_records"] == 4 and a["horizon_hours"] == 24
    other_machine = pd.DataFrame({"machineID": [2], "datetime": [T0 + 36 * H]})     # right time, wrong machine
    assert error_timing_audit(other_machine, events)["errors_exactly_horizon_before_a_failure"] == 0


def test_flat_event_metrics_drops_nan_threshold_and_non_numbers():
    ev_dict = {"event_recall": 0.5, "events_detected": 3, "lead_time_median_h": float("nan"), "threshold": 0.3, "note": "x"}
    assert flat_event_metrics("test", ev_dict) == {"test_event_recall": 0.5, "test_events_detected": 3.0}
