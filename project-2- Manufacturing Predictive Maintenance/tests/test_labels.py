import pandas as pd
import pytest

from src.dataset import DatasetError
from src.labels import make_labels
from conftest import empty_events, ev, make_telemetry


def labels_for(failures, ids=(1,), hours=120, **kw):
    tel = make_telemetry(ids=ids, hours=hours)
    return tel, make_labels(tel, failures, **kw)


def row(tel, mid, ts):
    return tel.index[(tel["machineID"] == mid) & (tel["datetime"] == pd.Timestamp(ts))][0]


def test_window_is_open_at_t_and_closed_at_t_plus_24h():
    f = ev([(1, "2015-01-02 12:00", "comp1")], "failure")
    tel, lab = labels_for(f)
    assert lab.loc[row(tel, 1, "2015-01-01 11:00"), "y"] == 0   # failure at t + 25h: outside
    assert lab.loc[row(tel, 1, "2015-01-01 12:00"), "y"] == 1   # failure at t + 24h: included
    assert lab.loc[row(tel, 1, "2015-01-02 11:00"), "y"] == 1   # failure at t + 1h
    assert lab.loc[row(tel, 1, "2015-01-02 12:00"), "y"] == 0   # failure exactly at t: not a future failure
    assert lab.loc[row(tel, 1, "2015-01-02 13:00"), "y"] == 0   # failure in the past


def test_failure_exactly_at_t_is_flagged_for_audit_but_not_positive():
    f = ev([(1, "2015-01-02 12:00", "comp1")], "failure")
    tel, lab = labels_for(f)
    i = row(tel, 1, "2015-01-02 12:00")
    assert lab.loc[i, "failure_at_t"] and lab.loc[i, "y"] == 0
    assert lab["failure_at_t"].sum() == 1


def test_second_failure_inside_the_window_makes_the_row_positive():
    f = ev([(1, "2015-01-02 12:00", "comp1"), (1, "2015-01-02 20:00", "comp2")], "failure")
    tel, lab = labels_for(f)
    assert lab.loc[row(tel, 1, "2015-01-02 12:00"), "y"] == 1   # the 20:00 failure is in (t, t+24h]


def test_machine_isolation():
    f = ev([(2, "2015-01-02 12:00", "comp1")], "failure")
    tel, lab = labels_for(f, ids=(1, 2))
    assert (lab.loc[tel["machineID"] == 1, "y"] == 0).all()
    assert lab.loc[tel["machineID"] == 2, "y"].sum() == 24      # exactly the 24 hours before the failure
    assert lab.loc[row(tel, 2, "2015-01-01 12:00"), "y"] == 1


def test_failures_of_machines_not_in_telemetry_are_ignored():
    f = ev([(99, "2015-01-02 12:00", "comp1")], "failure")
    tel, lab = labels_for(f)
    assert lab["y"].sum() == 0


def test_multi_component_failure_at_same_time_gives_one_machine_level_window():
    f = ev([(1, "2015-01-02 12:00", "comp1"), (1, "2015-01-02 12:00", "comp3")], "failure")
    tel, lab = labels_for(f)
    assert lab["y"].sum() == 24
    assert make_labels(tel, f, component="comp3")["y"].sum() == 24
    assert make_labels(tel, f, component="comp2")["y"].sum() == 0


def test_incomplete_future_windows_are_na_not_zero():
    tel, lab = labels_for(empty_events("failure"), hours=60)
    incomplete = (tel["datetime"] > tel["datetime"].max() - pd.Timedelta(hours=24)).to_numpy()
    assert incomplete.sum() == 24
    assert (~lab.loc[incomplete, "window_complete"]).all()
    assert lab.loc[incomplete, "y"].isna().all()
    assert lab.loc[~incomplete, "y"].notna().all()
    assert lab.loc[~incomplete, "window_complete"].all()


def test_last_observation_override_and_horizon_parameter():
    f = ev([(1, "2015-01-01 20:00", "comp1")], "failure")
    tel = make_telemetry(hours=60)
    lab = make_labels(tel, f, horizon_hours=12, last_observation=pd.Timestamp("2015-01-02 00:00"))
    assert lab.loc[row(tel, 1, "2015-01-01 08:00"), "y"] == 1   # 12h ahead
    assert lab.loc[row(tel, 1, "2015-01-01 07:00"), "y"] == 0
    assert pd.isna(lab.loc[row(tel, 1, "2015-01-01 13:00"), "y"])   # window runs past the override end
    with pytest.raises(DatasetError):
        make_labels(tel, f, horizon_hours=0)


def test_unsorted_telemetry_is_rejected():
    with pytest.raises(DatasetError, match="sorted"):
        make_labels(make_telemetry(hours=10).iloc[::-1], empty_events("failure"))
