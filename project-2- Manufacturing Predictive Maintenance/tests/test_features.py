import numpy as np
import pandas as pd
import pytest

from src.dataset import DatasetError, SENSORS
from src.features import (NO_RECORD_HOURS, WARMUP_ROWS, StreamingFeatureComputer, compute_features,
                          feature_definitions, feature_names)
from conftest import empty_events, ev, make_machines, make_telemetry

H = pd.Timedelta(hours=1)


def feats(tel, errors=None, maint=None, machines=None):
    return compute_features(tel, empty_events("errorID") if errors is None else errors,
                            empty_events("comp") if maint is None else maint,
                            make_machines() if machines is None else machines)


def at(tel, mid, ts):
    return tel.index[(tel["machineID"] == mid) & (tel["datetime"] == pd.Timestamp(ts))][0]


def test_feature_names_are_unique_documented_and_contain_no_failure_history():
    names = feature_names()
    assert len(names) == len(set(names)) == 83
    assert set(feature_definitions()) == set(names)
    assert not [n for n in names if "fail" in n]            # Version 1: no failure-history features


def test_rolling_values_match_hand_computation():
    tel = make_telemetry(ids=(1,), hours=40)
    f = feats(tel)
    i = 30
    v = tel["volt"].to_numpy()
    assert f.loc[i, "volt_mean_3h"] == pytest.approx(v[i - 2:i + 1].mean())
    assert f.loc[i, "volt_std_12h"] == pytest.approx(v[i - 11:i + 1].std(ddof=1))
    assert f.loc[i, "volt_min_24h"] == v[i - 23:i + 1].min()
    assert f.loc[i, "volt_max_24h"] == v[i - 23:i + 1].max()
    assert f.loc[i, "volt_lag_6h"] == v[i - 6]
    assert f.loc[i, "volt_minus_mean_24h"] == pytest.approx(v[i] - v[i - 23:i + 1].mean())


def test_warmup_rows_are_flagged_not_filled():
    f = feats(make_telemetry(ids=(1,), hours=40))
    assert WARMUP_ROWS == 23
    assert not f.loc[:22, "features_ok"].any() and f.loc[23:, "features_ok"].all()
    assert f.loc[:22, "volt_mean_24h"].isna().all() and f.loc[23:, "volt_mean_24h"].notna().all()


def test_rolling_windows_are_causal_future_changes_do_not_alter_past_features():
    tel = make_telemetry(ids=(1, 2), hours=80)
    errors = ev([(1, "2015-01-02 10:00", "error1"), (1, "2015-01-03 02:00", "error2")], "errorID")
    maint = ev([(1, "2014-12-20 06:00", "comp1"), (1, "2015-01-03 01:00", "comp2")], "comp")
    base = feats(tel, errors, maint)
    k = 50                                                    # prediction time index within each machine
    cutoff = tel["datetime"].min() + k * H
    rng = np.random.default_rng(1)
    future = (tel["datetime"] > cutoff).to_numpy()
    tel2 = tel.copy()
    for c in SENSORS:
        tel2.loc[future, c] = rng.normal(1e6, 1, future.sum())      # rewrite the future
    errors2 = pd.concat([errors, ev([(1, "2015-01-03 03:00", "error3")], "errorID")], ignore_index=True)
    maint2 = pd.concat([maint, ev([(1, "2015-01-03 04:00", "comp3")], "comp")], ignore_index=True)
    changed = feats(tel2, errors2, maint2)
    past = (tel["datetime"] <= cutoff).to_numpy()
    pd.testing.assert_frame_equal(base[past], changed[past])
    assert not np.allclose(base.loc[~past, "volt_mean_3h"].dropna(), changed.loc[~past, "volt_mean_3h"].dropna())


def test_truncating_the_data_does_not_change_earlier_features():
    tel = make_telemetry(ids=(1,), hours=70)
    full = feats(tel)
    cut = feats(tel.iloc[:50].copy())
    pd.testing.assert_frame_equal(full.iloc[:50], cut)


def test_machine_isolation_in_rolling_windows_and_events():
    tel = make_telemetry(ids=(1, 2), hours=60)
    base = feats(tel)
    tel2 = tel.copy()
    tel2.loc[tel2["machineID"] == 2, list(SENSORS)] = 1e9
    other = feats(tel2, ev([(2, "2015-01-02 00:00", "error1")], "errorID"), ev([(2, "2015-01-01 20:00", "comp1")], "comp"))
    m1 = (tel["machineID"] == 1).to_numpy()
    pd.testing.assert_frame_equal(base[m1], other[m1])


def test_error_window_is_half_open_t_minus_24h_inclusive_t_exclusive():
    tel = make_telemetry(ids=(1,), hours=60)
    t = pd.Timestamp("2015-01-02 12:00")
    errors = ev([(1, str(t - 25 * H), "error1"), (1, str(t - 24 * H), "error1"), (1, str(t - 1 * H), "error2"),
                 (1, str(t), "error1"), (1, str(t + 1 * H), "error1")], "errorID")
    f = feats(tel, errors)
    r = f.loc[at(tel, 1, t)]
    assert r["errors_24h_error1"] == 1          # only the record at exactly t-24h; t-25h too old, t and t+1h not yet known
    assert r["errors_24h_error2"] == 1
    assert r["errors_24h_total"] == 2
    # one hour later the window is [t-23h, t+1h): the t-24h record has left and the record at t has entered
    assert f.loc[at(tel, 1, t + H), "errors_24h_error1"] == 1
    assert f.loc[at(tel, 1, t + H), "errors_24h_total"] == 2
    assert f.loc[at(tel, 1, t - H), "errors_24h_error1"] == 2   # window [t-25h, t-1h): both old records in, nothing from t-1h onward


def test_maintenance_record_at_or_after_t_is_never_used():
    tel = make_telemetry(ids=(1,), hours=60)
    maint = ev([(1, "2015-01-01 06:00", "comp2"), (1, "2015-01-02 06:00", "comp2")], "comp")
    f = feats(tel, maint=maint)
    assert f.loc[at(tel, 1, "2015-01-02 06:00"), "hours_since_maint_comp2"] == 24      # old record, not the one at t
    assert f.loc[at(tel, 1, "2015-01-02 07:00"), "hours_since_maint_comp2"] == 1
    assert f.loc[at(tel, 1, "2015-01-01 06:00"), "hours_since_maint_comp2"] == NO_RECORD_HOURS
    assert (f["hours_since_maint_comp1"] == NO_RECORD_HOURS).all()


def test_maintenance_logged_at_the_failure_time_cannot_leak_into_features_before_it():
    """The replacement record coincides with the failure; features at t <= failure must ignore it."""
    tel = make_telemetry(ids=(1,), hours=80)
    failure_time = pd.Timestamp("2015-01-03 06:00")
    with_record = feats(tel, maint=ev([(1, str(failure_time), "comp4")], "comp"))
    without = feats(tel)
    before = (tel["datetime"] <= failure_time).to_numpy()
    pd.testing.assert_frame_equal(with_record[before], without[before])
    after = at(tel, 1, failure_time + H)
    assert with_record.loc[after, "hours_since_maint_comp4"] == 1       # known only once t > record time


def _events():
    errors = ev([(1, "2015-01-01 03:00", "error3"), (1, "2015-01-02 08:00", "error1"), (1, "2015-01-02 08:00", "error5"),
                 (1, "2015-01-02 20:00", "error1"), (1, "2015-01-03 01:00", "error2")], "errorID")
    maint = ev([(1, "2014-11-01 06:00", "comp3"), (1, "2015-01-02 06:00", "comp1"), (1, "2015-01-02 15:00", "comp4")], "comp")
    return errors, maint


@pytest.mark.parametrize("events_first", [True, False])
def test_batch_features_equal_row_by_row_streaming_features(events_first):
    tel = make_telemetry(ids=(1,), hours=90)
    errors, maint = _events()
    machines = make_machines(ids=(1,), model="model3", age=11)
    batch = compute_features(tel, errors, maint, machines)
    s = StreamingFeatureComputer(1, 11, "model3")
    if events_first:                                      # future events fed early must still be ignored until t > ts
        for r in errors.itertuples():
            s.add_error(r.datetime, r.errorID)
        for r in maint.itertuples():
            s.add_maint(r.datetime, r.comp)
    err_rows, maint_rows = list(errors.itertuples()), list(maint.itertuples())
    produced = 0
    for i, r in enumerate(tel.itertuples()):
        if not events_first:                              # realistic order: events strictly before t arrive first
            while err_rows and err_rows[0].datetime < r.datetime:
                e = err_rows.pop(0); s.add_error(e.datetime, e.errorID)
            while maint_rows and maint_rows[0].datetime < r.datetime:
                m = maint_rows.pop(0); s.add_maint(m.datetime, m.comp)
        out = s.update(r.datetime, r.volt, r.rotate, r.pressure, r.vibration)
        if not batch.loc[i, "features_ok"]:
            assert out is None
            continue
        produced += 1
        assert list(out) == feature_names()
        np.testing.assert_allclose(np.array(list(out.values())), batch.loc[i, feature_names()].to_numpy("float64"),
                                   rtol=1e-9, atol=1e-9)
    assert produced == 90 - WARMUP_ROWS


def test_streaming_rejects_skipped_hours_and_unknown_models():
    s = StreamingFeatureComputer(1, 5, "model1")
    s.update("2015-01-01 00:00", 1, 2, 3, 4)
    with pytest.raises(DatasetError, match="exactly one hour"):
        s.update("2015-01-01 02:00", 1, 2, 3, 4)
    with pytest.raises(DatasetError, match="unknown machine model"):
        StreamingFeatureComputer(1, 5, "modelX")


def test_features_require_hourly_grid_sorted_input_and_known_model():
    tel = make_telemetry(ids=(1,), hours=40)
    with pytest.raises(DatasetError, match="hourly grid"):
        feats(tel.drop(index=10).reset_index(drop=True))
    with pytest.raises(DatasetError, match="sorted"):
        feats(tel.iloc[::-1])
    with pytest.raises(DatasetError, match="unknown machine model"):
        feats(tel, machines=make_machines(ids=(1,), model="weird"))
