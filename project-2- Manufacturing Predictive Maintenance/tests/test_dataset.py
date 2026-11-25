import gzip

import numpy as np
import pandas as pd
import pytest

from src.dataset import (COMPONENTS, DatasetError, assert_sorted, clean_events, clean_machines,
                         clean_telemetry, load_raw)
from conftest import ev, make_machines, make_telemetry


def test_clean_telemetry_sorts_and_resets_index():
    tel = make_telemetry(ids=(2, 1), hours=5).sample(frac=1, random_state=1)
    out = clean_telemetry(tel, make_machines())
    assert_sorted(out)
    assert list(out["machineID"].unique()) == [1, 2]
    assert (out.index == range(len(out))).all()


def test_string_timestamps_are_parsed_strictly():
    tel = make_telemetry(hours=3)
    tel["datetime"] = tel["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    assert clean_telemetry(tel, make_machines())["datetime"].dtype == "datetime64[ns]"
    tel.loc[0, "datetime"] = "01/01/2015 00:00"
    with pytest.raises(DatasetError, match="does not match"):
        clean_telemetry(tel, make_machines())


def test_missing_column_and_unexpected_column():
    tel = make_telemetry(hours=3)
    with pytest.raises(DatasetError, match=r"missing=\['vibration'\]"):
        clean_telemetry(tel.drop(columns="vibration"), make_machines())
    with pytest.raises(DatasetError, match=r"unexpected=\['extra'\]"):
        clean_telemetry(tel.assign(extra=1), make_machines())


def test_missing_values_raise_and_are_not_imputed():
    tel = make_telemetry(hours=5)
    tel.loc[2, "rotate"] = np.nan
    with pytest.raises(DatasetError, match="not imputed.*'rotate': 1"):
        clean_telemetry(tel, make_machines())


def test_wrong_dtypes_raise():
    tel = make_telemetry(hours=3)
    with pytest.raises(DatasetError, match="sensor column 'volt' must be numeric"):
        clean_telemetry(tel.assign(volt=["a", "b", "c"] * 2), make_machines())
    with pytest.raises(DatasetError, match="machineID must be an integer"):
        clean_telemetry(tel.assign(machineID=tel["machineID"].astype(float)), make_machines())
    with pytest.raises(DatasetError, match="finite"):
        clean_telemetry(tel.assign(vibration=np.inf), make_machines())


def test_duplicate_telemetry_raises_by_default():
    tel = make_telemetry(hours=4)
    dup = pd.concat([tel, tel.iloc[[1]]], ignore_index=True)
    with pytest.raises(DatasetError, match="exact duplicate"):
        clean_telemetry(dup, make_machines())


def test_exact_duplicates_dropped_only_when_requested_and_conflicts_always_raise():
    tel = make_telemetry(hours=4)
    dup = pd.concat([tel, tel.iloc[[1]]], ignore_index=True)
    out = clean_telemetry(dup, make_machines(), duplicates="drop_exact")
    assert len(out) == len(tel)
    conflict = pd.concat([tel, tel.iloc[[1]].assign(volt=999.0)], ignore_index=True)
    with pytest.raises(DatasetError, match="differ in value"):
        clean_telemetry(conflict, make_machines(), duplicates="drop_exact")
    with pytest.raises(DatasetError, match="duplicates must be one of"):
        clean_telemetry(tel, make_machines(), duplicates="keep_last")


def test_gap_in_hourly_grid_raises_with_location():
    tel = make_telemetry(hours=6).drop(index=3)
    with pytest.raises(DatasetError, match=r"not exactly 1 hour.*machineID=1"):
        clean_telemetry(tel, make_machines())


def test_non_whole_hour_and_unknown_machine_raise():
    tel = make_telemetry(hours=3)
    with pytest.raises(DatasetError, match="whole hours"):
        clean_telemetry(tel.assign(datetime=tel["datetime"] + pd.Timedelta(minutes=30)), make_machines())
    with pytest.raises(DatasetError, match="not in machines"):
        clean_telemetry(make_telemetry(ids=(1, 9), hours=3), make_machines())


def test_events_validate_kind_machine_and_duplicates():
    m = make_machines()
    ok = ev([(1, "2015-01-02 06:00", "comp1"), (1, "2015-01-02 06:00", "comp2")], "failure")
    out = clean_events(ok, "failures", "failure", COMPONENTS, m)      # same time, different component: allowed
    assert len(out) == 2
    with pytest.raises(DatasetError, match="unexpected failure value"):
        clean_events(ev([(1, "2015-01-02 06:00", "comp9")], "failure"), "failures", "failure", COMPONENTS, m)
    with pytest.raises(DatasetError, match="not in machines"):
        clean_events(ev([(7, "2015-01-02 06:00", "comp1")], "failure"), "failures", "failure", COMPONENTS, m)
    with pytest.raises(DatasetError, match="exact duplicate"):
        clean_events(pd.concat([ok, ok.iloc[[0]]]), "failures", "failure", COMPONENTS, m)


def test_machines_must_have_unique_ids():
    with pytest.raises(DatasetError, match="unique"):
        clean_machines(make_machines(ids=(1, 1)))


def test_assert_sorted_detects_disorder():
    with pytest.raises(DatasetError, match="sorted"):
        assert_sorted(make_telemetry(hours=4).iloc[::-1])


def _write_csv_gz(path, df):
    df = df.copy()
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    with gzip.open(path, "wt") as f:
        df.to_csv(f, index=False)


def test_load_raw_roundtrip_machine_filter_and_clear_errors(tmp_path):
    files = {
        "telemetry.csv.gz": make_telemetry(ids=(1, 2, 3), hours=5),
        "failures.csv.gz": ev([(1, "2015-01-01 03:00", "comp1"), (3, "2015-01-01 04:00", "comp2")], "failure"),
        "maint.csv.gz": ev([(2, "2014-12-01 06:00", "comp3")], "comp"),
        "errors.csv.gz": ev([(3, "2015-01-01 01:00", "error2")], "errorID"),
        "machines.csv.gz": make_machines(ids=(1, 2, 3)),
    }
    for name, df in files.items():
        _write_csv_gz(tmp_path / name, df)
    raw = load_raw(tmp_path, machine_ids=[1, 3])
    assert sorted(raw.telemetry["machineID"].unique()) == [1, 3]
    assert len(raw.telemetry) == 10 and len(raw.failures) == 2 and len(raw.maint) == 0
    assert list(raw.machines["machineID"]) == [1, 3]
    assert raw.last_observation == pd.Timestamp("2015-01-01 04:00")
    with pytest.raises(DatasetError, match="not in machines"):
        load_raw(tmp_path, machine_ids=[1, 99])
    with pytest.raises(DatasetError, match=r"not found; run scripts/download_dataset.py"):
        load_raw(tmp_path / "nowhere")
