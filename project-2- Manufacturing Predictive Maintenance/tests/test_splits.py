import numpy as np
import pandas as pd
import pytest

from src.dataset import RawData
from src.features import feature_names
from src.pipeline import build_examples
from src.preprocessing import FeatureScaler
from src.splits import DEFAULT_SPLIT, SplitConfig, SplitError, assign_partitions, verify_partition_integrity
from conftest import empty_events, ev, make_machines, make_telemetry

TS = pd.Timestamp
H24 = pd.Timedelta(hours=24)


def part(ts):
    return assign_partitions(pd.Series([TS(ts)])).iloc[0]


def test_documented_boundaries_are_exact():
    assert part("2015-01-02 05:00") == "train"
    assert part("2015-08-31 23:00") == "train"
    assert pd.isna(part("2015-09-01 00:00")) and pd.isna(part("2015-09-01 23:00"))   # 24-hour gap
    assert part("2015-09-02 00:00") == "val"
    assert part("2015-10-30 23:00") == "val"
    assert pd.isna(part("2015-10-31 00:00")) and pd.isna(part("2015-10-31 23:00"))   # 24-hour gap
    assert part("2015-11-01 00:00") == "test"
    assert part("2015-12-31 06:00") == "test"


def test_default_config_label_windows_clear_the_next_partition():
    c = DEFAULT_SPLIT
    assert c.train_end + H24 < c.val_start and c.val_end + H24 < c.test_start


def test_config_rejects_overlap_and_too_small_a_gap():
    with pytest.raises(SplitError, match="train label windows"):
        SplitConfig(TS("2015-08-31 23:00"), TS("2015-09-01 12:00"), TS("2015-10-30 23:00"), TS("2015-11-01"))
    with pytest.raises(SplitError, match="validation label windows"):
        SplitConfig(TS("2015-08-31 23:00"), TS("2015-09-02"), TS("2015-10-31 12:00"), TS("2015-11-01"))
    with pytest.raises(SplitError, match="boundaries must satisfy"):
        SplitConfig(TS("2015-09-05"), TS("2015-09-02"), TS("2015-10-30"), TS("2015-11-01"))


def test_verify_integrity_catches_data_that_violates_the_gap():
    ok = pd.DataFrame({"datetime": [TS("2015-01-01"), TS("2015-01-10"), TS("2015-01-20")],
                       "partition": pd.Categorical(["train", "val", "test"], categories=["train", "val", "test"])})
    assert set(verify_partition_integrity(ok)) == {"train", "val", "test"}
    bad = ok.assign(datetime=[TS("2015-01-01"), TS("2015-01-01 12:00"), TS("2015-01-20")])
    with pytest.raises(SplitError, match="label windows"):
        verify_partition_integrity(bad)
    overlap = ok.assign(datetime=[TS("2015-01-10"), TS("2015-01-02"), TS("2015-01-20")])
    with pytest.raises(SplitError, match="overlap or are out of order"):
        verify_partition_integrity(overlap)


# --- end-to-end on a small synthetic timeline (20 days) with a custom split -------------------------
CFG = SplitConfig(train_end=TS("2015-01-08 23:00"), val_start=TS("2015-01-10 00:00"),
                  val_end=TS("2015-01-13 23:00"), test_start=TS("2015-01-15 00:00"))


def synthetic_raw(failures, ids=(1, 2), hours=480):
    return RawData(telemetry=make_telemetry(ids=ids, hours=hours), failures=failures, maint=empty_events("comp"),
                   errors=empty_events("errorID"), machines=make_machines(ids=ids))


def brute_force_label(failures, mid, t):
    f = failures[failures["machineID"] == mid]["datetime"]
    return int(((f > t) & (f <= t + H24)).any())


def test_pipeline_partitions_exclusions_and_labels_on_synthetic_data():
    failures = ev([(1, "2015-01-05 06:00", "comp1"), (1, "2015-01-11 06:00", "comp2"), (1, "2015-01-11 06:00", "comp3"),
                   (2, "2015-01-09 12:00", "comp1"), (2, "2015-01-17 03:00", "comp4")], "failure")
    raw = synthetic_raw(failures)
    ex, summary = build_examples(raw, CFG)
    assert summary["rows_excluded_warmup"] == 2 * 23
    assert summary["rows_excluded_unlabelable_future_window"] == 2 * 24
    assert summary["rows_excluded_gap"] == 2 * (24 + 24)                # Jan 9 and Jan 14, per machine
    assert summary["rows_total"] == summary["rows_kept"] + 2 * 23 + 2 * 24 + summary["rows_excluded_gap"]
    for p in ("train", "val", "test"):
        assert summary["partitions"][p]["rows"] == summary["partitions"][p]["positive"] + summary["partitions"][p]["negative"]
    # partitions are disjoint, chronological, and every label window ends before the next partition starts
    spans = {p: (g["datetime"].min(), g["datetime"].max()) for p, g in ex.groupby("partition", observed=True)}
    assert spans["train"][1] + H24 < spans["val"][0] and spans["val"][1] + H24 < spans["test"][0]
    # no row is labelled from an incomplete window; labels equal an independent brute-force computation
    last = raw.telemetry["datetime"].max()
    assert (ex["datetime"] + H24 <= last).all()
    expected = [brute_force_label(failures, r.machineID, r.datetime) for r in ex.itertuples()]
    assert ex["y"].tolist() == expected
    # kept rows keep chronological order within each machine
    assert ex.groupby("machineID")["datetime"].apply(lambda s: s.is_monotonic_increasing).all()
    assert ex["y"].dtype == np.int8


def test_failure_inside_validation_cannot_change_any_training_label():
    f_without = ev([(1, "2015-01-05 06:00", "comp1")], "failure")
    f_with = pd.concat([f_without, ev([(1, "2015-01-10 00:00", "comp2"), (1, "2015-01-10 06:00", "comp3")], "failure")],
                       ignore_index=True)
    a, _ = build_examples(synthetic_raw(f_without, ids=(1,)), CFG)
    b, _ = build_examples(synthetic_raw(f_with, ids=(1,)), CFG)
    ta, tb = a[a["partition"] == "train"], b[b["partition"] == "train"]
    pd.testing.assert_frame_equal(ta.reset_index(drop=True), tb.reset_index(drop=True))


def test_features_of_validation_rows_use_only_past_data_but_may_cross_the_boundary():
    raw = synthetic_raw(empty_events("failure"), ids=(1,))
    ex, _ = build_examples(raw, CFG)
    first_val = ex[ex["partition"] == "val"].iloc[0]
    tel = raw.telemetry.set_index("datetime")["volt"]
    t = first_val["datetime"]
    assert first_val["volt_mean_24h"] == pytest.approx(tel.loc[t - 23 * pd.Timedelta(hours=1):t].mean())   # reaches into the gap/train


def test_horizon_must_match_split_config():
    with pytest.raises(ValueError, match="horizon_hours must equal"):
        build_examples(synthetic_raw(empty_events("failure"), ids=(1,)), CFG, horizon_hours=12)


# --- preprocessing fitted on training rows only ----------------------------------------------------
def scaled_frame():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"partition": pd.Categorical(["train"] * 50 + ["val"] * 20 + ["test"] * 20,
                                                   categories=["train", "val", "test"]),
                       "a": rng.normal(10, 2, 90), "b": 3.0})
    return df


def test_scaler_statistics_come_from_training_rows_only():
    df = scaled_frame()
    s1 = FeatureScaler(["a", "b"]).fit(df)
    df2 = df.copy()
    df2.loc[df2["partition"] != "train", "a"] = 1e6                    # wreck val/test: stats must not move
    s2 = FeatureScaler(["a", "b"]).fit(df2)
    assert s1.mean_ == s2.mean_ and s1.std_ == s2.std_
    train = df.loc[df["partition"] == "train", "a"]
    assert s1.mean_["a"] == pytest.approx(train.mean()) and s1.std_["a"] == pytest.approx(train.std(ddof=0))
    assert s1.std_["b"] == 1.0                                         # zero variance: centred only
    out = s1.transform(df)
    assert out.loc[df["partition"] == "train", "a"].mean() == pytest.approx(0, abs=1e-12)
    assert s1.n_train_rows_ == 50


def test_scaler_needs_training_rows_and_roundtrips(tmp_path):
    df = scaled_frame()
    with pytest.raises(ValueError, match="no training rows"):
        FeatureScaler(["a"]).fit(df[df["partition"] != "train"])
    with pytest.raises(ValueError, match="not fitted"):
        FeatureScaler(["a"]).transform(df)
    s = FeatureScaler(["a", "b"]).fit(df)
    s.to_json(tmp_path / "s.json")
    r = FeatureScaler.from_json(tmp_path / "s.json")
    assert r.mean_ == s.mean_ and r.std_ == s.std_


def test_example_columns_are_labels_plus_documented_features():
    ex, _ = build_examples(synthetic_raw(empty_events("failure"), ids=(1,)), CFG)
    assert list(ex.columns) == ["machineID", "datetime", "partition", "y", "failure_at_t", *feature_names()]
    assert not ex[feature_names()].isna().any().any()
