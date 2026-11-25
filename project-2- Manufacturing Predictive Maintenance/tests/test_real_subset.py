"""Checks on the real 100-machine development subset (needs data/raw; about a minute)."""
import pandas as pd
import pytest

from src.dataset import RAW_DIR, load_raw
from src.features import compute_features
from src.pipeline import build_examples
from src.subset import dev_subset_ids

pytestmark = pytest.mark.realdata

pytest.importorskip("pyarrow")
if not (RAW_DIR / "telemetry.csv.gz").is_file():
    pytest.skip("raw data not downloaded", allow_module_level=True)


@pytest.fixture(scope="module")
def built():
    raw = load_raw(machine_ids=dev_subset_ids())
    ex, summary = build_examples(raw)
    return raw, ex, summary


def test_partition_rows_and_label_counts_match_the_plan(built):
    _, _, s = built
    p = s["partitions"]
    assert (p["train"]["rows"], p["val"]["rows"], p["test"]["rows"]) == (580_300, 141_600, 144_700)
    assert (p["train"]["positive"], p["val"]["positive"], p["test"]["positive"]) == (9_398, 2_442, 2_400)
    assert (s["rows_excluded_warmup"], s["rows_excluded_gap"], s["rows_excluded_unlabelable_future_window"]) == (
        2_300, 4_800, 2_400)
    assert s["rows_total"] == 876_100 == s["rows_kept"] + 2_300 + 4_800 + 2_400
    assert s["partition_time_spans"]["train"][1] == "2015-08-31 23:00:00"
    assert s["partition_time_spans"]["test"][1] == "2015-12-31 06:00:00"


def test_real_data_features_are_causal_on_a_sample_machine(built):
    raw, ex, _ = built
    mid = dev_subset_ids()[0]
    tel = raw.telemetry[raw.telemetry["machineID"] == mid].reset_index(drop=True)
    cut = tel["datetime"].iloc[4000]
    full = compute_features(tel, raw.errors, raw.maint, raw.machines)
    trunc_tel = tel[tel["datetime"] <= cut].reset_index(drop=True)
    trunc = compute_features(trunc_tel, raw.errors[raw.errors["datetime"] <= cut],
                             raw.maint[raw.maint["datetime"] <= cut], raw.machines)
    pd.testing.assert_frame_equal(full.iloc[: len(trunc)], trunc)


def test_no_nans_in_kept_features_and_failure_at_t_rows_are_rare(built):
    _, ex, _ = built
    from src.features import feature_names
    assert not ex[feature_names()].isna().any().any()
    assert ex["failure_at_t"].sum() > 0


def test_real_data_streaming_features_equal_batch_features(built):
    import numpy as np
    from src.features import StreamingFeatureComputer, feature_names

    raw, _, _ = built
    mid = dev_subset_ids()[0]
    tel = raw.telemetry[raw.telemetry["machineID"] == mid].reset_index(drop=True)
    batch = compute_features(tel, raw.errors, raw.maint, raw.machines)
    m = raw.machines[raw.machines["machineID"] == mid].iloc[0]
    s = StreamingFeatureComputer(mid, m["age"], m["model"])
    for e in raw.errors[raw.errors["machineID"] == mid].itertuples():
        s.add_error(e.datetime, e.errorID)                 # all events fed up front: only ts < t may count
    for e in raw.maint[raw.maint["machineID"] == mid].itertuples():
        s.add_maint(e.datetime, e.comp)
    checked = 0
    for i, r in enumerate(tel.itertuples()):
        out = s.update(r.datetime, r.volt, r.rotate, r.pressure, r.vibration)
        if out is not None and i % 7 == 0:
            np.testing.assert_allclose(np.array(list(out.values())), batch.loc[i, feature_names()].to_numpy("float64"),
                                       rtol=1e-8, atol=1e-8)
            checked += 1
    assert checked > 1000
