import numpy as np
import pandas as pd
import pytest

from src.modeling.sequences import (eligible_mask, gather_windows, make_windows, run_positions, validate_meta)
from src.splits import DEFAULT_SPLIT, assign_partitions

H = pd.Timedelta(hours=1)
T0 = pd.Timestamp("2015-03-01 00:00")


def meta_of(runs):
    """runs: list of (machineID, start_offset_hours, n_rows) -> sorted meta of consecutive hourly rows."""
    rows = [(m, T0 + (start + i) * H) for m, start, n in runs for i in range(n)]
    return pd.DataFrame(rows, columns=["machineID", "datetime"])


def feature_matrix(meta, n_features=3):
    """Each row's features encode (machine, hour) so a window's provenance can be read back."""
    hours = ((meta["datetime"] - T0) / H).to_numpy()
    return np.column_stack([meta["machineID"].to_numpy() * 1000.0 + hours, hours, np.arange(len(meta), dtype=float)])[:, :n_features]


def test_run_positions_reset_at_machine_changes_and_time_gaps():
    meta = meta_of([(1, 0, 5), (1, 7, 3), (2, 0, 4)])               # machine 1 has a 2-hour gap before its second run
    assert run_positions(meta).tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 0, 1, 2, 3]
    assert run_positions(meta.iloc[0:0]).tolist() == []


def test_eligible_rows_need_a_complete_history_inside_one_run():
    meta = meta_of([(1, 0, 6), (2, 0, 6)])
    assert eligible_mask(meta, 3).tolist() == [False, False, True, True, True, True] * 2
    assert eligible_mask(meta, 1).all()
    assert not eligible_mask(meta, 7).any()
    with pytest.raises(ValueError, match="at least 1"):
        eligible_mask(meta, 0)


def test_windows_contain_exactly_the_previous_rows_in_chronological_order():
    meta = meta_of([(1, 0, 40), (2, 0, 40)])
    X = feature_matrix(meta)
    ws = make_windows(meta, np.zeros(len(meta), dtype=int), 24)
    assert len(ws) == 2 * (40 - 23)
    win = gather_windows(X, ws.end_idx, 24)
    assert win.shape == (len(ws), 24, 3)
    for k, i in enumerate(ws.end_idx):
        np.testing.assert_array_equal(win[k], X[i - 23:i + 1])
        assert (np.diff(win[k][:, 1]) == 1).all()                    # strictly increasing hourly history
        assert win[k][-1, 2] == i                                    # the last step is the prediction row itself


def test_windows_never_cross_machines_or_gaps():
    meta = meta_of([(1, 0, 30), (1, 40, 30), (2, 0, 30)])
    X = feature_matrix(meta)
    ws = make_windows(meta, np.zeros(len(meta), dtype=int), 24)
    win = gather_windows(X, ws.end_idx, 24)
    machines = (win[:, :, 0] // 1000)
    assert (machines == machines[:, :1]).all()                        # one machine per window
    assert (np.diff(win[:, :, 1], axis=1) == 1).all()                 # no time gap inside any window
    assert len(ws) == 3 * (30 - 23)                                   # none of the 2 gap-straddling or machine-straddling rows


def test_windows_use_no_data_after_the_prediction_time():
    meta = meta_of([(1, 0, 60)])
    X = feature_matrix(meta)
    ws = make_windows(meta, np.zeros(len(meta), dtype=int), 24)
    base = gather_windows(X, ws.end_idx, 24)
    k = 40                                                             # rewrite every row after row 40
    X2 = X.copy(); X2[k + 1:] = -999.0
    changed = gather_windows(X2, ws.end_idx, 24)
    upto = ws.end_idx <= k
    np.testing.assert_array_equal(base[upto], changed[upto])
    assert not np.array_equal(base[~upto], changed[~upto])


def test_target_alignment_is_the_label_of_the_window_end_row():
    meta = meta_of([(1, 0, 50), (2, 0, 50)])
    y = (np.arange(len(meta)) % 3 == 0).astype(int)
    ws = make_windows(meta, y, 24)
    np.testing.assert_array_equal(ws.y, y[ws.end_idx])
    assert ws.y.dtype == np.int8 and ws.seq_len == 24
    with pytest.raises(ValueError, match="same length"):
        make_windows(meta, y[:-1], 24)


def test_a_24_hour_gap_between_partitions_makes_boundary_crossing_windows_impossible():
    """Even if train and validation rows were stacked into one array, no window can span the gap."""
    train = pd.DataFrame({"machineID": 1, "datetime": pd.date_range("2015-08-30 00:00", "2015-08-31 23:00", freq="h")})
    val = pd.DataFrame({"machineID": 1, "datetime": pd.date_range("2015-09-02 00:00", "2015-09-03 23:00", freq="h")})
    stacked = pd.concat([train, val], ignore_index=True)
    part = assign_partitions(stacked["datetime"], DEFAULT_SPLIT).astype(str).to_numpy()
    X = feature_matrix(stacked)
    ws = make_windows(stacked, np.zeros(len(stacked), dtype=int), 24)
    for i in ws.end_idx:
        assert len(set(part[i - 23:i + 1])) == 1                      # every window lies inside one partition
    first_val_row = len(train)
    assert first_val_row not in ws.end_idx and first_val_row + 22 not in ws.end_idx and first_val_row + 23 in ws.end_idx


def test_each_split_is_windowed_on_its_own_so_the_first_rows_are_dropped_not_borrowed():
    meta = meta_of([(1, 0, 30)])
    ws = make_windows(meta, np.zeros(30, dtype=int), 24)
    assert ws.end_idx.tolist() == list(range(23, 30))


def test_window_generation_is_deterministic():
    meta = meta_of([(1, 0, 50), (2, 5, 50), (3, 0, 10)])
    y = np.arange(len(meta)) % 2
    a, b = make_windows(meta, y, 12), make_windows(meta.copy(), y.copy(), 12)
    np.testing.assert_array_equal(a.end_idx, b.end_idx)
    np.testing.assert_array_equal(a.y, b.y)
    X = feature_matrix(meta)
    np.testing.assert_array_equal(gather_windows(X, a.end_idx, 12), gather_windows(X, b.end_idx, 12))


def test_unsorted_or_duplicated_meta_is_rejected():
    meta = meta_of([(1, 0, 10)])
    with pytest.raises(ValueError, match="sorted"):
        validate_meta(meta.iloc[::-1])
    with pytest.raises(ValueError, match="sorted"):
        validate_meta(pd.concat([meta, meta.iloc[[3]]], ignore_index=True).sort_values(["machineID", "datetime"]))


def test_gather_refuses_indices_without_a_complete_history():
    X = np.zeros((50, 3))
    with pytest.raises(IndexError):
        gather_windows(X, np.array([5]), 24)
    with pytest.raises(IndexError):
        gather_windows(X, np.array([50]), 24)
    assert gather_windows(X, np.array([], dtype="int64"), 24).shape == (0, 24, 3)


def test_memory_footprint_is_one_index_array_not_copied_windows():
    meta = meta_of([(m, 0, 400) for m in range(1, 6)])
    ws = make_windows(meta, np.zeros(len(meta), dtype=int), 24)
    assert ws.end_idx.nbytes < 0.2 * 24 * 3 * 8 * len(ws)             # indices only; windows are gathered per batch
