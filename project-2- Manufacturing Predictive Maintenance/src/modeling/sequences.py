"""Fixed-length history windows for the sequence models (GRU / LSTM).

Prediction-time interpretation
    A window for prediction time t is the seq_len consecutive hourly rows
    t - (seq_len - 1)h, ..., t of ONE machine inside ONE partition. The target is the
    existing label y(t) = failure in (t, t + 24h]. Nothing after t is ever in the window.

Guarantees (each is covered by a test)
    - Windows never cross machines, and never cross a time gap: a window is valid only if all
      its rows are consecutive hourly timestamps of the same machine. Because train, validation
      and test are separated by 24-hour gaps (and each split is windowed on its own), no window
      can cross a partition boundary either.
    - The first seq_len - 1 rows of every contiguous run have no complete window and are not
      scored by the sequence models. Rows without a complete target window were already removed
      upstream (the unlabeled-window policy), so every window here has a label.
    - Missing values are never imputed here: the feature matrix must be finite (the existing
      processed data is; NaN raises, as everywhere else in the project).
    - Memory: windows are never stored. Only the end-row index of each window is kept; a batch
      is gathered from the single feature matrix when needed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

_NS_HOUR = 3600 * 10**9


def validate_meta(meta: pd.DataFrame) -> None:
    ids = meta["machineID"].to_numpy()
    t = meta["datetime"].to_numpy("datetime64[ns]").astype("int64")
    if len(ids) > 1:
        same = ids[1:] == ids[:-1]
        if (ids[1:] < ids[:-1]).any() or (same & (t[1:] <= t[:-1])).any():
            raise ValueError("rows must be sorted by (machineID, datetime) with unique timestamps")


def run_positions(meta: pd.DataFrame) -> np.ndarray:
    """Position of each row inside its run of consecutive hourly rows of one machine (first row = 0)."""
    validate_meta(meta)
    n = len(meta)
    if n == 0:
        return np.zeros(0, dtype="int64")
    ids = meta["machineID"].to_numpy()
    t = meta["datetime"].to_numpy("datetime64[ns]").astype("int64")
    new_run = np.ones(n, dtype=bool)
    new_run[1:] = (ids[1:] != ids[:-1]) | (np.diff(t) != _NS_HOUR)
    start = np.maximum.accumulate(np.where(new_run, np.arange(n), 0))
    return np.arange(n) - start


def eligible_mask(meta: pd.DataFrame, seq_len: int) -> np.ndarray:
    """True for rows whose full seq_len-hour history exists (same machine, consecutive hours)."""
    if seq_len < 1:
        raise ValueError("seq_len must be at least 1")
    return run_positions(meta) >= seq_len - 1


@dataclass
class WindowSet:
    """End-row indices (into the split's arrays) of every valid window, with their labels."""
    end_idx: np.ndarray        # int64, ascending
    y: np.ndarray              # int8, label of the end row
    seq_len: int

    def __len__(self):
        return len(self.end_idx)


def make_windows(meta: pd.DataFrame, y, seq_len: int) -> WindowSet:
    y = np.asarray(y)
    if len(y) != len(meta):
        raise ValueError("meta and y must have the same length")
    end_idx = np.flatnonzero(eligible_mask(meta, seq_len)).astype("int64")
    return WindowSet(end_idx, y[end_idx].astype("int8"), seq_len)


def gather_windows(X: np.ndarray, end_idx: np.ndarray, seq_len: int) -> np.ndarray:
    """(len(end_idx), seq_len, n_features) array of the histories ending at end_idx (oldest first)."""
    if len(end_idx) and (end_idx.min() < seq_len - 1 or end_idx.max() >= len(X)):
        raise IndexError("window end index outside the feature matrix or before a complete history")
    offsets = np.arange(-seq_len + 1, 1, dtype="int64")
    return X[end_idx[:, None] + offsets[None, :]]
