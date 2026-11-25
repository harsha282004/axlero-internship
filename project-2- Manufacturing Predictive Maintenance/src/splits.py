"""Chronological train / validation / test partitions by prediction time t.

A row's label depends on (t, t + horizon], so a partition may only hold rows whose whole
label window ends before the next partition starts. The documented boundaries leave a
24-hour gap (all of 2015-09-01 and 2015-10-31) between partitions. Rows in a gap, rows
whose future window is incomplete and rows without a full 24-hour feature window are
excluded by the pipeline. There is no random row-level splitting anywhere.

Features may look back across a boundary (past telemetry); labels and failure events
never cross it.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

PARTITIONS = ("train", "val", "test")


class SplitError(ValueError):
    """Raised when a split configuration or partitioned data would allow leakage."""


@dataclass(frozen=True)
class SplitConfig:
    train_end: pd.Timestamp     # last train prediction time (inclusive)
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    horizon_hours: int = 24

    def __post_init__(self):
        h = pd.Timedelta(hours=self.horizon_hours)
        if not (self.train_end < self.val_start <= self.val_end < self.test_start):
            raise SplitError("boundaries must satisfy train_end < val_start <= val_end < test_start")
        if self.train_end + h >= self.val_start:
            raise SplitError("train label windows would reach the validation period "
                             f"(need train_end + {self.horizon_hours}h < val_start)")
        if self.val_end + h >= self.test_start:
            raise SplitError("validation label windows would reach the test period "
                             f"(need val_end + {self.horizon_hours}h < test_start)")


DEFAULT_SPLIT = SplitConfig(
    train_end=pd.Timestamp("2015-08-31 23:00"),
    val_start=pd.Timestamp("2015-09-02 00:00"),
    val_end=pd.Timestamp("2015-10-30 23:00"),
    test_start=pd.Timestamp("2015-11-01 00:00"),
    horizon_hours=24,
)


def assign_partitions(datetimes: pd.Series, cfg: SplitConfig = DEFAULT_SPLIT) -> pd.Series:
    """Label each prediction time 'train', 'val' or 'test'; gap / out-of-range times get NaN.

    The test partition has no explicit end: rows with an incomplete future window are
    removed by the pipeline using window_complete.
    """
    part = pd.Series(pd.NA, index=datetimes.index, dtype="object")
    part[datetimes <= cfg.train_end] = "train"
    part[(datetimes >= cfg.val_start) & (datetimes <= cfg.val_end)] = "val"
    part[datetimes >= cfg.test_start] = "test"
    return pd.Series(pd.Categorical(part, categories=list(PARTITIONS)), index=datetimes.index)


def verify_partition_integrity(df: pd.DataFrame, cfg: SplitConfig = DEFAULT_SPLIT) -> dict:
    """Check the data itself (not just the config): order, disjointness, label-window clearance."""
    h = pd.Timedelta(hours=cfg.horizon_hours)
    spans = {}
    for p in PARTITIONS:
        t = df.loc[df["partition"] == p, "datetime"]
        if len(t):
            spans[p] = (t.min(), t.max())
    present = [p for p in PARTITIONS if p in spans]
    for earlier, later in zip(present[:-1], present[1:]):
        if spans[earlier][1] >= spans[later][0]:
            raise SplitError(f"{earlier} and {later} overlap or are out of order: {spans}")
        if spans[earlier][1] + h >= spans[later][0]:
            raise SplitError(f"label windows of {earlier} reach into {later}: "
                             f"{earlier} ends {spans[earlier][1]}, {later} starts {spans[later][0]}")
    return {p: (str(a), str(b)) for p, (a, b) in spans.items()}
