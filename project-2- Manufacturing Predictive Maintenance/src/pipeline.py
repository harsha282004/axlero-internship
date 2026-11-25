"""Assemble labelled, partitioned, causal-feature examples from cleaned raw data."""
from __future__ import annotations

import pandas as pd

from .dataset import RawData
from .features import compute_features, feature_names
from .labels import HORIZON_HOURS, make_labels
from .splits import DEFAULT_SPLIT, SplitConfig, assign_partitions, verify_partition_integrity


def build_examples(raw: RawData, cfg: SplitConfig = DEFAULT_SPLIT,
                   horizon_hours: int = HORIZON_HOURS) -> tuple[pd.DataFrame, dict]:
    """Return (examples, summary).

    examples: one row per kept (machineID, datetime), sorted by machine then time, with
    columns machineID, datetime, partition, y (int8), failure_at_t (audit only, not a
    feature) and every feature in feature_names().

    Exclusions are applied in this order and counted separately in summary:
    warm-up (incomplete 24-hour feature window), unlabelable (future window incomplete),
    gap (prediction time outside every partition).
    """
    if horizon_hours != cfg.horizon_hours:
        raise ValueError("horizon_hours must equal the split configuration's horizon")
    tel = raw.telemetry
    labels = make_labels(tel, raw.failures, horizon_hours=horizon_hours)
    feats = compute_features(tel, raw.errors, raw.maint, raw.machines)
    df = pd.concat([tel[["machineID", "datetime"]], labels, feats], axis=1)
    df["partition"] = assign_partitions(df["datetime"], cfg)

    warm = ~df["features_ok"]
    unlab = ~warm & ~df["window_complete"]
    gap = ~warm & ~unlab & df["partition"].isna()
    keep = ~(warm | unlab | gap)
    kept = df[keep].copy()
    kept["y"] = kept["y"].astype("int8")
    kept["partition"] = kept["partition"].astype(pd.CategoricalDtype(["train", "val", "test"]))
    kept = kept[["machineID", "datetime", "partition", "y", "failure_at_t", *feature_names()]].reset_index(drop=True)

    spans = verify_partition_integrity(kept, cfg)
    summary = {
        "rows_total": int(len(df)),
        "rows_excluded_warmup": int(warm.sum()),
        "rows_excluded_unlabelable_future_window": int(unlab.sum()),
        "rows_excluded_gap": int(gap.sum()),
        "rows_kept": int(len(kept)),
        "partition_time_spans": spans,
        "partitions": {
            p: {"rows": int((kept["partition"] == p).sum()),
                "positive": int(((kept["partition"] == p) & (kept["y"] == 1)).sum()),
                "negative": int(((kept["partition"] == p) & (kept["y"] == 0)).sum()),
                "machines": int(kept.loc[kept["partition"] == p, "machineID"].nunique())}
            for p in ("train", "val", "test")},
    }
    return kept, summary
