"""Preprocessing statistics that are fitted on the training partition only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


class FeatureScaler:
    """Standardiser whose mean and std come from training rows only.

    fit() takes the full partitioned frame and selects partition == 'train' itself, so
    validation and test rows cannot influence the statistics by construction.
    Zero-variance columns get std = 1 (they are only centred).
    """

    def __init__(self, columns):
        self.columns = list(columns)
        self.mean_: dict[str, float] | None = None
        self.std_: dict[str, float] | None = None
        self.n_train_rows_: int | None = None

    def fit(self, df: pd.DataFrame) -> "FeatureScaler":
        train = df.loc[df["partition"] == "train", self.columns]
        if train.empty:
            raise ValueError("no training rows available to fit the scaler")
        mean, std = train.mean(), train.std(ddof=0).replace(0.0, 1.0)
        self.mean_ = {c: float(mean[c]) for c in self.columns}
        self.std_ = {c: float(std[c]) for c in self.columns}
        self.n_train_rows_ = int(len(train))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.mean_ is None:
            raise ValueError("scaler is not fitted")
        out = df.copy()
        mean = pd.Series(self.mean_)
        std = pd.Series(self.std_)
        out[self.columns] = (df[self.columns] - mean) / std
        return out

    def to_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"fitted_on": "train partition only", "n_train_rows": self.n_train_rows_,
                                          "mean": self.mean_, "std": self.std_}, indent=2))

    @classmethod
    def from_json(cls, path: Path) -> "FeatureScaler":
        d = json.loads(Path(path).read_text())
        s = cls(d["mean"].keys())
        s.mean_, s.std_, s.n_train_rows_ = d["mean"], d["std"], d["n_train_rows"]
        return s
