"""Baseline models: majority class, a single-feature rule, class-weighted logistic regression.

All three share one interface:
    fit(X, y)              X is a DataFrame holding at least the model's features
    predict_scores(X)      score per row; higher = more likely to fail
    predict(X, threshold)  1 where score >= threshold (default: the model's own threshold_)
    predict_proba(X)       (n, 2) probabilities, only for models with outputs_probability
Preprocessing (scaling, rule cutoffs, class prevalence) is learned inside fit(), i.e. from
whatever rows are passed to fit(); the trainer passes training rows only.
Input columns may arrive in any order, but every feature the model needs must be present
and finite (MissingFeatureError / ValueError otherwise).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import check_features
from .metrics import select_threshold_max_f1


class _Baseline:
    name = "baseline"
    outputs_probability = False
    tunable_threshold = False          # True: the trainer may set threshold_ from validation data
    feature_names_: list[str]
    threshold_: float

    def _check(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "threshold_"):
            raise RuntimeError(f"{self.name} is not fitted")
        return check_features(X, self.feature_names_, f"{self.name} input")

    def predict_scores(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def predict(self, X: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        t = self.threshold_ if threshold is None else threshold
        return (self.predict_scores(X) >= t).astype("int8")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.outputs_probability:
            raise NotImplementedError(f"{self.name} does not output probabilities; use predict_scores")
        p = self.predict_scores(X)
        return np.column_stack([1.0 - p, p])

    def set_threshold(self, threshold: float) -> None:
        if not self.tunable_threshold:
            raise ValueError(f"{self.name} has a fixed decision rule; its threshold cannot be tuned")
        self.threshold_ = float(threshold)

    def get_config(self) -> dict:
        raise NotImplementedError


class MajorityClassBaseline(_Baseline):
    """Always predicts the majority class of the training data (here: no failure)."""
    name = "majority"
    outputs_probability = True

    def fit(self, X, y):
        y = np.asarray(y)
        self.feature_names_ = []
        self.prevalence_ = float(y.mean())
        self.majority_class_ = int(self.prevalence_ >= 0.5)
        self.threshold_ = 0.5            # score = training prevalence, so every row gets the majority class
        return self

    def predict_scores(self, X):
        self._check(X)
        return np.full(len(X), self.prevalence_)

    def describe(self) -> str:
        return f"always predict class {self.majority_class_} (training prevalence {self.prevalence_:.4f})"

    def get_config(self) -> dict:
        return {"model": self.name, "prevalence": self.prevalence_, "majority_class": self.majority_class_}


class RuleBasedBaseline(_Baseline):
    """Alert when one feature crosses a cutoff: 'ge' means feature >= cutoff, 'le' feature <= cutoff.

    cutoff=None fits the cutoff on the training rows (max F1 on training data). A fixed
    cutoff makes the rule fully domain-defined. Scores are the signed raw feature value, so
    PR-AUC for this model ranks rows by that feature; they are not probabilities.
    """
    name = "rule"

    def __init__(self, feature: str, direction: str = "ge", cutoff: float | None = None):
        if direction not in ("ge", "le"):
            raise ValueError("direction must be 'ge' or 'le'")
        self.feature, self.direction, self.cutoff = feature, direction, cutoff
        self._sign = 1.0 if direction == "ge" else -1.0

    def fit(self, X, y):
        self.feature_names_ = [self.feature]
        scores = self._sign * check_features(X, self.feature_names_, "rule training input")[self.feature].to_numpy()
        if self.cutoff is None:
            self.threshold_, _ = select_threshold_max_f1(y, scores)
        else:
            self.threshold_ = self._sign * float(self.cutoff)
        return self

    def predict_scores(self, X):
        return self._sign * self._check(X)[self.feature].to_numpy(dtype="float64")

    @property
    def fitted_cutoff(self) -> float:
        return self._sign * self.threshold_

    def describe(self) -> str:
        op = ">=" if self.direction == "ge" else "<="
        origin = "fixed" if self.cutoff is not None else "fitted on training data"
        return f"alert if {self.feature} {op} {self.fitted_cutoff:.6g} ({origin})"

    def get_config(self) -> dict:
        return {"model": self.name, "feature": self.feature, "direction": self.direction,
                "cutoff_given": self.cutoff, "fitted_cutoff": self.fitted_cutoff}


class LogisticBaseline(_Baseline):
    """Standardise (fitted on the rows given to fit) then class-weighted logistic regression."""
    name = "logreg"
    outputs_probability = True
    tunable_threshold = True

    def __init__(self, features, C: float = 1.0, max_iter: int = 1000, class_weight="balanced", random_state: int = 42):
        self.features = list(features)
        self.C, self.max_iter, self.class_weight, self.random_state = C, max_iter, class_weight, random_state

    def fit(self, X, y):
        self.feature_names_ = list(self.features)
        Xf = check_features(X, self.feature_names_, "logreg training input")
        self.pipeline_ = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=self.C, class_weight=self.class_weight, max_iter=self.max_iter,
                                       solver="lbfgs", random_state=self.random_state)),
        ])
        self.pipeline_.fit(Xf, np.asarray(y))
        self.n_iter_ = int(np.max(self.pipeline_.named_steps["clf"].n_iter_))
        self.converged_ = self.n_iter_ < self.max_iter
        self.threshold_ = 0.5
        return self

    def predict_scores(self, X):
        checked = self._check(X)                      # raises 'not fitted' / missing-feature errors first
        return self.pipeline_.predict_proba(checked)[:, 1]

    def describe(self) -> str:
        return (f"standardised logistic regression, C={self.C}, class_weight={self.class_weight}, "
                f"{len(self.feature_names_)} features")

    def get_config(self) -> dict:
        return {"model": self.name, "C": self.C, "max_iter": self.max_iter, "class_weight": self.class_weight,
                "random_state": self.random_state, "n_features": len(self.feature_names_),
                "n_iter": self.n_iter_, "converged": self.converged_}


# --------------------------------------------------------------------------- persistence
def save_model(model: _Baseline, directory: Path | str, extra_config: dict | None = None) -> Path:
    """Write model.joblib and model_config.json into directory; returns the directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / "model.joblib")
    config = {**model.get_config(), "description": model.describe(), "threshold": float(model.threshold_),
              "features": list(model.feature_names_), "outputs_probability": model.outputs_probability,
              **(extra_config or {})}
    (directory / "model_config.json").write_text(json.dumps(config, indent=2, default=str))
    return directory


def load_model(directory: Path | str) -> _Baseline:
    path = Path(directory) / "model.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    return joblib.load(path)
