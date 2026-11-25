"""XGBoost and LightGBM binary classifiers behind the baselines' model interface.

Both implement fit / predict_scores / predict / predict_proba / set_threshold /
describe / get_config, so save_model, load_model and the metric code work unchanged.

Design choices (deliberate, see reports/advanced_comparison.md):
- Class imbalance: scale_pos_weight = n_negative / n_positive, computed from the labels
  passed to fit() (the training split only).
- No early stopping and no evaluation set: fitting never sees validation labels, so the
  validation split stays usable for threshold choice and model ranking.
- No preprocessing is needed (trees are scale-invariant); nothing is fitted besides the
  model itself, and it is fitted on training rows only.
- Fixed, moderate hyper-parameters; no tuning on the 100-machine development subset.
- Determinism: fixed seed, fixed thread count, histogram trees; LightGBM deterministic=True.
"""
from __future__ import annotations

import numpy as np

from .baselines import _Baseline
from .data import check_features

XGBOOST_DEFAULTS = {
    "n_estimators": 300, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 10,
    "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0,
    "tree_method": "hist", "eval_metric": "aucpr", "n_jobs": 4,
}
LIGHTGBM_DEFAULTS = {
    "n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 50,
    "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0,
    "n_jobs": 4, "deterministic": True, "force_row_wise": True, "verbose": -1,
}
TOP_IMPORTANCES = 10


class _BoostedBase(_Baseline):
    outputs_probability = True
    tunable_threshold = True
    defaults: dict = {}

    def __init__(self, features, seed: int = 42, **params):
        unknown = set(params) - set(self.defaults)
        if unknown:
            raise ValueError(f"unknown {self.name} parameter(s): {sorted(unknown)}")
        self.features = list(features)
        self.seed = int(seed)
        self.params = {**self.defaults, **params}

    def _make_estimator(self, scale_pos_weight: float):
        raise NotImplementedError

    def fit(self, X, y):
        self.feature_names_ = list(self.features)
        Xf = check_features(X, self.feature_names_, f"{self.name} training input")
        y = np.asarray(y).astype(int)
        n_pos, n_neg = int(y.sum()), int((1 - y).sum())
        if n_pos == 0 or n_neg == 0:
            raise ValueError(f"{self.name} needs both classes in the training labels (pos={n_pos}, neg={n_neg})")
        self.scale_pos_weight_ = n_neg / n_pos
        self.estimator_ = self._make_estimator(self.scale_pos_weight_)
        self.estimator_.fit(Xf, y)
        self.threshold_ = 0.5
        imp = np.asarray(self.estimator_.feature_importances_, dtype="float64")
        total = imp.sum()
        self.feature_importance_ = {f: float(v / total if total else 0.0) for f, v in zip(self.feature_names_, imp)}
        return self

    def predict_scores(self, X):
        checked = self._check(X)                       # 'not fitted' / missing-feature errors first
        return self.estimator_.predict_proba(checked)[:, 1]

    def top_features(self, k: int = TOP_IMPORTANCES) -> dict:
        ranked = sorted(self.feature_importance_.items(), key=lambda kv: -kv[1])[:k]
        return {name: round(v, 6) for name, v in ranked}

    def describe(self) -> str:
        return (f"{self.label}, {len(self.feature_names_)} features, {self.params['n_estimators']} trees, "
                f"scale_pos_weight={self.scale_pos_weight_:.2f}")

    def get_config(self) -> dict:
        return {"model": self.name, **{k: v for k, v in self.params.items()}, "random_state": self.seed,
                "scale_pos_weight": self.scale_pos_weight_, "n_features": len(self.feature_names_),
                "top_features_by_gain": self.top_features()}


class XGBoostModel(_BoostedBase):
    name = "xgboost"
    label = "XGBoost"
    defaults = XGBOOST_DEFAULTS

    def _make_estimator(self, scale_pos_weight):
        from xgboost import XGBClassifier
        return XGBClassifier(objective="binary:logistic", scale_pos_weight=scale_pos_weight,
                             random_state=self.seed, importance_type="gain", **self.params)


class LightGBMModel(_BoostedBase):
    name = "lightgbm"
    label = "LightGBM"
    defaults = LIGHTGBM_DEFAULTS

    def _make_estimator(self, scale_pos_weight):
        from lightgbm import LGBMClassifier
        return LGBMClassifier(objective="binary", scale_pos_weight=scale_pos_weight, random_state=self.seed,
                              importance_type="gain", **self.params)


MODEL_CLASSES = {"xgboost": XGBoostModel, "lightgbm": LightGBMModel}
