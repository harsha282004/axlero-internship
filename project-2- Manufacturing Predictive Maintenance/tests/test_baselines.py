import numpy as np
import pandas as pd
import pytest

from src.modeling.baselines import (LogisticBaseline, MajorityClassBaseline, RuleBasedBaseline, load_model,
                                    save_model)
from src.modeling.data import ALL_FEATURES, FEATURE_SETS, SENSOR_ONLY_FEATURES, MissingFeatureError
from conftest import make_split_frame


@pytest.fixture(scope="module")
def frames():
    tr, va = make_split_frame("train"), make_split_frame("val")
    return tr[ALL_FEATURES], tr["y"].to_numpy(), va[ALL_FEATURES], va["y"].to_numpy()


def build_all(Xtr, ytr):
    models = [MajorityClassBaseline(), RuleBasedBaseline("errors_24h_total", "ge", cutoff=1.0),
              LogisticBaseline(ALL_FEATURES)]
    return [m.fit(Xtr, ytr) for m in models]


def test_feature_sets_are_disjoint_by_construction():
    assert len(ALL_FEATURES) == 83 and len(SENSOR_ONLY_FEATURES) == 68
    assert not any(f.startswith(("errors_", "hours_since_maint_", "is_model")) or f == "machine_age"
                   for f in SENSOR_ONLY_FEATURES)
    assert set(SENSOR_ONLY_FEATURES) < set(ALL_FEATURES) and FEATURE_SETS["all"] == ALL_FEATURES


def test_prediction_shapes_and_binary_outputs(frames):
    Xtr, ytr, Xva, _ = frames
    for m in build_all(Xtr, ytr):
        assert m.predict_scores(Xva).shape == (len(Xva),)
        pred = m.predict(Xva)
        assert pred.shape == (len(Xva),) and set(np.unique(pred)) <= {0, 1}


def test_probability_outputs_are_valid(frames):
    Xtr, ytr, Xva, _ = frames
    for m in build_all(Xtr, ytr):
        if not m.outputs_probability:
            with pytest.raises(NotImplementedError):
                m.predict_proba(Xva)
            continue
        p = m.predict_proba(Xva)
        assert p.shape == (len(Xva), 2)
        assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
        np.testing.assert_allclose(p.sum(axis=1), 1.0)


def test_majority_baseline_predicts_the_training_majority_for_every_row(frames):
    Xtr, ytr, Xva, _ = frames
    m = MajorityClassBaseline().fit(Xtr, ytr)
    assert m.majority_class_ == 0 and m.prevalence_ == pytest.approx(ytr.mean())
    assert (m.predict(Xva) == 0).all()
    assert m.get_config()["majority_class"] == 0
    with pytest.raises(ValueError, match="fixed decision rule"):
        m.set_threshold(0.1)


def test_rule_baseline_semantics_and_training_only_cutoff(frames):
    Xtr, ytr, Xva, _ = frames
    rule = RuleBasedBaseline("errors_24h_total", "ge", cutoff=1.0).fit(Xtr, ytr)
    np.testing.assert_array_equal(rule.predict(Xva), (Xva["errors_24h_total"].to_numpy() >= 1).astype("int8"))
    assert rule.describe().startswith("alert if errors_24h_total >= 1 ")
    le = RuleBasedBaseline("rotate_mean_24h", "le").fit(Xtr, ytr)        # cutoff fitted on training rows
    np.testing.assert_array_equal(le.predict(Xva), (Xva["rotate_mean_24h"].to_numpy() <= le.fitted_cutoff).astype("int8"))
    changed = Xva.copy()
    changed["rotate_mean_24h"] = 1e6                                      # new data cannot move a fitted cutoff
    assert le.fitted_cutoff == RuleBasedBaseline("rotate_mean_24h", "le").fit(Xtr, ytr).fitted_cutoff
    with pytest.raises(ValueError, match="direction"):
        RuleBasedBaseline("rotate_mean_24h", "lt")


def test_logistic_baseline_is_class_weighted_and_learns_the_signal(frames):
    Xtr, ytr, Xva, yva = frames
    lr = LogisticBaseline(ALL_FEATURES).fit(Xtr, ytr)
    assert lr.pipeline_.named_steps["clf"].class_weight == "balanced" and lr.converged_
    assert lr.predict_scores(Xva[yva == 1]).mean() > lr.predict_scores(Xva[yva == 0]).mean()
    assert lr.predict(Xva).mean() > yva.mean()          # balanced weights over-predict the rare class at 0.5
    lr.set_threshold(0.9)
    assert lr.threshold_ == 0.9 and lr.predict(Xva).sum() <= (lr.predict(Xva, threshold=0.5)).sum()


def test_scaling_statistics_come_from_the_training_rows_only(frames):
    Xtr, ytr, Xva, _ = frames
    lr = LogisticBaseline(ALL_FEATURES).fit(Xtr, ytr)
    scaler = lr.pipeline_.named_steps["scale"]
    np.testing.assert_allclose(scaler.mean_, Xtr[ALL_FEATURES].mean().to_numpy())
    wrecked = Xva.copy() + 1e6
    lr.predict_scores(wrecked)                           # scoring other data must not refit anything
    np.testing.assert_allclose(scaler.mean_, Xtr[ALL_FEATURES].mean().to_numpy())


def test_missing_feature_is_reported_by_name_for_every_model(frames):
    Xtr, ytr, Xva, _ = frames
    for m in build_all(Xtr, ytr)[1:]:
        bad = Xva.drop(columns=[m.feature_names_[0]])
        with pytest.raises(MissingFeatureError, match=m.feature_names_[0]):
            m.predict_scores(bad)
    with pytest.raises(MissingFeatureError, match="errors_24h_total"):
        RuleBasedBaseline("errors_24h_total").fit(Xtr.drop(columns=["errors_24h_total"]), ytr)
    with pytest.raises(MissingFeatureError, match="rotate_mean_24h"):
        LogisticBaseline(ALL_FEATURES).fit(Xtr.drop(columns=["rotate_mean_24h"]), ytr)


def test_nan_and_infinite_inputs_are_rejected_and_column_order_is_irrelevant(frames):
    Xtr, ytr, Xva, _ = frames
    lr = LogisticBaseline(ALL_FEATURES).fit(Xtr, ytr)
    nan = Xva.copy(); nan.iloc[0, 3] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        lr.predict_scores(nan)
    inf = Xva.copy(); inf.iloc[0, 5] = np.inf
    with pytest.raises(ValueError, match="NaN or infinite"):
        lr.predict_scores(inf)
    shuffled = Xva[list(reversed(ALL_FEATURES))]
    np.testing.assert_allclose(lr.predict_scores(shuffled), lr.predict_scores(Xva))
    extra = Xva.assign(unrelated=1.0)
    np.testing.assert_allclose(lr.predict_scores(extra), lr.predict_scores(Xva))


def test_unfitted_model_refuses_to_predict(frames):
    with pytest.raises(RuntimeError, match="not fitted"):
        LogisticBaseline(ALL_FEATURES).predict_scores(frames[2])


def test_serialization_roundtrip_preserves_predictions_threshold_and_config(frames, tmp_path):
    Xtr, ytr, Xva, _ = frames
    for i, m in enumerate(build_all(Xtr, ytr)):
        if m.tunable_threshold:
            m.set_threshold(0.37)
        d = save_model(m, tmp_path / f"m{i}", {"run_name": "x"})
        assert (d / "model.joblib").is_file() and (d / "model_config.json").is_file()
        loaded = load_model(d)
        np.testing.assert_allclose(loaded.predict_scores(Xva), m.predict_scores(Xva))
        np.testing.assert_array_equal(loaded.predict(Xva), m.predict(Xva))
        assert loaded.threshold_ == m.threshold_ and loaded.feature_names_ == m.feature_names_
        cfg = pd.read_json(d / "model_config.json", typ="series")
        assert cfg["threshold"] == m.threshold_ and cfg["run_name"] == "x"
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "nope")
