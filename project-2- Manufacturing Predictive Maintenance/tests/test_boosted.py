import numpy as np
import pytest

from src.modeling.baselines import load_model, save_model
from src.modeling.boosted import LIGHTGBM_DEFAULTS, MODEL_CLASSES, XGBOOST_DEFAULTS
from src.modeling.data import ALL_FEATURES, FEATURE_SETS, MissingFeatureError
from conftest import make_split_frame

KINDS = ["xgboost", "lightgbm"]
ERROR_COLS = ["errors_24h_total", "errors_24h_error1"]


@pytest.fixture(scope="module")
def frames():
    tr, va = make_split_frame("train"), make_split_frame("val")
    return tr[ALL_FEATURES], tr["y"].to_numpy(), va[ALL_FEATURES], va["y"].to_numpy()


def build(kind, feature_set="all", **kw):
    return MODEL_CLASSES[kind](FEATURE_SETS[feature_set], seed=42, n_estimators=40, **kw)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("feature_set", ["all", "sensor_only"])
def test_training_prediction_shapes_and_probability_validity(frames, kind, feature_set):
    Xtr, ytr, Xva, yva = frames
    m = build(kind, feature_set).fit(Xtr, ytr)
    assert m.feature_names_ == FEATURE_SETS[feature_set]
    scores = m.predict_scores(Xva)
    assert scores.shape == (len(Xva),) and np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 1).all()
    p = m.predict_proba(Xva)
    assert p.shape == (len(Xva), 2)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)
    assert len(np.unique(scores)) > 10                                  # a real model, not a constant
    pred = m.predict(Xva)
    assert pred.shape == (len(Xva),) and set(np.unique(pred)) <= {0, 1}
    assert m.outputs_probability and m.tunable_threshold


@pytest.mark.parametrize("kind", KINDS)
def test_full_feature_model_learns_the_planted_signal(frames, kind):
    Xtr, ytr, Xva, yva = frames
    s = build(kind).fit(Xtr, ytr).predict_scores(Xva)
    assert s[yva == 1].mean() > s[yva == 0].mean() + 0.2


@pytest.mark.parametrize("kind", KINDS)
def test_feature_columns_are_consistent_ordered_and_checked(frames, kind):
    Xtr, ytr, Xva, _ = frames
    m = build(kind).fit(Xtr, ytr)
    internal = (m.estimator_.get_booster().feature_names if kind == "xgboost" else list(m.estimator_.feature_name_))
    assert internal == ALL_FEATURES == m.feature_names_
    np.testing.assert_allclose(m.predict_scores(Xva[list(reversed(ALL_FEATURES))]), m.predict_scores(Xva))
    np.testing.assert_allclose(m.predict_scores(Xva.assign(unrelated=1.0)), m.predict_scores(Xva))
    with pytest.raises(MissingFeatureError, match="rotate_mean_24h"):
        m.predict_scores(Xva.drop(columns=["rotate_mean_24h"]))
    with pytest.raises(MissingFeatureError, match="volt_mean_3h"):
        build(kind).fit(Xtr.drop(columns=["volt_mean_3h"]), ytr)
    bad = Xva.copy(); bad.iloc[0, 4] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        m.predict_scores(bad)


@pytest.mark.parametrize("kind", KINDS)
def test_sensor_only_model_cannot_see_error_or_maintenance_columns(frames, kind):
    Xtr, ytr, Xva, _ = frames
    sensor = build(kind, "sensor_only").fit(Xtr, ytr)
    assert not set(sensor.feature_names_) & set(ERROR_COLS)
    assert len(sensor.feature_names_) == 68
    changed = Xva.copy()
    for c in ERROR_COLS + ["hours_since_maint_comp1", "machine_age"]:
        changed[c] = changed[c] * 0 + 999
    np.testing.assert_array_equal(sensor.predict_scores(changed), sensor.predict_scores(Xva))
    full = build(kind).fit(Xtr, ytr)
    assert not np.allclose(full.predict_scores(changed), full.predict_scores(Xva))      # the full model does use them


@pytest.mark.parametrize("kind", KINDS)
def test_class_imbalance_weight_comes_from_training_labels_only(frames, kind):
    Xtr, ytr, Xva, yva = frames
    m = build(kind).fit(Xtr, ytr)
    assert m.scale_pos_weight_ == pytest.approx((ytr == 0).sum() / (ytr == 1).sum())
    assert m.scale_pos_weight_ > 1
    m2 = build(kind).fit(Xtr, ytr)                                      # nothing about val data can enter fit()
    assert m2.scale_pos_weight_ == m.scale_pos_weight_
    flipped = np.where(np.arange(len(ytr)) < 300, 1 - ytr, ytr)
    assert build(kind).fit(Xtr, flipped).scale_pos_weight_ != m.scale_pos_weight_


@pytest.mark.parametrize("kind", KINDS)
def test_same_seed_and_data_give_identical_models(frames, kind):
    Xtr, ytr, Xva, _ = frames
    a, b = build(kind).fit(Xtr, ytr), build(kind).fit(Xtr, ytr)
    np.testing.assert_array_equal(a.predict_scores(Xva), b.predict_scores(Xva))
    assert a.feature_importance_ == b.feature_importance_


@pytest.mark.parametrize("kind", KINDS)
def test_model_does_not_depend_on_any_data_it_is_not_fitted_on(frames, kind):
    Xtr, ytr, Xva, _ = frames
    m = build(kind).fit(Xtr, ytr)
    before = m.predict_scores(Xtr)
    m.predict_scores(Xva + 1e6)                                         # scoring other data must not alter the model
    np.testing.assert_array_equal(m.predict_scores(Xtr), before)


@pytest.mark.parametrize("kind", KINDS)
def test_serialization_roundtrip_preserves_scores_threshold_and_config(frames, kind, tmp_path):
    Xtr, ytr, Xva, _ = frames
    m = build(kind).fit(Xtr, ytr)
    m.set_threshold(0.42)
    d = save_model(m, tmp_path / kind, {"run_name": "x"})
    loaded = load_model(d)
    np.testing.assert_array_equal(loaded.predict_scores(Xva), m.predict_scores(Xva))
    np.testing.assert_array_equal(loaded.predict(Xva), m.predict(Xva))
    assert loaded.threshold_ == 0.42 and loaded.feature_names_ == m.feature_names_
    import json
    cfg = json.loads((d / "model_config.json").read_text())
    assert cfg["model"] == kind and cfg["threshold"] == 0.42 and cfg["random_state"] == 42
    assert cfg["scale_pos_weight"] == pytest.approx(m.scale_pos_weight_) and cfg["n_estimators"] == 40
    assert len(cfg["top_features_by_gain"]) == 10 and set(cfg["top_features_by_gain"]) <= set(ALL_FEATURES)
    assert cfg["description"].startswith(m.label)


@pytest.mark.parametrize("kind", KINDS)
def test_threshold_setting_changes_predictions_consistently(frames, kind):
    Xtr, ytr, Xva, _ = frames
    m = build(kind).fit(Xtr, ytr)
    s = m.predict_scores(Xva)
    m.set_threshold(0.9)
    np.testing.assert_array_equal(m.predict(Xva), (s >= 0.9).astype("int8"))
    np.testing.assert_array_equal(m.predict(Xva, threshold=0.1), (s >= 0.1).astype("int8"))


@pytest.mark.parametrize("kind", KINDS)
def test_input_validation_and_unfitted_use(frames, kind):
    Xtr, ytr, Xva, _ = frames
    with pytest.raises(RuntimeError, match="not fitted"):
        build(kind).predict_scores(Xva)
    with pytest.raises(ValueError, match="both classes"):
        build(kind).fit(Xtr, np.zeros(len(ytr), dtype=int))
    with pytest.raises(ValueError, match="unknown"):
        MODEL_CLASSES[kind](ALL_FEATURES, not_a_parameter=1)


def test_importances_are_normalised_and_defaults_are_the_documented_ones(frames):
    Xtr, ytr, _, _ = frames
    m = build("xgboost").fit(Xtr, ytr)
    assert sum(m.feature_importance_.values()) == pytest.approx(1.0)
    assert m.top_features(3) == dict(sorted(m.top_features(10).items(), key=lambda kv: -kv[1])[:3])
    assert XGBOOST_DEFAULTS["tree_method"] == "hist" and LIGHTGBM_DEFAULTS["deterministic"] is True
    assert XGBOOST_DEFAULTS["n_estimators"] == LIGHTGBM_DEFAULTS["n_estimators"] == 300
