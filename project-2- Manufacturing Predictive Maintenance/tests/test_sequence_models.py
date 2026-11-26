import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from src.modeling.data import SENSOR_ONLY_FEATURES, MissingFeatureError, SplitData, load_split
from src.modeling.sequence_models import KINDS, RecurrentNet, SequenceClassifier
from src.modeling.sequences import make_windows
from conftest import write_processed_dir

TINY = dict(seq_len=24, hidden=8, layers=1, dropout=0.1, batch_size=64, samples_per_epoch=300, max_epochs=3,
            patience=3, threads=2, seed=42)


@pytest.fixture(scope="module")
def splits(tmp_path_factory):
    d = write_processed_dir(tmp_path_factory.mktemp("seq"))
    return {s: load_split(s, d) for s in ("train", "val", "test")}


def fitted(kind, splits, ckpt=None, **over):
    return SequenceClassifier(kind, SENSOR_ONLY_FEATURES, **{**TINY, **over}).fit(splits["train"], splits["val"], ckpt)


@pytest.mark.parametrize("kind", KINDS)
def test_network_output_dimensions(kind):
    for layers in (1, 2):
        net = RecurrentNet(kind, 68, hidden=16, layers=layers, dropout=0.2)
        out = net(torch.randn(5, 24, 68))
        assert out.shape == (5,)
    assert isinstance(RecurrentNet("gru", 4, 8, 1, 0.0).rnn, torch.nn.GRU)
    assert isinstance(RecurrentNet("lstm", 4, 8, 1, 0.0).rnn, torch.nn.LSTM)
    with pytest.raises(ValueError, match="kind must be"):
        RecurrentNet("rnn", 4, 8, 1, 0.0)


@pytest.mark.parametrize("kind", KINDS)
def test_predictions_cover_exactly_the_scoreable_rows_and_are_valid_probabilities(kind, splits):
    m = fitted(kind, splits)
    scores, mask = m.predict_scores(splits["val"])
    expected = make_windows(splits["val"].meta, splits["val"].y, 24)
    assert mask.shape == (len(splits["val"]),) and mask.sum() == len(expected) == scores.shape[0]
    np.testing.assert_array_equal(np.flatnonzero(mask), expected.end_idx)
    assert np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 1).all() and len(np.unique(scores)) > 10
    p = m.predict_proba(splits["val"])
    assert p.shape == (len(scores), 2)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    pred = m.predict(splits["val"])
    assert pred.shape == scores.shape and set(np.unique(pred)) <= {0, 1}
    m.set_threshold(0.9)
    np.testing.assert_array_equal(m.predict(splits["val"]), (scores >= 0.9).astype("int8"))


def test_class_weight_comes_from_the_training_windows_only(splits):
    m = fitted("gru", splits)
    w = make_windows(splits["train"].meta, splits["train"].y, 24)
    assert m.pos_weight_ == pytest.approx((w.y == 0).sum() / (w.y == 1).sum())
    assert m.pos_weight_ > 1


def test_scaler_is_fitted_on_training_rows_only(splits):
    m = fitted("lstm", splits)
    train_X = splits["train"].X[SENSOR_ONLY_FEATURES].to_numpy()
    np.testing.assert_allclose(m.mean_, train_X.mean(axis=0))
    wrecked = replace(splits["val"], X=splits["val"].X + 1e6)
    m.predict_scores(wrecked)                                        # scoring other data never refits the scaler
    np.testing.assert_allclose(m.mean_, train_X.mean(axis=0))
    other = fitted("lstm", {**splits, "val": wrecked, "test": wrecked})
    np.testing.assert_allclose(other.mean_, m.mean_)                 # validation/test features cannot move it


def test_missing_features_and_nan_are_rejected_not_imputed(splits):
    m = fitted("gru", splits)
    no_col = replace(splits["val"], X=splits["val"].X.drop(columns=["rotate_mean_24h"]))
    with pytest.raises(MissingFeatureError, match="rotate_mean_24h"):
        m.predict_scores(no_col)
    bad = splits["val"].X.copy(); bad.iloc[5, 3] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        m.predict_scores(replace(splits["val"], X=bad))
    bad_train = splits["train"].X.copy(); bad_train.iloc[7, 2] = np.inf
    with pytest.raises(ValueError, match="NaN or infinite"):
        SequenceClassifier("gru", SENSOR_ONLY_FEATURES, **TINY).fit(replace(splits["train"], X=bad_train), splits["val"])


def test_early_stopping_restores_best_weights_and_writes_a_checkpoint(splits, tmp_path):
    m = fitted("gru", splits, ckpt=tmp_path / "ck", lr=0.0, max_epochs=6, patience=1)   # lr=0: nothing improves after epoch 1
    assert len(m.history_) == 2 and m.best_epoch_ == 1 and m.stopped_early_
    ck = torch.load(tmp_path / "ck" / "checkpoint_best.pt", weights_only=False)
    assert ck["epoch"] == 1 and ck["val_pr_auc"] == pytest.approx(m.best_val_pr_auc_)
    for k, v in m.net_.state_dict().items():
        torch.testing.assert_close(v, ck["state_dict"][k])
    full = fitted("gru", splits, max_epochs=3, patience=10)
    assert len(full.history_) == 3 and not full.stopped_early_
    assert all(set(h) == {"epoch", "train_loss", "val_pr_auc", "seconds"} for h in full.history_)


def test_the_restored_model_is_the_best_validation_epoch(splits):
    m = fitted("lstm", splits, max_epochs=4, patience=10)
    from sklearn.metrics import average_precision_score
    scores, mask = m.predict_scores(splits["val"])
    ap = average_precision_score(splits["val"].y[mask], scores)
    assert ap == pytest.approx(max(h["val_pr_auc"] for h in m.history_))
    assert m.best_val_pr_auc_ == pytest.approx(ap)


@pytest.mark.parametrize("kind", KINDS)
def test_same_seed_reproduces_training_exactly_and_a_different_seed_does_not(kind, splits):
    a, b = fitted(kind, splits), fitted(kind, splits)
    sa, _ = a.predict_scores(splits["test"]); sb, _ = b.predict_scores(splits["test"])
    np.testing.assert_array_equal(sa, sb)
    assert [h["train_loss"] for h in a.history_] == [h["train_loss"] for h in b.history_]
    assert [h["val_pr_auc"] for h in a.history_] == [h["val_pr_auc"] for h in b.history_]
    c = fitted(kind, splits, seed=7)
    assert not np.array_equal(c.predict_scores(splits["test"])[0], sa)


@pytest.mark.parametrize("kind", KINDS)
def test_save_and_load_roundtrip(kind, splits, tmp_path):
    m = fitted(kind, splits)
    m.set_threshold(0.37)
    d = m.save(tmp_path / kind, {"run_name": "x"})
    loaded = SequenceClassifier.load(d)
    np.testing.assert_array_equal(loaded.predict_scores(splits["test"])[0], m.predict_scores(splits["test"])[0])
    assert loaded.threshold_ == 0.37 and loaded.feature_names_ == m.feature_names_ and loaded.hp == m.hp
    cfg = json.loads((d / "model_config.json").read_text())
    assert cfg["model"] == kind and cfg["seq_len"] == 24 and cfg["n_features"] == 68 and cfg["run_name"] == "x"
    assert cfg["threshold"] == 0.37 and len(cfg["history"]) == len(m.history_) and cfg["pos_weight"] == pytest.approx(m.pos_weight_)
    assert not any(f.startswith(("errors_", "hours_since_maint", "is_model", "machine_age")) for f in cfg["features"])
    with pytest.raises(FileNotFoundError):
        SequenceClassifier.load(tmp_path / "missing")


def test_unfitted_and_invalid_use(splits):
    with pytest.raises(RuntimeError, match="not fitted"):
        SequenceClassifier("gru", SENSOR_ONLY_FEATURES, **TINY).predict_scores(splits["val"])
    with pytest.raises(ValueError, match="kind must be"):
        SequenceClassifier("transformer", SENSOR_ONLY_FEATURES)
    no_pos = replace(splits["train"], y=np.zeros(len(splits["train"]), dtype="int8"))
    with pytest.raises(ValueError, match="positive and negative"):
        SequenceClassifier("gru", SENSOR_ONLY_FEATURES, **TINY).fit(no_pos, splits["val"])


def test_the_model_never_receives_the_test_split(splits):
    """fit() takes (train, val) only; changing every test label or feature cannot change the fitted model."""
    a = fitted("gru", splits)
    scrambled_test = replace(splits["test"], y=1 - splits["test"].y, X=splits["test"].X * 0)
    b = SequenceClassifier("gru", SENSOR_ONLY_FEATURES, **TINY).fit(splits["train"], splits["val"])
    np.testing.assert_array_equal(a.predict_scores(splits["val"])[0], b.predict_scores(splits["val"])[0])
    a.predict_scores(scrambled_test)                                  # scoring the test split does not alter the model
    np.testing.assert_array_equal(a.predict_scores(splits["val"])[0], b.predict_scores(splits["val"])[0])
