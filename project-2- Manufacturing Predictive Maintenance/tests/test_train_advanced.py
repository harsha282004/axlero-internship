"""End-to-end advanced training on synthetic processed data (no raw data needed)."""
import json
import shutil

import mlflow
import numpy as np
import pandas as pd
import pytest

from src.modeling import tracking
from src.modeling.baselines import load_model
from src.modeling.data import SplitStore
from src.modeling.train import TrainConfig, run_baselines
from src.modeling.train_advanced import (AdvancedConfig, StaleBaselineError, operating_points, run_advanced,
                                         load_failure_log)
from conftest import write_processed_dir

ADV = {"advanced__xgboost__all", "advanced__lightgbm__all", "advanced__xgboost__sensor_only",
       "advanced__lightgbm__sensor_only"}
BASE = {"baseline__majority__all", "baseline__rule__all", "baseline__logreg__all",
        "baseline__rule__sensor_only", "baseline__logreg__sensor_only", "baseline__summary__all"}
FAST = {"xgboost": {"n_estimators": 30}, "lightgbm": {"n_estimators": 30}}


def synthetic_logs():
    """Failure and error logs with events placed so every warning window lies inside val and test."""
    rows, errs = [], []
    for m in (1, 2, 3):
        for day in ("2015-09-20 10:00", "2015-12-05 10:00"):
            rows.append((m, pd.Timestamp(day), "comp1"))
            errs.append((m, pd.Timestamp(day) - pd.Timedelta(hours=24)))
    failures = pd.DataFrame(rows, columns=["machineID", "datetime", "failure"])
    errors = pd.DataFrame(errs, columns=["machineID", "datetime"])
    return failures, errors


def tracking_uri(path):
    return "sqlite:///" + (path / "mlflow.db").resolve().as_posix()


def snapshot(client, exp_name=tracking.EXPERIMENT_NAME, prefix="baseline__"):
    exp = client.get_experiment_by_name(exp_name)
    return {r.info.run_name: (r.info.run_id, r.info.status, dict(r.data.metrics), dict(r.data.params), dict(r.data.tags))
            for r in client.search_runs([exp.experiment_id]) if r.info.run_name.startswith(prefix)}


def make_root(tmp, processed=None, with_baselines=True, mutate=None):
    processed = processed or write_processed_dir(tmp / "processed", mutate=mutate)
    base = None
    if with_baselines:
        base = run_baselines(TrainConfig(processed_dir=processed, models_dir=tmp / "models", reports_dir=tmp / "reports",
                                         tracking_dir=tmp / "mlruns"))
    return processed, base


def adv_cfg(tmp, processed, **kw):
    return AdvancedConfig(processed_dir=processed, models_dir=tmp / "models", reports_dir=tmp / "reports",
                          tracking_dir=tmp / "mlruns", check_event_labels=False, params=FAST, **kw)


def by_name(result):
    return {r["run_name"]: r for r in result["records"]}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("adv")
    processed, base = make_root(tmp)
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri(tmp / "mlruns"))
    before = snapshot(client)
    failures, errors = synthetic_logs()
    store = SplitStore(processed)
    cfg = adv_cfg(tmp, processed)
    result = run_advanced(cfg, store, failures=failures, errors=errors)
    return {"tmp": tmp, "processed": processed, "cfg": cfg, "store": store, "result": result, "client": client,
            "before": before, "base": base, "failures": failures, "errors": errors}


def test_four_advanced_experiments_run_with_full_metrics(world):
    recs = by_name(world["result"])
    assert ADV <= set(recs) and {"baseline__logreg__all", "baseline__logreg__sensor_only"} <= set(recs)
    for name in ADV:
        r = recs[name]
        assert r["origin"] == "advanced"
        for split in ("train", "val", "test"):
            assert all(k in r[split] for k in ("accuracy", "precision", "recall", "f1", "fpr", "pr_auc", "confusion_matrix"))
            assert sum(map(sum, r[split]["confusion_matrix"])) == r[split]["n"]
        assert r["train_seconds"] > 0
        assert (world["cfg"].models_dir / f"advanced_{r['model']}_{r['feature_set']}" / "model.joblib").is_file()
    assert recs["advanced__xgboost__all"]["hyperparameters"]["n_features"] == 83
    assert recs["advanced__xgboost__sensor_only"]["hyperparameters"]["n_features"] == 68


def test_reference_baselines_are_the_saved_models_with_unchanged_metrics(world):
    recs, base = by_name(world["result"]), by_name(world["base"])
    for name in ("baseline__logreg__all", "baseline__logreg__sensor_only"):
        assert recs[name]["origin"] == "baseline_reference" and recs[name]["run_id"] is None
        for split in ("train", "val", "test"):
            assert recs[name][split] == base[name][split]
        assert recs[name]["threshold"] == base[name]["threshold"]


def test_existing_baseline_runs_are_untouched_and_new_runs_use_the_same_experiment(world):
    client = world["client"]
    assert snapshot(client) == world["before"]                    # ids, status, metrics, params and tags all identical
    assert set(world["before"]) == BASE
    exp = client.get_experiment_by_name(tracking.EXPERIMENT_NAME)
    names = {r.info.run_name for r in client.search_runs([exp.experiment_id])}
    assert ADV | {"advanced__summary__all"} <= names and BASE <= names


def test_mlflow_logging_of_params_metrics_tags_and_artifacts(world):
    client = world["client"]
    runs = {r.info.run_name: r for r in client.search_runs([client.get_experiment_by_name(tracking.EXPERIMENT_NAME).experiment_id])}
    for name in ADV:
        r = runs[name]
        assert r.info.status == "FINISHED"
        for key in ("model", "feature_set", "n_features", "seed", "decision_threshold", "threshold_policy", "train_sha256",
                    "val_sha256", "test_sha256", "hp_n_estimators", "hp_learning_rate", "hp_scale_pos_weight", "hp_random_state"):
            assert key in r.data.params, (name, key)
        for split in ("train", "val", "test"):
            for k in ("precision", "recall", "f1", "fpr", "pr_auc", "accuracy"):
                assert f"{split}_{k}" in r.data.metrics, (name, split, k)
        assert r.data.metrics["train_seconds"] > 0
        for key in ("val_event_recall", "test_event_recall", "val_alert_episodes", "test_false_alert_episodes"):
            assert key in r.data.metrics, (name, key)
        assert r.data.tags["stage"] == "advanced" and r.data.tags["feature_set"] in ("all", "sensor_only")
        assert r.data.tags["role"] == ("main_comparison" if r.data.tags["feature_set"] == "all" else "ablation")
        paths = {a.path for a in client.list_artifacts(r.info.run_id)}
        assert {"confusion_matrix_train.json", "confusion_matrix_val.json", "confusion_matrix_test.json", "model",
                "feature_importance_top25.json", "event_metrics_val.json", "event_metrics_test.json"} <= paths
        assert {a.path for a in client.list_artifacts(r.info.run_id, "model")} == {"model/model.joblib", "model/model_config.json"}
    assert runs["advanced__xgboost__all"].data.params["n_features"] == "83"
    assert runs["advanced__lightgbm__sensor_only"].data.params["n_features"] == "68"
    assert runs["advanced__summary__all"].data.tags["selected_run"] == world["result"]["selection"]["selected_run"]


def test_ranking_uses_validation_pr_auc_and_the_test_split_is_read_last(world):
    r = world["result"]
    key = lambda x: (x["val"]["pr_auc"], x["val"]["f1"])
    for fs in ("all", "sensor_only"):
        group = [x for x in r["records"] if x["feature_set"] == fs]
        best = max(group, key=key)
        assert r["selection"]["selected_by_group"][fs] == best["run_name"]
        assert [x["run_name"] for x in group if x["selected_in_group"]] == [best["run_name"]]
    full = [x for x in r["records"] if x["feature_set"] == "all"]
    assert r["selection"]["selected_run"] == max(full, key=key)["run_name"]
    assert [x["run_name"] for x in r["records"] if x["selected"]] == [r["selection"]["selected_run"]]
    assert world["store"].access_log == ["train", "val", "test"] == r["test_access_order"]


def test_thresholds_come_from_validation_and_reported_metrics_match_recomputation(world):
    from src.modeling.metrics import compute_metrics, select_threshold_max_f1
    store = world["store"]
    val, test = store.get("val"), store.get("test")
    for r in world["result"]["records"]:
        if r["origin"] != "advanced":
            continue
        model = load_model(r["model_dir"])
        assert r["threshold"] == model.threshold_ == select_threshold_max_f1(val.y, model.predict_scores(val.X))[0]
        for split, data in (("val", val), ("test", test)):
            fresh = compute_metrics(data.y, model.predict_scores(data.X), model.threshold_)
            for k in ("accuracy", "precision", "recall", "f1", "fpr", "pr_auc"):
                assert r[split][k] == pytest.approx(fresh[k])
        assert r["threshold_policy"] == "max F1 on validation"


def test_models_use_only_their_declared_features(world):
    for fs, n in (("all", 83), ("sensor_only", 68)):
        m = load_model(world["cfg"].models_dir / f"advanced_xgboost_{fs}")
        assert len(m.feature_names_) == n
        if fs == "sensor_only":
            assert not any(f.startswith("errors_") for f in m.feature_names_)
        cfg = json.loads((world["cfg"].models_dir / f"advanced_lightgbm_{fs}" / "model_config.json").read_text())
        assert cfg["n_features"] == n and cfg["features"] == m.feature_names_ and cfg["trained_on"] == "train split only"


def test_event_level_results_and_error_audit_are_in_the_report(world):
    r = world["result"]
    for rec in r["records"]:
        for split in ("val", "test"):
            e = rec["events"][split]
            assert e["events_eligible"] > 0 and e["events_detected"] + e["events_missed"] == e["events_eligible"]
    audit = r["error_log_audit"]
    assert audit["share_of_events"] == 1.0 and audit["share_of_errors"] == 1.0
    md = (world["cfg"].reports_dir / "advanced_comparison.md").read_text()
    for section in ("## Event-level results", "## Operating points", "Data finding: the error log is aligned",
                    "Full features (83", "Sensor-only features (68", "No numerical false-positive-rate target",
                    "scale_pos_weight"):
        assert section in md, section
    assert json.loads((world["cfg"].reports_dir / "advanced_comparison.json").read_text())["selection"] == r["selection"]


def test_operating_points_are_chosen_on_validation_labels_only():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.1).astype(int)
    s = np.clip(0.6 * y + rng.normal(0.3, 0.2, 2000), 0, 1)
    pts = operating_points(y, s, fpr_targets=(0.01, 0.05, 0.2))
    from src.modeling.metrics import compute_metrics
    thresholds = [p["threshold"] for p in pts]
    assert thresholds == sorted(thresholds, reverse=True) and len(pts) == 3
    for p in pts:
        assert compute_metrics(y, s, p["threshold"])["fpr"] <= p["validation_fpr_limit"] + 1e-12


def test_flipping_test_labels_changes_no_choice_made_before_the_test_stage(world, tmp_path):
    def flip(name, df):
        if name == "test":
            df["y"] = (1 - df["y"]).astype("int8")
        return df
    processed, _ = make_root(tmp_path, mutate=flip)
    failures, errors = synthetic_logs()
    other = run_advanced(adv_cfg(tmp_path, processed), failures=failures, errors=errors)
    a, b = by_name(world["result"]), by_name(other)
    assert world["result"]["selection"] == other["selection"]
    for name in a:
        assert a[name]["threshold"] == b[name]["threshold"]
        assert a[name]["train"] == b[name]["train"] and a[name]["val"] == b[name]["val"]
        assert a[name]["events"]["val"] == b[name]["events"]["val"] and a[name]["test"] != b[name]["test"]
    for name, pts in world["result"]["operating_points"].items():
        assert [p["threshold"] for p in pts] == [p["threshold"] for p in other["operating_points"][name]]


def test_flipping_validation_labels_changes_thresholds_but_not_the_fitted_models(world, tmp_path):
    def flip(name, df):
        if name == "val":
            df["y"] = (1 - df["y"]).astype("int8")
        return df
    processed, _ = make_root(tmp_path, mutate=flip)
    failures, errors = synthetic_logs()
    other = run_advanced(adv_cfg(tmp_path, processed), failures=failures, errors=errors)
    train = world["store"].get("train")
    for kind in ("xgboost", "lightgbm"):
        a = load_model(world["cfg"].models_dir / f"advanced_{kind}_all")
        b = load_model(tmp_path / "models" / f"advanced_{kind}_all")
        np.testing.assert_array_equal(a.predict_scores(train.X), b.predict_scores(train.X))
        assert a.scale_pos_weight_ == b.scale_pos_weight_
    assert by_name(world["result"])["advanced__xgboost__all"]["threshold"] != by_name(other)["advanced__xgboost__all"]["threshold"]


def test_runs_are_reproducible(world, tmp_path):
    shutil.copytree(world["cfg"].models_dir, tmp_path / "models", ignore=shutil.ignore_patterns("advanced_*"))
    failures, errors = synthetic_logs()
    second = run_advanced(adv_cfg(tmp_path, world["processed"]), failures=failures, errors=errors)
    a, b = by_name(world["result"]), by_name(second)
    for name in a:
        for split in ("train", "val", "test"):
            assert a[name][split] == b[name][split], (name, split)
        assert a[name]["threshold"] == b[name]["threshold"] and a[name]["events"] == b[name]["events"]
    assert world["result"]["selection"] == second["selection"]


def test_baselines_trained_on_other_data_are_rejected(tmp_path):
    processed, _ = make_root(tmp_path / "a")
    stale_processed = write_processed_dir(tmp_path / "b", seed=7)
    shutil.copytree(tmp_path / "a" / "models", tmp_path / "b" / "models")
    failures, errors = synthetic_logs()
    with pytest.raises(StaleBaselineError, match="different data"):
        run_advanced(adv_cfg(tmp_path / "b", stale_processed), failures=failures, errors=errors)


def test_missing_baselines_and_missing_raw_failure_log_fail_clearly(tmp_path):
    processed, _ = make_root(tmp_path, with_baselines=False)
    failures, errors = synthetic_logs()
    with pytest.raises(FileNotFoundError, match="train_baselines.py"):
        run_advanced(adv_cfg(tmp_path, processed), failures=failures, errors=errors)
    with pytest.raises(FileNotFoundError, match="download_dataset.py"):
        load_failure_log([1, 2], tmp_path / "no_raw")


def test_label_log_disagreement_stops_the_run_before_any_training(tmp_path):
    processed, _ = make_root(tmp_path)
    failures, errors = synthetic_logs()                       # synthetic labels are random, so the log disagrees
    cfg = adv_cfg(tmp_path, processed)
    cfg.check_event_labels = True
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri(tmp_path / "mlruns"))
    n_before = len(client.search_runs([client.get_experiment_by_name(tracking.EXPERIMENT_NAME).experiment_id]))
    with pytest.raises(ValueError, match="disagrees with the processed validation labels"):
        run_advanced(cfg, failures=failures, errors=errors)
    assert len(client.search_runs([client.get_experiment_by_name(tracking.EXPERIMENT_NAME).experiment_id])) == n_before
    assert not (tmp_path / "models" / "advanced_xgboost_all").exists()
