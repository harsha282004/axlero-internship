"""End-to-end baseline training on synthetic processed data: pipeline, MLflow, reproducibility, leakage."""
import json

import mlflow
import numpy as np
import pandas as pd
import pytest

from src.modeling import tracking
from src.modeling.baselines import load_model
from src.modeling.data import SplitStore
from src.modeling.train import SELECTION_CRITERION, TrainConfig, run_baselines, select_best
from conftest import write_processed_dir

MAIN_RUNS = {"baseline__majority__all", "baseline__rule__all", "baseline__logreg__all"}
ABLATION_RUNS = {"baseline__rule__sensor_only", "baseline__logreg__sensor_only"}


def make_cfg(root, processed, **kw):
    return TrainConfig(processed_dir=processed, models_dir=root / "models", reports_dir=root / "reports",
                       tracking_dir=root / "mlruns", **kw)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    processed = write_processed_dir(root / "processed")
    cfg = make_cfg(root, processed)
    store = SplitStore(processed)
    return cfg, store, run_baselines(cfg, store)


def by_name(result):
    return {r["run_name"]: r for r in result["records"]}


def test_pipeline_runs_and_produces_models_reports_and_all_metrics(run):
    cfg, _, result = run
    recs = by_name(result)
    assert set(recs) == MAIN_RUNS | ABLATION_RUNS
    for r in recs.values():
        for split in ("train", "val", "test"):
            m = r[split]
            assert all(k in m for k in ("accuracy", "precision", "recall", "f1", "fpr", "pr_auc", "confusion_matrix"))
            assert 0 <= m["fpr"] <= 1 and 0 <= m["recall"] <= 1 and 0 <= m["pr_auc"] <= 1
            assert sum(sum(row) for row in m["confusion_matrix"]) == m["n"]
        assert (cfg.models_dir / f"baseline_{r['model']}_{r['feature_set']}" / "model.joblib").is_file()
    md = (cfg.reports_dir / "baseline_comparison.md").read_text()
    assert "Validation (used for model comparison)" in md and "Test (scored once" in md and "Ablation" in md
    saved = json.loads((cfg.reports_dir / "baseline_comparison.json").read_text())
    assert saved["selection"]["selected_run"] in MAIN_RUNS and saved["split_row_counts"] == {"train": 600, "val": 600, "test": 600}


def test_reported_metrics_equal_a_fresh_recomputation_from_the_saved_models(run):
    from src.modeling.metrics import compute_metrics
    cfg, store, result = run
    val, test = store.get("val"), store.get("test")
    for r in result["records"]:
        model = load_model(r["model_dir"])
        for split, data in (("val", val), ("test", test)):
            fresh = compute_metrics(data.y, model.predict_scores(data.X), model.threshold_)
            for k in ("accuracy", "precision", "recall", "f1", "fpr", "pr_auc"):
                assert r[split][k] == pytest.approx(fresh[k]), (r["run_name"], split, k)


def test_selection_uses_validation_metrics_only_and_the_test_split_is_read_last(run):
    _, store, result = run
    main = [r for r in result["records"] if r["feature_set"] == "all"]
    best = max(main, key=lambda r: (r["val"]["pr_auc"], r["val"]["f1"]))
    assert result["selection"]["selected_run"] == best["run_name"] == select_best(main)["run_name"]
    assert [r["run_name"] for r in result["records"] if r["selected"]] == [best["run_name"]]
    assert store.access_log == ["train", "val", "test"] == result["test_access_order"]
    assert result["selection"]["criterion"] == SELECTION_CRITERION


def test_thresholds_are_reported_and_policies_are_explicit(run):
    _, _, result = run
    recs = by_name(result)
    assert recs["baseline__logreg__all"]["threshold_policy"] == "max F1 on validation"
    assert recs["baseline__majority__all"]["threshold_policy"].startswith("set by the rule itself")
    for r in recs.values():
        assert r["threshold"] == r["val"]["threshold"] == r["test"]["threshold"] == r["train"]["threshold"]


def test_logreg_threshold_is_the_validation_f1_optimum(run):
    from src.modeling.metrics import compute_metrics
    _, store, result = run
    r = by_name(result)["baseline__logreg__all"]
    model = load_model(r["model_dir"])
    val = store.get("val")
    scores = model.predict_scores(val.X)
    best_f1 = max(compute_metrics(val.y, scores, t)["f1"] for t in np.unique(scores))
    assert r["val"]["f1"] == pytest.approx(best_f1)


def test_mlflow_logging_experiment_runs_params_metrics_tags_and_artifacts(run):
    cfg, _, result = run
    client = mlflow.tracking.MlflowClient(tracking_uri="sqlite:///" + (cfg.tracking_dir / "mlflow.db").resolve().as_posix())
    exp = client.get_experiment_by_name(tracking.EXPERIMENT_NAME)
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    names = {r.info.run_name: r for r in runs}
    assert (MAIN_RUNS | ABLATION_RUNS | {"baseline__summary__all"}) <= set(names)
    lr = names["baseline__logreg__all"]
    assert lr.info.status == "FINISHED"
    for key in ("model", "feature_set", "n_features", "seed", "decision_threshold", "threshold_policy", "hp_C",
                "hp_class_weight", "train_sha256", "val_sha256", "test_sha256", "train_rows"):
        assert key in lr.data.params, key
    for split in ("train", "val", "test"):
        for k in ("precision", "recall", "f1", "fpr", "pr_auc", "accuracy"):
            assert f"{split}_{k}" in lr.data.metrics, (split, k)
    assert lr.data.metrics["val_f1"] == pytest.approx(by_name(result)["baseline__logreg__all"]["val"]["f1"])
    assert lr.data.tags["stage"] == "baseline" and lr.data.tags["feature_set"] == "all"
    assert lr.data.tags["project"] == tracking.PROJECT_TAG and "git_commit" in lr.data.tags
    paths = {a.path for a in client.list_artifacts(lr.info.run_id)}
    assert {"confusion_matrix_train.json", "confusion_matrix_val.json", "confusion_matrix_test.json", "model"} <= paths
    assert {a.path for a in client.list_artifacts(lr.info.run_id, "model")} == {"model/model.joblib", "model/model_config.json"}
    selected = [n for n, r in names.items() if r.data.tags.get("selected") == "true"]
    assert selected == [result["selection"]["selected_run"]]
    assert names["baseline__summary__all"].data.tags["selected_run"] == result["selection"]["selected_run"]


def test_runs_are_reproducible_with_the_same_config_and_data(run, tmp_path):
    cfg, _, first = run
    second = run_baselines(make_cfg(tmp_path, cfg.processed_dir))
    a, b = by_name(first), by_name(second)
    for name in a:
        for split in ("train", "val", "test"):
            assert a[name][split] == b[name][split], (name, split)
        assert a[name]["threshold"] == b[name]["threshold"]
    assert first["selection"] == second["selection"]
    m1, m2 = load_model(a["baseline__logreg__all"]["model_dir"]), load_model(b["baseline__logreg__all"]["model_dir"])
    np.testing.assert_array_equal(m1.pipeline_.named_steps["clf"].coef_, m2.pipeline_.named_steps["clf"].coef_)


def test_test_labels_cannot_influence_training_thresholds_or_selection(run, tmp_path):
    """Leakage guard: rewrite every test label; nothing chosen before the test stage may change."""
    cfg, _, base = run

    def flip_test(name, df):
        if name == "test":
            df["y"] = (1 - df["y"]).astype("int8")
        return df
    other = run_baselines(make_cfg(tmp_path, write_processed_dir(tmp_path / "p", mutate=flip_test)))
    a, b = by_name(base), by_name(other)
    assert base["selection"] == other["selection"]
    for name in a:
        assert a[name]["threshold"] == b[name]["threshold"]
        assert a[name]["train"] == b[name]["train"] and a[name]["val"] == b[name]["val"]
        assert a[name]["test"] != b[name]["test"]                        # only test numbers move


def test_validation_labels_do_not_change_the_fitted_models_only_thresholds_and_selection(run, tmp_path):
    cfg, _, base = run

    def flip_val(name, df):
        if name == "val":
            df["y"] = (1 - df["y"]).astype("int8")
        return df
    other = run_baselines(make_cfg(tmp_path, write_processed_dir(tmp_path / "p", mutate=flip_val)))
    a = load_model(by_name(base)["baseline__logreg__all"]["model_dir"])
    b = load_model(by_name(other)["baseline__logreg__all"]["model_dir"])
    np.testing.assert_array_equal(a.pipeline_.named_steps["clf"].coef_, b.pipeline_.named_steps["clf"].coef_)
    np.testing.assert_array_equal(a.pipeline_.named_steps["scale"].mean_, b.pipeline_.named_steps["scale"].mean_)
    assert by_name(base)["baseline__logreg__all"]["threshold"] != by_name(other)["baseline__logreg__all"]["threshold"]


def test_tampered_data_stops_training_before_anything_is_logged(tmp_path):
    processed = write_processed_dir(tmp_path / "p")
    df = pd.read_parquet(processed / "subset_train.parquet")
    df.loc[0, "volt_mean_3h"] += 5
    df.to_parquet(processed / "subset_train.parquet", index=False)
    from src.modeling.data import DataIntegrityError
    with pytest.raises(DataIntegrityError):
        run_baselines(make_cfg(tmp_path, processed))
    assert not (tmp_path / "models").exists()


def test_no_ablation_option_runs_only_the_three_main_models(tmp_path):
    result = run_baselines(make_cfg(tmp_path, write_processed_dir(tmp_path / "p"), ablation=False))
    assert {r["run_name"] for r in result["records"]} == MAIN_RUNS
    assert "Ablation" not in (tmp_path / "reports" / "baseline_comparison.md").read_text()
