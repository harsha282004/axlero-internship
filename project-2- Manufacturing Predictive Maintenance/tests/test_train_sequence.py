"""End-to-end sequence-model training on synthetic processed data (no raw data needed)."""
import json
import shutil

import mlflow
import numpy as np
import pytest

from src.modeling import tracking
from src.modeling.data import SENSOR_ONLY_FEATURES, SplitStore, load_split
from src.modeling.events import evaluate_events, failure_events
from src.modeling.metrics import compute_metrics, select_threshold_max_f1
from src.modeling.sequence_models import SequenceClassifier
from src.modeling.sequences import eligible_mask
from src.modeling.train import TrainConfig, run_baselines
from src.modeling.train_advanced import AdvancedConfig, StaleBaselineError, run_advanced
from src.modeling.train_sequence import SequenceConfig, _verdict, run_sequence
from conftest import write_processed_dir
from test_train_advanced import synthetic_logs, tracking_uri

TINY = {"hidden": 8, "samples_per_epoch": 400, "max_epochs": 3, "patience": 3, "batch_size": 64, "threads": 2}
PARAMS = {"gru": dict(TINY), "lstm": dict(TINY)}
SEQ_RUNS = {"sequence__gru__sensor_only", "sequence__lstm__sensor_only"}
REFS = {"baseline__logreg__sensor_only", "advanced__xgboost__sensor_only", "advanced__lightgbm__sensor_only"}


def build_world(tmp, mutate=None, seed=0):
    processed = write_processed_dir(tmp / "processed", mutate=mutate, seed=seed)
    run_baselines(TrainConfig(processed_dir=processed, models_dir=tmp / "models", reports_dir=tmp / "reports",
                              tracking_dir=tmp / "mlruns"))
    failures, errors = synthetic_logs()
    run_advanced(AdvancedConfig(processed_dir=processed, models_dir=tmp / "models", reports_dir=tmp / "reports",
                                tracking_dir=tmp / "mlruns", check_event_labels=False,
                                params={"xgboost": {"n_estimators": 20}, "lightgbm": {"n_estimators": 20}}),
                 failures=failures, errors=errors)
    return processed, failures


def seq_cfg(tmp, processed, **kw):
    return SequenceConfig(processed_dir=processed, models_dir=tmp / "models", reports_dir=tmp / "reports",
                          tracking_dir=tmp / "mlruns", check_event_labels=False, model_params=PARAMS, **kw)


def runs_by_name(client):
    exp = client.get_experiment_by_name(tracking.EXPERIMENT_NAME)
    out = {}
    for r in client.search_runs([exp.experiment_id]):
        out.setdefault(r.info.run_name, []).append(r)
    return out


def same(a, b):
    """Equality that treats NaN == NaN (event metrics contain NaN when nothing was detected)."""
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def by_name(result):
    return {r["run_name"]: r for r in result["records"]}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("seqworld")
    processed, failures = build_world(tmp)
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri(tmp / "mlruns"))
    before = {n: [(r.info.run_id, dict(r.data.metrics), dict(r.data.params), dict(r.data.tags)) for r in rs]
              for n, rs in runs_by_name(client).items()}
    store = SplitStore(processed)
    cfg = seq_cfg(tmp, processed)
    result = run_sequence(cfg, store, failures=failures)
    return {"tmp": tmp, "processed": processed, "failures": failures, "client": client, "before": before, "store": store,
            "cfg": cfg, "result": result}


def test_both_sequence_models_and_three_references_are_compared(world):
    recs = by_name(world["result"])
    assert set(recs) == SEQ_RUNS | REFS
    assert {r["origin"] for r in recs.values()} == {"sequence", "reference"}
    for name in SEQ_RUNS:
        assert recs[name]["train"] is not None and recs[name]["hyperparameters"]["seq_len"] == 24
    for r in recs.values():
        assert r["feature_set"] == "sensor_only"
        for split in ("val", "test"):
            assert all(k in r[split] for k in ("precision", "recall", "f1", "fpr", "pr_auc", "confusion_matrix"))
            e = r["events"][split]
            assert e["events_eligible"] > 0 and e["events_detected"] + e["events_missed"] == e["events_eligible"]


def test_all_models_are_scored_on_exactly_the_same_rows(world):
    r, recs = world["result"], by_name(world["result"])
    n_val = {x["val"]["n"] for x in recs.values()}
    n_test = {x["test"]["n"] for x in recs.values()}
    assert n_val == {r["rows"]["val_scored"]} and n_test == {r["rows"]["test_scored"]}
    assert r["rows"]["val_scored"] == r["rows"]["val_all"] - 3 * 23 and r["rows"]["test_scored"] == r["rows"]["test_all"] - 3 * 23
    for x in recs.values():
        assert x["val"]["n_positive"] == recs["sequence__gru__sensor_only"]["val"]["n_positive"]


def test_only_sensor_only_features_are_used_by_the_sequence_models(world):
    for kind in ("gru", "lstm"):
        m = SequenceClassifier.load(world["cfg"].models_dir / f"sequence_{kind}_sensor_only")
        assert m.feature_names_ == SENSOR_ONLY_FEATURES and len(m.feature_names_) == 68
        cfg = json.loads((world["cfg"].models_dir / f"sequence_{kind}_sensor_only" / "model_config.json").read_text())
        assert cfg["trained_on"].startswith("train windows") and cfg["feature_set"] == "sensor_only"
        assert (world["cfg"].models_dir / f"sequence_{kind}_sensor_only" / "checkpoint_best.pt").is_file()


def test_thresholds_are_validation_optima_and_metrics_equal_a_recomputation(world):
    store = world["store"]
    val, test = store.get("val"), store.get("test")
    mv, mt = eligible_mask(val.meta, 24), eligible_mask(test.meta, 24)
    events = failure_events(world["failures"])
    for kind in ("gru", "lstm"):
        r = by_name(world["result"])[f"sequence__{kind}__sensor_only"]
        m = SequenceClassifier.load(r["model_dir"])
        sv, _ = m.predict_scores(val)
        assert r["threshold"] == m.threshold_ == select_threshold_max_f1(val.y[mv], sv)[0]
        assert r["threshold_policy"] == "max F1 on validation"
        for split, data, mask in (("val", val, mv), ("test", test, mt)):
            s, _ = m.predict_scores(data)
            fresh = compute_metrics(data.y[mask], s, m.threshold_)
            for k in ("accuracy", "precision", "recall", "f1", "fpr", "pr_auc"):
                assert r[split][k] == pytest.approx(fresh[k])
            ev = evaluate_events(data.meta[mask].reset_index(drop=True), s, m.threshold_, events)
            assert same(r["events"][split], ev)                       # event-level evaluation reuses src/modeling/events.py


def test_ranking_uses_validation_pr_auc_and_the_test_split_is_read_last(world):
    r = world["result"]
    key = lambda x: (x["val"]["pr_auc"], x["val"]["f1"])
    assert r["selection"]["selected_run"] == max(r["records"], key=key)["run_name"]
    assert r["selection"]["selected_sequence_model"] == max((x for x in r["records"] if x["origin"] == "sequence"), key=key)["run_name"]
    assert [x["run_name"] for x in r["records"] if x["selected"]] == [r["selection"]["selected_run"]]
    assert world["store"].access_log == ["train", "val", "test"] == r["test_access_order"]


def test_mlflow_runs_params_metrics_artifacts_and_existing_runs_untouched(world):
    client, runs = world["client"], runs_by_name(world["client"])
    for name in SEQ_RUNS:
        assert len(runs[name]) == 1
        r = runs[name][0]
        assert r.info.status == "FINISHED"
        for key in ("model", "seq_len", "feature_set", "n_features", "seed", "decision_threshold", "train_sha256", "val_sha256",
                    "test_sha256", "hp_hidden", "hp_layers", "hp_dropout", "hp_lr", "hp_batch_size", "hp_pos_weight"):
            assert key in r.data.params, (name, key)
        assert r.data.params["seq_len"] == "24" and r.data.params["n_features"] == "68"
        for split in ("train", "val", "test"):
            for k in ("precision", "recall", "f1", "fpr", "pr_auc", "accuracy"):
                assert f"{split}_{k}" in r.data.metrics
        for key in ("val_event_recall", "test_event_recall", "val_alert_episodes", "test_false_alert_episodes", "train_seconds",
                    "best_epoch", "epoch_val_pr_auc"):
            assert key in r.data.metrics, (name, key)
        assert r.data.tags["stage"] == "sequence" and r.data.tags["feature_set"] == "sensor_only" and r.data.tags["config_hash"]
        paths = {a.path for a in client.list_artifacts(r.info.run_id)}
        assert {"confusion_matrix_train.json", "confusion_matrix_val.json", "confusion_matrix_test.json", "model",
                "training_history.json", "event_metrics_val.json", "event_metrics_test.json"} <= paths
        assert {a.path for a in client.list_artifacts(r.info.run_id, "model")} >= {"model/model.pt", "model/model_config.json"}
    assert len(runs["sequence__summary__all"]) == 1
    for name, old in world["before"].items():                       # baseline and boosted runs are unchanged
        now = [(r.info.run_id, dict(r.data.metrics), dict(r.data.params), dict(r.data.tags)) for r in runs[name]]
        assert sorted(now, key=str) == sorted(old, key=str), name


def test_rerunning_identical_training_resumes_the_same_mlflow_runs_instead_of_duplicating(world):
    client = world["client"]
    first = {n: runs_by_name(client)[n][0].info.run_id for n in SEQ_RUNS | {"sequence__summary__all"}}
    again = run_sequence(world["cfg"], failures=world["failures"])
    runs = runs_by_name(client)
    for n, rid in first.items():
        assert len(runs[n]) == 1 and runs[n][0].info.run_id == rid
    a, b = by_name(world["result"]), by_name(again)
    for n in SEQ_RUNS:
        assert a[n]["val"] == b[n]["val"] and a[n]["test"] == b[n]["test"] and a[n]["threshold"] == b[n]["threshold"]


def test_a_changed_configuration_creates_a_new_run(world, tmp_path):
    shutil.copytree(world["cfg"].tracking_dir, tmp_path / "mlruns")
    shutil.copytree(world["cfg"].models_dir, tmp_path / "models")
    cfg = seq_cfg(tmp_path, world["processed"], seed=7)
    run_sequence(cfg, failures=world["failures"])
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri(tmp_path / "mlruns"))
    assert all(len(runs_by_name(client)[n]) == 2 for n in SEQ_RUNS)


def test_flipping_test_labels_changes_nothing_decided_before_the_test_stage(world, tmp_path):
    def flip(name, df):
        if name == "test":
            df["y"] = (1 - df["y"]).astype("int8")
        return df
    processed, failures = build_world(tmp_path, mutate=flip)
    other = run_sequence(seq_cfg(tmp_path, processed), failures=failures)
    a, b = by_name(world["result"]), by_name(other)
    assert world["result"]["selection"] == other["selection"]
    for n in a:
        assert a[n]["threshold"] == b[n]["threshold"] and a[n]["val"] == b[n]["val"] and same(a[n]["events"]["val"], b[n]["events"]["val"])
        assert a[n]["test"] != b[n]["test"]
    for n in SEQ_RUNS:
        assert a[n]["hyperparameters"]["best_epoch"] == b[n]["hyperparameters"]["best_epoch"]
        assert a[n]["train"] == b[n]["train"]


def test_stale_reference_models_are_rejected(world, tmp_path):
    other = write_processed_dir(tmp_path / "other", seed=9)
    shutil.copytree(world["cfg"].models_dir, tmp_path / "other" / "models")
    cfg = SequenceConfig(processed_dir=other, models_dir=tmp_path / "other" / "models", reports_dir=tmp_path / "r",
                         tracking_dir=tmp_path / "mlruns", check_event_labels=False, model_params=PARAMS)
    with pytest.raises(StaleBaselineError, match="different data"):
        run_sequence(cfg, failures=world["failures"])


def test_missing_reference_models_fail_clearly(world, tmp_path):
    other = write_processed_dir(tmp_path / "p")
    cfg = SequenceConfig(processed_dir=other, models_dir=tmp_path / "none", reports_dir=tmp_path / "r",
                         tracking_dir=tmp_path / "mlruns", check_event_labels=False, model_params=PARAMS)
    with pytest.raises(FileNotFoundError, match="train_baselines.py"):
        run_sequence(cfg, failures=world["failures"])


def test_reports_are_written_with_the_required_comparison_and_caveats(world):
    reports = world["cfg"].reports_dir
    md = (reports / "sequence_model_comparison.md").read_text()
    for needle in ("Primary experiment: sensor-only", "## Row-level results", "## Event-level results",
                   "Do sequence models improve", "100-machine development subset", "Simulated data", "one seed",
                   "chosen a priori, not tuned", "0.995", "logreg", "xgboost", "lightgbm", "gru", "lstm"):
        assert needle in md, needle
    js = json.loads((reports / "sequence_model_comparison.json").read_text())
    assert js["selection"] == world["result"]["selection"] and js["seq_len"] == 24 and js["n_features"] == 68
    assert js["verdict"]["label"] in ("sequence_model_better", "sequence_model_worse", "no_clear_difference")


def _rec(model, origin, val_ap, test_ap, test_recall=0.9):
    m = lambda ap: {"pr_auc": ap, "f1": 0.5}
    return {"model": model, "run_name": model, "origin": origin, "val": m(val_ap), "test": m(test_ap),
            "events": {"test": {"event_recall": test_recall}}}


def test_verdict_requires_a_clear_gain_on_both_validation_and_test():
    refs = [_rec("logreg", "reference", 0.20, 0.20), _rec("xgboost", "reference", 0.22, 0.21)]
    assert _verdict(refs + [_rec("gru", "sequence", 0.30, 0.29)])["label"] == "sequence_model_better"
    assert _verdict(refs + [_rec("gru", "sequence", 0.30, 0.215)])["label"] == "no_clear_difference"     # test gain too small
    assert _verdict(refs + [_rec("gru", "sequence", 0.10, 0.09)])["label"] == "sequence_model_worse"
    v = _verdict(refs + [_rec("gru", "sequence", 0.23, 0.22), _rec("lstm", "sequence", 0.25, 0.20)])
    assert v["best_sequence_model"] == "lstm" and v["best_reference_model"] == "xgboost" and v["label"] == "no_clear_difference"


def test_seed_check_is_informational_deterministic_and_adds_a_report_section(world):
    from src.modeling.seed_check import run_seed_check
    client = world["client"]
    before = {n: [r.info.run_id for r in rs] for n, rs in runs_by_name(client).items()}
    store = SplitStore(world["processed"])
    r = run_seed_check(seeds=(11, 12), processed_dir=world["processed"], reports_dir=world["cfg"].reports_dir,
                       tracking_dir=world["cfg"].tracking_dir, model_params=PARAMS, store=store,
                       failures=world["failures"], determinism_samples=300)
    assert [(x["kind"], x["seed"]) for x in r["runs"]] == [("gru", 11), ("lstm", 11), ("gru", 12), ("lstm", 12)]
    assert r["determinism"]["identical_scores"] is True
    assert store.access_log == ["train", "val", "test"]                  # test read after every fit and threshold
    for x in r["runs"]:
        assert x["val"]["n"] == world["result"]["rows"]["val_scored"] and x["test"]["n"] == world["result"]["rows"]["test_scored"]
        assert 0 <= x["val"]["pr_auc"] <= 1 and 0 <= x["test"]["pr_auc"] <= 1 and x["events_test"]["events_eligible"] > 0
    for kind, agg in r["summary"].items():
        assert agg["n_runs"] == 3                                        # two extra seeds plus the main run
        assert agg["val_pr_auc_min"] <= agg["val_pr_auc_max"] and 0 <= agg["runs_above_best_reference_test"] <= 3
    assert (world["cfg"].reports_dir / "sequence_seed_check.json").is_file()
    md = (world["cfg"].reports_dir / "sequence_model_comparison.md").read_text()
    assert "Seed sensitivity" in md and "Real-data determinism check" in md and "Training noise" in md
    after = {n: [r.info.run_id for r in rs] for n, rs in runs_by_name(client).items()}
    assert after == before                                               # no new MLflow runs were created
    assert not (world["cfg"].models_dir / "sequence_gru_sensor_only_seed11").exists()


def test_seed_check_needs_the_main_report(tmp_path):
    from src.modeling.seed_check import run_seed_check
    with pytest.raises(FileNotFoundError, match="train_sequence.py"):
        run_seed_check(reports_dir=tmp_path)


def test_rebuilding_the_seed_summary_needs_no_training_and_matches_the_stored_runs(world):
    from src.modeling.seed_check import rebuild_seed_summary, summarize_seed_runs
    reports = world["cfg"].reports_dir
    seeds = rebuild_seed_summary(reports)
    main = json.loads((reports / "sequence_model_comparison.json").read_text())
    assert seeds["summary"] == summarize_seed_runs(seeds["runs"], main, seeds["kinds"])
    for kind, agg in seeds["summary"].items():
        detected = [r["events_test"]["events_detected"] for r in seeds["runs"] if r["kind"] == kind]
        main_det = next(r for r in main["records"] if r["model"] == kind and r["origin"] == "sequence")["events"]["test"]["events_detected"]
        assert agg["test_events_detected_min"] == min(detected + [main_det]) and agg["test_events_detected_max"] == max(detected + [main_det])
    assert "Non-sequence models detected on test" in (reports / "sequence_model_comparison.md").read_text()
