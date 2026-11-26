"""Train GRU and LSTM sequence models (sensor-only features) and compare them with the saved
sensor-only Logistic Regression, XGBoost and LightGBM models.

Order of operations (checked by tests):
 1. Load TRAIN and VALIDATION only; load the three reference models read-only and reject them
    if their recorded data hashes differ from the current processed files.
 2. Fit each sequence model on TRAIN windows; early stopping uses VALIDATION PR-AUC.
 3. Choose each model's threshold on VALIDATION only (max F1), and log train/validation row
    metrics and validation event metrics.
 4. Rank all five sensor-only models by VALIDATION PR-AUC (ties: F1).
 5. Only then load TEST, score every model once on the same rows, and log test metrics.
 6. Write reports/sequence_model_comparison.{json,md}.

All five models are scored on exactly the same rows: the rows that have a complete
seq_len-hour history inside their own partition (the first seq_len - 1 rows of each machine's
partition are not scoreable by a sequence model). The reference models are re-scored on that
subset with their own saved thresholds, so the table compares like with like.

Experiment naming: experiment axlero-p2-predictive-maintenance (shared), run names
sequence__<gru|lstm>__sensor_only, plus sequence__summary__all. If a finished run with the
same name and configuration hash exists it is resumed instead of duplicated.
"""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass, field
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch

from . import tracking
from .baselines import load_model
from .data import SENSOR_ONLY_FEATURES, PROCESSED_DIR, SplitData, SplitStore, read_manifest
from .events import check_events_match_labels, evaluate_events, failure_events, flat_event_metrics
from .metrics import compute_metrics, select_threshold_max_f1
from .sequence_models import KINDS, SequenceClassifier
from .sequences import eligible_mask
from .train import THRESHOLD_POLICY_TUNED, _cm_json, select_best
from .train_advanced import RAW_DIR, StaleBaselineError, load_failure_log

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURE_SET = "sensor_only"
SELECTION_CRITERION = "val_pr_auc (ties: val_f1)"
REFERENCES = {                       # model key -> (saved directory, run name used in earlier reports)
    "logreg": ("baseline_logreg_sensor_only", "baseline__logreg__sensor_only"),
    "xgboost": ("advanced_xgboost_sensor_only", "advanced__xgboost__sensor_only"),
    "lightgbm": ("advanced_lightgbm_sensor_only", "advanced__lightgbm__sensor_only"),
}
IMPROVEMENT_MARGIN = 0.01            # PR-AUC gap on BOTH validation and test before calling a difference "clear"


@dataclass
class SequenceConfig:
    processed_dir: Path = PROCESSED_DIR
    models_dir: Path = PROJECT_ROOT / "models"
    reports_dir: Path = PROJECT_ROOT / "reports"
    tracking_dir: Path = tracking.TRACKING_DIR
    raw_dir: Path = RAW_DIR
    seed: int = 42
    verify_hash: bool = True
    check_event_labels: bool = True
    kinds: tuple = KINDS
    model_params: dict = field(default_factory=dict)       # per-kind overrides, e.g. {"gru": {"hidden": 32}}


def load_reference(models_dir: Path, dirname: str, manifest: dict):
    directory = Path(models_dir) / dirname
    if not (directory / "model.joblib").is_file():
        raise FileNotFoundError(f"{directory} not found; run scripts/train_baselines.py and scripts/train_advanced.py first")
    config = json.loads((directory / "model_config.json").read_text())
    if config.get("data_sha256") != manifest["file_sha256"]:
        raise StaleBaselineError(f"{dirname} was trained on different data than the current processed files; "
                                 f"rerun the baseline and advanced training")
    return load_model(directory), directory


def config_hash(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def start_or_resume(run_name: str, cfg_hash: str):
    """Resume the newest finished run with this name and configuration hash, else start a new run."""
    client = mlflow.tracking.MlflowClient()
    exp = mlflow.get_experiment_by_name(tracking.EXPERIMENT_NAME)
    found = client.search_runs([exp.experiment_id], max_results=1, order_by=["attributes.start_time DESC"],
                               filter_string=f"tags.mlflow.runName = '{run_name}' and tags.config_hash = '{cfg_hash}' "
                                             f"and attributes.status = 'FINISHED'")
    return mlflow.start_run(run_id=found[0].info.run_id) if found else mlflow.start_run(run_name=run_name)


def log_params_safe(params: dict) -> None:
    """Log params; when resuming a run, a parameter whose value changed is kept as first logged and noted in a tag."""
    conflicts = []
    for k, v in params.items():
        try:
            mlflow.log_param(k, v)
        except mlflow.exceptions.MlflowException:
            conflicts.append(k)
    if conflicts:
        mlflow.set_tag("param_conflicts_on_resume", ",".join(conflicts))


def _subset(split: SplitData, mask: np.ndarray):
    return split.y[mask], split.meta[mask].reset_index(drop=True)


def _record(run_name, kind, origin, description, threshold, hp, m_train, m_val, ev_val, model_dir, run_id=None,
            seconds=None) -> dict:
    return {"run_name": run_name, "run_id": run_id, "model": kind, "feature_set": FEATURE_SET, "origin": origin,
            "description": description, "threshold": float(threshold), "threshold_policy": THRESHOLD_POLICY_TUNED,
            "train_seconds": seconds, "hyperparameters": hp, "train": m_train, "val": m_val, "test": None,
            "events": {"val": ev_val, "test": None}, "model_dir": str(model_dir), "selected": False,
            "selected_in_group": False}


def run_sequence(cfg: SequenceConfig | None = None, store: SplitStore | None = None,
                 failures: pd.DataFrame | None = None) -> dict:
    cfg = cfg or SequenceConfig()
    cfg.models_dir, cfg.reports_dir = Path(cfg.models_dir), Path(cfg.reports_dir)
    manifest = read_manifest(Path(cfg.processed_dir))
    store = store or SplitStore(cfg.processed_dir, cfg.verify_hash)
    commit = tracking.git_commit()
    refs = {k: load_reference(cfg.models_dir, d, manifest) for k, (d, _) in REFERENCES.items()}

    train, val = store.get("train"), store.get("val")                 # the test split is NOT touched yet
    machine_ids = sorted(set(train.meta["machineID"]) | set(val.meta["machineID"]))
    events = failure_events(failures if failures is not None else load_failure_log(machine_ids, cfg.raw_dir))
    if cfg.check_event_labels:
        bad = check_events_match_labels(val.meta, val.y, events)
        if bad:
            raise ValueError(f"the failure log disagrees with the processed validation labels on {bad} rows")
    tracking.configure(cfg.tracking_dir)

    records: list[dict] = []
    models: dict[str, object] = {}
    for kind in cfg.kinds:
        model = SequenceClassifier(kind, SENSOR_ONLY_FEATURES, seed=cfg.seed, **cfg.model_params.get(kind, {}))
        name = tracking.run_name("sequence", kind, FEATURE_SET)
        model_dir = cfg.models_dir / f"sequence_{kind}_{FEATURE_SET}"
        model.fit(train, val, checkpoint_dir=model_dir)
        v_scores, v_mask = model.predict_scores(val)
        y_v, meta_v = _subset(val, v_mask)
        threshold, _ = select_threshold_max_f1(y_v, v_scores)         # validation labels only
        model.set_threshold(threshold)
        t_scores, t_mask = model.predict_scores(train)
        m_train = compute_metrics(train.y[t_mask], t_scores, threshold)
        m_val = compute_metrics(y_v, v_scores, threshold)
        ev_val = evaluate_events(meta_v, v_scores, threshold, events)

        hashes = {"train": train.sha256, "val": val.sha256}
        cfg_hash = config_hash({"kind": kind, "hp": model.hp, "features": model.feature_names_, "hashes": hashes,
                                "data": manifest["file_sha256"], "seed": cfg.seed})
        model.save(model_dir, {"run_name": name, "feature_set": FEATURE_SET, "threshold_policy": THRESHOLD_POLICY_TUNED,
                               "seed": cfg.seed, "target": manifest["target"], "data_sha256": manifest["file_sha256"],
                               "scope": manifest["scope"], "trained_on": "train windows; early stopping on validation",
                               "config_hash": cfg_hash, "train_seconds": model.train_seconds_,
                               "versions": {"python": platform.python_version(), "numpy": np.__version__,
                                            "torch": torch.__version__, "mlflow": mlflow.__version__}})
        with start_or_resume(name, cfg_hash) as run:
            mlflow.set_tags({"project": tracking.PROJECT_TAG, "stage": "sequence", "model": kind,
                             "feature_set": FEATURE_SET, "target": tracking.TARGET_TAG, "config_hash": cfg_hash,
                             "dataset_scope": "dev_subset_100_machines", "git_commit": commit, "role": "main_comparison"})
            log_params_safe({"model": kind, "model_description": model.describe(), "feature_set": FEATURE_SET,
                               "n_features": len(model.feature_names_), "seq_len": model.seq_len, "seed": cfg.seed,
                               "decision_threshold": threshold, "threshold_policy": THRESHOLD_POLICY_TUNED,
                               "train_windows": int(t_mask.sum()), "val_windows": int(v_mask.sum()),
                               "train_prevalence": float(train.y[t_mask].mean()),
                               "train_sha256": train.sha256, "val_sha256": val.sha256,
                               **{f"hp_{k}": v for k, v in model.get_config().items()
                                  if k not in ("model", "best_val_pr_auc")}})
            mlflow.log_metrics({**tracking.flat_metrics("train", m_train), **tracking.flat_metrics("val", m_val),
                                **flat_event_metrics("val", ev_val), "train_seconds": model.train_seconds_,
                                "best_epoch": float(model.best_epoch_), "epochs_run": float(len(model.history_))})
            for h in model.history_:
                mlflow.log_metrics({"epoch_train_loss": h["train_loss"], "epoch_val_pr_auc": h["val_pr_auc"]}, step=h["epoch"])
            mlflow.log_dict(_cm_json(m_train), "confusion_matrix_train.json")
            mlflow.log_dict(_cm_json(m_val), "confusion_matrix_val.json")
            mlflow.log_dict(ev_val, "event_metrics_val.json")
            mlflow.log_dict(model.history_, "training_history.json")
            mlflow.log_artifacts(str(model_dir), artifact_path="model")
            run_id = run.info.run_id
        models[name] = model
        records.append(_record(name, kind, "sequence", model.describe(), threshold, model.get_config(), m_train, m_val,
                               ev_val, model_dir, run_id, model.train_seconds_))

    seq_lens = {r["hyperparameters"]["seq_len"] for r in records}
    if len(seq_lens) != 1:
        raise ValueError(f"all sequence models must share one sequence length to be compared, got {sorted(seq_lens)}")
    seq_len = seq_lens.pop()
    seq_mask_val = eligible_mask(val.meta, seq_len)
    y_v, meta_v = _subset(val, seq_mask_val)
    for key, (model, directory) in refs.items():
        name = REFERENCES[key][1]
        scores = model.predict_scores(val.X)[seq_mask_val]
        thr = float(model.threshold_)
        ev = evaluate_events(meta_v, scores, thr, events)
        records.append(_record(name, key, "reference", model.describe(), thr, model.get_config(), None,
                               compute_metrics(y_v, scores, thr), ev, directory))
        models[name] = model

    best_seq = select_best([r for r in records if r["origin"] == "sequence"])
    best_seq["selected_in_group"] = True
    best = select_best(records)                                        # validation PR-AUC across all five
    best["selected"] = True

    test = store.get("test")                                           # first and only access to the test split
    if cfg.check_event_labels:
        bad = check_events_match_labels(test.meta, test.y, events)
        if bad:
            raise ValueError(f"the failure log disagrees with the processed test labels on {bad} rows")
    mask_test = eligible_mask(test.meta, seq_len)
    y_t, meta_t = _subset(test, mask_test)
    for r in records:
        model = models[r["run_name"]]
        scores = model.predict_scores(test)[0] if r["origin"] == "sequence" else model.predict_scores(test.X)[mask_test]
        r["test"] = compute_metrics(y_t, scores, r["threshold"])
        r["events"]["test"] = evaluate_events(meta_t, scores, r["threshold"], events)
        if r["origin"] == "sequence":
            with mlflow.start_run(run_id=r["run_id"]):
                mlflow.log_metrics({**tracking.flat_metrics("test", r["test"]),
                                    **flat_event_metrics("test", r["events"]["test"])})
                mlflow.log_dict(_cm_json(r["test"]), "confusion_matrix_test.json")
                mlflow.log_dict(r["events"]["test"], "event_metrics_test.json")
                log_params_safe({"test_sha256": test.sha256})
                mlflow.set_tags({"selected_overall": str(r["selected"]).lower(),
                                 "selected_among_sequence": str(r["selected_in_group"]).lower()})

    result = {"selection": {"criterion": SELECTION_CRITERION, "selected_run": best["run_name"],
                            "selected_sequence_model": best_seq["run_name"], "selected_origin": best["origin"]},
              "scope": manifest["scope"], "target": manifest["target"], "seq_len": seq_len, "feature_set": FEATURE_SET,
              "n_features": len(SENSOR_ONLY_FEATURES),
              "rows": {"val_all": len(val), "val_scored": int(seq_mask_val.sum()),
                       "test_all": len(test), "test_scored": int(mask_test.sum()),
                       "train_all": len(train), "train_scored": records[0]["train"]["n"]},
              "records": records, "test_access_order": store.access_log}
    verdict = _verdict(records)
    result["verdict"] = verdict
    _write_reports(result, cfg.reports_dir)
    with start_or_resume(tracking.run_name("sequence", "summary", "all"), "summary"):
        mlflow.set_tags({"project": tracking.PROJECT_TAG, "stage": "sequence", "role": "summary", "config_hash": "summary",
                         "selected_run": best["run_name"], "git_commit": commit, "verdict": verdict["label"]})
        mlflow.log_artifact(str(cfg.reports_dir / "sequence_model_comparison.json"))
        mlflow.log_artifact(str(cfg.reports_dir / "sequence_model_comparison.md"))
    return result


# --------------------------------------------------------------------------- verdict and reporting
def _verdict(records: list[dict]) -> dict:
    """Do sequence models clearly beat the best reference model on validation AND test PR-AUC?"""
    seq = max((r for r in records if r["origin"] == "sequence"), key=lambda r: (r["val"]["pr_auc"], r["val"]["f1"]))
    ref = max((r for r in records if r["origin"] == "reference"), key=lambda r: (r["val"]["pr_auc"], r["val"]["f1"]))
    dv = seq["val"]["pr_auc"] - ref["val"]["pr_auc"]
    dt = seq["test"]["pr_auc"] - ref["test"]["pr_auc"]
    if dv >= IMPROVEMENT_MARGIN and dt >= IMPROVEMENT_MARGIN:
        label = "sequence_model_better"
    elif dv <= -IMPROVEMENT_MARGIN and dt <= -IMPROVEMENT_MARGIN:
        label = "sequence_model_worse"
    else:
        label = "no_clear_difference"
    return {"label": label, "best_sequence_model": seq["run_name"], "best_reference_model": ref["run_name"],
            "val_pr_auc_difference": dv, "test_pr_auc_difference": dt, "margin": IMPROVEMENT_MARGIN,
            "test_event_recall_difference": seq["events"]["test"]["event_recall"] - ref["events"]["test"]["event_recall"]}


_ROW = (("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("fpr", "FPR"),
        ("pr_auc", "PR-AUC"))
_EVENT = (("events_eligible", "Events"), ("events_detected", "Detected"), ("events_missed", "Missed"),
          ("event_recall", "Event recall"), ("lead_time_median_h", "Median lead (h)"), ("alert_episodes", "Alert episodes"),
          ("false_alert_episodes", "False episodes"), ("false_alert_episodes_per_machine_week", "False episodes / machine-week"))


def _num(v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:,}" if isinstance(v, int) else f"{v:.4f}"


def _order(records):
    rank = {"logreg": 0, "xgboost": 1, "lightgbm": 2, "gru": 3, "lstm": 4}
    return sorted(records, key=lambda r: rank[r["model"]])


def _row_table(records, split):
    lines = ["| Model | Type | Threshold | " + " | ".join(n for _, n in _ROW) + " | TP | FP | FN | TN |",
             "|" + "---|" * (len(_ROW) + 7)]
    for r in _order(records):
        m = r[split]
        lines.append(f"| {r['model']} | {r['origin']} | {m['threshold']:.6g} | " + " | ".join(f"{m[k]:.4f}" for k, _ in _ROW)
                     + f" | {m['tp']:,} | {m['fp']:,} | {m['fn']:,} | {m['tn']:,} |")
    return lines


def _event_table(records, split):
    lines = ["| Model | Type | " + " | ".join(n for _, n in _EVENT) + " |", "|" + "---|" * (len(_EVENT) + 2)]
    for r in _order(records):
        e = r["events"][split]
        lines.append(f"| {r['model']} | {r['origin']} | " + " | ".join(_num(e[k]) for k, _ in _EVENT) + " |")
    return lines


def _seed_section(seeds: dict, result: dict) -> list[str]:
    """Report section from reports/sequence_seed_check.json (written by scripts/check_sequence_seeds.py)."""
    refs = [r for r in result["records"] if r["origin"] == "reference"]
    ref_val = max(r["val"]["pr_auc"] for r in refs)
    ref_test = max(r["test"]["pr_auc"] for r in refs)
    main_seed = result["records"][0]["hyperparameters"]["seed"]
    det = "identical scores" if seeds["determinism"]["identical_scores"] else "scores DIFFER"
    L = ["### Seed sensitivity (extra training runs; informational, nothing here was used for selection)", "",
         f"Same configuration and data, seeds {seeds['seeds']} in addition to the reported run (seed {main_seed}). "
         f"Real-data determinism check (same seed, trained twice): {det}. "
         f"Best non-sequence PR-AUC for reference: validation {ref_val:.4f}, test {ref_test:.4f}.", "",
         "| Model | Seed | Best epoch | Val PR-AUC | Test PR-AUC | Test F1 | Test FPR | Test events detected |",
         "|---|---|---|---|---|---|---|---|"]
    for r in seeds["runs"]:
        ev = r["events_test"]
        L.append(f"| {r['kind']} | {r['seed']} | {r['best_epoch']} | {r['val']['pr_auc']:.4f} | {r['test']['pr_auc']:.4f} | "
                 f"{r['test']['f1']:.4f} | {r['test']['fpr']:.4f} | {ev['events_detected']}/{ev['events_eligible']} |")
    L += [""]
    for kind, agg in seeds["summary"].items():
        L.append(f"- {kind} over {agg['n_runs']} runs (main seed included): validation PR-AUC {agg['val_pr_auc_min']:.4f} to "
                 f"{agg['val_pr_auc_max']:.4f}, test PR-AUC {agg['test_pr_auc_min']:.4f} to {agg['test_pr_auc_max']:.4f}; test PR-AUC "
                 f"above the best non-sequence model's in {agg['runs_above_best_reference_test']} of {agg['n_runs']} runs; test failure "
                 f"events detected (of {agg['test_events_eligible']}) ranged from {agg['test_events_detected_min']} to "
                 f"{agg['test_events_detected_max']}.")
    ref_events = ", ".join(f"{r['model']} {r['events']['test']['events_detected']}" for r in _order(refs))
    L += ["", f"Non-sequence models detected on test: {ref_events} (of {refs[0]['events']['test']['events_eligible']}). "
          "Event detection at a validation-chosen threshold moves a lot between seeds even when PR-AUC does not, so a "
          "single run's event recall should not be read as a stable advantage or disadvantage.", ""]
    return L


def _write_reports(result: dict, reports_dir: Path) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "sequence_model_comparison.json").write_text(json.dumps(result, indent=2, default=str))
    recs, v, rows, sel = result["records"], result["verdict"], result["rows"], result["selection"]
    seq = [r for r in recs if r["origin"] == "sequence"]
    L = ["# Sequence models (GRU, LSTM) against sensor-only baselines", "",
         "Generated by `scripts/train_sequence.py`; every number was computed in that run.",
         f"Scope: {result['scope']}. Target (provisional): {result['target']}.", "",
         "**Primary experiment: sensor-only.** Inputs are the 68 sensor-derived features per hour (no error counts, no "
         "maintenance history, no static attributes, nothing derived from failures). The full 83-feature set is not "
         "used: the audit in `reports/advanced_comparison.md` shows the error log is aligned exactly 24 hours before "
         "failures, so full-feature scores (e.g. PR-AUC 0.995) reflect that artefact and are not sensor-based skill.", "",
         "**Caveats.** Simulated data; 100-machine development subset; one training run per model (one seed); "
         "no hyper-parameter tuning; results must not be presented as validated performance on real machinery. "
         "No numerical false-positive-rate target has been approved, so thresholds maximise F1 on validation.", "",
         "## Windows and sequence length", "",
         f"- Each prediction at hour t sees the previous {result['seq_len']} consecutive hourly rows (t-{result['seq_len'] - 1}h ... t) "
         f"of the same machine, {result['n_features']} features per row; the label is the existing y(t) = failure in (t, t+24h].",
         "- Sampling interval verified from the data: every step is exactly 1 hour, every machine has one unbroken run per "
         "partition. Windows never cross a machine, a time gap or a partition boundary; each split is windowed on its own.",
         f"- Sequence length {result['seq_len']} was chosen a priori, not tuned: it is one day of hourly steps, equal to the "
         "prediction horizon, and each step's features already summarise up to 24 h of rolling statistics, so a window "
         "carries about two days of context. Other lengths were not evaluated.",
         f"- Rows scored by every model below: validation {rows['val_scored']:,} of {rows['val_all']:,}, test "
         f"{rows['test_scored']:,} of {rows['test_all']:,} (the first {result['seq_len'] - 1} rows of each machine's partition "
         "lack a full window). The reference models were re-scored on exactly these rows with their saved thresholds, "
         "so numbers differ slightly from the earlier reports, which used all rows.", "",
         "## Models", ""]
    for r in seq:
        hp = {k: x for k, x in r["hyperparameters"].items() if k != "model"}
        L.append(f"- **{r['run_name']}**: {r['description']}. Threshold {r['threshold']:.6g} ({r['threshold_policy']}); "
                 f"trained {r['train_seconds']:.0f}s. Configuration: `{json.dumps(hp, default=str)}`")
    L += ["", "Training: BCE-with-logits with `pos_weight` = negatives / positives of the training windows; scaler fitted on "
          "training rows only; an epoch is a fresh seeded random sample of training windows; early stopping on "
          "validation PR-AUC (best weights restored); CPU, fixed seed and threads. Validation labels therefore choose "
          "the stopping epoch, the threshold and the ranking; test labels are never used.", "",
          f"## Selection (validation only; {sel['criterion']})", "",
          f"- Best of the five sensor-only models: **{sel['selected_run']}** ({sel['selected_origin']}).",
          f"- Best sequence model: **{sel['selected_sequence_model']}**.", "",
          "## Row-level results (hourly rows treated as independent; they are not)", "", "### Validation", ""]
    L += _row_table(recs, "val") + ["", "### Test (scored once, after selection)", ""] + _row_table(recs, "test")
    L += ["", "## Event-level results", "",
          "Same definitions as `src/modeling/events.py`: an event is a distinct (machine, failure time); eligible events have "
          "their full 24-hour warning window among the scored rows; an alert episode is a group of one machine's alerts at "
          "most 24 hours apart; a false episode has no failure within 24 hours after any of its alerts.", "",
          "### Validation", ""] + _event_table(recs, "val") + ["", "### Test", ""] + _event_table(recs, "test")
    L += ["", "## Do sequence models improve sensor-based failure prediction?", ""]
    best_seq, best_ref = v["best_sequence_model"], v["best_reference_model"]
    bs = next(r for r in recs if r["run_name"] == best_seq)
    stat = (f"Best sequence model by validation PR-AUC ({best_seq}) against the best reference by validation PR-AUC "
            f"({best_ref}): validation PR-AUC difference {v['val_pr_auc_difference']:+.4f}, test PR-AUC difference "
            f"{v['test_pr_auc_difference']:+.4f}, test event-recall difference {_num(v['test_event_recall_difference'])}. "
            f"A PR-AUC gap of at least {v['margin']} on both splits is the pre-set condition for calling a difference "
            "clear; it is a heuristic noise guard, not a significance test.")
    text = {"sequence_model_better": "By the pre-set rule the best sequence model is ahead of every non-sequence model. "
                                     "Read this as a modest gain on one seed, not as an established advantage (see the "
                                     "noise and seed evidence below).",
            "sequence_model_worse": "By the pre-set rule the best sequence model is behind the best non-sequence model.",
            "no_clear_difference": "No clear difference: the sequence models do not demonstrably improve on the best "
                                   "non-sequence sensor-only model."}[v["label"]]
    e = bs["events"]["test"]
    L += [f"**{text}**", "", stat, "",
          f"In absolute terms the task stays hard for every model. {best_seq} on test: precision {bs['test']['precision']:.3f}, "
          f"recall {bs['test']['recall']:.3f}, F1 {bs['test']['f1']:.3f}, false-positive rate {bs['test']['fpr']:.3f}; "
          f"{e['events_detected']} of {e['events_eligible']} failure events detected, with "
          f"{e['false_alert_episodes_per_machine_week']:.2f} false alert episodes per machine-week.", "",
          "### Differences against each reference model (sequence minus reference)", "",
          "| Sequence model | Reference | Val PR-AUC diff | Test PR-AUC diff | Test events detected diff |",
          "|---|---|---|---|---|"]
    for sq in seq:
        for rf in _order([r for r in recs if r["origin"] == "reference"]):
            L.append(f"| {sq['model']} | {rf['model']} | {sq['val']['pr_auc'] - rf['val']['pr_auc']:+.4f} | "
                     f"{sq['test']['pr_auc'] - rf['test']['pr_auc']:+.4f} | "
                     f"{sq['events']['test']['events_detected'] - rf['events']['test']['events_detected']:+d} |")
    ref_best_test = max((r for r in recs if r["origin"] == "reference"), key=lambda r: r["test"]["pr_auc"])
    L += ["", f"The best reference by validation ({best_ref}) is not the best by test ({ref_best_test['run_name']}); the "
          "ordering among the non-sequence models is itself unstable at this sample size.", "",
          "### Training noise", ""]
    for r in seq:
        aps = [h["val_pr_auc"] for h in json.loads(Path(r["model_dir"], "model_config.json").read_text())["history"]]
        L.append(f"- {r['run_name']}: validation PR-AUC across {len(aps)} epochs ranged from {min(aps):.3f} to {max(aps):.3f} "
                 f"(best epoch {r['hyperparameters']['best_epoch']}). The checkpoint with the highest validation value is kept, "
                 "which selects partly on noise.")
    L += ["", "Differences between models that are no larger than this epoch-to-epoch swing cannot be called real "
          "from one run.", ""]
    seed_file = reports_dir / "sequence_seed_check.json"
    if seed_file.is_file():
        L += _seed_section(json.loads(seed_file.read_text()), result)
    L += ["Interpretation limits: one training run per model in the main table, no tuning, 100 machines, about 100 failure "
          "events per split (one event moves event recall by a percentage point), simulated data. A model that only "
          "matches the baselines is not evidence that sequence modelling cannot help on real data, and a small gain would "
          "not be evidence that it does.", "", "## Training history", ""]
    for r in seq:
        h = r["hyperparameters"]
        L.append(f"- {r['run_name']}: {h['epochs_run']} epochs run, best epoch {h['best_epoch']} "
                 f"(validation PR-AUC {h['best_val_pr_auc']:.4f}), stopped early: {h['stopped_early']}.")
    L.append("")
    (reports_dir / "sequence_model_comparison.md").write_text("\n".join(L))
