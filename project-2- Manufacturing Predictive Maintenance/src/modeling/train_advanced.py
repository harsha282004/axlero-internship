"""Train and compare XGBoost and LightGBM against the Logistic Regression baseline.

Order of operations (checked by tests):
 1. Load TRAIN and VALIDATION only. The saved logistic baselines are loaded read-only
    (their existing MLflow runs are never modified) and rejected if their recorded data
    hashes differ from the current processed files.
 2. Fit each boosted model on TRAIN only; choose its threshold on VALIDATION only (max F1).
 3. Log train/validation row metrics and validation event metrics to MLflow.
 4. Rank by VALIDATION PR-AUC (ties: F1) inside each feature group; the full-feature group
    decides the overall selection.
 5. Only then load TEST; score every model once; log test row and event metrics.
 6. Write reports/advanced_comparison.{json,md}.
"""
from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_curve

from . import tracking
from .baselines import load_model, save_model
from .boosted import MODEL_CLASSES
from .data import FEATURE_SETS, PROCESSED_DIR, SplitStore, read_manifest
from .events import (check_events_match_labels, error_timing_audit, evaluate_events, failure_events,
                     flat_event_metrics)
from .metrics import compute_metrics, select_threshold_max_f1
from .train import THRESHOLD_POLICY_TUNED, _cm_json, select_best

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SELECTION_CRITERION = "val_pr_auc (ties: val_f1)"
FEATURE_GROUPS = ("all", "sensor_only")
MODEL_ORDER = ("xgboost", "lightgbm")
FPR_ILLUSTRATIONS = (0.001, 0.005, 0.01, 0.02, 0.05)     # illustrative only; NOT approved targets


@dataclass
class AdvancedConfig:
    processed_dir: Path = PROCESSED_DIR
    models_dir: Path = PROJECT_ROOT / "models"
    reports_dir: Path = PROJECT_ROOT / "reports"
    tracking_dir: Path = tracking.TRACKING_DIR
    raw_dir: Path = RAW_DIR
    seed: int = 42
    verify_hash: bool = True
    check_event_labels: bool = True        # confirm the failure log reproduces the processed labels
    params: dict = field(default_factory=lambda: {"xgboost": {}, "lightgbm": {}})


class StaleBaselineError(ValueError):
    """The saved baseline model was trained on different data than the current processed files."""


def load_failure_log(machine_ids, raw_dir: Path | str = RAW_DIR) -> pd.DataFrame:
    """Failure records of the given machines from the raw log, validated like the pipeline does."""
    from ..dataset import COMPONENTS, clean_events, clean_machines
    raw_dir = Path(raw_dir)
    for name in ("failures.csv.gz", "machines.csv.gz"):
        if not (raw_dir / name).is_file():
            raise FileNotFoundError(f"{raw_dir / name} not found; event-level evaluation needs the raw failure log "
                                    f"(run scripts/download_dataset.py)")
    ids = sorted(int(i) for i in machine_ids)
    machines = clean_machines(pd.read_csv(raw_dir / "machines.csv.gz"))
    machines = machines[machines["machineID"].isin(ids)].reset_index(drop=True)
    failures = pd.read_csv(raw_dir / "failures.csv.gz")
    failures = failures[failures["machineID"].isin(ids)]
    return clean_events(failures, "failures", "failure", COMPONENTS, machines)


def load_error_log(machine_ids, raw_dir: Path | str = RAW_DIR) -> pd.DataFrame | None:
    """Error records of the given machines (for the timing audit), or None if the raw file is absent."""
    path = Path(raw_dir) / "errors.csv.gz"
    if not path.is_file():
        return None
    df = pd.read_csv(path, parse_dates=["datetime"])
    return df[df["machineID"].isin(list(machine_ids))]


def load_reference_baseline(models_dir: Path, feature_set: str, manifest: dict):
    """Saved logistic baseline for this feature set, after checking it matches the current data."""
    directory = Path(models_dir) / f"baseline_logreg_{feature_set}"
    if not (directory / "model.joblib").is_file():
        raise FileNotFoundError(f"{directory} not found; run scripts/train_baselines.py first")
    config = json.loads((directory / "model_config.json").read_text())
    if config.get("data_sha256") != manifest["file_sha256"]:
        raise StaleBaselineError(f"{directory.name} was trained on different data than the current processed "
                                 f"files; rerun scripts/train_baselines.py")
    return load_model(directory), directory


def operating_points(y_val, scores_val, fpr_targets=FPR_ILLUSTRATIONS) -> list[dict]:
    """For each illustrative FPR level, the lowest VALIDATION threshold whose validation FPR is within it."""
    fpr, _, thr = roc_curve(np.asarray(y_val).astype(int), np.asarray(scores_val, dtype="float64"))
    points = []
    for target in fpr_targets:
        idx = int(np.flatnonzero(fpr <= target)[-1])
        if np.isfinite(thr[idx]):
            points.append({"validation_fpr_limit": target, "threshold": float(thr[idx])})
    return points


def _fit_one(feature_set: str, kind: str, cfg: AdvancedConfig, train, val, manifest, events, commit) -> dict:
    model = MODEL_CLASSES[kind](FEATURE_SETS[feature_set], seed=cfg.seed, **cfg.params.get(kind, {}))
    t0 = time.perf_counter()
    model.fit(train.X, train.y)
    train_seconds = time.perf_counter() - t0
    val_scores = model.predict_scores(val.X)
    threshold, _ = select_threshold_max_f1(val.y, val_scores)         # validation labels only
    model.set_threshold(threshold)
    name = tracking.run_name("advanced", kind, feature_set)
    m_train = compute_metrics(train.y, model.predict_scores(train.X), threshold)
    m_val = compute_metrics(val.y, val_scores, threshold)
    ev_val = evaluate_events(val.meta, val_scores, threshold, events)

    model_dir = Path(cfg.models_dir) / f"advanced_{kind}_{feature_set}"
    save_model(model, model_dir, {
        "run_name": name, "feature_set": feature_set, "threshold_policy": THRESHOLD_POLICY_TUNED, "seed": cfg.seed,
        "target": manifest["target"], "data_sha256": manifest["file_sha256"], "scope": manifest["scope"],
        "trained_on": "train split only", "train_seconds": train_seconds,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                     "mlflow": mlflow.__version__, "xgboost": _version("xgboost"), "lightgbm": _version("lightgbm")}})
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"project": tracking.PROJECT_TAG, "stage": "advanced", "model": kind,
                         "feature_set": feature_set, "target": tracking.TARGET_TAG,
                         "dataset_scope": "dev_subset_100_machines", "git_commit": commit,
                         "role": "main_comparison" if feature_set == "all" else "ablation"})
        mlflow.log_params({"model": kind, "model_description": model.describe(), "feature_set": feature_set,
                           "n_features": len(model.feature_names_), "seed": cfg.seed,
                           "decision_threshold": threshold, "threshold_policy": THRESHOLD_POLICY_TUNED,
                           "train_rows": len(train), "val_rows": len(val), "train_prevalence": float(train.y.mean()),
                           "train_sha256": train.sha256, "val_sha256": val.sha256,
                           **{f"hp_{k}": v for k, v in model.get_config().items()
                              if k not in ("model", "top_features_by_gain")}})
        mlflow.log_metrics({**tracking.flat_metrics("train", m_train), **tracking.flat_metrics("val", m_val),
                            **flat_event_metrics("val", ev_val), "train_seconds": train_seconds})
        mlflow.log_dict(_cm_json(m_train), "confusion_matrix_train.json")
        mlflow.log_dict(_cm_json(m_val), "confusion_matrix_val.json")
        mlflow.log_dict(ev_val, "event_metrics_val.json")
        mlflow.log_dict(model.top_features(25), "feature_importance_top25.json")
        mlflow.log_artifacts(str(model_dir), artifact_path="model")
        run_id = run.info.run_id
    return {"run_name": name, "run_id": run_id, "model": kind, "feature_set": feature_set, "origin": "advanced",
            "description": model.describe(), "threshold": float(threshold), "threshold_policy": THRESHOLD_POLICY_TUNED,
            "train_seconds": train_seconds, "hyperparameters": model.get_config(), "train": m_train, "val": m_val,
            "test": None, "events": {"val": ev_val, "test": None}, "model_dir": str(model_dir), "selected": False,
            "selected_in_group": False, "_model": model}


def _version(pkg: str) -> str:
    import importlib
    return getattr(importlib.import_module(pkg), "__version__", "unknown")


def run_advanced(cfg: AdvancedConfig | None = None, store: SplitStore | None = None,
                 failures: pd.DataFrame | None = None, errors: pd.DataFrame | None = None) -> dict:
    cfg = cfg or AdvancedConfig()
    cfg.models_dir, cfg.reports_dir = Path(cfg.models_dir), Path(cfg.reports_dir)
    manifest = read_manifest(Path(cfg.processed_dir))
    store = store or SplitStore(cfg.processed_dir, cfg.verify_hash)
    commit = tracking.git_commit()

    references = {fs: load_reference_baseline(cfg.models_dir, fs, manifest) for fs in FEATURE_GROUPS}
    train, val = store.get("train"), store.get("val")                 # the test split is NOT touched yet
    machine_ids = sorted(set(train.meta["machineID"]) | set(val.meta["machineID"]))
    log = failures if failures is not None else load_failure_log(machine_ids, cfg.raw_dir)
    events = failure_events(log)
    error_log = errors if errors is not None else load_error_log(machine_ids, cfg.raw_dir)
    audit = error_timing_audit(error_log, events) if error_log is not None else None
    if cfg.check_event_labels:
        bad = check_events_match_labels(val.meta, val.y, events)
        if bad:
            raise ValueError(f"the failure log disagrees with the processed validation labels on {bad} rows")
    tracking.configure(cfg.tracking_dir)

    records: list[dict] = []
    for fs in FEATURE_GROUPS:                                          # reference logistic baselines (read-only)
        model, directory = references[fs]
        scores = model.predict_scores(val.X)
        records.append({"run_name": tracking.run_name("baseline", "logreg", fs), "run_id": None, "model": "logreg",
                        "feature_set": fs, "origin": "baseline_reference", "description": model.describe(),
                        "threshold": float(model.threshold_), "threshold_policy": THRESHOLD_POLICY_TUNED,
                        "train_seconds": None, "hyperparameters": model.get_config(),
                        "train": compute_metrics(train.y, model.predict_scores(train.X), model.threshold_),
                        "val": compute_metrics(val.y, scores, model.threshold_), "test": None,
                        "events": {"val": evaluate_events(val.meta, scores, model.threshold_, events), "test": None},
                        "model_dir": str(directory), "selected": False, "selected_in_group": False, "_model": model})
    for fs in FEATURE_GROUPS:
        for kind in MODEL_ORDER:
            records.append(_fit_one(fs, kind, cfg, train, val, manifest, events, commit))

    for fs in FEATURE_GROUPS:                                          # validation-only ranking
        select_best([r for r in records if r["feature_set"] == fs])["selected_in_group"] = True
    best = select_best([r for r in records if r["feature_set"] == "all"])
    best["selected"] = True

    test = store.get("test")                                           # first and only access to the test split
    if cfg.check_event_labels:
        bad = check_events_match_labels(test.meta, test.y, events)
        if bad:
            raise ValueError(f"the failure log disagrees with the processed test labels on {bad} rows")
    for r in records:
        scores = r["_model"].predict_scores(test.X)
        r["test"] = compute_metrics(test.y, scores, r["threshold"])
        r["events"]["test"] = evaluate_events(test.meta, scores, r["threshold"], events)
        if r["origin"] == "advanced":
            with mlflow.start_run(run_id=r["run_id"]):
                mlflow.log_metrics({**tracking.flat_metrics("test", r["test"]),
                                    **flat_event_metrics("test", r["events"]["test"])})
                mlflow.log_dict(_cm_json(r["test"]), "confusion_matrix_test.json")
                mlflow.log_dict(r["events"]["test"], "event_metrics_test.json")
                mlflow.log_param("test_sha256", test.sha256)
                mlflow.set_tags({"selected": str(r["selected"]).lower(),
                                 "selected_in_feature_group": str(r["selected_in_group"]).lower()})

    op_points = {}
    for r in records:
        if r["selected_in_group"]:
            val_scores = r["_model"].predict_scores(val.X)
            test_scores = r["_model"].predict_scores(test.X)
            op_points[r["run_name"]] = [
                {**p, "val": compute_metrics(val.y, val_scores, p["threshold"]),
                 "test": compute_metrics(test.y, test_scores, p["threshold"]),
                 "val_events": evaluate_events(val.meta, val_scores, p["threshold"], events),
                 "test_events": evaluate_events(test.meta, test_scores, p["threshold"], events)}
                for p in operating_points(val.y, val_scores)]
    importances = {r["run_name"]: r["_model"].top_features() for r in records if r["origin"] == "advanced"}
    for r in records:
        r.pop("_model")
    result = {"selection": {"criterion": SELECTION_CRITERION, "selected_run": best["run_name"],
                            "selected_origin": best["origin"],
                            "selected_by_group": {fs: next(r["run_name"] for r in records
                                                           if r["feature_set"] == fs and r["selected_in_group"])
                                                  for fs in FEATURE_GROUPS}},
              "scope": manifest["scope"], "target": manifest["target"],
              "split_row_counts": {"train": len(train), "val": len(val), "test": len(test)},
              "n_failure_events_in_log": int(len(events)), "error_log_audit": audit,
              "records": records, "operating_points": op_points, "feature_importance": importances,
              "test_access_order": store.access_log}
    _write_reports(result, cfg.reports_dir)
    with mlflow.start_run(run_name=tracking.run_name("advanced", "summary", "all")):
        mlflow.set_tags({"project": tracking.PROJECT_TAG, "stage": "advanced", "role": "summary",
                         "selected_run": best["run_name"], "selected_origin": best["origin"], "git_commit": commit})
        mlflow.log_artifact(str(cfg.reports_dir / "advanced_comparison.json"))
        mlflow.log_artifact(str(cfg.reports_dir / "advanced_comparison.md"))
    return result


# --------------------------------------------------------------------------- reporting
_ROW = (("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
        ("fpr", "FPR"), ("pr_auc", "PR-AUC"))
_EVENT = (("events_eligible", "Events"), ("events_detected", "Detected"), ("events_missed", "Missed"),
          ("event_recall", "Event recall"), ("lead_time_median_h", "Median lead (h)"),
          ("alert_episodes", "Alert episodes"), ("false_alert_episodes", "False episodes"),
          ("episode_precision", "Episode precision"), ("false_alert_episodes_per_machine_week", "False episodes / machine-week"))
_LABEL = {"baseline_reference": "baseline", "advanced": "advanced"}


def _num(v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:,}" if isinstance(v, int) else f"{v:.4f}"


def _row_table(recs, split) -> list[str]:
    lines = ["| Model | Type | Threshold | " + " | ".join(n for _, n in _ROW) + " | TP | FP | FN | TN |",
             "|" + "---|" * (len(_ROW) + 7)]
    for r in recs:
        m = r[split]
        lines.append(f"| {r['model']} | {_LABEL[r['origin']]} | {m['threshold']:.6g} | "
                     + " | ".join(f"{m[k]:.4f}" for k, _ in _ROW) + f" | {m['tp']:,} | {m['fp']:,} | {m['fn']:,} | {m['tn']:,} |")
    return lines


def _event_table(recs, split) -> list[str]:
    lines = ["| Model | Type | " + " | ".join(n for _, n in _EVENT) + " |", "|" + "---|" * (len(_EVENT) + 2)]
    for r in recs:
        e = r["events"][split]
        lines.append(f"| {r['model']} | {_LABEL[r['origin']]} | " + " | ".join(_num(e[k]) for k, _ in _EVENT) + " |")
    return lines


def _write_reports(result: dict, reports_dir: Path) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "advanced_comparison.json").write_text(json.dumps(result, indent=2, default=str))
    recs = result["records"]
    groups = {"all": [r for r in recs if r["feature_set"] == "all"],
              "sensor_only": [r for r in recs if r["feature_set"] == "sensor_only"]}
    titles = {"all": "Full features (83: sensor + errors + maintenance recency + static)",
              "sensor_only": "Sensor-only features (68: no errors, no maintenance history, no static attributes)"}
    sel = result["selection"]
    adv = [r for r in recs if r["origin"] == "advanced"]
    L = ["# Advanced model comparison: XGBoost and LightGBM against the logistic baseline", "",
         "Generated by `scripts/train_advanced.py`; every number was computed in that run.",
         f"Scope: {result['scope']}. Rows: " + ", ".join(f"{k} {v:,}" for k, v in result["split_row_counts"].items())
         + f". Failure events in the log for these machines: {result['n_failure_events_in_log']:,}.",
         f"Target (provisional): {result['target']}.", "",
         "**Caveats.** Simulated data; 100-machine development subset; results must not be presented as validated "
         "performance on real machinery. No numerical false-positive-rate target has been approved, so thresholds are "
         "chosen to maximise F1 on validation and the achieved operating points are reported as they are. "
         "Full-feature and sensor-only results are different questions and are never mixed below.", "",
         "## Models and hyper-parameters", ""]
    for r in adv:
        hp = {k: v for k, v in r["hyperparameters"].items() if k not in ("model", "top_features_by_gain")}
        L.append(f"- **{r['run_name']}**: {r['description']}; threshold {r['threshold']:.6g}; training time "
                 f"{r['train_seconds']:.1f}s. Hyper-parameters: `{json.dumps(hp, default=str)}`")
    audit = result.get("error_log_audit")
    if audit:
        L += ["", "## Data finding: the error log is aligned to the prediction horizon", "",
              f"{audit['errors_exactly_horizon_before_a_failure']:,} of {audit['n_error_records']:,} error records "
              f"({audit['share_of_errors']:.1%}) occur exactly {audit['horizon_hours']} hours before a failure event of the "
              f"same machine, and {audit['events_with_error_exactly_horizon_before']:,} of {audit['n_failure_events']:,} "
              f"failure events ({audit['share_of_events']:.1%}) have such an error. The error log therefore tracks the "
              "failure log shifted by the prediction horizon. Error counts use only records strictly before the "
              "prediction time, so this is not a pipeline leak, but in this simulated data they carry the label "
              "almost directly. Full-feature results mainly measure that artefact and are not evidence of general "
              "predictive skill; the sensor-only results are the more informative comparison of the models.", ""]
    L += ["", "Class imbalance: `scale_pos_weight` = negatives / positives in the training split. No early stopping "
          "and no evaluation set were used, so validation labels play no part in fitting. No preprocessing is "
          "fitted (trees are scale-invariant). The logistic baselines are the saved models from "
          "`scripts/train_baselines.py`, re-scored here without any change to their MLflow runs.", "",
          f"## Selection (validation only; {sel['criterion']})", ""]
    for fs, name in sel["selected_by_group"].items():
        L.append(f"- {titles[fs]}: **{name}**")
    kind = "an advanced model" if sel["selected_origin"] == "advanced" else "the logistic baseline"
    L += ["", f"Overall selection (full-feature group): **{sel['selected_run']}**, i.e. {kind}.", ""]
    for split, heading in (("val", "Validation (used for ranking and thresholds)"),
                           ("test", "Test (scored once, after selection; used for no decision)")):
        L += [f"## Row-level results: {heading}", ""]
        for fs, rs in groups.items():
            L += [f"### {titles[fs]}", ""] + _row_table(rs, split) + [""]
    L += ["## Event-level results", "",
          "A failure makes about 24 hourly rows positive, so row-level metrics count one failure many times. "
          "Event-level metrics follow the definitions in `src/modeling/events.py`:", "",
          "- *Event*: a distinct (machine, failure timestamp); simultaneous component failures on one machine are one event.",
          "- *Eligible event*: its whole 24-hour warning window lies inside the evaluated split; boundary-straddling "
          "events are excluded from event recall and not counted as detected or missed.",
          "- *Detected*: at least one alert (score >= threshold) in the 24 hours before the failure; lead time is "
          "failure time minus the first such alert.",
          "- *Alert episode*: consecutive alert rows of one machine at most 24 hours apart; *false episode*: no failure "
          "within 24 hours after any alert of the episode.", ""]
    for split in ("val", "test"):
        L += [f"### {'Validation' if split == 'val' else 'Test'}", ""]
        for fs, rs in groups.items():
            L += [f"**{titles[fs]}**", ""] + _event_table(rs, split) + [""]
    L += ["## Operating points (illustrative; not approved targets)", "",
          "For the model selected in each feature group, thresholds were chosen on validation so that validation FPR "
          "stays within each level. Test results at those thresholds are shown for information only. "
          "These levels are examples, not requirements; the project has no approved FPR target.", ""]
    for name, pts in result["operating_points"].items():
        L += [f"**{name}**", "", "| Validation FPR limit | Threshold | Val recall | Val FPR | Test recall | Test FPR | Test precision | "
              "Test event recall | Test false episodes / machine-week |", "|---|---|---|---|---|---|---|---|---|"]
        for p in pts:
            L.append(f"| {p['validation_fpr_limit']:.3%} | {p['threshold']:.6g} | {p['val']['recall']:.4f} | {p['val']['fpr']:.4f} | "
                     f"{p['test']['recall']:.4f} | {p['test']['fpr']:.4f} | {p['test']['precision']:.4f} | "
                     f"{_num(p['test_events']['event_recall'])} | {_num(p['test_events']['false_alert_episodes_per_machine_week'])} |")
        L.append("")
    L += ["## Top features by gain", ""]
    for name, top in result["feature_importance"].items():
        L.append(f"- **{name}**: " + ", ".join(f"{k} ({v:.3f})" for k, v in list(top.items())[:8]))
    L.append("")
    (reports_dir / "advanced_comparison.md").write_text("\n".join(L))
