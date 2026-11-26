"""Seed-sensitivity check for the sequence models (informational; never used for selection).

Retrains the GRU and LSTM with extra seeds, using the same data, configuration and
validation-only threshold rule as the main run, and records validation and test metrics so the
report can show how much of an apparent advantage is run-to-run noise. Nothing is logged as new
MLflow runs and no models are saved. Also re-checks determinism on the real data: the same seed
trained twice must give identical scores.

The test split is read only after every model has been fitted and every threshold chosen.
"""
from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np

from . import tracking
from .data import PROCESSED_DIR, SENSOR_ONLY_FEATURES, SplitStore
from .events import evaluate_events, failure_events
from .metrics import compute_metrics, select_threshold_max_f1
from .sequence_models import KINDS, SequenceClassifier
from .train_advanced import RAW_DIR, load_failure_log
from .train_sequence import PROJECT_ROOT, _write_reports, start_or_resume


def summarize_seed_runs(runs: list[dict], main: dict, kinds) -> dict:
    """Per-model ranges over the extra seeds plus the main run (pure function of already-computed results)."""
    best_ref_test = max(r["test"]["pr_auc"] for r in main["records"] if r["origin"] == "reference")
    summary = {}
    for kind in kinds:
        main_rec = next(r for r in main["records"] if r["origin"] == "sequence" and r["model"] == kind)
        pts = [(r["val"]["pr_auc"], r["test"]["pr_auc"], r["events_test"]["events_detected"],
                r["events_test"]["events_eligible"]) for r in runs if r["kind"] == kind]
        pts.append((main_rec["val"]["pr_auc"], main_rec["test"]["pr_auc"], main_rec["events"]["test"]["events_detected"],
                    main_rec["events"]["test"]["events_eligible"]))
        vals, tests, det = [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]
        summary[kind] = {"n_runs": len(pts), "val_pr_auc_min": min(vals), "val_pr_auc_max": max(vals),
                         "test_pr_auc_min": min(tests), "test_pr_auc_max": max(tests),
                         "runs_above_best_reference_test": int(sum(t > best_ref_test for t in tests)),
                         "test_events_detected_min": min(det), "test_events_detected_max": max(det),
                         "test_events_eligible": pts[-1][3]}
    return summary


def rebuild_seed_summary(reports_dir: Path | str = PROJECT_ROOT / "reports") -> dict:
    """Recompute the summary from the stored seed runs and regenerate the report (no training)."""
    reports_dir = Path(reports_dir)
    seeds = json.loads((reports_dir / "sequence_seed_check.json").read_text())
    main = json.loads((reports_dir / "sequence_model_comparison.json").read_text())
    seeds["summary"] = summarize_seed_runs(seeds["runs"], main, seeds["kinds"])
    (reports_dir / "sequence_seed_check.json").write_text(json.dumps(seeds, indent=2, default=str))
    _write_reports(main, reports_dir)
    return seeds


def run_seed_check(seeds=(43, 44), kinds=KINDS, processed_dir: Path | str = PROCESSED_DIR, raw_dir: Path | str = RAW_DIR,
                   reports_dir: Path | str = PROJECT_ROOT / "reports", tracking_dir: Path | str = tracking.TRACKING_DIR,
                   model_params: dict | None = None, store: SplitStore | None = None, failures=None,
                   determinism_samples: int = 30_000, refresh_summary: bool = True) -> dict:
    reports_dir = Path(reports_dir)
    main_path = reports_dir / "sequence_model_comparison.json"
    if not main_path.is_file():
        raise FileNotFoundError(f"{main_path} not found; run scripts/train_sequence.py first")
    main = json.loads(main_path.read_text())
    model_params = model_params or {}
    store = store or SplitStore(processed_dir)
    train, val = store.get("train"), store.get("val")                    # the test split is not touched yet
    events = failure_events(failures if failures is not None else
                            load_failure_log(sorted(set(train.meta["machineID"]) | set(val.meta["machineID"])), raw_dir))

    det_kind = kinds[0]
    det = {**model_params.get(det_kind, {}), "max_epochs": 1, "samples_per_epoch": determinism_samples, "seed": 42}
    a = SequenceClassifier(det_kind, SENSOR_ONLY_FEATURES, **det).fit(train, val)
    b = SequenceClassifier(det_kind, SENSOR_ONLY_FEATURES, **det).fit(train, val)
    identical = bool(np.array_equal(a.predict_scores(val)[0], b.predict_scores(val)[0]))

    fitted = []
    for seed in seeds:
        for kind in kinds:
            m = SequenceClassifier(kind, SENSOR_ONLY_FEATURES, **{**model_params.get(kind, {}), "seed": seed}).fit(train, val)
            s_val, mask_val = m.predict_scores(val)
            thr, _ = select_threshold_max_f1(val.y[mask_val], s_val)     # validation labels only
            m.set_threshold(thr)
            fitted.append((kind, seed, m, s_val, mask_val))

    test = store.get("test")                                             # read only after every choice is made
    runs = []
    for kind, seed, m, s_val, mask_val in fitted:
        s_test, mask_test = m.predict_scores(test)
        runs.append({"kind": kind, "seed": seed, "epochs_run": len(m.history_), "best_epoch": m.best_epoch_,
                     "threshold": m.threshold_,
                     "val": compute_metrics(val.y[mask_val], s_val, m.threshold_),
                     "test": compute_metrics(test.y[mask_test], s_test, m.threshold_),
                     "events_test": evaluate_events(test.meta[mask_test].reset_index(drop=True), s_test, m.threshold_, events)})

    best_ref_test = max(r["test"]["pr_auc"] for r in main["records"] if r["origin"] == "reference")
    summary = summarize_seed_runs(runs, main, kinds)
    result = {"note": "Informational seed-sensitivity runs; not used for model selection. Main-run seed included in summary.",
              "seeds": list(seeds), "kinds": list(kinds), "determinism": {"model": det_kind, "identical_scores": identical,
              "samples_per_epoch": determinism_samples, "epochs": 1},
              "best_reference_test_pr_auc": best_ref_test, "runs": runs, "summary": summary,
              "test_access_order": store.access_log}
    (reports_dir / "sequence_seed_check.json").write_text(json.dumps(result, indent=2, default=str))
    _write_reports(main, reports_dir)                                    # regenerate the report with the new section
    if refresh_summary:
        tracking.configure(tracking_dir)
        exp = mlflow.get_experiment_by_name(tracking.EXPERIMENT_NAME)
        found = mlflow.tracking.MlflowClient().search_runs(
            [exp.experiment_id], filter_string="tags.mlflow.runName = 'sequence__summary__all'", max_results=1)
        if found:
            with start_or_resume("sequence__summary__all", "summary"):
                mlflow.log_artifact(str(reports_dir / "sequence_model_comparison.md"))
                mlflow.log_artifact(str(reports_dir / "sequence_seed_check.json"))
    return result
