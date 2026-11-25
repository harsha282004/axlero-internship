"""Train and compare the baseline models, tracked with MLflow.

Order of operations (enforced here, checked by tests):
 1. Fit every baseline on the TRAIN split only.
 2. Choose each tunable model's threshold on the VALIDATION split only (max F1).
 3. Log train and validation metrics; save the model and its configuration.
 4. Select the best of the three main models using VALIDATION metrics only.
 5. Only now load the TEST split, score all runs once, and log test metrics.
 6. Write reports/baseline_comparison.{json,md} from the computed numbers.

Main comparison: majority class, rule (errors_24h_total >= 1), logistic regression, all 83
features. A sensor-only ablation (no error, maintenance or static features) is reported
separately and never used for selection, because error counts are a very strong signal
in this simulated data.
"""
from __future__ import annotations

import json
import platform
import random
from dataclasses import dataclass, field
from pathlib import Path

import mlflow
import numpy as np
import sklearn

from . import tracking
from .baselines import LogisticBaseline, MajorityClassBaseline, RuleBasedBaseline, save_model
from .data import FEATURE_SETS, PROCESSED_DIR, SplitStore, read_manifest
from .metrics import compute_metrics, select_threshold_max_f1

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SELECTION_CRITERION = "val_pr_auc (ties: val_f1)"
THRESHOLD_POLICY_TUNED = "max F1 on validation"
THRESHOLD_POLICY_FIXED = "set by the rule itself (fixed or fitted on training data); not tuned on validation"


@dataclass
class TrainConfig:
    processed_dir: Path = PROCESSED_DIR
    models_dir: Path = PROJECT_ROOT / "models"
    reports_dir: Path = PROJECT_ROOT / "reports"
    tracking_dir: Path = tracking.TRACKING_DIR
    seed: int = 42
    ablation: bool = True
    verify_hash: bool = True
    logreg: dict = field(default_factory=lambda: {"C": 1.0, "max_iter": 1000, "class_weight": "balanced"})


def _plan(cfg: TrainConfig) -> list[tuple[str, str, object]]:
    """(feature_set, model_key, unfitted model); the first block is the main comparison."""
    lr = dict(cfg.logreg, random_state=cfg.seed)
    plan = [
        ("all", "majority", MajorityClassBaseline()),
        ("all", "rule", RuleBasedBaseline("errors_24h_total", "ge", cutoff=1.0)),
        ("all", "logreg", LogisticBaseline(FEATURE_SETS["all"], **lr)),
    ]
    if cfg.ablation:
        plan += [
            ("sensor_only", "rule", RuleBasedBaseline("rotate_mean_24h", "le", cutoff=None)),
            ("sensor_only", "logreg", LogisticBaseline(FEATURE_SETS["sensor_only"], **lr)),
        ]
    return plan


def _cm_json(m: dict) -> dict:
    return {"rows": "actual (0, 1)", "columns": "predicted (0, 1)", "matrix": m["confusion_matrix"],
            "threshold": m["threshold"]}


def select_best(records: list[dict]) -> dict:
    """Best record by validation PR-AUC, then validation F1. Uses validation numbers only."""
    return max(records, key=lambda r: (r["val"]["pr_auc"], r["val"]["f1"]))


def run_baselines(cfg: TrainConfig | None = None, store: SplitStore | None = None) -> dict:
    cfg = cfg or TrainConfig()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    cfg.models_dir, cfg.reports_dir = Path(cfg.models_dir), Path(cfg.reports_dir)
    manifest = read_manifest(Path(cfg.processed_dir))
    store = store or SplitStore(cfg.processed_dir, cfg.verify_hash)
    tracking.configure(cfg.tracking_dir)
    commit = tracking.git_commit()

    train, val = store.get("train"), store.get("val")          # the test split is NOT touched yet
    records: list[dict] = []
    for feature_set, key, model in _plan(cfg):
        name = tracking.run_name("baseline", key, feature_set)
        model.fit(train.X, train.y)
        if model.tunable_threshold:
            threshold, _ = select_threshold_max_f1(val.y, model.predict_scores(val.X))
            model.set_threshold(threshold)
            policy = THRESHOLD_POLICY_TUNED
        else:
            policy = THRESHOLD_POLICY_FIXED
        m_train = compute_metrics(train.y, model.predict_scores(train.X), model.threshold_)
        m_val = compute_metrics(val.y, model.predict_scores(val.X), model.threshold_)

        model_dir = cfg.models_dir / f"baseline_{key}_{feature_set}"
        extra = {"run_name": name, "feature_set": feature_set, "threshold_policy": policy, "seed": cfg.seed,
                 "target": manifest["target"], "data_sha256": manifest["file_sha256"],
                 "scope": manifest["scope"], "trained_on": "train split only",
                 "versions": {"python": platform.python_version(), "numpy": np.__version__,
                              "scikit-learn": sklearn.__version__, "mlflow": mlflow.__version__}}
        save_model(model, model_dir, extra)

        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tags({"project": tracking.PROJECT_TAG, "stage": "baseline", "model": key,
                             "feature_set": feature_set, "target": tracking.TARGET_TAG,
                             "dataset_scope": "dev_subset_100_machines", "git_commit": commit,
                             "role": "main_comparison" if feature_set == "all" else "ablation"})
            mlflow.log_params({"model": key, "model_description": model.describe(), "feature_set": feature_set,
                               "n_features": len(model.feature_names_), "seed": cfg.seed,
                               "decision_threshold": model.threshold_, "threshold_policy": policy,
                               "train_rows": len(train), "val_rows": len(val),
                               "train_prevalence": float(train.y.mean()),
                               "train_sha256": train.sha256, "val_sha256": val.sha256,
                               **{f"hp_{k}": v for k, v in model.get_config().items()
                                  if k not in ("model", "features")}})
            mlflow.log_metrics({**tracking.flat_metrics("train", m_train), **tracking.flat_metrics("val", m_val)})
            mlflow.log_dict(_cm_json(m_train), "confusion_matrix_train.json")
            mlflow.log_dict(_cm_json(m_val), "confusion_matrix_val.json")
            mlflow.log_artifacts(str(model_dir), artifact_path="model")
            run_id = run.info.run_id
        records.append({"run_name": name, "run_id": run_id, "model": key, "feature_set": feature_set,
                        "description": model.describe(), "threshold": float(model.threshold_),
                        "threshold_policy": policy, "train": m_train, "val": m_val, "test": None,
                        "model_dir": str(model_dir), "selected": False, "_model": model})

    main = [r for r in records if r["feature_set"] == "all"]
    best = select_best(main)                                    # validation numbers only
    best["selected"] = True

    test = store.get("test")                                    # first and only access to the test split
    for r in records:
        m_test = compute_metrics(test.y, r["_model"].predict_scores(test.X), r["threshold"])
        r["test"] = m_test
        with mlflow.start_run(run_id=r["run_id"]):
            mlflow.log_metrics(tracking.flat_metrics("test", m_test))
            mlflow.log_dict(_cm_json(m_test), "confusion_matrix_test.json")
            mlflow.log_param("test_sha256", test.sha256)
            mlflow.set_tag("selected", str(r["selected"]).lower())

    for r in records:
        r.pop("_model")
    result = {"selection": {"criterion": SELECTION_CRITERION, "selected_run": best["run_name"],
                            "candidates": [r["run_name"] for r in main]},
              "scope": manifest["scope"], "target": manifest["target"],
              "split_row_counts": {"train": len(train), "val": len(val), "test": len(test)},
              "records": records,
              "test_access_order": store.access_log}
    _write_reports(result, cfg.reports_dir)
    with mlflow.start_run(run_name=tracking.run_name("baseline", "summary", "all")):
        mlflow.set_tags({"project": tracking.PROJECT_TAG, "stage": "baseline", "role": "summary",
                         "selected_run": best["run_name"], "git_commit": commit})
        mlflow.log_artifact(str(cfg.reports_dir / "baseline_comparison.json"))
        mlflow.log_artifact(str(cfg.reports_dir / "baseline_comparison.md"))
    return result


# --------------------------------------------------------------------------- reporting
_COLS = (("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
         ("fpr", "FPR"), ("pr_auc", "PR-AUC"))


def _table(records: list[dict], split: str) -> list[str]:
    head = "| Model | Features | Threshold | " + " | ".join(n for _, n in _COLS) + " | TP | FP | FN | TN |"
    lines = [head, "|" + "---|" * (len(_COLS) + 7)]
    for r in records:
        m = r[split]
        lines.append(f"| {r['model']} | {r['feature_set']} | {m['threshold']:.6g} | "
                     + " | ".join(f"{m[k]:.4f}" for k, _ in _COLS)
                     + f" | {m['tp']:,} | {m['fp']:,} | {m['fn']:,} | {m['tn']:,} |")
    return lines


def _write_reports(result: dict, reports_dir: Path) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "baseline_comparison.json").write_text(json.dumps(result, indent=2, default=str))
    recs = result["records"]
    main = [r for r in recs if r["feature_set"] == "all"]
    abl = [r for r in recs if r["feature_set"] != "all"]
    sel = result["selection"]["selected_run"]
    lines = ["# Baseline model comparison",
             "",
             "Generated by `scripts/train_baselines.py`; every number below was computed in that run.",
             f"Scope: {result['scope']}. Rows: " + ", ".join(f"{k} {v:,}" for k, v in result["split_row_counts"].items()) + ".",
             f"Target (provisional): {result['target']}.",
             "",
             "**Caveats.** Simulated data; development subset of 100 machines; these are baselines and must not be "
             "presented as validated performance on real machinery. Thresholds are chosen on validation only. "
             "Rows are autocorrelated (about 24 positive rows per failure), so row-level metrics overstate the "
             "effective sample size; event-level evaluation comes later.",
             "",
             "## Models",
             ""] + [f"- **{r['run_name']}**: {r['description']}; threshold {r['threshold']:.6g} ({r['threshold_policy']})."
                    for r in recs] + [
             "",
             f"Selection: best of the three main models by {result['selection']['criterion']} on validation "
             f"data. Selected: **{sel}**.",
             "",
             "## Validation (used for model comparison)", ""] + _table(main, "val") + [
             "",
             "## Test (scored once, after selection; not used for any choice)", ""] + _table(main, "test")
    if abl:
        lines += ["", "## Ablation: sensor-only features (not used for selection)", "", "Validation:", ""] \
                 + _table(abl, "val") + ["", "Test:", ""] + _table(abl, "test")
    lines += ["", "Rule thresholds are in score space: for a '<=' rule the score is the negated feature, so its threshold "
                  "appears negated (alert if rotate_mean_24h <= 384.4 is threshold -384.4). "
                  "PR-AUC for the rule baselines ranks rows by the signed raw feature value; it is not a probability. "
                  "For the majority class every score is the training prevalence, so its PR-AUC equals the "
                  "positive rate of the evaluated split.", ""]
    (reports_dir / "baseline_comparison.md").write_text("\n".join(lines))
