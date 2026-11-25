"""MLflow conventions for Project 2.

Backend: a local SQLite database (the file-store backend is in maintenance mode in
MLflow 3), kept under mlruns/ together with the artifact store. mlruns/ is gitignored.

Naming convention:
    experiment   axlero-p2-predictive-maintenance
    run name     <stage>__<model>__<feature_set>      e.g. baseline__logreg__all
    tags         project, stage, model, feature_set, target, dataset_scope, selected, git_commit
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import mlflow

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACKING_DIR = PROJECT_ROOT / "mlruns"
EXPERIMENT_NAME = "axlero-p2-predictive-maintenance"
PROJECT_TAG = "axlero-p2-manufacturing-predictive-maintenance"
TARGET_TAG = "failure_within_24h_machine_level_provisional"


def run_name(stage: str, model: str, feature_set: str) -> str:
    return f"{stage}__{model}__{feature_set}"


def configure(tracking_dir: Path | str | None = None, experiment_name: str = EXPERIMENT_NAME) -> str:
    """Point MLflow at the local SQLite store and return the experiment id (created if needed)."""
    base = Path(tracking_dir) if tracking_dir is not None else TRACKING_DIR
    base.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + (base / "mlflow.db").resolve().as_posix())
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        artifacts = base / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        exp_id = mlflow.create_experiment(experiment_name, artifact_location=artifacts.resolve().as_uri())
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_name=experiment_name)
    return exp_id


def git_commit() -> str:
    """Current commit id for the run tags, or 'unknown' (read-only; never fails the run)."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def flat_metrics(prefix: str, metrics: dict) -> dict[str, float]:
    """Scalar metrics as 'prefix_name' -> float, for mlflow.log_metrics."""
    scalar = ("accuracy", "precision", "recall", "f1", "fpr", "pr_auc", "tn", "fp", "fn", "tp",
              "n", "n_positive", "n_predicted_positive")
    return {f"{prefix}_{k}": float(metrics[k]) for k in scalar if k in metrics}
