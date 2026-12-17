# Project 2 — Manufacturing Predictive Maintenance (24h Failure Forecast)

## Setup
## Run Unit Tests
## Run Baseline Pipeline
Place the five Azure PdM CSV files (`PdM_telemetry.csv`, `PdM_errors.csv`, `PdM_maint.csv`, `PdM_machines.csv`, `PdM_failures.csv`) in `data/` and run:

## Day 2: Model Comparison, Evaluation Plots & Error Analysis

- **Model Comparison (`src/compare_models.py`)**: Benchmarks `logistic_regression`, `random_forest`, and `hist_gradient_boosting` on the 24-hour failure target (`target_fail_24h`), tunes the decision threshold for F1 score, and exports `model_comparison.json` and `model_comparison.csv`.
- **Evaluation Plots (`src/plot_results.py`)**: Generates ROC curves (`roc_curve.png`), Precision-Recall curves (`pr_curve.png`), and confusion matrices at each model's tuned threshold (`confusion_matrices.png`).
- **Error Analysis (`src/error_analysis.py`)**: Breaks down false positives, false negatives, true positives, and true negatives by `model` and `machineID` into `error_analysis_by_machine.csv` and `error_analysis_summary.json`.

## Results & Data Notes
- **Pipeline Verification:** Verified end-to-end via `./run_pipeline.sh --smoke` (synthetic sample data, `val-start = 2015-01-03 00:00:00`) alongside the `unittest` suite.
- **Full Dataset Run:** Pass the directory containing `PdM_telemetry.csv` (and related `PdM_*.csv` files) to `./run_pipeline.sh <data-dir>` to generate full-dataset metrics, plots, and per-machine error breakdowns.
