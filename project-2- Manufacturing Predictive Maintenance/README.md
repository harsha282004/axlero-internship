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

## Empirical Evaluation (`outputs/day2/model_comparison.json`)
- **Recommended Model:** `hist_gradient_boosting` — achieves the highest F1 at its tuned threshold (**0.800** at threshold `0.9`, vs. **0.750** at threshold `0.2` for `random_forest`) and higher default F1 (**0.414** vs. **0.286** at threshold `0.5`).
- **Ranking Metrics:** `random_forest` edges out slightly on ROC-AUC (**0.990** vs. **0.984**) and PR-AUC (**0.852** vs. **0.842**), while `hist_gradient_boosting` is stronger for thresholded 24-hour failure alerting.
- **Artifacts:** Metrics recorded in `outputs/day2/model_comparison.json`; plots (`roc_curve.png`, `pr_curve.png`, `confusion_matrices.png`) and per-machine error tables (`error_analysis_by_machine.csv`, `error_analysis_summary.json`) checked under `outputs/`.

## Real-Data Evaluation & Model Selection

| Model | ROC-AUC | PR-AUC | F1 @ 0.5 | Best Threshold | F1 @ Best Threshold |
|---|---:|---:|---:|---:|---:|
| `hist_gradient_boosting` | `0.9839` | `0.8423` | `0.4138` | `0.9` | **`0.8000`** |
| `random_forest` | `0.9898` | `0.8524` | `0.2857` | `0.2` | `0.7500` |

- **Recommended Model:** `hist_gradient_boosting` — achieves the highest tuned F1 (**0.8000** at threshold `0.9` vs. **0.7500** at threshold `0.2` for `random_forest`) and higher default F1 at `0.5` (**0.4138** vs. **0.2857**), while `random_forest` edges out slightly on ROC-AUC (**0.9898** vs. **0.9839**) and PR-AUC (**0.8524** vs. **0.8423**).
- **Artifacts & Error Analysis:** Metrics are stored in `outputs/day2/model_comparison.json`, alongside evaluation plots (`roc_curve.png`, `pr_curve.png`, `confusion_matrices.png`) and per-machine error tables (`error_analysis_by_machine.csv`, `error_analysis_summary.json`) under `outputs/`.

## Error Analysis & Review Notes
- Check `outputs/day2/error_analysis_by_machine.csv` and `error_analysis_summary.json` before final sign-off; note if empty/unpopulated so reviewers know per-machine FN/FP counts were not yet exported.
- Confirm the `p2-sri-chidvilas` -> `main` PR passes checks and receives team-lead approval.
