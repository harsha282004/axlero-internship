# Model Card: Azure PdM 24-Hour Failure Baseline

## Intended Use
- **Primary Task:** Estimate 24-hour machine component failure risk from telemetry, error logs, maintenance history, and machine metadata.
- **Users:** Maintenance engineers and reliability analysts prioritizing preventive inspections.

## Evaluation & Trade-Offs
- Because machine failures are rare in hourly telemetry, accuracy alone is misleading; monitor **PR-AUC**, **Recall**, and **Precision** alongside F1-optimal threshold tuning.
- Lowering the decision threshold increases recall (fewer missed failures) at the cost of extra inspection alerts (false positives).

## Limitations & Maintenance
- Trained on historical Azure PdM records; retrain and re-validate thresholds whenever machine fleet composition, sensor baselines, or failure horizons change.

## Day 2 Model Comparison (Synthetic Sample Data)

Benchmarked `RandomForestClassifier` against `HistGradientBoostingClassifier` on the same chronological split (`--val-start "2015-01-03 00:00:00"`, 24-hour forward failure horizon) via `src/compare_models.py`:

| Metric | RandomForest | HistGradientBoosting |
| :--- | :--- | :--- |
| ROC AUC | 0.9898 | 0.9839 |
| PR AUC | 0.8524 | 0.8423 |
| Precision @ 0.5 | 1.0000 | 0.2609 |
| Recall @ 0.5 | 0.1667 | 1.0000 |
| F1 @ 0.5 | 0.2857 | 0.4138 |
| Best Threshold | 0.20 | 0.90 |
| F1 @ Best Threshold | 0.7500 | 0.8000 |

### Takeaway
* Both models achieve nearly identical ranking quality (`ROC AUC` and `PR AUC` within ~0.01).
* At the default `0.5` threshold, `RandomForest` favors precision while `HistGradientBoosting` favors recall; tuning each model's decision threshold yields a higher peak F1 for `HistGradientBoosting` (`0.80` vs `0.75`).
* *Note:* Metrics above were generated on synthetic smoke data (`generate_sample_data.py`). Re-run `src/compare_models.py` against the full Azure PdM CSVs before finalizing production model selection.
