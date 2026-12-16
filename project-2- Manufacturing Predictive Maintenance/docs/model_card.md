# Model Card: Azure PdM 24-Hour Failure Baseline

## Intended Use
- **Primary Task:** Estimate 24-hour machine component failure risk from telemetry, error logs, maintenance history, and machine metadata.
- **Users:** Maintenance engineers and reliability analysts prioritizing preventive inspections.

## Evaluation & Trade-Offs
- Because machine failures are rare in hourly telemetry, accuracy alone is misleading; monitor **PR-AUC**, **Recall**, and **Precision** alongside F1-optimal threshold tuning.
- Lowering the decision threshold increases recall (fewer missed failures) at the cost of extra inspection alerts (false positives).

## Limitations & Maintenance
- Trained on historical Azure PdM records; retrain and re-validate thresholds whenever machine fleet composition, sensor baselines, or failure horizons change.
