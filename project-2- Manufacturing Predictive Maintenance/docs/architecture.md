# Project 2 Architecture & Data Flow

## Pipeline Stages
1. **Ingestion (`src/data_prep.py`):** Loads `PdM_telemetry.csv`, `PdM_errors.csv`, `PdM_maint.csv`, `PdM_machines.csv`, and `PdM_failures.csv` with validated timestamps and machine identifiers.
2. **Feature Engineering (`src/data_prep.py`):** Builds backward-only rolling telemetry summaries and recent error/maintenance counts per `machineID` without reading future observations.
3. **Target Labeling (`src/data_prep.py`):** Marks observations where a failure for the same `machineID` occurs inside `(t, t + horizon_hours]`.
4. **Chronological Split & Training (`src/train_baseline.py`):** Splits training and validation strictly by timestamp (`--val-start`) to prevent temporal leakage, fits a `RandomForestClassifier`, and exports `outputs/metrics.json` and `outputs/feature_importance.csv`.
5. **Evaluation & Threshold Tuning (`src/evaluate.py`):** Computes ROC-AUC, PR-AUC, precision/recall/F1 at `0.5`, and F1-optimal decision thresholds.
