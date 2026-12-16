# Azure Predictive Maintenance — Dataset & Leakage Analysis

## Source Tables
- `PdM_telemetry.csv`: Hourly `volt`, `rotate`, `pressure`, and `vibration` per `machineID`.
- `PdM_errors.csv`: Non-fatal error events (`datetime`, `machineID`, `errorID`).
- `PdM_maint.csv`: Scheduled or unscheduled component replacements (`comp`).
- `PdM_machines.csv`: Static metadata (`model`, `age`).
- `PdM_failures.csv`: Failure timestamps (`datetime`, `machineID`, `failure`).

## Target Definition & Leakage Prevention
- **Target (`target_fail_24h`):** `1` if a failure occurs for `machineID` inside `(t, t + 24h]`, else `0`.
- **No future leakage:** Rolling sensor windows (`3h`, `24h`) and `merge_asof(..., direction="backward")` only read events at or before timestamp `t`.
- **Chronological split:** Training and validation sets are split by timestamp (`datetime`) rather than random row shuffling.
