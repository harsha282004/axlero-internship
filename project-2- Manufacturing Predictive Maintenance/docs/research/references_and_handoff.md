# References & Team Handoff Note

**Project:** Manufacturing Predictive Maintenance (24-Hour Ahead Alert System)
**From:** Sri Chidvilas Govindarajula (Research, Dataset/Source Background & References)
**To:** M Harshavardhana (Team Leader), Polepalli Sai Sushmanth (Documentation Owner)
**Date:** December 2, 2026

## 1. References
1. **Microsoft Azure Predictive Maintenance (Kaggle Community Mirror / Dataset Card)** — Dataset files (`PdM_telemetry.csv`, `PdM_errors.csv`, `PdM_maint.csv`, `PdM_failures.csv`, `PdM_Machines.csv`), synthetic nature note, and legacy source context. URL: `https://www.kaggle.com/arnabbiswas1/microsoft-azure-predictive-maintenance/tasks` (Accessed: December 2, 2026).
2. **Predictive-Maintenance Repository Documentation — MAPM Data Loading and Cleaning** — MAPM table schemas, 100-machine structure, sensor fields, and event records. URL: `https://deepwiki.com/kokikwbt/predictive-maintenance/2.2.1-mapm-data-loading-and-cleaning` (Accessed: December 2, 2026).
3. **IJCT — Robust Failure Prediction for Industrial IoT** — Temporal leakage prevention, distribution shifts across splits, and threshold selection under class imbalance. URL: `https://ictactjournals.in/paper/IJCT_Vol_17_Iss_2_Paper_6_3901_3909.pdf` (Accessed: December 2, 2026).
4. **Predictive Maintenance with XGBoost and LSTM** — Gradient-boosted trees and LSTM approaches for imbalanced machine failure prediction. URL: `https://www.scribd.com/document/790118915/Predicting-machine-failures-using-machine-learning-and-deep-learning-algorithms` (Accessed: December 2, 2026).
5. **Microsoft Azure Blog — Predicting and Detecting Failures (Mark Russinovich, Nov 4, 2026)** — Telemetry-driven failure prediction and resilience context in Azure workloads. URL: `https://azure.microsoft.com/en-us/blog/predicting-and-detecting-failures-how-azure-strengthens-reliability-for-mission-critical-workloads/` (Accessed: December 2, 2026).

## 2. Handoff Summary
* **To Team Leader (M Harshavardhana):** Provisional `(t, t+24h]` label notes, unlabeled incomplete windows, maintenance vs. failure alignment questions, and sensor-only ablation / event-level evaluation context are documented for technical alignment.
* **To Documentation Owner (Polepalli Sai Sushmanth):** Dataset background, required disclosures (simulated data, archived source, no separate license assumed, coordinator suitability check), and references are ready for `README.md` and final report compilation.
