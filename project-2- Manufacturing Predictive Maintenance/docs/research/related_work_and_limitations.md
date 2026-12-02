# Related Work & Limitations: 24-Hour-Ahead Failure Prediction

**Project:** Manufacturing Predictive Maintenance (24-Hour Ahead Alert System)
**Author:** Sri Chidvilas Govindarajula (Research, Dataset/Source Background & References)
**Date:** December 2, 2026

## 1. Related Work & Technical Background
Framing predictive maintenance as a 24-hour-ahead alert over `(t, t+24 hours]` targets actionable maintenance lead times ahead of failure. Reliable evaluation depends on:
* **Strict Causality:** Only information available at or before time `t` may enter features or preprocessing/scaling so future telemetry cannot leak into historical rows.
* **Chronological Splits & Incomplete Windows:** Time-ordered splits (with 24-hour gaps) and leaving incomplete right-tail horizon windows unlabeled rather than treating them as negatives prevent leakage and optimism bias.
* **Validation Threshold Calibration:** Calibrating thresholds on validation data rather than relying on a default cutoff helps manage false alarms versus missed failures under class imbalance and temporal shifts.
* **Model Families & Error Signals:** Gradient-boosted trees (such as XGBoost/LightGBM) on causal features and sequence models (such as GRU/LSTM) on windows are common approaches; because error logs (`errorID`) can carry a strong signal, pairing a sensor-only ablation with event-level evaluation alongside row-level results clarifies genuine sensor predictability.

## 2. Limitations & Required Disclosures
* **Simulated Data:** The dataset is simulated rather than live production data from a specific factory floor, so real-world generalization requires caution.
* **Archived Source Repository:** Upstream example/tutorial sources are legacy/archived, making provenance tracking and file verification important.
* **License & Coordinator Suitability:** No separate data license is assumed, and coordinator confirmation of dataset suitability is required.
* **Provisional Labels & Signal Concentration:** Failure labels over `(t, t+24 hours]` are provisional with incomplete right-tail windows left unlabeled, and strong error features require sensor-only ablation and event-level evaluation.
