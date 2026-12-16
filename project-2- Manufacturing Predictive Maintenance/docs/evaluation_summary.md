# Model Results & Evaluation Summary

## Metrics Tracked
- **ROC-AUC:** Overall ranking quality across probability thresholds.
- **PR-AUC:** Precision-recall area under curve, suited for imbalanced 24-hour failure windows.
- **Precision / Recall / F1:** Evaluated at `0.50` default cutoff and at the F1-optimal threshold written to `outputs/metrics.json`.

## Diagnostic Plots & Tables
- Export metrics via `src/evaluate.py` (`outputs/metrics.json`).
- Compare precision-recall trade-offs across thresholds before deploying maintenance alerts so false alarms do not overwhelm operators.
