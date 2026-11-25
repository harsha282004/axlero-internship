"""Train XGBoost and LightGBM (full-feature and sensor-only) and compare them with the baselines.

Usage (from anywhere):  python scripts/train_advanced.py
Needs: data/processed/subset_*.parquet (scripts/prepare_data.py), the saved logistic baselines
       in models/ (scripts/train_baselines.py) and data/raw/failures.csv.gz (event-level metrics).
Writes models/advanced_<model>_<features>/, reports/advanced_comparison.{json,md} and logs four
new runs to the existing MLflow experiment; existing baseline runs are not modified.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.modeling.train_advanced import AdvancedConfig, run_advanced  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    result = run_advanced(AdvancedConfig(seed=args.seed))
    print("selected overall (validation PR-AUC):", result["selection"]["selected_run"])
    print("selected per group:", result["selection"]["selected_by_group"])
    for r in result["records"]:
        v, t, e = r["val"], r["test"], r["events"]["test"]
        print(f"{r['run_name']:34s} thr={r['threshold']:<9.4g} val P={v['precision']:.3f} R={v['recall']:.3f} "
              f"F1={v['f1']:.3f} FPR={v['fpr']:.4f} AP={v['pr_auc']:.3f} | test P={t['precision']:.3f} R={t['recall']:.3f} "
              f"F1={t['f1']:.3f} FPR={t['fpr']:.4f} AP={t['pr_auc']:.3f} | test events {e['events_detected']}/{e['events_eligible']}")
    print("reports/advanced_comparison.md written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
