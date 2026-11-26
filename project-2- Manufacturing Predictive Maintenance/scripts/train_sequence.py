"""Train GRU and LSTM sequence models (sensor-only features) and compare them with the baselines.

Usage (from anywhere):  python scripts/train_sequence.py
Needs: data/processed/subset_*.parquet (scripts/prepare_data.py), the saved sensor-only models in models/
       (scripts/train_baselines.py, scripts/train_advanced.py) and data/raw/failures.csv.gz (event metrics).
Writes models/sequence_<gru|lstm>_sensor_only/ (model.pt, checkpoint_best.pt, model_config.json),
reports/sequence_model_comparison.{json,md}, and runs in the existing MLflow experiment (an identical
earlier run is resumed, not duplicated; baseline and boosted runs are not modified).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.modeling.train_sequence import SequenceConfig, run_sequence  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kinds", nargs="+", default=["gru", "lstm"], choices=["gru", "lstm"])
    args = ap.parse_args()
    result = run_sequence(SequenceConfig(seed=args.seed, kinds=tuple(args.kinds)))
    print("selected among all five (validation PR-AUC):", result["selection"]["selected_run"])
    print("verdict:", result["verdict"]["label"], {k: round(v, 4) for k, v in result["verdict"].items() if isinstance(v, float)})
    for r in result["records"]:
        v, t, e = r["val"], r["test"], r["events"]["test"]
        print(f"{r['run_name']:36s} thr={r['threshold']:<8.4g} val P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} "
              f"AP={v['pr_auc']:.3f} | test P={t['precision']:.3f} R={t['recall']:.3f} F1={t['f1']:.3f} FPR={t['fpr']:.4f} "
              f"AP={t['pr_auc']:.3f} | test events {e['events_detected']}/{e['events_eligible']}")
    print("reports/sequence_model_comparison.md written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
