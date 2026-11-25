"""Train the baseline models on the processed development subset, tracked with MLflow.

Usage (from anywhere):  python scripts/train_baselines.py [--no-ablation]
Reads  data/processed/subset_{train,val,test}.parquet (run scripts/prepare_data.py first).
Writes models/baseline_<model>_<features>/{model.joblib,model_config.json},
       reports/baseline_comparison.{json,md}, and the MLflow store under mlruns/.
View runs:  mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.modeling.train import TrainConfig, run_baselines  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-ablation", action="store_true", help="skip the sensor-only ablation runs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    result = run_baselines(TrainConfig(seed=args.seed, ablation=not args.no_ablation))
    sel = result["selection"]["selected_run"]
    print(f"selected (validation PR-AUC): {sel}")
    for r in result["records"]:
        v, t = r["val"], r["test"]
        print(f"{r['run_name']:34s} thr={r['threshold']:<10.5g} "
              f"val P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} FPR={v['fpr']:.4f} AP={v['pr_auc']:.3f} | "
              f"test P={t['precision']:.3f} R={t['recall']:.3f} F1={t['f1']:.3f} FPR={t['fpr']:.4f} AP={t['pr_auc']:.3f}")
    print("reports/baseline_comparison.md written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
