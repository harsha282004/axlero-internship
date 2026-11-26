"""Retrain GRU and LSTM with extra seeds to show run-to-run variability (informational only).

Usage (from anywhere):  python scripts/check_sequence_seeds.py [--seeds 43 44]
Needs the outputs of scripts/train_sequence.py. Writes reports/sequence_seed_check.json, regenerates
reports/sequence_model_comparison.md with a seed-sensitivity section, and refreshes the artifacts of
the existing MLflow summary run. It creates no new model runs and saves no models.
Takes roughly as long as the main sequence training per extra seed.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.modeling.seed_check import run_seed_check  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[43, 44])
    args = ap.parse_args()
    r = run_seed_check(seeds=tuple(args.seeds))
    print("determinism (same seed twice, real data):", r["determinism"]["identical_scores"])
    for run in r["runs"]:
        print(f"{run['kind']:5s} seed={run['seed']} best_epoch={run['best_epoch']} val AP={run['val']['pr_auc']:.4f} "
              f"test AP={run['test']['pr_auc']:.4f} test F1={run['test']['f1']:.4f} FPR={run['test']['fpr']:.4f} "
              f"events {run['events_test']['events_detected']}/{run['events_test']['events_eligible']}")
    for kind, s in r["summary"].items():
        print(kind, {k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
