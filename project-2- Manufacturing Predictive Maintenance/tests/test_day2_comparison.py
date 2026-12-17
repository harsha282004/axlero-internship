import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from compare_models import build_model_registry, evaluate_model, find_best_threshold
from data_prep import summarize_split
from error_analysis import summarize_errors
from plot_results import plot_confusion_matrices, plot_pr_curves, plot_roc_curves


class TestDay2Comparison(unittest.TestCase):
    def test_summarize_split_counts_and_rates(self):
        train_df = pd.DataFrame({"target_fail_24h": [0, 0, 1, 0]})
        val_df = pd.DataFrame({"target_fail_24h": [1, 0]})

        summary = summarize_split(train_df, val_df, target_col="target_fail_24h")
        self.assertEqual(summary["train_rows"], 4)
        self.assertEqual(summary["val_rows"], 2)
        self.assertAlmostEqual(summary["train_positive_rate"], 0.25)
        self.assertAlmostEqual(summary["val_positive_rate"], 0.50)

    def test_find_best_threshold_selects_high_f1(self):
        y_true = np.array([0, 0, 1, 1])
        probs = np.array([0.15, 0.20, 0.70, 0.85])

        best_t, best_f1 = find_best_threshold(y_true, probs)
        self.assertGreaterEqual(best_t, 0.25)
        self.assertLessEqual(best_t, 0.70)
        self.assertAlmostEqual(best_f1, 1.0)

    def test_build_model_registry_and_evaluate_model(self):
        registry = build_model_registry()
        self.assertEqual(
            set(registry.keys()),
            {"logistic_regression", "random_forest", "hist_gradient_boosting"},
        )

        y_val = np.array([0, 0, 1, 1])
        probs = np.array([0.10, 0.20, 0.80, 0.90])
        metrics = evaluate_model(y_val, probs)
        self.assertIn("roc_auc", metrics)
        self.assertIn("pr_auc", metrics)
        self.assertAlmostEqual(metrics["f1_at_best_threshold"], 1.0)

    def test_summarize_errors_per_machine(self):
        val_df = pd.DataFrame({
            "machineID": [1, 1, 2, 2],
            "target_fail_24h": [0, 1, 0, 1],
        })
        probs = np.array([0.70, 0.20, 0.10, 0.85])
        out = summarize_errors(val_df, "random_forest", probs, threshold=0.50)

        m1 = out[out["machineID"] == 1].iloc[0]
        m2 = out[out["machineID"] == 2].iloc[0]
        self.assertEqual(int(m1["fp"]), 1)
        self.assertEqual(int(m1["fn"]), 1)
        self.assertEqual(int(m2["tp"]), 1)
        self.assertEqual(int(m2["tn"]), 1)

    def test_plot_functions_create_png_files(self):
        y_val = np.array([0, 0, 1, 1])
        probs = {"random_forest": np.array([0.15, 0.25, 0.75, 0.90])}

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            roc_path = out_dir / "roc.png"
            pr_path = out_dir / "pr.png"
            cm_path = out_dir / "cm.png"

            plot_roc_curves(y_val, probs, roc_path)
            plot_pr_curves(y_val, probs, pr_path)
            plot_confusion_matrices(y_val, probs, cm_path)

            self.assertTrue(roc_path.exists())
            self.assertTrue(pr_path.exists())
            self.assertTrue(cm_path.exists())


if __name__ == "__main__":
    unittest.main()
