import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from compare_models import find_best_threshold
from data_prep import summarize_split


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


if __name__ == "__main__":
    unittest.main()
