import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import find_best_threshold, compute_and_save_metrics


class TestEvaluateModule(unittest.TestCase):
    def test_find_best_threshold_separable(self):
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_prob = np.array([0.05, 0.1, 0.2, 0.8, 0.85, 0.95])
        best_t, best_f1 = find_best_threshold(y_true, y_prob)
        self.assertGreaterEqual(best_f1, 0.99)
        self.assertGreater(best_t, 0.2)
        self.assertLess(best_t, 0.8)

    def test_compute_and_save_metrics_writes_valid_json(self):
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.7, 0.9])
        expected_keys = (
            "roc_auc",
            "pr_auc",
            "precision_at_0_5",
            "recall_at_0_5",
            "f1_at_0_5",
            "best_threshold",
            "f1_at_best_threshold",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "metrics.json"
            metrics = compute_and_save_metrics(y_true, y_prob, str(out_file))
            self.assertTrue(out_file.exists())
            loaded = json.loads(out_file.read_text(encoding="utf-8"))
            for key in expected_keys:
                self.assertIn(key, loaded)
                self.assertEqual(metrics[key], loaded[key])


if __name__ == "__main__":
    unittest.main()
