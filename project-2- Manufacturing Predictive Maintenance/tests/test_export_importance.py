import sys
import tempfile
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from export_importance import sort_feature_importances


class TestExportImportance(unittest.TestCase):
    def test_sort_feature_importances_orders_descending(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "feature_importance.csv"
            pd.DataFrame({
                "feature": ["volt_mean_24h", "rotate_mean_24h", "age"],
                "importance": [0.12, 0.65, 0.23],
            }).to_csv(csv_path, index=False)

            ranked = sort_feature_importances(str(csv_path))
            self.assertEqual(list(ranked["feature"]), ["rotate_mean_24h", "age", "volt_mean_24h"])
            self.assertGreater(ranked.loc[0, "importance"], ranked.loc[1, "importance"])


if __name__ == "__main__":
    unittest.main()
