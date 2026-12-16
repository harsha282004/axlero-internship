import sys
from pathlib import Path
import unittest
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from data_prep import build_features, create_24h_failure_labels


class TestPdMPipeline(unittest.TestCase):
    def test_24h_failure_label_window(self):
        dates = pd.date_range("2025-01-01 00:00:00", periods=6, freq="h")
        telemetry = pd.DataFrame({
            "datetime": dates,
            "machineID": [1] * 6,
            "volt": [170.0] * 6,
        })
        failures = pd.DataFrame({
            "datetime": [dates[4]],  # 04:00
            "machineID": [1],
            "failure": ["comp1"],
        })

        labeled = create_24h_failure_labels(telemetry, failures, horizon_hours=2)
        expected = [0, 0, 1, 1, 0, 0]
        self.assertEqual(labeled["target_fail_24h"].tolist(), expected)

    def test_build_features_columns(self):
        dates = pd.date_range("2025-01-01 00:00:00", periods=5, freq="h")
        tables = {
            "telemetry": pd.DataFrame({
                "datetime": dates,
                "machineID": [1] * 5,
                "volt": [165, 170, 175, 168, 172],
                "rotate": [440, 450, 460, 445, 455],
                "pressure": [98, 100, 102, 99, 101],
                "vibration": [38, 40, 42, 39, 41],
            }),
            "machines": pd.DataFrame({"machineID": [1], "model": ["model1"], "age": [4]}),
            "errors": pd.DataFrame({"datetime": [dates[1]], "machineID": [1], "errorID": ["error1"]}),
            "maint": pd.DataFrame({"datetime": [dates[0]], "machineID": [1], "comp": ["comp1"]}),
            "failures": pd.DataFrame({"datetime": [dates[3]], "machineID": [1], "failure": ["comp1"]}),
        }
        df = build_features(tables)
        for col in ["volt_mean_3h", "volt_std_24h", "errors_last_24h", "hours_since_maint", "target_fail_24h"]:
            self.assertIn(col, df.columns)


if __name__ == "__main__":
    unittest.main()
