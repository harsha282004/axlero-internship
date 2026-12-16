import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_prep import add_failure_label


class TestBoundaryAndIsolation(unittest.TestCase):
    def test_exact_24h_boundary_and_after_24h(self):
        base = pd.Timestamp("2015-01-01 00:00:00")
        df = pd.DataFrame({
            "machineID": [1, 1, 1],
            "datetime": [
                base,
                base + pd.Timedelta(seconds=1),
                base + pd.Timedelta(hours=24, seconds=1),
            ],
        })
        failures = pd.DataFrame({
            "machineID": [1],
            "datetime": [base + pd.Timedelta(hours=24)],
        })
        labeled = add_failure_label(df, failures, horizon_hours=24)
        self.assertEqual(int(labeled.loc[0, "target"]), 1)
        self.assertEqual(int(labeled.loc[1, "target"]), 1)
        self.assertEqual(int(labeled.loc[2, "target"]), 0)

    def test_failure_isolated_to_matching_machine(self):
        base = pd.Timestamp("2015-01-01 00:00:00")
        df = pd.DataFrame({
            "machineID": [1, 2],
            "datetime": [base, base],
        })
        failures = pd.DataFrame({
            "machineID": [1],
            "datetime": [base + pd.Timedelta(hours=6)],
        })
        labeled = add_failure_label(df, failures, horizon_hours=24)
        self.assertEqual(int(labeled.loc[labeled["machineID"] == 1, "target"].iloc[0]), 1)
        self.assertEqual(int(labeled.loc[labeled["machineID"] == 2, "target"].iloc[0]), 0)


if __name__ == "__main__":
    unittest.main()
