import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def generate_pdm_sample(out_dir: str, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    machines = pd.DataFrame({
        "machineID": [1, 2, 3, 4],
        "model": ["model1", "model2", "model3", "model4"],
        "age": [10, 8, 14, 5],
    })
    machines.to_csv(target_dir / "PdM_machines.csv", index=False)

    dates = pd.date_range("2015-01-01 06:00:00", periods=72, freq="1h")
    rows = []
    for mid in machines["machineID"]:
        for dt in dates:
            rows.append({
                "datetime": dt,
                "machineID": mid,
                "volt": float(rng.normal(170, 12)),
                "rotate": float(rng.normal(445, 45)),
                "pressure": float(rng.normal(100, 10)),
                "vibration": float(rng.normal(40, 5)),
            })
    telemetry = pd.DataFrame(rows)
    telemetry.to_csv(target_dir / "PdM_telemetry.csv", index=False)

    errors = pd.DataFrame({
        "datetime": [pd.Timestamp("2015-01-02 10:00:00"), pd.Timestamp("2015-01-03 14:00:00")],
        "machineID": [1, 2],
        "errorID": ["error1", "error2"],
    })
    errors.to_csv(target_dir / "PdM_errors.csv", index=False)

    maint = pd.DataFrame({
        "datetime": [pd.Timestamp("2015-01-01 12:00:00"), pd.Timestamp("2015-01-03 08:00:00")],
        "machineID": [1, 3],
        "comp": ["comp1", "comp2"],
    })
    maint.to_csv(target_dir / "PdM_maint.csv", index=False)

    failures = pd.DataFrame({
        "datetime": [pd.Timestamp("2015-01-03 06:00:00")],
        "machineID": [1],
        "failure": ["comp1"],
    })
    failures.to_csv(target_dir / "PdM_failures.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic Azure PdM CSV files.")
    parser.add_argument("--out-dir", default="sample_data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_pdm_sample(args.out_dir, seed=args.seed)
    print(f"Generated sample PdM dataset in {args.out_dir}")


if __name__ == "__main__":
    main()
