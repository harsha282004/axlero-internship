"""Download and validate the Project 2 dataset (Azure predictive-maintenance telemetry).

Source: https://github.com/Azure/BatchSparkScoringPredictiveMaintenance (MIT licence),
files under data/ stored with Git LFS and fetched from media.githubusercontent.com.

Usage (from anywhere):
    python scripts/download_dataset.py                 # download missing files, then validate
    python scripts/download_dataset.py --validate-only # no network access
    python scripts/download_dataset.py --force         # re-download files that fail the checksum

Existing files are never overwritten unless --force is given. Each file is checked
against a pinned SHA-256 (equal to the Git LFS object id published in the source repo).
Writes a machine-readable summary to reports/dataset_validation.json.
Exit code is 0 only if every download/validation check passes.
"""
import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_JSON = PROJECT_ROOT / "reports" / "dataset_validation.json"

BASE_URL = ("https://media.githubusercontent.com/media/Azure/"
            "BatchSparkScoringPredictiveMaintenance/master/data/")

# name -> (sha256, size in bytes); sha256 equals the LFS oid in the source repository
FILES = {
    "telemetry.csv.gz": ("f3b268875ec359efdb90f85d72c09ecdc00bfe01b715a621ebbd58cc76f0894a", 324428000),
    "failures.csv.gz": ("c8dc17890a7b49522cdfb5d2d2ff5210a43af6579ab9eb93cc69effa78bde658", 27787),
    "maint.csv.gz": ("fed91dfcbe95e3396a6a5fa144dbacb0ca463eefb5176ab4b695e0703dbd1442", 119750),
    "errors.csv.gz": ("95f46c65080e66ecb5cfe586ff835aaad53f5c056efd4b5f63341d9292ed7d0b", 51410),
    "machines.csv.gz": ("6e11afee4cf18242acf2eb3a43c50b0770b9041758e020b853b15a87cf4b2f42", 3664),
}

EXPECTED_COLUMNS = {
    "telemetry.csv.gz": ["datetime", "machineID", "volt", "rotate", "pressure", "vibration"],
    "failures.csv.gz": ["datetime", "machineID", "failure"],
    "maint.csv.gz": ["datetime", "machineID", "comp"],
    "errors.csv.gz": ["datetime", "machineID", "errorID"],
    "machines.csv.gz": ["machineID", "model", "age"],
}
EXPECTED_ROWS = {"telemetry.csv.gz": 8_761_000, "failures.csv.gz": 6_726,
                 "maint.csv.gz": 32_592, "errors.csv.gz": 11_967, "machines.csv.gz": 1_000}
SENSORS = ["volt", "rotate", "pressure", "vibration"]
HORIZON_HOURS = 24


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name, force):
    """Fetch one file. Returns True on success. Never overwrites a file silently."""
    expected_sha, expected_size = FILES[name]
    dest = RAW_DIR / name
    if dest.exists():
        if sha256_of(dest) == expected_sha:
            print(f"[SKIP] {name}: already present, checksum OK")
            return True
        if not force:
            print(f"[FAIL] {name}: exists but checksum differs; not overwriting (use --force)")
            return False
        print(f"[WARN] {name}: checksum differs, re-downloading (--force)")
    part = dest.with_suffix(dest.suffix + ".part")
    url = BASE_URL + name
    print(f"[DOWN] {name} ({expected_size / 1e6:.1f} MB) <- {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "axlero-project2-downloader"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        part.unlink(missing_ok=True)
        print(f"[FAIL] {name}: download error: {exc}")
        return False
    if part.stat().st_size != expected_size or sha256_of(part) != expected_sha:
        part.unlink(missing_ok=True)
        print(f"[FAIL] {name}: size/checksum mismatch after download; file discarded")
        return False
    part.replace(dest)
    print(f"[ OK ] {name}: downloaded and verified")
    return True


def read(name):
    # no parse_dates here: explicit, strict parsing happens in validate()
    return pd.read_csv(RAW_DIR / name)


def validate():
    checks, summary = {}, {}

    def check(name, ok, detail=""):
        checks[name] = bool(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    tables = {}
    for name in FILES:
        path = RAW_DIR / name
        if not path.is_file():
            check(f"{name} present", False, "missing")
            return checks, summary
        check(f"{name} sha256", sha256_of(path) == FILES[name][0])
        df = read(name)
        check(f"{name} columns", list(df.columns) == EXPECTED_COLUMNS[name], str(list(df.columns)))
        check(f"{name} row count", len(df) == EXPECTED_ROWS[name], f"{len(df):,}")
        check(f"{name} no missing values", int(df.isna().sum().sum()) == 0)
        if "datetime" in df:
            df["datetime"] = pd.to_datetime(df["datetime"], format="%Y-%m-%d %H:%M:%S")
        tables[name] = df
        summary[name] = {"rows": int(len(df)), "sha256": FILES[name][0]}

    tel, fail = tables["telemetry.csv.gz"], tables["failures.csv.gz"]
    maint, err, mach = tables["maint.csv.gz"], tables["errors.csv.gz"], tables["machines.csv.gz"]

    # ---- telemetry: temporal structure ----
    check("telemetry: no duplicate (machineID, datetime)", int(tel.duplicated(["machineID", "datetime"]).sum()) == 0)
    tel = tel.sort_values(["machineID", "datetime"], kind="stable").reset_index(drop=True)
    gaps = tel.groupby("machineID")["datetime"].diff().dropna()
    check("telemetry: strictly hourly, no gaps per machine", bool((gaps.dt.total_seconds() == 3600).all()))
    per_machine = tel.groupby("machineID").size()
    check("telemetry: 1000 machines x 8761 hourly rows", len(per_machine) == 1000 and bool((per_machine == 8761).all()))
    t0, t1 = tel["datetime"].min(), tel["datetime"].max()
    summary["telemetry_range"] = [str(t0), str(t1)]
    print(f"       telemetry range: {t0} -> {t1}")
    summary["sensor_describe"] = {s: {k: float(v) for k, v in tel[s].describe().items()} for s in SENSORS}
    check("telemetry: sensor values finite", bool(np.isfinite(tel[SENSORS].to_numpy()).all()))

    # ---- failures ----
    check("failures: no exact duplicate rows", int(fail.duplicated().sum()) == 0)
    check("failures: components are comp1-comp4", sorted(fail["failure"].unique()) == ["comp1", "comp2", "comp3", "comp4"])
    check("failures: all machineIDs exist in machines", set(fail["machineID"]) <= set(mach["machineID"]))
    keys = set(zip(tel["machineID"], tel["datetime"]))
    on_grid = all((m, t) in keys for m, t in zip(fail["machineID"], fail["datetime"]))
    check("failures: every failure timestamp lies on the telemetry grid", on_grid)
    check("failures: all within telemetry period", bool(fail["datetime"].between(t0, t1).all()))
    summary["failures_by_component"] = {k: int(v) for k, v in fail["failure"].value_counts().sort_index().items()}
    summary["failures_per_machine"] = {k: float(v) for k, v in fail.groupby("machineID").size().describe().items()}
    summary["machines_with_no_failure"] = int(1000 - fail["machineID"].nunique())
    fm = fail.groupby(fail["datetime"].dt.to_period("M")).size()
    summary["failures_by_month"] = {str(k): int(v) for k, v in fm.items()}
    print("       failures by component:", summary["failures_by_component"])
    print("       failures by month    :", summary["failures_by_month"])
    same_time = int(fail.duplicated(["machineID", "datetime"]).sum())
    summary["failures_same_machine_same_time"] = same_time
    print(f"       failures sharing machine+timestamp (multi-component): {same_time}")

    # ---- other tables ----
    check("maint/errors: machineIDs exist in machines",
          set(maint["machineID"]) <= set(mach["machineID"]) and set(err["machineID"]) <= set(mach["machineID"]))
    summary["maint_range"] = [str(maint["datetime"].min()), str(maint["datetime"].max())]
    summary["errors_range"] = [str(err["datetime"].min()), str(err["datetime"].max())]
    summary["machines_model_counts"] = {k: int(v) for k, v in mach["model"].value_counts().sort_index().items()}
    check("machines: unique machineID", mach["machineID"].is_unique)

    # ---- target preview: any failure in (t, t+24h] (no model is trained here) ----
    fail_times = {m: np.sort(g["datetime"].to_numpy()) for m, g in fail.groupby("machineID")}
    h = np.timedelta64(HORIZON_HOURS, "h")
    labelled = 0
    positives = 0
    pos_by_month = {}
    for m, g in tel.groupby("machineID", sort=True):
        t = g["datetime"].to_numpy()
        ft = fail_times.get(m, np.array([], dtype="datetime64[ns]"))
        lo = np.searchsorted(ft, t, side="right")        # first failure strictly after t
        hi = np.searchsorted(ft, t + h, side="right")    # failures at or before t + 24h
        y = hi > lo
        labelled += len(y)
        positives += int(y.sum())
        months = pd.Series(t[y]).dt.to_period("M").astype(str)
        for k, v in months.value_counts().items():
            pos_by_month[k] = pos_by_month.get(k, 0) + int(v)
    summary["target_preview_24h"] = {"rows": labelled, "positive_rows": positives,
                                     "positive_rate": positives / labelled,
                                     "positive_rows_by_month": dict(sorted(pos_by_month.items()))}
    print(f"       24h-ahead target preview: {positives:,}/{labelled:,} positive rows ({positives / labelled:.3%})")

    summary["checks"] = checks
    return checks, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate-only", action="store_true", help="skip downloading")
    ap.add_argument("--force", action="store_true", help="re-download files whose checksum differs")
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not args.validate_only:
        results = [download(n, args.force) for n in FILES]
        if not all(results):
            print("RESULT: FAIL (download)")
            return 1
    checks, summary = validate()
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(summary, indent=2, default=str))
    ok = bool(checks) and all(checks.values())
    print(f"Summary written to {REPORT_JSON}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
