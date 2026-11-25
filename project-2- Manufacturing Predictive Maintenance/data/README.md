# Dataset: Azure predictive-maintenance telemetry (simulated, 1,000 machines)

## Provenance
- **Source repository:** https://github.com/Azure/BatchSparkScoringPredictiveMaintenance
  (Microsoft; archived, last push 2019-05-24)
- **Files:** `data/*.csv.gz` in that repository, stored with Git LFS and fetched from
  `https://media.githubusercontent.com/media/Azure/BatchSparkScoringPredictiveMaintenance/master/data/<file>`
- **Downloaded:** 2026-11-03 by `scripts/download_dataset.py`
- **Licence:** MIT (Copyright Microsoft Corporation), the licence of the source repository.
  The repository does not state a separate licence for the data files, and its README
  describes them as "simulated data sets". Treat the MIT licence as covering them, keep
  the attribution below, and confirm with the coordinator if redistribution is planned.
- **Attribution:** Data: Microsoft, BatchSparkScoringPredictiveMaintenance (MIT).
- **Nature of the data:** simulated, not measured on real machines. See the limitations.

## Files (all in `data/raw/`, ignored by Git)
| File | Rows | Columns | Meaning | SHA-256 |
|---|---|---|---|---|
| `telemetry.csv.gz` (324 MB) | 8,761,000 | datetime, machineID, volt, rotate, pressure, vibration | hourly sensor readings | `f3b268875ec359efdb90f85d72c09ecdc00bfe01b715a621ebbd58cc76f0894a` |
| `failures.csv.gz` | 6,726 | datetime, machineID, failure | component failure events (comp1 to comp4) | `c8dc17890a7b49522cdfb5d2d2ff5210a43af6579ab9eb93cc69effa78bde658` |
| `maint.csv.gz` | 32,592 | datetime, machineID, comp | component replacement records | `fed91dfcbe95e3396a6a5fa144dbacb0ca463eefb5176ab4b695e0703dbd1442` |
| `errors.csv.gz` | 11,967 | datetime, machineID, errorID | non-fatal error events (error1 to error5) | `95f46c65080e66ecb5cfe586ff835aaad53f5c056efd4b5f63341d9292ed7d0b` |
| `machines.csv.gz` | 1,000 | machineID, model, age | machine metadata (model1 to model4, age 0 to 20; the unit is not documented in the source) | `6e11afee4cf18242acf2eb3a43c50b0770b9041758e020b853b15a87cf4b2f42` |

The SHA-256 values equal the Git LFS object ids published in the source repository, so
they verify the files independently of the download.

## Setup (reproducible)
Run from the project folder, with `numpy` and `pandas` available:

    python scripts/download_dataset.py                  # download missing files and validate
    python scripts/download_dataset.py --validate-only  # validate without network access

The script never overwrites an existing file (use `--force` to re-download a file whose
checksum differs), checks size and SHA-256 after download, and writes
`reports/dataset_validation.json`. It exits non-zero if anything fails.
About 325 MB of disk and roughly 1 to 2 GB of RAM are needed to load telemetry.

## Validation summary (from the run on 2026-11-03; all checks passed)
- Columns, row counts and checksums match the expected values; no missing values in any file.
- Telemetry: 1,000 machines x 8,761 hourly rows each, 2015-01-01 06:00 to 2016-01-01 06:00,
  no duplicate (machineID, datetime), no gaps (every step is exactly one hour).
- Failures: 6,726 events (comp1 1,886; comp2 2,587; comp3 1,012; comp4 1,241); every
  failure lies on the telemetry time grid; every machine has at least one failure (1 to 17,
  mean 6.7). 358 failures share a machine and timestamp with another component's failure.
- Maintenance records start 2014-06-01 (4,000 of them precede the telemetry period).

Full details and the recommended target and split: `reports/dataset_selection.md`.

## Known limitations
- Simulated data: results show the pipeline works, not that it works on real machines.
- Only one year of data, one stream per machine, a single hour-aligned sampling rate.
- Failure events are component-level; there is no explicit failure label in telemetry.
- The maintenance log records the replacement made at a failure (6,540 of 6,726 failures
  have a same-timestamp maintenance record for the same component), so it cannot be used
  as an input at or after the prediction time.
