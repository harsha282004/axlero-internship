# Data preparation implementation plan

Project 2: Manufacturing Predictive Maintenance. Planning document only: no pipeline code,
model training or dashboard exists yet. Date: 2026-11-03.

Everything here applies to a **provisional** target and to **simulated** data. The source
repository is archived; the repo is MIT licensed but a separate dataset licence has not
been established; suitability for the internship needs coordinator confirmation. Results
must not be represented as validated performance on real industrial machinery.

Inputs: `data/raw/*.csv.gz` (checksums in `data/README.md`), requirements from
`data science & ML.pdf` pp. 4 to 6 (rolling windows of 3/12/24 hours, lag features,
temporally split validation with no future leakage, precision/recall/F1, a streaming
`predict.py` that processes one row at a time).

## 1. Target and prediction timestamp (provisional)

- **Prediction timestamp `t`:** an hourly timestamp on a machine's telemetry grid. The
  model sees what was observable at `t` and predicts for that machine.
- **Label:** `y(m, t) = 1` if machine `m` has at least one failure event with
  `t < failure_time <= t + 24h`; otherwise 0.
  - Strictly after `t`: a failure at `t` or earlier never counts as a future failure.
    Only 2 of the 6,368 rows with a failure exactly at `t` are positive.
  - `t + 24h` is included. Per machine only: other machines' failures never count.
  - The window is closed at 24 h; the horizon is a single named constant
    (`HORIZON_HOURS = 24`) so 12/48 h variants need no code change.
- **Final 24 hours:** rows with `t + 24h > last observation (2016-01-01 06:00)`, i.e.
  `t > 2015-12-31 06:00`, are dropped (24,000 rows). Their windows are incomplete, so a
  "no failure" label would be unsupported. They are not labelled negative.
- **Machine-level versus component-level:** machine-level is the primary target.
  Reasons: telemetry has no per-component signal; 358 machine-timestamps have several
  components failing together; the PRD alert is per machine. Component labels
  `y_comp1` to `y_comp4` are built with the same rule for analysis and reporting only.
  Positive rows (full data, train/val/test): comp1 29,922/6,804/7,110; comp2
  39,825/10,092/9,906; comp3 16,040/3,540/4,068; comp4 19,448/4,344/4,842.
- **Overlap:** each failure produces about 24 consecutive positive rows, so rows are
  strongly autocorrelated. Positive rows are not independent examples (see section 8).
- Stays provisional until confirmed against the project requirements and coordinator.

## 2. What is "available at prediction time"

| Source | Rule for row `t` | Reason |
|---|---|---|
| Telemetry (volt, rotate, pressure, vibration) | observations at timestamps `<= t` | measured in or before hour `t` |
| `errors` | records with timestamp `< t` | event logs may be written after the hour; strict is conservative |
| `maint` (replacements and scheduled maintenance) | records with timestamp `< t` | 6,540 of 6,726 failures have a same-timestamp maintenance record for the same component; the record at or after the failure is the failure itself |
| `failures` | **never used as an input feature in v1** | label source; failure history is an optional later ablation, strictly `< t` |
| `machines` (model, age) | static, allowed | known in advance |

Maintenance leakage safeguard: no maintenance feature may use a record with timestamp
`>= t`. A unit test builds a synthetic machine whose only maintenance record coincides
with a failure and asserts that the features for every `t <= failure_time` are identical
with and without that record. The permitted maintenance feature is "hours since the last
replacement of each component using records strictly before `t`". Because failures
trigger replacements, this feature could encode the failure history indirectly after a
failure; that is legitimate (known at `t`), but ablate it (section 5) so its effect is
visible.

## 3. Temporal partitioning

Partition by prediction time `t`, with a 24-hour gap so that no label window crosses into
the next partition.

| Partition | `t` range (inclusive) | Notes |
|---|---|---|
| Warm-up (excluded) | first 23 rows per machine, up to 2015-01-02 04:00 | 24-hour rolling windows incomplete |
| Train | 2015-01-02 05:00 to 2015-08-31 23:00 | last label window ends 2015-09-01 23:00 |
| Gap (excluded) | 2015-09-01 00:00 to 23:00 | |
| Validation | 2015-09-02 00:00 to 2015-10-30 23:00 | last label window ends 2015-10-31 23:00 |
| Gap (excluded) | 2015-10-31 00:00 to 23:00 | |
| Test | 2015-11-01 00:00 to 2015-12-31 06:00 | last label window ends 2016-01-01 06:00 |
| Unlabelable (excluded) | after 2015-12-31 06:00 | |

Full-data sizes: train 5,803,000 rows (99,475 positive); validation 1,416,000 (23,508);
test 1,447,000 (24,702). Excluded: warm-up 23,000; gaps 48,000; unlabelable 24,000.

Rules:
- **Features may look back across a boundary** (a validation row at 2015-09-02 00:00 uses
  telemetry from 09-01); that is past data and is correct. **Labels and failure events
  must never cross a boundary:** the gap guarantees train labels contain no validation
  failures.
- Every partition contains all machines (fleet forecasting). It does not test generalising
  to unseen machines; an optional machine-held-out experiment can be added later.
- Scalers, imputers and any learned statistic are fit on train rows only, then applied.
- No random row-level splitting anywhere. The split is a pure function of `t`, so the
  same code is used for the subset and the full data.
- Boundaries are constants in one module (`src/splits.py`) and written to
  `data/processed/split_manifest.json` with row counts and a content hash.

## 4. Development subset

- **Method:** `numpy.random.default_rng(42).choice(sorted machineIDs, 100, replace=False)`,
  then sorted. Selection happens on machine IDs only; all hourly rows, events and records
  of a chosen machine are kept together and chronological order is untouched.
- **Result (recorded in `reports/dataset_validation.json`, key
  `planning_2026-11-03.dev_subset`):** 100 machines; models model1 10, model2 16,
  model3 50, model4 24; 650 failure events. Positive rows: train 9,398 (98 machines have
  one), validation 2,442 (70 machines), test 2,400 (74 machines). Rejected alternatives
  checked: seed 0 (similar) and 200 machines (more rows, not needed).
- **IDs:** `42, 60, 65, 74, 78, 81, 86, 96, 118, 127, 140, 148, 156, 158, 169, 184, 185,
  186, 212, 222, 239, 260, 288, 309, 315, 323, 335, 342, 347, 354, 359, 374, 386, 392,
  397, 413, 415, 420, 423, 430, 432, 446, 451, 456, 461, 465, 471, 476, 480, 507, 518,
  524, 553, 592, 594, 597, 621, 634, 637, 644, 656, 657, 661, 670, 672, 682, 691, 696,
  699, 713, 715, 717, 721, 723, 740, 760, 764, 772, 773, 777, 778, 799, 805, 820, 824,
  831, 836, 847, 857, 876, 887, 890, 894, 919, 923, 933, 951, 964, 965, 980`
  (SHA-256 of the comma-joined list: `0e9f2c7c83b2f90e75840b1e944a50588b87fc86989f8ac08173c93c39a3f167`).
- **Reproducibility:** generator output is not guaranteed identical across NumPy versions
  (analysis used NumPy 2.5.2), so the committed ID list is authoritative. The code writes
  `data/interim/subset_machine_ids.json` (IDs, seed, method, hash) and a test asserts the
  regenerated IDs equal the committed list.
- **Use:** development, debugging and tests only. Never quote subset results as final
  performance. The final model is trained and scored on the full dataset and the
  prescribed test period, subject to hardware (section 10).

## 5. Planned pipeline and modules

PRD layout, adding `labels.py` and `splits.py` for testability.

| Step | Module | Output |
|---|---|---|
| Load and validate schema | `src/dataset.py` | typed DataFrames |
| Hourly grid, ordering, duplicates | `src/dataset.py` | `data/interim/telemetry_clean.*` |
| Labels | `src/labels.py` | `y` and `y_comp1..4`, `window_complete` |
| Features | `src/features.py` | `data/processed/features_<split>.*` |
| Partitions | `src/splits.py` | split manifest |
| Subset | `src/subset.py` | `data/interim/subset_machine_ids.json` |
| Command line | `scripts/prepare_data.py` | runs all of the above with `--subset` / `--full` |

**5.1 Loading and schema validation.** Reuse the column and dtype expectations in
`scripts/download_dataset.py`. Assert exact column names and dtypes, parse `datetime`
with an explicit format, require `machineID` to be an integer in machines, and fail loudly
on any deviation. Verify raw file checksums before reading (already pinned in the
download script).

**5.2 Timestamps and ordering.** Sort by (`machineID`, `datetime`) with a stable sort;
assert each machine has exactly one row per hour with 3600-second steps (currently true
for all 1,000 machines). All joins are by (`machineID`, time) so cross-machine mixing
cannot occur. Event logs are sorted per machine for `searchsorted` lookups.

**5.3 Identifiers.** `machineID` (1 to 1000) is the group key for rolling operations,
splits of work and tests. Components are `comp1` to `comp4`; failures and maintenance are
per (machine, component).

**5.4 Failure events and labels.** Use per-machine sorted failure times and
`searchsorted`: `y = right(t + 24h) > right(t)`. Do not deduplicate multi-component
timestamps for the machine-level label (union is correct); keep them for component
labels. Do not drop the 186-event burst at 2015-01-02 03:00 (anomaly, to be raised with
the coordinator): its label windows fall in the excluded warm-up rows, so training labels
are unaffected, and failure-history features are not used in v1.

**5.5 Leakage-safe features.** All trailing, causal, computed per machine, window =
last `W` observations including `t`:
- Rolling mean, std, min, max of each sensor for `W` = 3, 12, 24 (48 features); std uses
  `ddof=1` (document it).
- Lags of each sensor at 1, 3, 12 and 24 hours; differences from the 24-hour mean.
- Error counts per `errorID` and total over the previous 24 hours (records `< t`).
- Hours since last maintenance per component (records `< t`), capped for machines with no
  prior record; machine `model` (one-hot) and `age`.
- No smoothing that looks forward: the PRD suggests Savitzky-Golay, which is centred by
  default and **leaks**; only causal smoothing (trailing moving average, or causal
  filter) is allowed.
- FFT features: the PRD asks for FFT "if using vibration data". Here vibration is one
  hourly scalar, not a waveform, so FFT is not meaningful. Document this and ask the
  coordinator whether rolling spectral features of the hourly series are expected.
- Feature groups for ablation: A sensors; B + errors; C + maintenance history; D +
  failure history (off by default).
- Rows without a full 24-hour window are excluded (warm-up), never zero-filled.

**5.6 Missing values and duplicates.** Raw data has none today (validated). The pipeline
still asserts no nulls and no duplicate (`machineID`, `datetime`) and raises on
violation, rather than silently imputing. Resampling to hourly is therefore a verified
no-op. Imputation, if later needed, is causal (forward-fill with a limit) and fit on train
only; a streaming input with a missing value yields a defined "no alert, data missing"
status rather than a silent fill.

**5.7 Memory.** Full features at roughly 80 float32 columns for 8.76 M rows is about
3 GB. Process one machine (or a few) at a time, write per-split files in a chunked
format, and keep dev runs on the subset. Parquet needs `pyarrow` (not installed; propose
adding); otherwise use gzip CSV or NumPy files. Decision needed.

**5.8 Streaming consistency.** `predict.py` will process one row at a time, so every
batch feature must be reproducible from a bounded per-machine buffer (24 rows of
telemetry, 24 hours of errors, last maintenance times). A test feeds the same machine
row by row and asserts equality with the batch features.

## 6. Evaluation (imbalance-aware)

The positive rate is about 1.7%, so accuracy is not reported as a headline.
- Row level: precision, recall, F1 for the positive class, PR-AUC (average precision),
  confusion matrix, false-positive rate, all at an explicit threshold.
- Threshold: chosen on validation only, never on test; report validation and test.
- Event level (needed because one failure gives about 24 positive rows): fraction of
  failure events with at least one alert in the preceding 24 hours, lead time of the
  first alert, and false alerts per machine-week. These match the PRD's "low
  false-positive rate" intent.
- Baselines: always-negative; a simple rule (for example low `rotate`); a class-weighted
  logistic regression. The PRD compares gradient boosting and LSTM/GRU against these.
- Imbalance handling (class weights or resampling) applies to training rows only.
- No numeric false-positive-rate target is given in the documents; this needs the
  coordinator's definition.

## 7. Tests (pytest, written before or with the code)

Labels (`tests/test_labels.py`), on tiny hand-built frames:
- a failure exactly at `t` does not make row `t` positive; one at `t + 1h` does;
- a failure at `t + 24h` is positive; at `t + 25h` is not;
- a failure on machine B never labels machine A;
- two components failing at the same timestamp give one machine-level positive and
  correct component labels;
- rows with `t > last_observation - 24h` are excluded, not negative;
- two failures within 24 h do not break or double-count the label.

Leakage and splits (`tests/test_splits.py`, `tests/test_features.py`):
- partitions are disjoint, ordered, and `t + 24h < next partition start` for the last row
  of train and validation;
- for each partition, no label window contains an event timestamp from a later partition;
- causality: change all telemetry and logs after `t` and assert the features at `t` are
  unchanged;
- maintenance leakage test from section 2;
- scaler/imputer fit on train only: statistics unchanged when validation/test data change;
- batch features equal row-by-row streaming features;
- shuffling the rows of the input does not change the output (ordering is enforced).

Data and subset (`tests/test_dataset.py`, `tests/test_subset.py`):
- schema, nulls, duplicates and non-hourly steps each raise a clear error;
- raw checksum mismatch is reported;
- subset IDs equal the committed list and its hash; all hours of a chosen machine are
  present, and no other machine appears.

Planned acceptance: all tests pass on a clean checkout without raw data present for the
unit tests (synthetic frames), and a separate marked test runs against the real subset.

## 8. Risks and concerns

| Risk | Handling |
|---|---|
| Label autocorrelation (24 positive rows per event) | row-level metrics overstate the sample size; report event-level metrics; use time splits only |
| Simulated data | state in every report; no real-machine claims |
| Burst of 186 failures at 2015-01-02 03:00 | keep in logs, excluded from labels by warm-up, ask coordinator |
| Maintenance log shows failures | strictly `< t`; unit test; ablation |
| Gradient-boosting on lag features can look at "hours since maintenance" proxies | ablation groups to show the effect |
| Row-level high recall may be a few easy machines | report per-machine recall spread |
| Imbalance (about 1.7%) | PR-AUC, event-level metrics, validation-only threshold |
| Subset results misrepresent the final model | label all subset outputs "development"; final run on full data |
| Hardware | full data about 3 GB of features; chunk by machine; GRU may need subsampling windows (decision later) |
| numpy RNG stability | committed ID list is authoritative |
| `download_dataset.py --validate-only` overwrites `dataset_validation.json` | the planning key would be lost; the prep script should write its own artifacts, or the download script should merge keys |

## 9. Implementation order (after approval) with checkpoints

1. `src/dataset.py` and `tests/test_dataset.py`. Checkpoint: schema tests pass; validation on
   real files matches the existing report.
2. `src/labels.py` and `tests/test_labels.py`. Checkpoint: hand-built cases pass; the
   full-data positive counts equal 99,475 / 23,508 / 24,702 (this plan's numbers).
3. `src/splits.py`, `src/subset.py` and tests. Checkpoint: row counts equal this plan;
   subset hash matches.
4. `src/features.py`, causality and streaming tests. Checkpoint: all pass on subset.
5. `scripts/prepare_data.py` for subset, then full. Checkpoint: reproducible rerun gives
   identical file hashes.
6. Only then: baselines and models (not part of this task).

Daily small commits are required by the handbook; each step above is one or more commits.

## 10. Open decisions

1. Coordinator: confirm dataset suitability and licence, and the 24-hour horizon.
2. Machine-level versus component-level as the graded target (this plan: machine-level).
3. FFT: skip, or define rolling spectral features for the hourly series.
4. Failure-history and maintenance-history features: allowed groups for the final model.
5. Storage format: add `pyarrow` (Parquet) or use gzip CSV/NumPy.
6. Treatment of the 186 failures at 2015-01-02 03:00.
7. Numeric target for a "low" false-positive rate, and whether event-level metrics are
   acceptable alongside precision/recall/F1.
8. Keep rows with a failure exactly at `t` (this plan: yes, 6,368 rows, 2 positive) or
   exclude them.
9. Full-data GRU/LSTM training: hardware to be confirmed.
