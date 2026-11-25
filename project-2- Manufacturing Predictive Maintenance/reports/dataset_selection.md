# Dataset selection: Project 2, Manufacturing Predictive Maintenance

Date: 2026-11-03. Everything below was checked against the downloaded files or the
official pages unless marked "not verified".

## Status and decisions (updated 2026-11-03)
Decided by the project lead after reviewing the first version of this report:
- **Dataset:** the Microsoft Azure simulated dataset in `data/raw/` (not re-downloaded;
  checksums verified, see `data/README.md`).
- **Target (provisional):** will a failure occur within the next 24 hours, using only
  information available at prediction time. Machine-level; details below and in
  `reports/data_preparation_plan.md`. Stays provisional until confirmed against the
  project requirements and the coordinator's guidance.
- **Split:** chronological, January to August training, September to October
  validation, November to December testing, with 24-hour gaps (exact boundaries below).
- **Development subset:** a deterministic 100-machine subset for development only.

Mandatory caveats, to be repeated in the README, the final report and the presentation:
- The dataset is **simulated**. Results must not be represented as validated
  performance on real industrial machinery.
- The source repository is **archived** (last push 2019-05-24).
- The repository has an **MIT licence**, but a **separate dataset licence has not been
  established**. This report does not claim the data licence has been approved.
- The dataset's **suitability for the internship must be confirmed with the coordinator**.

## Requirements the dataset must support
From `data science & ML.pdf` (Axlero DS/ML PRD), Project 2, pp. 4 to 6:
- Rolling windows (3, 12 and 24 hours), lag features, FFT if vibration data is used.
- Resampling to a standard frequency (for example hourly) and missing-data handling.
- A failure state predicted at least 24 hours ahead, "or an appropriate dataset-specific window".
- A low false-positive rate.
- A strictly temporal validation split with no future leakage.
- Comparison of gradient boosting on lag features against an LSTM/GRU.
- A streaming simulation that processes one row at a time.

## Candidates

| | AI4I 2020 (UCI) | NASA C-MAPSS (turbofan) | Azure PdM telemetry (selected) |
|---|---|---|---|
| Official source | https://archive.ics.uci.edu/dataset/601 (DOI 10.24432/C5HS5C) | NASA data.nasa.gov; zip `https://data.nasa.gov/docs/legacy/CMAPSSData.zip` (downloaded and inspected). The dataset page itself was not verified | https://github.com/Azure/BatchSparkScoringPredictiveMaintenance |
| Download | Direct zip, 0.5 MB (also `ucimlrepo`) | Direct zip, 12.4 MB | Git LFS via `media.githubusercontent.com`, 325 MB |
| Licence | CC BY 4.0 | Not stated on the pages I found; not verified | MIT (repo licence; data licence not stated separately) |
| Size | 10,000 rows, 14 columns | FD001: 20,631 train rows, 100 engines; FD001 to FD004 total 160k train rows | 8.76 M telemetry rows, 1,000 machines |
| Real or simulated | Synthetic (UCI says so) | Simulated (NASA C-MAPSS simulator) | Simulated (repo README) |
| Time structure | **None.** Rows are independent products; no timestamp, no machine id. The "time series" tag is not backed by a time column | Cycle number per engine (not clock time) | **Hourly timestamps**, machineID, 1 year, complete grid |
| Labels | `Machine failure` flag plus 5 mode flags, describing the **current** row only | Run-to-failure; RUL is derivable for train, given for test (RUL_FD00x.txt) | Failure events with timestamp, machine and component |
| Rolling 3/12/24 h windows | Not meaningful (no time) | Possible only as cycle windows, not hours | Directly supported |
| 24 h-ahead target | Impossible: no future | Equivalent only as "within N cycles" | Genuine: the target is built from future events |
| Chronological validation | Not possible | Possible by engine, not by calendar time | Possible by calendar time |
| FFT / vibration | No vibration signal | 21 sensors, no raw waveform | Hourly vibration level, not a waveform (FFT would be weak) |
| Laptop practicality | Trivial | Easy | Heavy but workable (about 1 to 2 GB RAM; subsample machines if needed) |
| Main limitation | Cannot answer the PRD's temporal requirements | No hours; the "24 hours" spec must be reinterpreted as cycles; weaker fit for "streaming" and hourly resampling; licence unstated | Simulated; 325 MB; data licence not separately stated |

Other sources considered: the 100-machine Azure PdM variant on Kaggle (smaller; hosting, access
requirements and licence not verified); the original
`azuremlsampleexperiments` blob URL, which no longer responds (connection failed). No
other public dataset was downloaded.

## Why Azure PdM was selected
It is the only candidate that satisfies the PRD wording directly: hourly timestamps (so the
3/12/24 hour windows and the 24 hour horizon mean what the PRD says), a machine identifier,
timestamped failure events from which a **genuine future-failure target** can be built, and
enough machines and events to allow a temporal split plus a GRU/LSTM comparison. AI4I has no
temporal structure, and C-MAPSS would force the PRD's hour-based language into cycles.
Its downsides are real and listed below; C-MAPSS remains a reasonable fallback if the
coordinator requires a dataset with a published benchmark.

## Official source, licence, schema, size
See `data/README.md`. Summary: 5 gzip CSVs, 8,761,000 telemetry rows
(volt, rotate, pressure, vibration), 6,726 failures, 32,592 maintenance records, 11,967
errors, 1,000 machines. The licence is the repository's MIT licence; the data licence is
not stated separately (flagged for coordinator confirmation).

## Validation results (`scripts/download_dataset.py`, all passed)
- Checksums equal the Git LFS ids in the source repository for all five files.
- No missing values, no duplicate (machineID, datetime), no time gaps, 8,761 rows per machine.
- Every failure lies on the telemetry time grid and within the telemetry period.
- Period: 2015-01-01 06:00 to 2016-01-01 06:00.

## Target variable and interpretation
There is no label column in telemetry. The target must be constructed.

**Is there a genuine future-failure target? Yes**, because failures are timestamped events
independent of the sensor rows. This is not a "failure now" flag.

**Formulation (provisional):** for machine `m` at hour `t`, `y = 1` if any failure of `m`
occurs in `(t, t + 24h]`, else 0. The window excludes `t` itself (a failure at `t` or
earlier is never a future failure) and includes `t + 24h`. Sensor features use data at
or before `t`; event logs (errors, maintenance, failures) use records strictly before
`t`. See `reports/data_preparation_plan.md` for the full rules.

**Machine-level versus component-level.** Machine-level is the primary target:
telemetry is per machine (no component-specific signal), 358 machine-timestamps have
several components failing together (so component attribution is ambiguous), and the
PRD's alert is a per-machine maintenance alert. Component-level labels (`y_comp1` to
`y_comp4`) are constructed for analysis and reported, but are not the training target
in the first version.
- Preview on the full data (no model trained): 152,274 of 8,761,000 rows are positive
  (1.74%), so the problem is strongly imbalanced.
- Descriptive check that the sensors carry some signal: in the 24 h before a failure,
  mean rotate is 415 against 447 otherwise, pressure 104.7 against 100.8, volt 176.5
  against 170.7, vibration 42.3 against 40.3. This shows a shift exists; it does not show
  any model will reach a particular performance.

Alternatives, if the coordinator prefers: component-specific targets (4 binary targets),
or remaining time to next failure (regression). A multi-horizon version (12, 24, 48 h)
is a cheap extension.

## Known limitations and leakage risks
- **Simulated data.** Conclusions do not transfer to real machines. State this in the
  final report and the presentation.
- **Maintenance log leaks the answer.** 6,540 of 6,726 failures have a same-timestamp
  maintenance record for the same component: the replacement is the failure. Never use
  maintenance records at or after `t` as features. Records before `t` (time since last
  replacement) are legitimate.
- **Error log:** use only errors with timestamp at or before `t`.
- **Overlapping labels.** A 24 h target makes neighbouring rows near-duplicates; random
  row splits or shuffled CV would leak. Split by time only, with a 24 h purge gap.
- **Window warm-up and edge effects.** The first 24 rows per machine lack full rolling
  windows. The last 24 hours of the data cannot be labelled (the future is unobserved)
  and must be excluded; the preview above counts them as negative, which is a small bias.
- **Repeated failures.** 358 failures share a timestamp and machine with another failure,
  so labels cluster; the gap distribution between failures beyond that was not examined.
- **Fleet-level split.** All 1,000 machines appear in every period. That matches the
  intended use (forecasting for the same fleet) but is not a test of generalising to
  unseen machines. A machine-held-out check is an optional second experiment.
- **Class imbalance (1.7% positive).** Accuracy is meaningless. Use precision, recall,
  F1 and PR-AUC; apply class weights or resampling to training data only; choose the
  alert threshold on validation only.
- **Anomalous burst on 2015-01-02 03:00.** January's excess (777 against about 510 to
  560 in other months) comes from 186 failures on 172 machines at 03:00 on 2015-01-02
  (199 failures that day). Every other failure is at 06:00 and has a same-timestamp,
  same-component maintenance record; these 186 have none. This looks like an artefact
  of the simulation. Their label windows fall inside the first 23 warm-up hours that
  are excluded, but the events remain in the failure log. Raise with the coordinator.
- **Rows at a failure hour.** 6,368 rows have a failure at exactly `t`; only 2 are
  positive (a second failure within 24 h). They are kept, flagged for audit.
- **Data volume.** For development, use a subset of machines, then run the full set once.

## Chronological split (prediction-time `t`, all machines in every split)

A row's label depends on `(t, t + 24h]`, so a partition may only contain rows whose
whole label window ends before the next partition starts.

| Partition | Prediction times `t` | Rows (full data) | Positive rows |
|---|---|---|---|
| Excluded: warm-up | first 23 hours per machine, up to 2015-01-02 04:00 | 23,000 | n/a |
| Train | 2015-01-02 05:00 to 2015-08-31 23:00 | 5,803,000 | 99,475 (1.71%) |
| Gap (excluded) | all of 2015-09-01 | 24,000 | n/a |
| Validation | 2015-09-02 00:00 to 2015-10-30 23:00 | 1,416,000 | 23,508 (1.66%) |
| Gap (excluded) | all of 2015-10-31 | 24,000 | n/a |
| Test | 2015-11-01 00:00 to 2015-12-31 06:00 | 1,447,000 | 24,702 (1.71%) |
| Excluded: unlabelable | after 2015-12-31 06:00 (to 2016-01-01 06:00) | 24,000 | n/a |

Counts come from a one-off analysis with the label rule above (also summarised in
`reports/dataset_validation.json`, key `planning_2026-11-03`). Checks: the last training
row (08-31 23:00) has a label window ending 09-01 23:00, before validation starts; the
last validation row (10-30 23:00) ends 10-31 23:00, before test starts; the last test row
(12-31 06:00) ends exactly at the final observation. Rules: scalers and imputers are fit
on train only; hyper-parameters and the alert threshold are chosen on validation; test is
scored once. Validation and test rows may use earlier telemetry (past data) for rolling
features, but never labels or failures from a later partition.

## Open points for approval
1. Dataset licence and suitability: not established; confirm with the coordinator.
2. Confirm the 24 h horizon and the machine-level binary target.
3. Whether C-MAPSS should be used instead if a published benchmark is required.
4. Treatment of the 186-event burst on 2015-01-02 03:00.
More open items are in `reports/data_preparation_plan.md`.
