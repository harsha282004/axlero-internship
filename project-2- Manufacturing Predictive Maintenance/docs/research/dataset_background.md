# Dataset & Source Background: Microsoft Azure Predictive Maintenance

**Project:** Manufacturing Predictive Maintenance (24-Hour Ahead Alert System)
**Author:** Sri Chidvilas Govindarajula (Research, Dataset/Source Background & References)
**Date:** December 2, 2026

## 1. Source & Provenance
This project uses the Microsoft Azure Predictive Maintenance dataset (commonly referred to in community repositories as MAPM), originally introduced as an example/template dataset for predictive maintenance workflows on Azure. Because original tutorial materials were retired/archived over time while community mirrors and re-uploads remained available, exact upstream provenance and file snapshot verification should be checked against the repository's existing data pipeline and 100-machine development subset.

## 2. Dataset Structure, Fields & Coverage
The dataset covers 100 machines (`machineID` `1`–`100`) with hourly timestamps across five relational files:
* **Telemetry (`PdM_telemetry.csv`):** Hourly sensor readings (`datetime`, `machineID`, `volt`, `rotate`, `pressure`, `vibration`) across 2015.
* **Errors (`PdM_errors.csv`):** Non-shutdown operational error records (`datetime`, `machineID`, `errorID`), rounded to the closest hour; errors do not automatically equal failures.
* **Maintenance (`PdM_maint.csv`):** Component replacement records (`datetime`, `machineID`, `comp`), rounded to the closest hour.
* **Failures (`PdM_failures.csv`):** Failure-driven component replacements (`datetime`, `machineID`, `failure`), a subset of maintenance records rounded to the closest hour.
* **Machines (`PdM_Machines.csv`):** Static machine attributes (`machineID`, `model`, `age`).

## 3. Licensing, Repository Status & Unresolved Questions
* **No Separate Data License Assumed:** No separate standalone data license has been established or verified in project records; a separate data license must not be assumed.
* **Archived / Legacy Source Status:** Original example/template materials are legacy/archived, and community mirrors may vary in packaging.
* **Unresolved Questions for Confirmation:**
  * Which exact snapshot/checksum is canonical for the repository's 100-machine development subset?
  * Does the internship coordinator confirm dataset suitability and usage terms for the final submission?
  * How are maintenance records treated relative to failure labels, censoring, and gaps in the existing pipeline?
