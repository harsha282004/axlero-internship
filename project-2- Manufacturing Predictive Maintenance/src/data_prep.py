from pathlib import Path
import numpy as np
import pandas as pd


def load_azure_pdm_data(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load standard Microsoft Azure Predictive Maintenance CSV tables."""
    data_path = Path(data_dir)
    files = {
        "telemetry": "PdM_telemetry.csv",
        "errors": "PdM_errors.csv",
        "maint": "PdM_maint.csv",
        "machines": "PdM_machines.csv",
        "failures": "PdM_failures.csv",
    }
    tables: dict[str, pd.DataFrame] = {}
    for key, filename in files.items():
        file_path = data_path / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Missing expected Azure PdM file: {file_path}")
        df = pd.read_csv(file_path)
        if "datetime" in df.columns:
            df["datetime"] = pd.to_datetime(df["datetime"])
        tables[key] = df
    return tables


def create_24h_failure_labels(
    telemetry: pd.DataFrame,
    failures: pd.DataFrame,
    horizon_hours: int = 24,
) -> pd.DataFrame:
    """
    Create binary target `target_fail_24h` = 1 if a failure occurs for that
    machine within (t, t + horizon_hours], else 0.
    """
    df = telemetry.sort_values(["machineID", "datetime"]).copy()
    df["target_fail_24h"] = 0

    failures_sorted = failures.sort_values(["machineID", "datetime"])
    for machine_id, group in df.groupby("machineID", sort=False):
        m_fails = failures_sorted[failures_sorted["machineID"] == machine_id]["datetime"]
        if m_fails.empty:
            continue
        fail_times = m_fails.to_numpy(dtype="datetime64[ns]")
        obs_times = group["datetime"].to_numpy(dtype="datetime64[ns]")
        horizon_ns = np.timedelta64(horizon_hours, "h")

        idx_left = np.searchsorted(fail_times, obs_times, side="right")
        idx_right = np.searchsorted(fail_times, obs_times + horizon_ns, side="right")
        df.loc[group.index, "target_fail_24h"] = (idx_right > idx_left).astype(int)

    return df


def build_features(
    tables: dict[str, pd.DataFrame],
    windows_hours: tuple[int, ...] = (3, 24),
) -> pd.DataFrame:
    """Build rolling sensor aggregates plus recent error and maintenance indicators."""
    telemetry = tables["telemetry"].sort_values(["machineID", "datetime"]).copy()
    machines = tables["machines"].copy()
    errors = tables["errors"].copy()
    maint = tables["maint"].copy()

    sensor_cols = [c for c in ["volt", "rotate", "pressure", "vibration"] if c in telemetry.columns]

    for w in windows_hours:
        for col in sensor_cols:
            grouped = telemetry.groupby("machineID")[col]
            telemetry[f"{col}_mean_{w}h"] = grouped.transform(
                lambda s: s.rolling(w, min_periods=1).mean()
            )
            telemetry[f"{col}_std_{w}h"] = grouped.transform(
                lambda s: s.rolling(w, min_periods=1).std().fillna(0.0)
            )

    merged = telemetry.merge(machines, on="machineID", how="left")
    if "model" in merged.columns:
        merged["model"] = merged["model"].astype("category").cat.codes

    if not errors.empty:
        errors = errors.sort_values("datetime").copy()
        errors["error_flag"] = 1
        merged = merged.sort_values("datetime")
        err_counts = pd.merge_asof(
            merged[["machineID", "datetime"]].sort_values("datetime"),
            errors[["machineID", "datetime", "error_flag"]].sort_values("datetime"),
            on="datetime",
            by="machineID",
            tolerance=pd.Timedelta(hours=24),
            direction="backward",
        )
        merged["errors_last_24h"] = err_counts["error_flag"].fillna(0).values
    else:
        merged["errors_last_24h"] = 0

    if not maint.empty:
        maint = maint.sort_values("datetime").copy()
        maint["last_maint_dt"] = maint["datetime"]
        merged = merged.sort_values("datetime")
        m_aligned = pd.merge_asof(
            merged[["machineID", "datetime"]].sort_values("datetime"),
            maint[["machineID", "datetime", "last_maint_dt"]].sort_values("datetime"),
            on="datetime",
            by="machineID",
            direction="backward",
        )
        hours_since = (
            m_aligned["datetime"] - m_aligned["last_maint_dt"]
        ).dt.total_seconds() / 3600.0
        merged["hours_since_maint"] = hours_since.fillna(9999.0).clip(lower=0.0).values
    else:
        merged["hours_since_maint"] = 9999.0

    labeled = create_24h_failure_labels(merged, tables["failures"], horizon_hours=24)
    return labeled.sort_values(["datetime", "machineID"]).reset_index(drop=True)


def summarize_split(train_df, val_df, target_col: str = "target_fail_24h") -> dict:
    return {
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "train_positive_rate": float(train_df[target_col].mean()) if len(train_df) > 0 else 0.0,
        "val_positive_rate": float(val_df[target_col].mean()) if len(val_df) > 0 else 0.0,
    }
