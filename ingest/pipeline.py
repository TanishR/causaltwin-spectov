"""Heterogeneous time-series and discrete event ingestion pipeline."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sim.metadata import SYSTEM_VARIABLES


@dataclass
class IngestedDataset:
    """Aligned, imputed dataset ready for causal discovery and modeling."""

    df: pd.DataFrame
    events: pd.DataFrame
    variables: List[str]
    event_columns: List[str]
    missing_before: Dict[str, int]
    missing_after: Dict[str, int]
    freq: str


def load_timeseries(path: Path | str) -> pd.DataFrame:
    """Load continuous time-series CSV and parse timestamps."""
    df = pd.read_csv(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def load_events(path: Path | str) -> pd.DataFrame:
    """Load discrete event CSV (maintenance, alarms) and parse timestamps."""
    events = pd.read_csv(path)
    if "timestamp" in events.columns and len(events) > 0:
        events["timestamp"] = pd.to_datetime(events["timestamp"])
        events = events.sort_values("timestamp").reset_index(drop=True)
    return events


def align_and_resample(
    ts_df: pd.DataFrame,
    events_df: Optional[pd.DataFrame] = None,
    variables: Sequence[str] = SYSTEM_VARIABLES,
    freq: str = "5min",
) -> Tuple[pd.DataFrame, List[str]]:
    """Align continuous series and discrete events onto a uniform timestamp grid."""
    df = ts_df.copy()
    if "timestamp" not in df.columns:
        raise ValueError("Time-series DataFrame must contain a 'timestamp' column.")

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp").sort_index()

    # Separate numeric continuous columns vs binary/metadata columns
    continuous_cols = [v for v in variables if v in df.columns and v != "failure"]
    agg_rules: Dict[str, str] = {col: "mean" for col in continuous_cols}
    if "failure" in df.columns:
        agg_rules["failure"] = "max"
    for extra in ("true_failure_prob", "step"):
        if extra in df.columns:
            agg_rules[extra] = "mean"
    for meta in ("regime", "episode"):
        if meta in df.columns:
            agg_rules[meta] = "first"

    resampled = df.resample(freq).agg(agg_rules)
    if "step" in resampled.columns:
        resampled["step"] = np.arange(len(resampled))
    else:
        resampled["step"] = np.arange(len(resampled))

    if "regime" in resampled.columns:
        resampled["regime"] = resampled["regime"].ffill().bfill()
    if "episode" in resampled.columns:
        resampled["episode"] = resampled["episode"].fillna("normal")

    # Align discrete events onto the same resampled grid
    event_columns: List[str] = ["event_alarm", "event_maintenance", "steps_since_maintenance"]
    for col in ("event_alarm", "event_maintenance"):
        resampled[col] = 0

    if events_df is not None and len(events_df) > 0:
        ev = events_df.copy()
        ev["timestamp"] = pd.to_datetime(ev["timestamp"])
        ev["bucket"] = ev["timestamp"].dt.floor(freq)
        for ev_type, col_name in [("alarm", "event_alarm"), ("maintenance", "event_maintenance")]:
            counts = (
                ev[ev["event_type"] == ev_type]
                .groupby("bucket")
                .size()
            )
            aligned_counts = counts.reindex(resampled.index, fill_value=0)
            resampled[col_name] = aligned_counts.to_numpy(dtype=int)

    # Compute steps since last maintenance event
    steps_since = np.zeros(len(resampled), dtype=int)
    last_maint = 0
    maint_vals = resampled["event_maintenance"].to_numpy()
    for i, m in enumerate(maint_vals):
        if m > 0:
            last_maint = i
        steps_since[i] = i - last_maint
    resampled["steps_since_maintenance"] = steps_since

    out = resampled.reset_index()
    return out, event_columns


def impute_missing(
    df: pd.DataFrame,
    variables: Sequence[str] = SYSTEM_VARIABLES,
) -> Tuple[pd.DataFrame, Dict[str, int], Dict[str, int]]:
    """Impute missing values in sensor columns via time/linear interpolation."""
    out = df.copy()
    present_vars = [v for v in variables if v in out.columns]
    missing_before = {v: int(out[v].isna().sum()) for v in present_vars}

    continuous_cols = [v for v in present_vars if v != "failure"]
    if continuous_cols:
        out[continuous_cols] = (
            out[continuous_cols]
            .interpolate(method="linear", limit_direction="both")
            .ffill()
            .bfill()
        )

    if "failure" in out.columns:
        out["failure"] = out["failure"].fillna(0).astype(int)

    missing_after = {v: int(out[v].isna().sum()) for v in present_vars}
    return out, missing_before, missing_after


def load_and_prepare(
    timeseries_path: Path | str,
    events_path: Optional[Path | str] = None,
    variables: Sequence[str] = SYSTEM_VARIABLES,
    freq: str = "5min",
) -> IngestedDataset:
    """End-to-end ingestion: load CSVs, align & resample, impute missing values."""
    ts_df = load_timeseries(timeseries_path)
    events_df = (
        load_events(events_path)
        if events_path is not None and Path(events_path).exists()
        else pd.DataFrame(columns=["timestamp", "step", "event_type", "severity", "detail"])
    )

    aligned, event_columns = align_and_resample(
        ts_df,
        events_df=events_df,
        variables=variables,
        freq=freq,
    )
    clean_df, missing_before, missing_after = impute_missing(aligned, variables=variables)
    present_vars = [v for v in variables if v in clean_df.columns]

    return IngestedDataset(
        df=clean_df,
        events=events_df,
        variables=present_vars,
        event_columns=event_columns,
        missing_before=missing_before,
        missing_after=missing_after,
        freq=freq,
    )


def build_lagged_features(
    df: pd.DataFrame,
    variables: Sequence[str] = SYSTEM_VARIABLES,
    max_lag: int = 5,
    target: Optional[str] = None,
    include_current: Sequence[str] = (),
) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """Build lagged feature matrix ``X`` (and optional aligned target ``y``) for lags 1..max_lag."""
    if max_lag < 1:
        raise ValueError("max_lag must be >= 1")
    if len(df) <= max_lag:
        raise ValueError(f"DataFrame length ({len(df)}) must exceed max_lag ({max_lag}).")

    lagged_cols: Dict[str, pd.Series] = {}
    for var in variables:
        if var not in df.columns:
            raise KeyError(f"Variable '{var}' not found in DataFrame.")
        for lag in range(1, max_lag + 1):
            lagged_cols[f"{var}_lag{lag}"] = df[var].shift(lag)

    for col in include_current:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in DataFrame.")
        lagged_cols[col] = df[col]

    X = pd.DataFrame(lagged_cols, index=df.index).iloc[max_lag:].reset_index(drop=True)
    y = df[target].iloc[max_lag:].reset_index(drop=True) if target is not None else None
    return X, y
