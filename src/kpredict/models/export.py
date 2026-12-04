"""Forecast record schema, target-timestamp join, and Parquet export (PRD Section 8.1)."""

from __future__ import annotations

import uuid
from pathlib import Path

import pandas as pd

FORECAST_COLUMNS = [
    "run_id",
    "forecast_id",
    "service_id",
    "model_name",
    "origin_timestamp",
    "target_timestamp",
    "horizon_minutes",
    "lead_steps",
    "q10",
    "q50",
    "q90",
    "actual",
]


def attach_actuals_by_timestamp(
    forecasts_df: pd.DataFrame,
    ground_truth_df: pd.DataFrame,
    target_col: str = "mean_qps",
) -> pd.DataFrame:
    """Join actual target values strictly by (service_id, target_timestamp), never row order."""
    truth = ground_truth_df[["service_id", "timestamp", target_col]].rename(
        columns={"timestamp": "target_timestamp", target_col: "actual"}
    )
    merged = forecasts_df.drop(columns=["actual"], errors="ignore").merge(
        truth, on=["service_id", "target_timestamp"], how="inner"
    )
    # Enforce quantile ordering q10 <= q50 <= q90 and non-negativity
    merged["q10"] = merged["q10"].clip(lower=0.0)
    merged["q50"] = merged[["q10", "q50"]].max(axis=1)
    merged["q90"] = merged[["q50", "q90"]].max(axis=1)
    return merged[FORECAST_COLUMNS].sort_values(
        ["model_name", "service_id", "origin_timestamp", "lead_steps"]
    ).reset_index(drop=True)


def make_forecast_id(model_name: str, service_id: str, origin_ts: pd.Timestamp) -> str:
    """Create a deterministic forecast identifier per model, service, and origin."""
    raw = f"{model_name}:{service_id}:{origin_ts.isoformat()}"
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, raw))


def export_forecasts_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    """Validate required columns and persist forecast records to Parquet."""
    missing = set(FORECAST_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Forecast dataframe missing columns: {sorted(missing)}")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df[FORECAST_COLUMNS].to_parquet(out, index=False)
    return out
