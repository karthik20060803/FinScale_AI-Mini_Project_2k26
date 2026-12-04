"""Forecast evaluation metrics: MAE, RMSE, WAPE, sMAPE, peak under-prediction, pinball loss."""

from __future__ import annotations

import numpy as np
import pandas as pd


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Compute quantile pinball loss."""
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def compute_forecast_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Compute accuracy, peak safety, and quantile calibration metrics on a forecast slice."""
    y = df["actual"].to_numpy(dtype=float)
    q50 = df["q50"].to_numpy(dtype=float)
    q10 = df["q10"].to_numpy(dtype=float)
    q90 = df["q90"].to_numpy(dtype=float)

    err = q50 - y
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    denom = float(np.sum(np.abs(y)))
    wape = float(np.sum(np.abs(err)) / denom) if denom > 1e-9 else 0.0
    smape_denom = np.abs(y) + np.abs(q50)
    smape_vals = np.divide(
        2.0 * np.abs(err),
        smape_denom,
        out=np.zeros_like(err, dtype=float),
        where=smape_denom > 1e-9,
    )
    smape = float(np.mean(smape_vals))

    # Peak under-prediction: shortfall (actual - pred) on top 10% actual demand points
    p90_thresh = float(np.percentile(y, 90)) if len(y) else 0.0
    peak_mask = y >= p90_thresh
    peak_under_p50 = float(np.mean(np.maximum(0.0, y[peak_mask] - q50[peak_mask]))) if peak_mask.any() else 0.0
    peak_under_p90 = float(np.mean(np.maximum(0.0, y[peak_mask] - q90[peak_mask]))) if peak_mask.any() else 0.0

    pb = (pinball_loss(y, q10, 0.1) + pinball_loss(y, q50, 0.5) + pinball_loss(y, q90, 0.9)) / 3.0
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "wape": round(wape, 4),
        "smape": round(smape, 4),
        "peak_under_p50": round(peak_under_p50, 4),
        "peak_under_p90": round(peak_under_p90, 4),
        "pinball_loss": round(pb, 4),
    }


def summarize_forecasts(
    forecasts_df: pd.DataFrame,
    audit_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return overall leaderboard and per-workload-class breakdown."""
    overall_rows = []
    for (model_name, horizon), grp in forecasts_df.groupby(["model_name", "horizon_minutes"], sort=True):
        overall_rows.append(
            {"model_name": model_name, "horizon_minutes": int(horizon), **compute_forecast_metrics(grp)}
        )
    overall_df = pd.DataFrame(overall_rows).sort_values(["horizon_minutes", "wape"])

    class_df = pd.DataFrame()
    if audit_df is not None and "workload_class" in audit_df.columns:
        merged = forecasts_df.merge(
            audit_df[["service_id", "workload_class"]], on="service_id", how="left"
        )
        class_rows = []
        for (model_name, horizon, w_class), grp in merged.groupby(
            ["model_name", "horizon_minutes", "workload_class"], sort=True
        ):
            class_rows.append(
                {
                    "model_name": model_name,
                    "horizon_minutes": int(horizon),
                    "workload_class": w_class,
                    **compute_forecast_metrics(grp),
                }
            )
        class_df = pd.DataFrame(class_rows).sort_values(
            ["horizon_minutes", "workload_class", "wape"]
        )

    return overall_df.reset_index(drop=True), class_df.reset_index(drop=True)
