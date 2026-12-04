"""Leakage-safe lag, rolling, and known-future calendar feature builder."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic known-future cyclical calendar features from timestamp only."""
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"], utc=True)
    hour_frac = ts.dt.hour + ts.dt.minute / 60.0
    dow = ts.dt.dayofweek.astype(float)

    out["cal_hour_sin"] = np.sin(2.0 * np.pi * hour_frac / 24.0)
    out["cal_hour_cos"] = np.cos(2.0 * np.pi * hour_frac / 24.0)
    out["cal_dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["cal_dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    return out


def build_origin_features(
    df: pd.DataFrame,
    target_col: str = "mean_qps",
    lags: tuple[int, ...] = (1, 2, 12, 24, 288),
    rolling_windows: tuple[int, ...] = (6, 12, 36),
) -> pd.DataFrame:
    """Build strictly causal features at origin t using only values at <= t.

    Note: lag_k at row t equals target[t - k]; rolling stats at row t use target[t-w+1 : t+1].
    Target horizons y(t + h) never enter any feature column.
    """
    out = df.sort_values(["service_id", "timestamp"]).reset_index(drop=True).copy()
    out = add_calendar_features(out)

    grouped = out.groupby("service_id", sort=False)[target_col]
    for k in lags:
        # lag_0 would be current observed value at t; lag_k is t - k
        out[f"lag_{k}"] = grouped.shift(k)

    out["obs_current"] = out[target_col]
    for w in rolling_windows:
        roll = grouped.rolling(window=w, min_periods=1)
        out[f"roll_mean_{w}"] = roll.mean().reset_index(level=0, drop=True)
        out[f"roll_std_{w}"] = roll.std(ddof=0).fillna(0.0).reset_index(level=0, drop=True)
        out[f"roll_max_{w}"] = roll.max().reset_index(level=0, drop=True)

    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return ordered causal feature column names."""
    prefixes = ("obs_current", "lag_", "roll_", "cal_")
    return [c for c in df.columns if c.startswith(prefixes)]
