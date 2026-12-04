"""Trace auditing and deterministic 4-class service classification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ClassificationThresholds:
    intermittent_zero_fraction: float = 0.20
    bursty_peak_to_median: float = 5.0
    bursty_cv: float = 1.0
    variable_cv: float = 0.35


def classify_series(
    qps: pd.Series,
    thresholds: ClassificationThresholds | None = None,
) -> str:
    """Deterministically classify a service into Stable, Variable, Intermittent, or Bursty."""
    th = thresholds or ClassificationThresholds()
    vals = qps.dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return "Intermittent"

    zero_frac = float(np.mean(vals <= 1e-9))
    if zero_frac >= th.intermittent_zero_fraction:
        return "Intermittent"

    mean_v = float(np.mean(vals))
    std_v = float(np.std(vals))
    cv = std_v / mean_v if mean_v > 1e-9 else 0.0
    med_v = float(np.median(vals))
    peak_to_med = float(np.max(vals) / med_v) if med_v > 1e-9 else (float(np.max(vals)) * 1e6)

    if peak_to_med >= th.bursty_peak_to_median or cv >= th.bursty_cv:
        return "Bursty"
    if cv >= th.variable_cv:
        return "Variable"
    return "Stable"


def audit_services(
    df_5m: pd.DataFrame,
    thresholds: ClassificationThresholds | None = None,
) -> pd.DataFrame:
    """Compute per-service coverage, dispersion statistics, and workload class."""
    th = thresholds or ClassificationThresholds()
    wide = df_5m.pivot(index="timestamp", columns="service_id", values="mean_qps")
    total_bins = len(wide)
    valid_bins = wide.notna().sum(axis=0).astype(int)
    coverage = (valid_bins / total_bins) if total_bins > 0 else valid_bins * 0.0
    mean_v = wide.mean(axis=0, skipna=True).fillna(0.0)
    std_v = wide.std(axis=0, ddof=0, skipna=True).fillna(0.0)
    med_v = wide.median(axis=0, skipna=True).fillna(0.0)
    max_v = wide.max(axis=0, skipna=True).fillna(0.0)
    zero_cnt = (wide <= 1e-9).sum(axis=0)
    zero_frac = np.where(valid_bins > 0, zero_cnt / valid_bins.clip(lower=1), 1.0)

    cv = np.where(mean_v > 1e-9, std_v / mean_v, 0.0)
    peak_to_med = np.where(
        med_v > 1e-9,
        max_v / med_v,
        np.where(max_v > 0, max_v * 1e6, 0.0),
    )

    w_class = np.full(len(wide.columns), "Stable", dtype=object)
    w_class = np.where(cv >= th.variable_cv, "Variable", w_class)
    w_class = np.where(
        (peak_to_med >= th.bursty_peak_to_median) | (cv >= th.bursty_cv),
        "Bursty",
        w_class,
    )
    w_class = np.where(
        (valid_bins == 0) | (zero_frac >= th.intermittent_zero_fraction),
        "Intermittent",
        w_class,
    )

    return pd.DataFrame(
        {
            "service_id": wide.columns.astype(str),
            "total_bins": total_bins,
            "valid_bins": valid_bins.to_numpy(),
            "coverage": np.round(coverage.to_numpy(), 4),
            "mean_qps": np.round(mean_v.to_numpy(), 4),
            "cv": np.round(cv, 4),
            "zero_fraction": np.round(zero_frac, 4),
            "peak_to_median": np.round(
                np.where(med_v > 1e-9, max_v / med_v, 0.0), 4
            ),
            "workload_class": w_class,
        }
    ).sort_values("service_id").reset_index(drop=True)
