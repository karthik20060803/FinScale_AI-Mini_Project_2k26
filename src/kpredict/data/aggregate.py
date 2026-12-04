"""5-minute aggregation, deduplication, gap handling, eligibility, and stratified sampling."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def aggregate_5min_chunks(
    chunks: Iterable[pd.DataFrame],
    freq_minutes: int = 5,
    sum_intra_timestamp: bool = False,
) -> tuple[pd.DataFrame, int]:
    """Aggregate raw trace chunks into 5-minute mean_qps and max_qps per service."""
    freq_str = f"{freq_minutes}min"
    partials: list[pd.DataFrame] = []
    duplicate_rows = 0

    for idx, chunk in enumerate(chunks, start=1):
        if len(chunk) == 0:
            continue
        if sum_intra_timestamp:
            per_ts = chunk.groupby(["service_id", "timestamp"], as_index=False)["qps"].sum()
        else:
            before = len(chunk)
            per_ts = chunk.drop_duplicates(subset=["timestamp", "service_id"], keep="last").copy()
            duplicate_rows += before - len(per_ts)
        partials.append(per_ts)

        # Periodically compact partials to keep memory low across 100M+ row traces
        if len(partials) >= 15:
            compacted = pd.concat(partials, ignore_index=True)
            if sum_intra_timestamp:
                compacted = compacted.groupby(["service_id", "timestamp"], as_index=False)["qps"].sum()
            else:
                before = len(compacted)
                compacted = compacted.drop_duplicates(subset=["timestamp", "service_id"], keep="last")
                duplicate_rows += before - len(compacted)
            partials = [compacted]

    if not partials:
        raise ValueError("No trace chunks received during aggregation.")

    ts_level = pd.concat(partials, ignore_index=True)
    if sum_intra_timestamp:
        ts_level = ts_level.groupby(["service_id", "timestamp"], as_index=False)["qps"].sum()
    else:
        before = len(ts_level)
        ts_level = ts_level.drop_duplicates(subset=["timestamp", "service_id"], keep="last")
        duplicate_rows += before - len(ts_level)

    ts_level["bin_ts"] = ts_level["timestamp"].dt.floor(freq_str)
    combined = (
        ts_level.groupby(["service_id", "bin_ts"], as_index=False)
        .agg(mean_qps=("qps", "mean"), max_qps=("qps", "max"))
        .rename(columns={"bin_ts": "timestamp"})
    )
    return combined.sort_values(["service_id", "timestamp"]).reset_index(drop=True), duplicate_rows


def reindex_and_fill_gaps(
    df_5m: pd.DataFrame,
    freq_minutes: int = 5,
    max_interp_gap_steps: int = 2,
) -> pd.DataFrame:
    """Reindex every service onto a uniform 5-minute grid, interpolating only short gaps."""
    freq_str = f"{freq_minutes}min"
    global_start = df_5m["timestamp"].min()
    global_end = df_5m["timestamp"].max()
    full_grid = pd.date_range(global_start, global_end, freq=freq_str, tz="UTC")

    wide_mean = df_5m.pivot(index="timestamp", columns="service_id", values="mean_qps").reindex(
        full_grid
    )
    wide_max = df_5m.pivot(index="timestamp", columns="service_id", values="max_qps").reindex(
        full_grid
    )
    was_missing = wide_mean.isna()

    mean_filled = wide_mean.interpolate(
        method="linear", limit=max_interp_gap_steps, limit_area="inside"
    )
    max_filled = wide_max.interpolate(
        method="linear", limit=max_interp_gap_steps, limit_area="inside"
    )
    is_interp = was_missing & mean_filled.notna()

    out = pd.DataFrame(
        {
            "mean_qps": mean_filled.stack(future_stack=True),
            "max_qps": max_filled.stack(future_stack=True),
            "is_interpolated": is_interp.stack(future_stack=True),
        }
    )
    out.index.names = ["timestamp", "service_id"]
    return out.reset_index()[["timestamp", "service_id", "mean_qps", "max_qps", "is_interpolated"]]


def filter_and_sample_services(
    df_grid: pd.DataFrame,
    audit_df: pd.DataFrame,
    min_coverage_ratio: float = 0.85,
    min_history_steps: int = 288,
    max_stable_sample: int = 40,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep eligible services and build a stratified subset oversampling non-Stable classes."""
    max_bins = int(audit_df["total_bins"].max()) if len(audit_df) else 0
    # Adapt min_history_steps when trace span is shorter than 24h (e.g. Alibaba 2021 12h = 144 bins)
    effective_min_history = min(min_history_steps, max(6, int(0.80 * max_bins)))
    eligible = audit_df[
        (audit_df["coverage"] >= min_coverage_ratio)
        & (audit_df["valid_bins"] >= effective_min_history)
    ].copy()

    non_stable = eligible[eligible["workload_class"] != "Stable"]
    stable = eligible[eligible["workload_class"] == "Stable"]
    if len(stable) > max_stable_sample:
        stable = stable.sample(n=max_stable_sample, random_state=seed)

    sampled_audit = pd.concat([non_stable, stable], ignore_index=True).sort_values("service_id")
    keep_ids = set(sampled_audit["service_id"])

    filtered_df = (
        df_grid[df_grid["service_id"].isin(keep_ids)]
        .merge(sampled_audit[["service_id", "workload_class"]], on="service_id", how="left")
        .dropna(subset=["mean_qps"])
        .sort_values(["service_id", "timestamp"])
        .reset_index(drop=True)
    )
    # Attach integer time_idx per service for PyTorch Forecasting compatibility
    min_ts = filtered_df["timestamp"].min()
    filtered_df["time_idx"] = (
        (filtered_df["timestamp"] - min_ts).dt.total_seconds() // 300
    ).astype(np.int64)
    return filtered_df, sampled_audit.reset_index(drop=True)
