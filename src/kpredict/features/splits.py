"""Chronological train/val/test splitting with gap enforcement against boundary leakage."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SplitBoundaries:
    mode: str
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def compute_chronological_splits(
    timestamps: pd.Series,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    gap_steps: int = 72,
    freq_minutes: int = 5,
) -> SplitBoundaries:
    """Compute leak-safe chronological splits separated by >= gap_steps."""
    unique_ts = pd.Series(sorted(timestamps.unique()))
    n = len(unique_ts)
    if n < 2 * gap_steps + 30:
        # Short-span fallback (e.g. 2.5h to 12h Alibaba trace): keep ~60% train, ~15% val, ~25% test
        local_gap = min(gap_steps, max(1, n // 20))
        test_len = max(4, int(0.25 * n))
        val_len = max(4, int(0.15 * n))
        train_end_idx = max(4, n - test_len - val_len - 2 * local_gap - 1)
        val_start_idx = min(n - 3, train_end_idx + local_gap + 1)
        val_end_idx = min(n - 2, val_start_idx + val_len - 1)
        test_start_idx = min(n - 1, val_end_idx + local_gap + 1)
        mode = "rolling_origin_short_span"
    else:
        train_end_idx = int(n * train_ratio) - 1
        val_start_idx = train_end_idx + gap_steps
        val_len = max(12, int(n * val_ratio))
        val_end_idx = min(n - gap_steps - 12, val_start_idx + val_len - 1)
        test_start_idx = val_end_idx + gap_steps
        mode = "chronological_70_15_15"

    return SplitBoundaries(
        mode=mode,
        train_end=pd.Timestamp(unique_ts.iloc[train_end_idx]),
        val_start=pd.Timestamp(unique_ts.iloc[val_start_idx]),
        val_end=pd.Timestamp(unique_ts.iloc[val_end_idx]),
        test_start=pd.Timestamp(unique_ts.iloc[test_start_idx]),
        test_end=pd.Timestamp(unique_ts.iloc[-1]),
    )


def assign_split_column(df: pd.DataFrame, bounds: SplitBoundaries) -> pd.DataFrame:
    """Tag each row with train / val / test / gap."""
    out = df.copy()
    ts = out["timestamp"]
    out["split"] = "gap"
    out.loc[ts <= bounds.train_end, "split"] = "train"
    out.loc[(ts >= bounds.val_start) & (ts <= bounds.val_end), "split"] = "val"
    out.loc[ts >= bounds.test_start, "split"] = "test"
    return out
