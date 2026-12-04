"""Data schemas, validation rules, and DatasetManifest contract."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


class DataValidationError(ValueError):
    """Raised when raw trace data violates schema, timestamp unit, or range checks."""


@dataclass
class DatasetManifest:
    """Versioned metadata for a processed 5-minute dataset."""

    version: str
    created_at_utc: str
    source_files: dict[str, str]  # filename -> sha256
    freq_minutes: int
    total_services_raw: int
    eligible_services: int
    sampled_services: int
    class_counts: dict[str, int]
    span_start_utc: str
    span_end_utc: str
    span_hours: float
    split_mode: str
    split_boundaries: dict[str, str]
    filters: dict[str, Any] = field(default_factory=dict)

    def to_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> DatasetManifest:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**raw)


def sha256_file(path: str | Path, chunk_bytes: int = 1024 * 1024) -> str:
    """Compute SHA256 digest of a file without loading it all into RAM."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk_bytes):
            h.update(block)
    return h.hexdigest()


def validate_raw_chunk(
    df: pd.DataFrame,
    ts_col: str,
    svc_col: str,
    qps_col: str,
    timestamp_unit: str = "ms",
    inbound_metrics: tuple[str, ...] = ("providerRPC_MCR", "HTTP_MCR", "consumerMQ_MCR"),
    base_epoch_utc: str = "2021-01-01T00:00:00Z",
) -> pd.DataFrame:
    """Validate schema, timestamp unit, and numeric range on a raw trace chunk.

    Supports both:
    - Simple 3-column format: (ts_col, svc_col, qps_col)
    - Raw Alibaba 2021 MSRTQps long format: (timestamp, msname, msinstanceid, metric, value)
    """
    is_alibaba_long = {"timestamp", "msname", "metric", "value"}.issubset(df.columns)
    if is_alibaba_long:
        work = df[df["metric"].isin(inbound_metrics)].copy()
        if len(work) == 0:
            return pd.DataFrame(columns=["timestamp", "service_id", "qps"])
        # Sum across container instances (msinstanceid) and inbound metrics per (timestamp, msname)
        work["value"] = pd.to_numeric(work["value"], errors="raise")
        work = work.dropna(subset=["msname", "timestamp", "value"])
        work["msname"] = work["msname"].astype(str)
        out = (
            work.groupby(["timestamp", "msname"], as_index=False)["value"]
            .sum()
            .rename(columns={"msname": "service_id", "value": "qps"})
        )
    else:
        required = {ts_col, svc_col, qps_col}
        missing = required - set(df.columns)
        if missing:
            raise DataValidationError(f"Missing required columns: {sorted(missing)}")

        out = df[[ts_col, svc_col, qps_col]].copy()
        out.columns = ["timestamp", "service_id", "qps"]
        if out["service_id"].isna().any():
            raise DataValidationError("Null values found in service_id column.")
        out["service_id"] = out["service_id"].astype(str)
        out["qps"] = pd.to_numeric(out["qps"], errors="raise")

    if (out["qps"] < 0).any() or out["qps"].isna().any():
        raise DataValidationError("Negative or NaN values found in QPS column.")

    ts_num = pd.to_numeric(out["timestamp"], errors="raise")
    median_ts = float(ts_num.median()) if len(ts_num) else 0.0

    # Epoch seconds sit in [1e9, 2e10]; epoch ms sit > 1e12; relative Alibaba ms sit in [0, 1e9)
    if timestamp_unit == "ms" and 1e8 < median_ts < 1e11:
        raise DataValidationError(
            f"Timestamp unit mismatch: expected ms, median={median_ts} looks like seconds."
        )
    if timestamp_unit == "s" and median_ts > 1e11:
        raise DataValidationError(
            f"Timestamp unit mismatch: expected s, median={median_ts} looks like milliseconds."
        )

    if timestamp_unit == "ms" and median_ts < 1e8:
        anchor = pd.Timestamp(base_epoch_utc)
        out["timestamp"] = anchor + pd.to_timedelta(ts_num, unit="ms")
    else:
        out["timestamp"] = pd.to_datetime(ts_num, unit=timestamp_unit, utc=True)
    return out
