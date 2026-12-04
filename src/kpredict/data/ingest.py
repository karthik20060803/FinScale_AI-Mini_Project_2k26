"""Chunked CSV/tar.gz reader for Alibaba MSRTQps traces plus download & synthetic generators."""

from __future__ import annotations

import io
import subprocess
import tarfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from kpredict.data.schema import sha256_file, validate_raw_chunk

ALIBABA_2021_BASE_URL = (
    "http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2021MicroservicesTraces/MSRTQps"
)


def download_alibaba_shards(
    raw_dir: str | Path = "data/raw",
    start_shard: int = 0,
    end_shard: int = 5,
) -> list[Path]:
    """Download MSRTQps_<i >.tar.gz shards from Alibaba 2021 OSS mirror with resume."""
    out_dir = Path(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for i in range(start_shard, end_shard + 1):
        fname = f"MSRTQps_{i}.tar.gz"
        dest = out_dir / fname
        url = f"{ALIBABA_2021_BASE_URL}/{fname}"
        print(f"Downloading {url} -> {dest} ...")
        subprocess.run(
            ["curl.exe", "-L", "-C", "-", "--retry", "3", "-o", str(dest), url],
            check=True,
        )
        downloaded.append(dest)
    return downloaded


class _NonSeekableStream(io.RawIOBase):
    """Adapter exposing tarfile's streaming ExFileObject with seekable()=False for TextIOWrapper."""

    def __init__(self, raw) -> None:
        self._raw = raw

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def read(self, size: int = -1) -> bytes:
        return self._raw.read(size)

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self._raw.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def _iter_csv_or_targz_frames(file_path: Path, chunksize: int) -> Iterator[pd.DataFrame]:
    """Yield raw DataFrame chunks from .csv, .csv.gz, or .tar.gz without full extraction."""
    needed_cols = {"timestamp", "msname", "metric", "value", "rt_qps"}
    usecols_fn = lambda col: col in needed_cols  # noqa: E731

    if file_path.name.endswith(".tar.gz"):
        with tarfile.open(file_path, "r|gz") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".csv"):
                    continue
                stream = tf.extractfile(member)
                if stream is None:
                    continue
                wrapped = io.TextIOWrapper(
                    io.BufferedReader(_NonSeekableStream(stream), buffer_size=1024 * 1024),
                    encoding="utf-8",
                )
                for chunk in pd.read_csv(wrapped, chunksize=chunksize, usecols=usecols_fn):
                    yield chunk
    else:
        for chunk in pd.read_csv(file_path, chunksize=chunksize):
            yield chunk


def iter_raw_chunks(
    raw_dir: str | Path,
    ts_col: str = "timestamp",
    svc_col: str = "msname",
    qps_col: str = "rt_qps",
    timestamp_unit: str = "ms",
    inbound_metrics: tuple[str, ...] = ("providerRPC_MCR", "HTTP_MCR", "consumerMQ_MCR"),
    chunksize: int = 1_000_000,
) -> tuple[Iterator[pd.DataFrame], dict[str, str]]:
    """Stream validated chunks across CSV/tar.gz files in raw_dir without full-file loads."""
    raw_path = Path(raw_dir)
    trace_files = (
        sorted(raw_path.glob("*.csv"))
        + sorted(raw_path.glob("*.csv.gz"))
        + sorted(raw_path.glob("*.tar.gz"))
    )
    if not trace_files:
        raise FileNotFoundError(f"No CSV or .tar.gz trace files found in {raw_path}")

    hashes = {f.name: sha256_file(f) for f in trace_files}

    def _gen() -> Iterator[pd.DataFrame]:
        for file_path in trace_files:
            print(f"Streaming {file_path.name} ...", flush=True)
            for raw_chunk in _iter_csv_or_targz_frames(file_path, chunksize):
                valid = validate_raw_chunk(
                    raw_chunk,
                    ts_col,
                    svc_col,
                    qps_col,
                    timestamp_unit,
                    inbound_metrics=inbound_metrics,
                )
                if len(valid) > 0:
                    yield valid

    return _gen(), hashes


def generate_synthetic_trace(
    output_path: str | Path,
    days: int = 10,
    services_per_class: int = 6,
    seed: int = 42,
) -> Path:
    """Generate realistic Alibaba-like MSRTQps CSV across 4 workload classes for offline testing."""
    rng = np.random.default_rng(seed)
    steps_per_day = 288  # 5-minute intervals
    total_steps = days * steps_per_day
    start_ts = pd.Timestamp("2021-06-01T00:00:00Z")
    timestamps_ms = (
        (pd.date_range(start_ts, periods=total_steps, freq="5min").astype("int64") // 10**6)
    )

    t = np.arange(total_steps)
    diurnal = 0.5 * (1.0 + np.sin(2 * np.pi * (t - 72) / steps_per_day))
    rows: list[pd.DataFrame] = []

    for cls_name in ("Stable", "Variable", "Intermittent", "Bursty"):
        for idx in range(services_per_class):
            svc_id = f"svc_{cls_name.lower()}_{idx:02d}"
            base = rng.uniform(40.0, 120.0)

            if cls_name == "Stable":
                qps = base + 8.0 * diurnal + rng.normal(0, 3.0, total_steps)
            elif cls_name == "Variable":
                qps = base * (0.4 + 1.2 * diurnal) + rng.normal(0, 12.0, total_steps)
            elif cls_name == "Intermittent":
                active = rng.random(total_steps) > 0.35
                qps = np.where(active, base * (0.5 + diurnal) + rng.normal(0, 8.0, total_steps), 0.0)
            else:  # Bursty
                qps = base * (0.4 + 0.8 * diurnal) + rng.normal(0, 6.0, total_steps)
                spike_starts = rng.choice(total_steps - 6, size=max(3, days), replace=False)
                for sp in spike_starts:
                    qps[sp : sp + 4] += base * rng.uniform(5.0, 9.0)

            qps = np.clip(qps, 0.0, None)
            rows.append(
                pd.DataFrame(
                    {
                        "timestamp": timestamps_ms,
                        "msname": svc_id,
                        "rt_qps": np.round(qps, 3),
                    }
                )
            )

    df = pd.concat(rows, ignore_index=True)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out
