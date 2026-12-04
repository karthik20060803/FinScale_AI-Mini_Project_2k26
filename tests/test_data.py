"""Data layer tests: schema validation, unit mix-ups, duplicates, classification, 5-min bins."""

import pandas as pd
import pytest

from kpredict.data.aggregate import aggregate_5min_chunks
from kpredict.data.audit import classify_series
from kpredict.data.schema import DataValidationError, validate_raw_chunk


def test_validate_raw_chunk_rejects_missing_column():
    df = pd.DataFrame({"timestamp": [1622505600000], "msname": ["svc_a"]})
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_raw_chunk(df, "timestamp", "msname", "rt_qps", timestamp_unit="ms")


def test_validate_raw_chunk_rejects_unit_mixup():
    # Epoch seconds passed when milliseconds expected
    df = pd.DataFrame({"timestamp": [1622505600], "msname": ["svc_a"], "rt_qps": [10.0]})
    with pytest.raises(DataValidationError, match="Timestamp unit mismatch"):
        validate_raw_chunk(df, "timestamp", "msname", "rt_qps", timestamp_unit="ms")


def test_alibaba_2021_long_format_sums_inbound_instances_and_relative_ms():
    df = pd.DataFrame(
        {
            "timestamp": [60000, 60000, 60000, 60000],
            "msname": ["svc_a", "svc_a", "svc_a", "svc_a"],
            "msinstanceid": ["pod_1", "pod_2", "pod_1", "pod_1"],
            "metric": ["providerRPC_MCR", "providerRPC_MCR", "consumerRPC_MCR", "providerRPC_RT"],
            "value": [12.5, 7.5, 99.0, 4.2],
        }
    )
    out = validate_raw_chunk(df, "timestamp", "msname", "rt_qps", timestamp_unit="ms")
    assert len(out) == 1
    assert out.iloc[0]["service_id"] == "svc_a"
    # Only inbound providerRPC_MCR is summed (12.5 + 7.5 = 20.0), ignoring consumerRPC_MCR and RT
    assert out.iloc[0]["qps"] == pytest.approx(20.0)
    assert out.iloc[0]["timestamp"] == pd.Timestamp("2021-01-01T00:01:00Z")


def test_aggregate_5min_dedup_and_manual_bin_check():
    t0 = 1622505600000  # 2021-06-01 00:00:00Z
    chunk = pd.DataFrame(
        {
            "timestamp": [t0, t0, t0 + 60_000, t0 + 120_000],
            "msname": ["svc_a", "svc_a", "svc_a", "svc_a"],
            "rt_qps": [10.0, 20.0, 40.0, 60.0],  # duplicate at t0 keeps last (20.0); mean=(20+40+60)/3=40
        }
    )
    valid = validate_raw_chunk(chunk, "timestamp", "msname", "rt_qps", "ms")
    agg, dups = aggregate_5min_chunks([valid], freq_minutes=5)
    assert dups == 1
    assert len(agg) == 1
    assert agg.iloc[0]["mean_qps"] == pytest.approx(40.0)
    assert agg.iloc[0]["max_qps"] == pytest.approx(60.0)


def test_classify_series_deterministic():
    stable = pd.Series([100.0, 102.0, 99.0, 101.0, 100.0])
    intermittent = pd.Series([0.0, 0.0, 50.0, 0.0, 60.0])
    bursty = pd.Series([10.0, 10.0, 11.0, 10.0, 100.0])
    assert classify_series(stable) == "Stable"
    assert classify_series(intermittent) == "Intermittent"
    assert classify_series(bursty) == "Bursty"


def test_iter_raw_chunks_reads_targz_archive(tmp_path):
    import io
    import tarfile

    from kpredict.data.ingest import iter_raw_chunks

    csv_bytes = (
        b",timestamp,msname,msinstanceid,metric,value\n"
        b"0,60000,svc_a,pod_1,providerRPC_MCR,15.0\n"
        b"1,60000,svc_a,pod_2,HTTP_MCR,5.0\n"
    )
    tar_path = tmp_path / "MSRTQps_0.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        info = tarfile.TarInfo("MSRTQps_0.csv")
        info.size = len(csv_bytes)
        tf.addfile(info, io.BytesIO(csv_bytes))

    chunks, hashes = iter_raw_chunks(tmp_path)
    collected = list(chunks)
    assert "MSRTQps_0.tar.gz" in hashes
    assert len(collected) == 1
    assert collected[0].iloc[0]["qps"] == pytest.approx(20.0)
