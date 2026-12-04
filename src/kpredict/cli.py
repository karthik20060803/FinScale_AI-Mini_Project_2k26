"""Command-line entry point for data prep, training baselines, simulation, and reproduction."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from kpredict.data.aggregate import (
    aggregate_5min_chunks,
    filter_and_sample_services,
    reindex_and_fill_gaps,
)
from kpredict.data.audit import ClassificationThresholds, audit_services
from kpredict.data.ingest import download_alibaba_shards, generate_synthetic_trace, iter_raw_chunks
from kpredict.data.schema import DatasetManifest
from kpredict.decision.policy import PolicyConfig
from kpredict.eval.forecast_metrics import summarize_forecasts
from kpredict.eval.reports import generate_reports
from kpredict.features.builder import build_origin_features, get_feature_columns
from kpredict.features.scalers import TrainOnlyScaler
from kpredict.features.splits import assign_split_column, compute_chronological_splits
from kpredict.models.baselines import run_baselines_rolling_origin
from kpredict.models.export import export_forecasts_parquet
from kpredict.models.lgbm import LGBMConfig, run_lgbm_rolling_origin
from kpredict.sim.replay import run_tier_a_simulation


def _load_yaml(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def cmd_generate_sample(args: argparse.Namespace) -> None:
    out = generate_synthetic_trace(
        output_path="data/raw/synthetic_msrtqps.csv",
        days=args.days,
        services_per_class=args.services_per_class,
    )
    print(f"Generated synthetic trace at {out}")


def cmd_download_alibaba(args: argparse.Namespace) -> None:
    d_cfg = _load_yaml("configs/data.yaml")
    start_s, end_s = (int(x) for x in args.shards.split("-"))
    paths = download_alibaba_shards(d_cfg["raw_dir"], start_shard=start_s, end_shard=end_s)
    print(f"Downloaded {len(paths)} Alibaba MSRTQps shard(s) to {d_cfg['raw_dir']}")


def cmd_prepare_data(_: argparse.Namespace) -> None:
    d_cfg = _load_yaml("configs/data.yaml")
    f_cfg = _load_yaml("configs/features.yaml")
    proc_dir = Path(d_cfg["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)

    cols = d_cfg["columns"]
    inbound = tuple(d_cfg.get("inbound_metrics", ("providerRPC_MCR", "HTTP_MCR", "consumerMQ_MCR")))
    chunks, src_hashes = iter_raw_chunks(
        d_cfg["raw_dir"],
        ts_col=cols["timestamp"],
        svc_col=cols["service_id"],
        qps_col=cols["qps"],
        timestamp_unit=d_cfg["timestamp_unit"],
        inbound_metrics=inbound,
    )
    has_targz = any(name.endswith(".tar.gz") for name in src_hashes)
    df_5m, dup_count = aggregate_5min_chunks(
        chunks,
        freq_minutes=d_cfg["freq_minutes"],
        sum_intra_timestamp=has_targz,
    )
    df_grid = reindex_and_fill_gaps(
        df_5m,
        freq_minutes=d_cfg["freq_minutes"],
        max_interp_gap_steps=d_cfg["max_interp_gap_steps"],
    )

    cls_cfg = d_cfg["classification"]
    thresholds = ClassificationThresholds(**cls_cfg)
    raw_audit = audit_services(df_grid, thresholds)

    sampled_df, sampled_audit = filter_and_sample_services(
        df_grid,
        raw_audit,
        min_coverage_ratio=d_cfg["min_coverage_ratio"],
        min_history_steps=d_cfg["min_history_steps"],
        max_stable_sample=d_cfg["sampling"]["max_stable_sample"],
        seed=d_cfg["sampling"]["seed"],
    )

    bounds = compute_chronological_splits(
        sampled_df["timestamp"],
        train_ratio=f_cfg["splits"]["train_ratio"],
        val_ratio=f_cfg["splits"]["val_ratio"],
        gap_steps=f_cfg["splits"]["gap_steps"],
        freq_minutes=d_cfg["freq_minutes"],
    )
    split_df = assign_split_column(sampled_df, bounds)
    train_steps = int(split_df[split_df["split"] == "train"]["timestamp"].nunique())
    usable_lags = tuple(k for k in f_cfg["features"]["lags"] if k < max(2, train_steps - 2)) or (1,)
    usable_windows = tuple(
        w for w in f_cfg["features"]["rolling_windows"] if w < max(2, train_steps)
    ) or (2,)
    feat_df = build_origin_features(
        split_df,
        lags=usable_lags,
        rolling_windows=usable_windows,
    )

    feat_cols = get_feature_columns(feat_df)
    scaler = TrainOnlyScaler.fit(feat_df[feat_df["split"] == "train"], feat_cols)
    scaler.save(proc_dir / "scaler.json")

    feat_df.to_parquet(proc_dir / "features.parquet", index=False)
    sampled_audit.to_parquet(proc_dir / "audit.parquet", index=False)

    span_start = sampled_df["timestamp"].min()
    span_end = sampled_df["timestamp"].max()
    manifest = DatasetManifest(
        version="v1.0",
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        source_files=src_hashes,
        freq_minutes=d_cfg["freq_minutes"],
        total_services_raw=len(raw_audit),
        eligible_services=int((raw_audit["coverage"] >= d_cfg["min_coverage_ratio"]).sum()),
        sampled_services=len(sampled_audit),
        class_counts=sampled_audit["workload_class"].value_counts().to_dict(),
        span_start_utc=span_start.isoformat(),
        span_end_utc=span_end.isoformat(),
        span_hours=round((span_end - span_start).total_seconds() / 3600.0, 2),
        split_mode=bounds.mode,
        split_boundaries={
            "train_end": bounds.train_end.isoformat(),
            "val_start": bounds.val_start.isoformat(),
            "val_end": bounds.val_end.isoformat(),
            "test_start": bounds.test_start.isoformat(),
            "test_end": bounds.test_end.isoformat(),
        },
        filters={"duplicates_removed": dup_count, **d_cfg["sampling"]},
    )
    manifest.to_json(d_cfg["manifest_path"])
    print(f"Prepared {len(sampled_audit)} services ({manifest.span_hours}h) -> {proc_dir}")


def _build_test_origins(feat_df: pd.DataFrame, max_horizon: int, stride: int) -> dict[str, list[pd.Timestamp]]:
    origins: dict[str, list[pd.Timestamp]] = {}
    test_df = feat_df[feat_df["split"] == "test"]
    for svc_id, grp in test_df.groupby("service_id", sort=True):
        ts_list = sorted(grp["timestamp"].unique())
        if len(ts_list) <= max_horizon:
            continue
        valid = ts_list[: len(ts_list) - max_horizon]
        origins[svc_id] = [pd.Timestamp(t) for t in valid[::stride]]
    return origins


def cmd_train_baselines(_: argparse.Namespace) -> None:
    d_cfg = _load_yaml("configs/data.yaml")
    m_cfg = _load_yaml("configs/tft.yaml")
    proc_dir = Path(d_cfg["processed_dir"])
    feat_df = pd.read_parquet(proc_dir / "features.parquet")

    horizons = tuple(m_cfg["horizons_steps"])
    test_steps = feat_df[feat_df["split"] == "test"]["timestamp"].nunique()
    # Keep horizons that fit inside the available test window (important for 12h Alibaba trace)
    valid_horizons = tuple(h for h in horizons if h < test_steps) or (max(1, test_steps // 2),)
    if valid_horizons != horizons:
        print(f"Short test span ({test_steps} bins): evaluating horizons {valid_horizons}")
    origins = _build_test_origins(
        feat_df, max(valid_horizons), min(m_cfg["rolling_origin_stride"], max(1, test_steps // 6))
    )

    frames = [run_baselines_rolling_origin(feat_df, origins, horizons_steps=valid_horizons)]
    try:
        lgbm_cfg = LGBMConfig(**m_cfg["lgbm"])
        frames.append(run_lgbm_rolling_origin(feat_df, origins, horizons_steps=valid_horizons, cfg=lgbm_cfg))
    except ImportError:
        print("LightGBM not installed; skipping LightGBM benchmark.")

    tft_path = proc_dir / "tft_forecasts.parquet"
    if tft_path.exists():
        frames.append(pd.read_parquet(tft_path))

    all_forecasts = pd.concat(frames, ignore_index=True)
    export_forecasts_parquet(all_forecasts, proc_dir / "forecasts.parquet")
    print(f"Saved {len(all_forecasts)} forecast records to {proc_dir / 'forecasts.parquet'}")


def cmd_simulate(_: argparse.Namespace) -> None:
    d_cfg = _load_yaml("configs/data.yaml")
    p_cfg = _load_yaml("configs/policy.yaml")
    s_cfg = _load_yaml("configs/sim.yaml")
    proc_dir = Path(d_cfg["processed_dir"])

    feat_df = pd.read_parquet(proc_dir / "features.parquet")
    audit_df = pd.read_parquet(proc_dir / "audit.parquet")
    forecasts_df = pd.read_parquet(proc_dir / "forecasts.parquet")

    test_df = feat_df[feat_df["split"] == "test"].copy()
    policy = PolicyConfig(**p_cfg)
    sim_df = run_tier_a_simulation(
        test_df,
        forecasts_df,
        policy,
        r_target_peak=s_cfg["r_target_peak"],
        pod_startup_steps=s_cfg["pod_startup_steps"],
        step_minutes=s_cfg["step_minutes"],
    )

    overall_f, class_f = summarize_forecasts(forecasts_df, audit_df)
    out_paths = generate_reports(overall_f, class_f, sim_df, reports_dir="reports")
    for name, path in out_paths.items():
        print(f"Generated {name}: {path}")


def cmd_reproduce(args: argparse.Namespace) -> None:
    raw_dir = Path("data/raw")
    has_raw = any(raw_dir.glob("*.csv")) or any(raw_dir.glob("*.csv.gz"))
    if args.use_synthetic and not has_raw:
        cmd_generate_sample(argparse.Namespace(days=10, services_per_class=4))
    cmd_prepare_data(args)
    cmd_train_baselines(args)
    cmd_simulate(args)


def cmd_dashboard(args: argparse.Namespace) -> None:
    try:
        import uvicorn
    except ImportError as exc:
        raise ImportError(
            "uvicorn and fastapi are required for the dashboard. "
            "Install with: pip install -e '.[demo]'"
        ) from exc
    uvicorn.run("kpredict.dashboard.server:app", host=args.host, port=args.port, reload=False)


def main() -> None:
    parser = argparse.ArgumentParser(prog="kpredict")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download-alibaba", help="Download Alibaba 2021 MSRTQps tar.gz shards")
    p_dl.add_argument("--shards", default="0-5", help="Shard range e.g. 0-5 (3h) or 0-24 (12h)")
    p_dl.set_defaults(func=cmd_download_alibaba)

    p_sample = sub.add_parser("generate-sample", help="Generate offline synthetic MSRTQps trace")
    p_sample.add_argument("--days", type=int, default=10)
    p_sample.add_argument("--services-per-class", type=int, default=4)
    p_sample.set_defaults(func=cmd_generate_sample)

    p_prep = sub.add_parser("prepare-data", help="Ingest, audit, classify, and build features")
    p_prep.set_defaults(func=cmd_prepare_data)

    p_train = sub.add_parser("train-baselines", help="Run rolling-origin baselines and LightGBM")
    p_train.set_defaults(func=cmd_train_baselines)

    p_sim = sub.add_parser("simulate", help="Run Tier A simulator and generate reports")
    p_sim.set_defaults(func=cmd_simulate)

    p_rep = sub.add_parser("reproduce", help="Run full pipeline and regenerate tables/figures")
    p_rep.add_argument("--use-synthetic", action="store_true")
    p_rep.set_defaults(func=cmd_reproduce)

    p_dash = sub.add_parser("dashboard", help="Launch local HTML web dashboard")
    p_dash.add_argument("--host", default="127.0.0.1")
    p_dash.add_argument("--port", type=int, default=8090)
    p_dash.set_defaults(func=cmd_dashboard)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
