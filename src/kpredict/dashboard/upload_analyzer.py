"""Analyze user-uploaded traffic CSVs, forecast +5m..+15m RPS, and size Kubernetes pods."""

from __future__ import annotations

import io
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kpredict.data.aggregate import aggregate_5min_chunks, reindex_and_fill_gaps
from kpredict.data.audit import ClassificationThresholds, audit_services
from kpredict.data.schema import DataValidationError
from kpredict.decision.policy import PolicyConfig, PolicyState, decide_replicas
from kpredict.features.builder import build_origin_features, get_feature_columns
from kpredict.models.baselines import _past_spread_quantiles, _predict_point

TS_ALIASES = ("timestamp", "time", "datetime", "date", "ts")
SVC_ALIASES = ("service_id", "service", "msname", "app", "endpoint", "workload", "name")
QPS_ALIASES = ("qps", "rps", "rt_qps", "requests", "traffic", "load", "value", "count")
INBOUND_METRICS = ("providerRPC_MCR", "HTTP_MCR", "consumerMQ_MCR")


def _find_column(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    lowered = {c.strip().lower(): c for c in columns}
    for alias in aliases:
        if alias in lowered:
            return lowered[alias]
    return None


def _parse_timestamps(series: pd.Series) -> pd.Series:
    """Parse ISO datetimes, epoch seconds/ms, or relative step numbers into UTC datetimes."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        max_val = float(numeric.max())
        base = pd.Timestamp("2026-01-01T00:00:00Z")
        if max_val >= 1e12:
            return pd.to_datetime(numeric.astype("int64"), unit="ms", utc=True)
        if max_val >= 1e9:
            return pd.to_datetime(numeric.astype("float64"), unit="s", utc=True)
        if max_val >= 1000:
            return base + pd.to_timedelta(numeric.astype("float64"), unit="ms")
        # Small integers (0, 1, 2...): treat as 5-minute steps
        return base + pd.to_timedelta(numeric.astype("float64") * 5.0, unit="min")

    parsed = pd.to_datetime(series, utc=True, errors="coerce")
    if parsed.isna().all():
        raise DataValidationError(
            "Could not parse timestamp column. Use ISO dates (e.g. 2026-12-01 10:00:00) "
            "or Unix timestamps."
        )
    return parsed


def parse_uploaded_csv(csv_text: str, filename: str = "uploaded.csv") -> pd.DataFrame:
    """Parse flexible single- or multi-service CSV text into (timestamp, service_id, qps)."""
    text = csv_text.strip()
    if not text:
        raise DataValidationError("Uploaded CSV file is empty.")

    try:
        raw = pd.read_csv(io.StringIO(text))
    except Exception as exc:
        raise DataValidationError(f"Failed to parse CSV: {exc}") from exc

    if len(raw) == 0:
        raise DataValidationError("Uploaded CSV contains headers but zero data rows.")

    raw.columns = [str(c).strip() for c in raw.columns]
    cols = list(raw.columns)

    is_alibaba = {"timestamp", "msname", "metric", "value"}.issubset(set(cols))
    if is_alibaba:
        work = raw.copy()
        inbound = work[work["metric"].isin(INBOUND_METRICS)]
        if len(inbound) > 0:
            work = inbound
        work["value"] = pd.to_numeric(work["value"], errors="coerce")
        work = work.dropna(subset=["timestamp", "msname", "value"])
        work["timestamp"] = _parse_timestamps(work["timestamp"])
        work = work.dropna(subset=["timestamp"])
        work["service_id"] = work["msname"].astype(str)
        work = (
            work.groupby(["timestamp", "service_id"], as_index=False)["value"]
            .sum()
            .rename(columns={"value": "qps"})
        )
    else:
        ts_col = _find_column(cols, TS_ALIASES)
        qps_col = _find_column(cols, QPS_ALIASES)
        svc_col = _find_column(cols, SVC_ALIASES)

        if ts_col is None or qps_col is None:
            raise DataValidationError(
                f"CSV must have a timestamp column ({', '.join(TS_ALIASES)}) and traffic column "
                f"({', '.join(QPS_ALIASES)}). Found: {cols}"
            )

        default_svc = Path(filename).stem or "uploaded-service"
        work = pd.DataFrame(
            {
                "timestamp": _parse_timestamps(raw[ts_col]),
                "service_id": raw[svc_col].astype(str) if svc_col else default_svc,
                "qps": pd.to_numeric(raw[qps_col], errors="coerce"),
            }
        ).dropna(subset=["timestamp", "service_id", "qps"])

    work = work[work["qps"] >= 0.0].copy()
    if len(work) == 0:
        raise DataValidationError("No valid non-negative traffic rows found in uploaded CSV.")
    return work.sort_values(["service_id", "timestamp"]).reset_index(drop=True)


def _forecast_short_history(
    hist: np.ndarray, horizon_steps: int = 3
) -> tuple[list[dict[str, float]], str]:
    """Causal exponential-smoothing + spread fallback for short traces."""
    pred = _predict_point("exp_smoothing", hist, 1)
    q10, q50, q90 = _past_spread_quantiles(hist, pred)
    # Reflect mild short-term upward slope when recent momentum is rising
    slope = float(hist[-1] - hist[-2]) if len(hist) >= 2 else 0.0
    points = []
    for step in range(1, horizon_steps + 1):
        drift = max(0.0, slope * 0.35 * step)
        s_q50 = max(0.0, q50 + drift * 0.5)
        s_q90 = max(s_q50, q90 + drift)
        s_q10 = max(0.0, min(s_q50, q10))
        points.append({"lead_steps": step, "q10": s_q10, "q50": s_q50, "q90": s_q90})
    return points, "exp_smoothing"


def _forecast_lgbm_multi_service(
    feat_df: pd.DataFrame, horizon_steps: int = 3
) -> tuple[dict[str, list[dict[str, float]]], dict[str, float], str] | None:
    """Train quantile LightGBM across all uploaded services and predict forward +5m..+15m."""
    try:
        from lightgbm import LGBMRegressor
    except ImportError:
        return None

    work = feat_df.sort_values(["service_id", "timestamp"]).copy()
    work["svc_code"] = work["service_id"].astype("category").cat.codes.astype(float)
    feat_cols = [c for c in get_feature_columns(work) if work[c].notna().any()]
    model_cols = [*feat_cols, "svc_code"]

    # Check if we have enough supervised samples across services for step 1..horizon
    min_rows = work.groupby("service_id").size().min()
    if min_rows < 14:
        return None

    models: dict[int, dict[str, Any]] = {}
    backtest_abs_err = 0.0
    backtest_actual_sum = 0.0

    for step in range(1, horizon_steps + 1):
        step_df = work.copy()
        step_df["y_target"] = step_df.groupby("service_id", sort=False)["mean_qps"].shift(-step)
        labeled = step_df.dropna(subset=["y_target"])
        if len(labeled) < 12:
            return None

        # Keep chronological tail (last 20% of timestamps per service) as backtest check
        split_idx = max(8, int(len(labeled) * 0.8))
        train_df = labeled.iloc[:split_idx]
        val_df = labeled.iloc[split_idx:]

        step_models: dict[str, Any] = {}
        for label, alpha in (("q10", 0.1), ("q50", 0.5), ("q90", 0.9)):
            reg = LGBMRegressor(
                objective="quantile",
                alpha=alpha,
                n_estimators=80,
                learning_rate=0.06,
                num_leaves=15,
                min_child_samples=5,
                random_state=42,
                verbose=-1,
                n_jobs=1,
            )
            reg.fit(train_df[model_cols], train_df["y_target"].astype(float))
            if label == "q50" and len(val_df) > 0:
                preds = np.clip(reg.predict(val_df[model_cols]), 0.0, None)
                actuals = val_df["y_target"].to_numpy(dtype=float)
                backtest_abs_err += float(np.sum(np.abs(actuals - preds)))
                backtest_actual_sum += float(np.sum(np.abs(actuals)))
            # Refit on all labeled rows so final forward prediction uses latest data
            reg.fit(labeled[model_cols], labeled["y_target"].astype(float))
            step_models[label] = reg
        models[step] = step_models

    # Predict forward from the latest row of each service
    latest_rows = work.groupby("service_id", sort=True).tail(1)
    forecasts: dict[str, list[dict[str, float]]] = {}
    for _, row in latest_rows.iterrows():
        svc = str(row["service_id"])
        x_row = pd.DataFrame([row[model_cols]])
        pts: list[dict[str, float]] = []
        for step in range(1, horizon_steps + 1):
            p10 = max(0.0, float(models[step]["q10"].predict(x_row)[0]))
            p50 = max(0.0, float(models[step]["q50"].predict(x_row)[0]))
            p90 = max(0.0, float(models[step]["q90"].predict(x_row)[0]))
            q10, q50, q90 = sorted((p10, p50, p90))
            pts.append({"lead_steps": step, "q10": q10, "q50": q50, "q90": q90})
        forecasts[svc] = pts

    wape = round(backtest_abs_err / max(backtest_actual_sum, 1e-6), 4)
    return forecasts, {"backtest_wape": wape}, "lightgbm"


def _size_pods(rps: float, cfg: PolicyConfig) -> int:
    """Compute bounded replica count for a target RPS using the calibrated policy formula."""
    raw = math.ceil((rps * (1.0 + cfg.margin)) / cfg.capacity_rps_per_pod)
    return max(cfg.r_min, min(cfg.r_max, raw))


def analyze_uploaded_dataset(
    csv_text: str,
    filename: str = "uploaded.csv",
    capacity_rps_per_pod: float = 70.0,
    margin: float = 0.20,
    quantile: str = "q90",
    r_min: int = 1,
    r_max: int | None = None,
    horizon_steps: int = 3,
) -> dict[str, Any]:
    """Run full pipeline on uploaded CSV and return per-service forecasts and pod requirements."""
    if capacity_rps_per_pod <= 0 or not math.isfinite(capacity_rps_per_pod):
        raise DataValidationError("Pod capacity c must be a positive number.")

    raw_df = parse_uploaded_csv(csv_text, filename=filename)
    df_5m, dupes = aggregate_5min_chunks([raw_df], freq_minutes=5, sum_intra_timestamp=False)
    df_grid = reindex_and_fill_gaps(df_5m, freq_minutes=5, max_interp_gap_steps=2)
    audit_df = audit_services(df_grid, ClassificationThresholds())

    clean_grid = df_grid.dropna(subset=["mean_qps"]).sort_values(["service_id", "timestamp"]).copy()
    clean_grid["split"] = "train"
    feat_df = build_origin_features(clean_grid, lags=(1, 2, 3, 6), rolling_windows=(3, 6))

    lgbm_res = _forecast_lgbm_multi_service(feat_df, horizon_steps=horizon_steps)
    model_used = "exp_smoothing"
    backtest_wape: float | None = None
    svc_forecasts: dict[str, list[dict[str, float]]] = {}

    if lgbm_res is not None:
        svc_forecasts, metrics, model_used = lgbm_res
        backtest_wape = metrics["backtest_wape"]
    else:
        for svc_id, grp in clean_grid.groupby("service_id", sort=True):
            hist = grp["mean_qps"].to_numpy(dtype=float)
            pts, model_used = _forecast_short_history(hist, horizon_steps=horizon_steps)
            svc_forecasts[str(svc_id)] = pts

    effective_r_min = max(1, int(r_min))
    effective_r_max = (
        max(effective_r_min, int(r_max)) if r_max is not None and int(r_max) > 0 else 10_000
    )
    cfg = PolicyConfig(
        capacity_rps_per_pod=float(capacity_rps_per_pod),
        margin=float(margin),
        quantile=quantile if quantile in ("q50", "q90") else "q90",
        r_min=effective_r_min,
        r_max=effective_r_max,
        dry_run=False,
    )

    now_epoch = time.time()
    audit_map = {str(r["service_id"]): r for _, r in audit_df.iterrows()}
    service_results: list[dict[str, Any]] = []

    for svc_id, grp in clean_grid.groupby("service_id", sort=True):
        svc = str(svc_id)
        grp_s = grp.sort_values("timestamp")
        last_ts = pd.Timestamp(grp_s["timestamp"].iloc[-1])
        latest_rps = float(grp_s["mean_qps"].iloc[-1])
        hist_peak_rps = float(grp_s["max_qps"].max())
        pts = svc_forecasts[svc]

        # Build forecast points with future timestamps & pod estimates at each step
        forecast_points = []
        for p in pts:
            t_ts = last_ts + pd.Timedelta(minutes=p["lead_steps"] * 5)
            step_pods = _size_pods(p[cfg.quantile], cfg)
            forecast_points.append(
                {
                    "lead_steps": p["lead_steps"],
                    "label": f"+{p['lead_steps'] * 5}m",
                    "target_timestamp": t_ts.isoformat(),
                    "q10": round(p["q10"], 2),
                    "q50": round(p["q50"], 2),
                    "q90": round(p["q90"], 2),
                    "pods_needed": step_pods,
                }
            )

        history_tail = [
            {
                "timestamp": pd.Timestamp(r["timestamp"]).isoformat(),
                "label": pd.Timestamp(r["timestamp"]).strftime("%H:%M"),
                "actual": round(float(r["mean_qps"]), 2),
            }
            for _, r in grp_s.tail(18).iterrows()
        ]

        q90_vals = [p["q90"] for p in pts]
        q50_vals = [p["q50"] for p in pts]
        selected_vals = q90_vals if cfg.quantile == "q90" else q50_vals

        current_est_pods = _size_pods(latest_rps, cfg)
        dec, _ = decide_replicas(
            forecast_values=selected_vals,
            forecast_age_seconds=5.0,
            now_epoch=now_epoch,
            state=PolicyState(current_replicas=current_est_pods),
            cfg=cfg,
            forecast_id=f"upload-{svc[:16]}",
        )
        q50_pods = _size_pods(max(q50_vals), cfg)
        q90_pods = _size_pods(max(q90_vals), cfg)
        static_peak_pods = _size_pods(hist_peak_rps, cfg)

        meta = audit_map.get(svc, {})
        target_peak = round(max(selected_vals), 2)
        cap_int = int(cfg.capacity_rps_per_pod)
        buf_pct = int(round(cfg.margin * 100))
        summary_line = (
            f"Peak forecast is {target_peak} req/s. At {cap_int} req/s per pod "
            f"with a {buf_pct}% buffer, you need {dec.desired_replicas} pod(s)."
        )
        service_results.append(
            {
                "service_id": svc,
                "workload_class": str(meta.get("workload_class", "Unknown")),
                "intervals": int(len(grp_s)),
                "mean_rps": round(float(meta.get("mean_qps", grp_s["mean_qps"].mean())), 2),
                "latest_rps": round(latest_rps, 2),
                "hist_peak_rps": round(hist_peak_rps, 2),
                "forecast_peak_q50": round(max(q50_vals), 2),
                "forecast_peak_q90": round(max(q90_vals), 2),
                "current_est_pods": current_est_pods,
                "recommended_pods": dec.desired_replicas,
                "pods_q50": q50_pods,
                "pods_q90": q90_pods,
                "static_peak_pods": static_peak_pods,
                "decision_status": dec.status,
                "decision_reason": dec.reason_code,
                "summary_line": summary_line,
                "history_tail": history_tail,
                "forecast_points": forecast_points,
            }
        )

    total_rec_pods = sum(s["recommended_pods"] for s in service_results)
    total_static_pods = sum(s["static_peak_pods"] for s in service_results)

    return {
        "filename": filename,
        "summary": {
            "services_analyzed": len(service_results),
            "total_recommended_pods": total_rec_pods,
            "total_static_peak_pods": total_static_pods,
            "pods_saved_vs_static_peak": max(0, total_static_pods - total_rec_pods),
            "model_used": model_used,
            "backtest_wape": backtest_wape,
            "duplicates_removed": dupes,
            "capacity_rps_per_pod": cfg.capacity_rps_per_pod,
            "margin": cfg.margin,
            "quantile": cfg.quantile,
            "r_min": cfg.r_min,
            "r_max": None if r_max is None or int(r_max) <= 0 else cfg.r_max,
        },
        "services": service_results,
    }


def build_sample_upload_csv() -> str:
    """Create a realistic 3-service, 3-hour CSV template for testing the upload workflow."""
    rng = np.random.default_rng(7)
    start = pd.Timestamp("2026-12-04T09:00:00Z")
    rows = ["timestamp,service_id,qps"]

    for step in range(36):
        ts = (start + pd.Timedelta(minutes=5 * step)).isoformat()
        # 1) checkout-api: rising flash-sale spike near end -> needs proactive scale-up
        checkout_base = 110 + 40 * math.sin(step / 5.0) + (280 if step >= 28 else 0)
        checkout_qps = max(20.0, checkout_base + float(rng.normal(0, 15)))

        # 2) auth-service: steady predictable traffic -> stays compact
        auth_qps = max(30.0, 130.0 + float(rng.normal(0, 8)))

        # 3) search-api: smooth periodic wave
        search_qps = max(25.0, 200.0 + 110.0 * math.sin(step / 4.2) + float(rng.normal(0, 12)))

        rows.append(f"{ts},checkout-api,{checkout_qps:.2f}")
        rows.append(f"{ts},auth-service,{auth_qps:.2f}")
        rows.append(f"{ts},search-api,{search_qps:.2f}")

    return "\n".join(rows) + "\n"
