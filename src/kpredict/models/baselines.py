"""Classical forecasting baselines evaluated over shared rolling origins."""

from __future__ import annotations

import numpy as np
import pandas as pd

from kpredict.models.export import attach_actuals_by_timestamp, make_forecast_id


def _past_spread_quantiles(history: np.ndarray, point_pred: float) -> tuple[float, float, float]:
    """Estimate P10/P50/P90 around point_pred using strictly past (<= origin) dispersion."""
    if len(history) < 4:
        return max(0.0, point_pred * 0.85), max(0.0, point_pred), max(0.0, point_pred * 1.15)
    diffs = np.abs(np.diff(history[-min(len(history), 72) :]))
    scale = float(np.quantile(diffs, 0.90)) if len(diffs) else 0.0
    q10 = max(0.0, point_pred - 1.28 * scale)
    q50 = max(0.0, point_pred)
    q90 = max(q50, point_pred + 1.28 * scale)
    return q10, q50, q90


def _predict_point(model_name: str, history: np.ndarray, lead_step: int) -> float:
    """Compute a strictly causal point forecast using only history <= origin."""
    if len(history) == 0:
        return 0.0
    if model_name == "persistence":
        return float(history[-1])
    if model_name == "moving_avg":
        window = min(12, len(history))  # 1-hour moving average
        return float(np.mean(history[-window:]))
    if model_name == "seasonal_naive":
        # 24h seasonal cycle = 288 5-min steps
        idx = len(history) - 288 + ((lead_step - 1) % 288)
        if 0 <= idx < len(history):
            return float(history[idx])
        return float(history[-1])
    if model_name == "exp_smoothing":
        alpha = 0.3
        level = float(history[0])
        for v in history[-min(len(history), 72) :]:
            level = alpha * float(v) + (1.0 - alpha) * level
        return level
    raise ValueError(f"Unknown baseline model: {model_name}")


def run_baselines_rolling_origin(
    df: pd.DataFrame,
    origins_by_service: dict[str, list[pd.Timestamp]],
    horizons_steps: tuple[int, ...] = (12, 72),
    model_names: tuple[str, ...] = (
        "persistence",
        "moving_avg",
        "seasonal_naive",
        "exp_smoothing",
    ),
    run_id: str = "baseline_run",
    target_col: str = "mean_qps",
    freq_minutes: int = 5,
) -> pd.DataFrame:
    """Generate rolling-origin forecasts for all baseline models over identical origins."""
    records: list[dict] = []
    max_h = max(horizons_steps)

    for svc_id, grp in df.groupby("service_id", sort=True):
        origins = origins_by_service.get(svc_id, [])
        if not origins:
            continue
        grp_s = grp.sort_values("timestamp").reset_index(drop=True)
        ts_arr = grp_s["timestamp"].to_numpy()
        val_arr = grp_s[target_col].to_numpy(dtype=float)

        for origin_ts in origins:
            # Strict causality: use only index <= origin_ts
            mask = grp_s["timestamp"] <= origin_ts
            hist = val_arr[mask.to_numpy()]
            if len(hist) == 0:
                continue

            for model_name in model_names:
                f_id = make_forecast_id(model_name, svc_id, origin_ts)
                for h in range(1, max_h + 1):
                    target_ts = origin_ts + pd.Timedelta(minutes=h * freq_minutes)
                    pred = _predict_point(model_name, hist, h)
                    q10, q50, q90 = _past_spread_quantiles(hist, pred)
                    for horizon in horizons_steps:
                        if h <= horizon:
                            records.append(
                                {
                                    "run_id": run_id,
                                    "forecast_id": f_id,
                                    "service_id": svc_id,
                                    "model_name": model_name,
                                    "origin_timestamp": origin_ts,
                                    "target_timestamp": target_ts,
                                    "horizon_minutes": horizon * freq_minutes,
                                    "lead_steps": h,
                                    "q10": q10,
                                    "q50": q50,
                                    "q90": q90,
                                }
                            )

    if not records:
        raise ValueError("No baseline forecast records produced; check origins and data span.")
    raw_df = pd.DataFrame(records)
    return attach_actuals_by_timestamp(raw_df, df, target_col=target_col)
