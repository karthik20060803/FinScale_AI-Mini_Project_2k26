"""Direct multi-horizon LightGBM quantile forecaster (CPU-friendly tabular benchmark)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from kpredict.features.builder import get_feature_columns
from kpredict.models.export import attach_actuals_by_timestamp, make_forecast_id


@dataclass
class LGBMConfig:
    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 31
    random_state: int = 42


def _make_regressor(alpha: float, cfg: LGBMConfig):
    try:
        from lightgbm import LGBMRegressor
    except ImportError as exc:
        raise ImportError(
            "lightgbm is not installed. Install with: pip install -e '.[forecast]'"
        ) from exc

    return LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=cfg.n_estimators,
        learning_rate=cfg.learning_rate,
        num_leaves=cfg.num_leaves,
        random_state=cfg.random_state,
        verbose=-1,
        n_jobs=-1,
    )


def run_lgbm_rolling_origin(
    featured_df: pd.DataFrame,
    origins_by_service: dict[str, list[pd.Timestamp]],
    horizons_steps: tuple[int, ...] = (12, 72),
    cfg: LGBMConfig | None = None,
    run_id: str = "lgbm_run",
    target_col: str = "mean_qps",
    freq_minutes: int = 5,
) -> pd.DataFrame:
    """Train direct quantile LightGBM models per horizon bucket on train split and forecast test."""
    config = cfg or LGBMConfig()
    feat_cols = get_feature_columns(featured_df)

    work = featured_df.sort_values(["service_id", "timestamp"]).copy()
    work["svc_code"] = work["service_id"].astype("category").cat.codes.astype(float)
    model_cols = [*feat_cols, "svc_code"]

    # Bucket lead steps to keep CPU training fast while preserving horizon dynamics
    max_h = max(horizons_steps)
    bucket_steps = sorted({1, 3, 6, 12, 24, 48, max_h} & set(range(1, max_h + 1)))

    train_base = work[work["split"] == "train"].copy()
    # Drop feature columns that are entirely NaN in train (e.g. long lags on short traces)
    model_cols = [c for c in model_cols if train_base[c].notna().any()]
    models_by_step: dict[int, dict[str, object]] = {}

    for step in bucket_steps:
        train_step = train_base.copy()
        train_step["y_target"] = train_step.groupby("service_id", sort=False)[target_col].shift(-step)
        valid_rows = train_step.dropna(subset=[*model_cols, "y_target"])
        if len(valid_rows) < 20:
            continue
        X_train = valid_rows[model_cols]
        y_train = valid_rows["y_target"].to_numpy(dtype=float)

        models_by_step[step] = {
            "q10": _make_regressor(0.1, config).fit(X_train, y_train),
            "q50": _make_regressor(0.5, config).fit(X_train, y_train),
            "q90": _make_regressor(0.9, config).fit(X_train, y_train),
        }

    if not models_by_step:
        raise ValueError("Insufficient training rows to fit LightGBM models.")

    trained_steps = sorted(models_by_step.keys())
    records: list[dict] = []

    for svc_id, grp in work.groupby("service_id", sort=True):
        origins = origins_by_service.get(svc_id, [])
        if not origins:
            continue
        origin_rows = grp[grp["timestamp"].isin(origins)].dropna(subset=model_cols)
        if len(origin_rows) == 0:
            continue

        X_pred = origin_rows[model_cols]
        preds_by_bucket = {
            b: {q: m.predict(X_pred) for q, m in q_models.items()}
            for b, q_models in models_by_step.items()
        }

        for row_idx, (_, row) in enumerate(origin_rows.iterrows()):
            origin_ts = row["timestamp"]
            f_id = make_forecast_id("lightgbm", svc_id, origin_ts)
            for h in range(1, max_h + 1):
                # Map step h to nearest trained bucket step
                nearest_b = min(trained_steps, key=lambda b: abs(b - h))
                q10 = float(preds_by_bucket[nearest_b]["q10"][row_idx])
                q50 = float(preds_by_bucket[nearest_b]["q50"][row_idx])
                q90 = float(preds_by_bucket[nearest_b]["q90"][row_idx])
                target_ts = origin_ts + pd.Timedelta(minutes=h * freq_minutes)
                for horizon in horizons_steps:
                    if h <= horizon:
                        records.append(
                            {
                                "run_id": run_id,
                                "forecast_id": f_id,
                                "service_id": svc_id,
                                "model_name": "lightgbm",
                                "origin_timestamp": origin_ts,
                                "target_timestamp": target_ts,
                                "horizon_minutes": horizon * freq_minutes,
                                "lead_steps": h,
                                "q10": q10,
                                "q50": q50,
                                "q90": q90,
                            }
                        )

    raw_df = pd.DataFrame(records)
    return attach_actuals_by_timestamp(raw_df, work, target_col=target_col)
