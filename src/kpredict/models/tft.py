"""Global Quantile Temporal Fusion Transformer (TFT) wrapper for GPU training (Kaggle/Colab)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from kpredict.models.export import attach_actuals_by_timestamp, make_forecast_id


@dataclass
class TFTConfig:
    lookback_steps: int = 288
    prediction_length: int = 72
    hidden_size: int = 32
    attention_head_size: int = 2
    dropout: float = 0.15
    hidden_continuous_size: int = 16
    learning_rate: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 20
    early_stopping_patience: int = 5
    gradient_clip_val: float = 0.1
    precision: str = "16-mixed"
    seed: int = 42


def train_and_export_tft(
    featured_df: pd.DataFrame,
    origins_by_service: dict[str, list[pd.Timestamp]],
    cfg: TFTConfig | None = None,
    checkpoint_dir: str | Path = "artifacts/tft_checkpoints",
    run_id: str = "tft_run",
    target_col: str = "mean_qps",
    horizons_steps: tuple[int, ...] = (12, 72),
    freq_minutes: int = 5,
) -> pd.DataFrame:
    """Train one Global TFT with service_id static categorical and QuantileLoss(0.1, 0.5, 0.9)."""
    try:
        import lightning.pytorch as pl
        import torch
        from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
        from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
        from pytorch_forecasting.data import GroupNormalizer
        from pytorch_forecasting.metrics import QuantileLoss
    except ImportError as exc:
        raise ImportError(
            "PyTorch Forecasting / Lightning required for TFT. "
            "Install with: pip install -e '.[tft]' or run notebooks/train_tft.ipynb on Kaggle/Colab."
        ) from exc

    config = cfg or TFTConfig()
    pl.seed_everything(config.seed, workers=True)
    eff_precision = config.precision if torch.cuda.is_available() else "32-true"

    work = featured_df.sort_values(["service_id", "time_idx"]).copy()
    work["service_id"] = work["service_id"].astype(str)

    train_df = work[work["split"] == "train"].copy()
    val_df = work[work["split"].isin(["train", "val"])].copy()
    val_cutoff = int(train_df["time_idx"].max())

    train_steps = int(train_df["time_idx"].nunique())
    val_steps = int(work[work["split"] == "val"]["time_idx"].nunique())
    eff_pred_len = min(config.prediction_length, max(3, val_steps))
    eff_lookback = min(config.lookback_steps, max(6, train_steps - eff_pred_len))
    eff_min_enc = max(3, min(eff_lookback // 2, train_steps - eff_pred_len))

    known_reals = ["time_idx", "cal_hour_sin", "cal_hour_cos", "cal_dow_sin", "cal_dow_cos"]
    observed_reals = [target_col]

    training = TimeSeriesDataSet(
        train_df,
        time_idx="time_idx",
        target=target_col,
        group_ids=["service_id"],
        min_encoder_length=eff_min_enc,
        max_encoder_length=eff_lookback,
        min_prediction_length=1,
        max_prediction_length=eff_pred_len,
        static_categoricals=["service_id"],
        time_varying_known_reals=known_reals,
        time_varying_unknown_reals=observed_reals,
        target_normalizer=GroupNormalizer(groups=["service_id"], transformation="softplus"),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training,
        val_df,
        predict=False,
        min_prediction_idx=val_cutoff + 1,
        stop_randomization=True,
    )

    train_loader = training.to_dataloader(train=True, batch_size=config.batch_size, num_workers=0)
    val_loader = validation.to_dataloader(
        train=False, batch_size=config.batch_size * 2, num_workers=0
    )

    ckpt_path = Path(checkpoint_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=config.early_stopping_patience, mode="min"),
        ModelCheckpoint(dirpath=str(ckpt_path), save_top_k=1, monitor="val_loss", mode="min"),
    ]

    trainer = pl.Trainer(
        max_epochs=config.max_epochs,
        accelerator="auto",
        precision=eff_precision,
        gradient_clip_val=config.gradient_clip_val,
        callbacks=callbacks,
    )

    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=config.learning_rate,
        hidden_size=config.hidden_size,
        attention_head_size=config.attention_head_size,
        dropout=config.dropout,
        hidden_continuous_size=config.hidden_continuous_size,
        loss=QuantileLoss(quantiles=[0.1, 0.5, 0.9]),
        reduce_on_plateau_patience=3,
    )
    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)
    best_path = trainer.checkpoint_callback.best_model_path
    try:
        best_tft = TemporalFusionTransformer.load_from_checkpoint(best_path, weights_only=False)
    except TypeError:
        best_tft = TemporalFusionTransformer.load_from_checkpoint(best_path)
    except Exception:
        best_tft = tft

    # Evaluate batched by unique origin_timestamp across all services (fast on GPU/CPU)
    origin_to_services: dict[pd.Timestamp, list[str]] = {}
    for svc_id, origins in origins_by_service.items():
        for origin_ts in origins:
            origin_to_services.setdefault(pd.Timestamp(origin_ts), []).append(svc_id)

    records: list[dict] = []
    for origin_ts, svc_list in sorted(origin_to_services.items()):
        sub_frames = []
        for svc_id in svc_list:
            svc_df = work[work["service_id"] == svc_id]
            origin_row = svc_df[svc_df["timestamp"] == origin_ts]
            if len(origin_row) == 0:
                continue
            origin_idx = int(origin_row["time_idx"].iloc[0])
            window_df = svc_df[
                (svc_df["time_idx"] > origin_idx - eff_lookback)
                & (svc_df["time_idx"] <= origin_idx + eff_pred_len)
            ]
            if len(window_df) >= eff_min_enc + eff_pred_len:
                sub_frames.append(window_df)

        if not sub_frames:
            continue

        batch_df = pd.concat(sub_frames, ignore_index=True)
        pred_ds = TimeSeriesDataSet.from_dataset(
            training,
            batch_df,
            predict=True,
            stop_randomization=True,
        )
        res = best_tft.predict(
            pred_ds.to_dataloader(train=False, batch_size=256, num_workers=0),
            mode="quantiles",
            return_index=True,
        )
        q_tensor = res.output if hasattr(res, "output") else res[0]
        idx_df = res.index if hasattr(res, "index") else res[1]
        q_np = q_tensor.detach().cpu().numpy()

        for i in range(len(idx_df)):
            svc_id = str(idx_df.iloc[i]["service_id"])
            q_arr = q_np[i]
            f_id = make_forecast_id("tft", svc_id, origin_ts)
            for h in range(1, min(config.prediction_length, q_arr.shape[0]) + 1):
                target_ts = origin_ts + pd.Timedelta(minutes=h * freq_minutes)
                q10, q50, q90 = float(q_arr[h - 1, 0]), float(q_arr[h - 1, 1]), float(q_arr[h - 1, 2])
                for horizon in horizons_steps:
                    if h <= horizon:
                        records.append(
                            {
                                "run_id": run_id,
                                "forecast_id": f_id,
                                "service_id": svc_id,
                                "model_name": "tft",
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
