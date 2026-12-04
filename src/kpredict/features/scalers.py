"""Train-only feature scalers to guarantee zero distribution leakage."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class TrainOnlyScaler:
    """Per-column z-score scaler fit exclusively on the training split."""

    feature_cols: list[str]
    means: dict[str, float]
    stds: dict[str, float]

    @classmethod
    def fit(cls, train_df: pd.DataFrame, feature_cols: list[str]) -> TrainOnlyScaler:
        if len(train_df) == 0:
            raise ValueError("Cannot fit scaler on empty training dataframe.")
        means: dict[str, float] = {}
        stds: dict[str, float] = {}
        for col in feature_cols:
            vals = train_df[col].dropna().to_numpy(dtype=float)
            m = float(np.mean(vals)) if len(vals) else 0.0
            s = float(np.std(vals)) if len(vals) else 1.0
            means[col] = m
            stds[col] = s if s > 1e-9 else 1.0
        return cls(feature_cols=list(feature_cols), means=means, stds=stds)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in self.feature_cols:
            out[col] = (out[col] - self.means[col]) / self.stds[col]
        return out

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {"feature_cols": self.feature_cols, "means": self.means, "stds": self.stds},
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> TrainOnlyScaler:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**payload)
