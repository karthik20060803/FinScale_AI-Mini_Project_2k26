"""Blocking CI leakage test: perturbing future targets must never alter features at origin t."""

import numpy as np
import pandas as pd

from kpredict.features.builder import build_origin_features, get_feature_columns
from kpredict.features.scalers import TrainOnlyScaler


def test_future_perturbation_does_not_change_origin_features():
    ts = pd.date_range("2021-06-01", periods=100, freq="5min", tz="UTC")
    df_orig = pd.DataFrame(
        {
            "service_id": ["svc_1"] * 100,
            "timestamp": ts,
            "mean_qps": np.linspace(10.0, 100.0, 100),
        }
    )
    df_perturbed = df_orig.copy()
    origin_idx = 60
    # Drastically perturb all timestamps strictly after origin_idx
    df_perturbed.loc[origin_idx + 1 :, "mean_qps"] = 999_999.0

    f_orig = build_origin_features(df_orig, lags=(1, 2, 12), rolling_windows=(6, 12))
    f_pert = build_origin_features(df_perturbed, lags=(1, 2, 12), rolling_windows=(6, 12))

    feat_cols = get_feature_columns(f_orig)
    row_orig = f_orig.loc[:origin_idx, feat_cols].reset_index(drop=True)
    row_pert = f_pert.loc[:origin_idx, feat_cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(row_orig, row_pert)


def test_train_only_scaler_ignores_test_outliers():
    train = pd.DataFrame({"obs_current": [10.0, 20.0, 30.0]})
    test = pd.DataFrame({"obs_current": [10_000.0]})
    scaler = TrainOnlyScaler.fit(train, ["obs_current"])
    assert scaler.means["obs_current"] == 20.0
    transformed_train = scaler.transform(train)
    assert np.isclose(transformed_train["obs_current"].mean(), 0.0)
    # Fitting only on train guarantees test extremes do not shift train stats
    assert scaler.stds["obs_current"] < 20.0
    assert scaler.transform(test)["obs_current"].iloc[0] > 100.0
