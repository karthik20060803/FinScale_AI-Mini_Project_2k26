"""Tier A simulator tests: HPA step response and end-to-end replay comparison."""

import numpy as np
import pandas as pd

from kpredict.decision.policy import PolicyConfig
from kpredict.sim.hpa_sim import HPAConfig, simulate_hpa_trace
from kpredict.sim.replay import run_tier_a_simulation


def test_hpa_reacts_to_step_increase():
    demand = np.array([15.0] * 5 + [100.0] * 10, dtype=float)
    out = simulate_hpa_trace(
        demand,
        capacity_rps_per_pod=25.0,
        cfg=HPAConfig(target_utilization=0.60, scale_down_stabilization_steps=2),
        pod_startup_steps=1,
    )
    assert out["ready"][0] < out["ready"][-1]
    # Steady state at 100 RPS with 25*0.6=15 RPS/pod target -> ceil(100/15)=7
    assert out["desired"][-1] >= 6


def test_tier_a_simulation_outputs_all_baselines():
    ts = pd.date_range("2021-06-01", periods=30, freq="5min", tz="UTC")
    df = pd.DataFrame(
        {
            "service_id": ["svc_a"] * 30,
            "workload_class": ["Bursty"] * 30,
            "timestamp": ts,
            "mean_qps": np.concatenate([np.full(15, 20.0), np.full(15, 180.0)]),
        }
    )
    sim_df = run_tier_a_simulation(df, None, PolicyConfig(capacity_rps_per_pod=25.0))
    systems = set(sim_df["system"].unique())
    assert {"tuned_hpa", "static_peak", "oracle"}.issubset(systems)
