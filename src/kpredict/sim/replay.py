"""Tier A replay simulator comparing Tuned HPA, Static Peak, Predictive P50/P90, and Oracle."""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import pandas as pd

from kpredict.decision.policy import PolicyConfig, PolicyState, decide_replicas, lookahead_window_seconds
from kpredict.eval.control_metrics import compute_control_metrics
from kpredict.sim.hpa_sim import HPAConfig, simulate_hpa_trace


def rescale_demand_to_cluster(
    demand: np.ndarray,
    capacity_rps_per_pod: float,
    r_target_peak: int = 10,
) -> tuple[np.ndarray, float]:
    """Rescale Alibaba trace QPS to match demo app capacity c (PRD Section 6.4)."""
    p99 = float(np.percentile(demand, 99))
    scale = (r_target_peak * capacity_rps_per_pod) / max(p99, 1e-6)
    return demand * scale, scale


def _simulate_policy_trace(
    actual_rps: np.ndarray,
    lookahead_forecasts: list[list[float]],
    cfg: PolicyConfig,
    pod_startup_steps: int = 1,
    step_minutes: int = 5,
) -> dict[str, np.ndarray]:
    """Run decision engine over a time series with pod startup delay."""
    n = len(actual_rps)
    desired_arr = np.zeros(n, dtype=int)
    ready_arr = np.zeros(n, dtype=int)

    init_rep = max(cfg.r_min, min(cfg.r_max, math.ceil(actual_rps[0] / cfg.capacity_rps_per_pod)))
    state = PolicyState(current_replicas=init_rep)
    ready = init_rep
    pending_ready: deque[tuple[int, int]] = deque()
    active_cfg = PolicyConfig(**{**cfg.__dict__, "dry_run": False})

    for t in range(n):
        while pending_ready and pending_ready[0][0] <= t:
            _, new_ready = pending_ready.popleft()
            ready = new_ready

        ready_arr[t] = ready
        now_epoch = float(t * step_minutes * 60)
        dec, state = decide_replicas(
            forecast_values=lookahead_forecasts[t],
            forecast_age_seconds=0.0,
            now_epoch=now_epoch,
            state=state,
            cfg=active_cfg,
            forecast_id=f"sim_{t}",
        )
        target = dec.applied_replicas
        desired_arr[t] = target

        if target > ready:
            pending_ready.append((t + max(0, pod_startup_steps), target))
        elif target < ready:
            pending_ready.clear()
            ready = target

    return {"desired": desired_arr, "ready": ready_arr}


def _tune_hpa_grid(
    demand_rps: np.ndarray,
    capacity_rps: float,
    r_min: int,
    r_max: int,
    pod_startup_steps: int,
    step_minutes: int,
) -> tuple[HPAConfig, dict[str, np.ndarray]]:
    """Grid search HPA targets (50/60/70%) and stabilization windows; pick best-of-grid."""
    best_score = float("inf")
    best_cfg = HPAConfig(r_min=r_min, r_max=r_max)
    best_out: dict[str, np.ndarray] = {}

    for target_u in (0.50, 0.60, 0.70):
        for down_stab in (1, 2, 3):
            cfg = HPAConfig(
                target_utilization=target_u,
                tolerance=0.10,
                scale_down_stabilization_steps=down_stab,
                scale_up_stabilization_steps=0,
                r_min=r_min,
                r_max=r_max,
            )
            out = simulate_hpa_trace(demand_rps, capacity_rps, cfg, pod_startup_steps)
            metrics = compute_control_metrics(
                demand_rps, out["ready"], out["desired"], capacity_rps, step_minutes
            )
            # Composite score: heavily penalize under-provisioned minutes + mild replica-minutes cost
            score = metrics["under_provisioned_minutes"] * 10.0 + metrics["replica_minutes"] * 0.1
            if score < best_score:
                best_score = score
                best_cfg = cfg
                best_out = out

    return best_cfg, best_out


def build_synthetic_stress_scenarios(
    capacity_rps: float,
    r_target_peak: int = 10,
    steps: int = 144,
) -> dict[str, np.ndarray]:
    """Create PRD Section 7.2 synthetic stress scenarios: step_surge and flash_spike."""
    base = np.full(steps, 2.0 * capacity_rps, dtype=float)
    step_surge = base.copy()
    step_surge[steps // 3 : 2 * steps // 3] = r_target_peak * capacity_rps

    flash_spike = base.copy()
    flash_spike[steps // 2 : steps // 2 + 4] = r_target_peak * capacity_rps
    return {"synthetic_step_surge": step_surge, "synthetic_flash_spike": flash_spike}


def run_tier_a_simulation(
    series_df: pd.DataFrame,
    forecasts_df: pd.DataFrame | None,
    policy_cfg: PolicyConfig,
    r_target_peak: int = 10,
    pod_startup_steps: int = 1,
    step_minutes: int = 5,
) -> pd.DataFrame:
    """Compare Tuned HPA, Static Peak, Predictive P50/P90, and Oracle across services."""
    lookahead_steps = max(1, math.ceil(lookahead_window_seconds(policy_cfg) / (step_minutes * 60)))
    rows: list[dict] = []

    for svc_id, grp in series_df.groupby("service_id", sort=True):
        grp_s = grp.sort_values("timestamp").reset_index(drop=True)
        w_class = str(grp_s["workload_class"].iloc[0]) if "workload_class" in grp_s else "Unknown"
        raw_demand = grp_s["mean_qps"].to_numpy(dtype=float)
        scaled_demand, scale_factor = rescale_demand_to_cluster(
            raw_demand, policy_cfg.capacity_rps_per_pod, r_target_peak=r_target_peak
        )
        n = len(scaled_demand)

        # 1. Tuned HPA
        _, hpa_out = _tune_hpa_grid(
            scaled_demand,
            policy_cfg.capacity_rps_per_pod,
            policy_cfg.r_min,
            policy_cfg.r_max,
            pod_startup_steps,
            step_minutes,
        )

        # 2. Static Peak
        peak_rep = max(
            policy_cfg.r_min,
            min(
                policy_cfg.r_max,
                math.ceil(
                    float(np.max(scaled_demand))
                    * (1.0 + policy_cfg.margin)
                    / policy_cfg.capacity_rps_per_pod
                ),
            ),
        )
        static_out = {"ready": np.full(n, peak_rep, dtype=int), "desired": np.full(n, peak_rep, dtype=int)}

        # 3. Oracle (perfect future demand over lookahead_steps)
        oracle_windows = [
            list(scaled_demand[t : min(n, t + lookahead_steps + 1)]) for t in range(n)
        ]
        oracle_out = _simulate_policy_trace(
            scaled_demand, oracle_windows, policy_cfg, pod_startup_steps, step_minutes
        )

        system_outputs: dict[str, dict[str, np.ndarray]] = {
            "tuned_hpa": hpa_out,
            "static_peak": static_out,
            "oracle": oracle_out,
        }

        # 4 & 5. Predictive P50 & P90 if forecasts available (pick best available model or per model)
        if forecasts_df is not None and len(forecasts_df) > 0:
            svc_f = forecasts_df[forecasts_df["service_id"] == svc_id]
            if len(svc_f) > 0:
                for model_name, m_grp in svc_f.groupby("model_name"):
                    # Align forecasts to origins on this series
                    by_origin = {
                        pd.Timestamp(o): o_grp.sort_values("lead_steps")
                        for o, o_grp in m_grp.groupby("origin_timestamp")
                    }
                    for q_col, label in (("q50", f"pred_p50_{model_name}"), ("q90", f"pred_p90_{model_name}")):
                        win_list: list[list[float]] = []
                        last_win = [float(scaled_demand[0])]
                        for t in range(n):
                            ts = pd.Timestamp(grp_s["timestamp"].iloc[t])
                            if ts in by_origin:
                                sub = by_origin[ts]
                                vals = sub[sub["lead_steps"] <= lookahead_steps][q_col].to_numpy(dtype=float)
                                if len(vals) > 0:
                                    last_win = list(vals * scale_factor)
                            win_list.append(last_win)
                        system_outputs[label] = _simulate_policy_trace(
                            scaled_demand, win_list, policy_cfg, pod_startup_steps, step_minutes
                        )

        for sys_name, out in system_outputs.items():
            m = compute_control_metrics(
                scaled_demand,
                out["ready"],
                out["desired"],
                policy_cfg.capacity_rps_per_pod,
                step_minutes,
            )
            rows.append({"service_id": svc_id, "workload_class": w_class, "system": sys_name, **m})

    # Synthetic stress scenarios (HPA vs Oracle vs Static)
    for stress_name, stress_demand in build_synthetic_stress_scenarios(
        policy_cfg.capacity_rps_per_pod, r_target_peak=r_target_peak
    ).items():
        _, hpa_s = _tune_hpa_grid(
            stress_demand,
            policy_cfg.capacity_rps_per_pod,
            policy_cfg.r_min,
            policy_cfg.r_max,
            pod_startup_steps,
            step_minutes,
        )
        oracle_w = [
            list(stress_demand[t : min(len(stress_demand), t + lookahead_steps + 1)])
            for t in range(len(stress_demand))
        ]
        oracle_s = _simulate_policy_trace(
            stress_demand, oracle_w, policy_cfg, pod_startup_steps, step_minutes
        )
        for sys_name, out in (("tuned_hpa", hpa_s), ("oracle", oracle_s)):
            m = compute_control_metrics(
                stress_demand,
                out["ready"],
                out["desired"],
                policy_cfg.capacity_rps_per_pod,
                step_minutes,
            )
            rows.append(
                {"service_id": stress_name, "workload_class": "Synthetic", "system": sys_name, **m}
            )

    return pd.DataFrame(rows)
