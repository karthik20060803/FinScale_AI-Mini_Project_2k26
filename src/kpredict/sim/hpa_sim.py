"""Kubernetes HPA algorithm simulator (formula, tolerance, stabilization windows, grid tuning)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HPAConfig:
    target_utilization: float = 0.60
    tolerance: float = 0.10
    scale_down_stabilization_steps: int = 2
    scale_up_stabilization_steps: int = 0
    r_min: int = 1
    r_max: int = 20


def simulate_hpa_trace(
    demand_rps: np.ndarray,
    capacity_rps_per_pod: float,
    cfg: HPAConfig,
    pod_startup_steps: int = 1,
) -> dict[str, np.ndarray]:
    """Simulate Kubernetes HPA over a 5-min demand trace.

    HPA formula: desired = ceil(current_ready * (current_utilization / target_utilization))
    where current_utilization = demand_rps[t] / (current_ready * capacity_rps_per_pod).
    """
    n = len(demand_rps)
    desired_arr = np.zeros(n, dtype=int)
    ready_arr = np.zeros(n, dtype=int)

    ready = max(cfg.r_min, math.ceil(demand_rps[0] / (capacity_rps_per_pod * cfg.target_utilization)))
    ready = max(cfg.r_min, min(cfg.r_max, ready))
    target_replicas = ready

    # Pending scale-ups become ready after pod_startup_steps
    pending_ready: deque[tuple[int, int]] = deque()
    rec_history: deque[int] = deque(maxlen=max(1, cfg.scale_down_stabilization_steps + 1))
    up_history: deque[int] = deque(maxlen=max(1, cfg.scale_up_stabilization_steps + 1))

    for t in range(n):
        while pending_ready and pending_ready[0][0] <= t:
            _, new_ready = pending_ready.popleft()
            ready = new_ready

        ready_arr[t] = ready
        util = float(demand_rps[t]) / max(1e-9, ready * capacity_rps_per_pod)
        ratio = util / cfg.target_utilization

        if abs(ratio - 1.0) <= cfg.tolerance:
            raw_desired = ready
        else:
            raw_desired = math.ceil(ready * ratio)
        raw_desired = max(cfg.r_min, min(cfg.r_max, raw_desired))
        rec_history.append(raw_desired)
        up_history.append(raw_desired)

        next_target = target_replicas
        if raw_desired > target_replicas:
            # Scale up using min over up stabilization window (0 steps = immediate)
            stabilized_up = min(up_history) if cfg.scale_up_stabilization_steps > 0 else raw_desired
            if stabilized_up > target_replicas:
                next_target = stabilized_up
        elif raw_desired < target_replicas:
            # Scale down using max over down stabilization window
            stabilized_down = max(rec_history)
            if stabilized_down < target_replicas:
                next_target = stabilized_down

        if next_target > ready:
            pending_ready.append((t + max(0, pod_startup_steps), next_target))
        elif next_target < ready:
            # Scale-down terminates pods promptly
            pending_ready.clear()
            ready = next_target

        target_replicas = next_target
        desired_arr[t] = target_replicas

    return {"desired": desired_arr, "ready": ready_arr}
