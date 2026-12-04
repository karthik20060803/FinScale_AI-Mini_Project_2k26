"""Control-plane evaluation metrics: under-provisioning, cost proxy, delay, reversals."""

from __future__ import annotations

import numpy as np


def compute_control_metrics(
    demand_rps: np.ndarray,
    ready_replicas: np.ndarray,
    desired_replicas: np.ndarray,
    capacity_rps_per_pod: float,
    step_minutes: int = 5,
) -> dict[str, float]:
    """Compute end-to-end scaling quality metrics for a simulated or replayed trace."""
    provided_rps = ready_replicas.astype(float) * capacity_rps_per_pod
    under_mask = demand_rps > provided_rps + 1e-6

    under_minutes = float(np.sum(under_mask) * step_minutes)
    over_cap = float(np.mean(np.maximum(0.0, provided_rps - demand_rps)))
    replica_minutes = float(np.sum(ready_replicas) * step_minutes)

    # Scale-up delay: consecutive under-provisioned steps at onset of under-provisioning
    max_streak = 0
    cur_streak = 0
    for is_under in under_mask:
        if is_under:
            cur_streak += 1
            max_streak = max(max_streak, cur_streak)
        else:
            cur_streak = 0
    scale_up_delay_minutes = float(max_streak * step_minutes)

    diffs = np.diff(desired_replicas)
    nonzero_diffs = diffs[diffs != 0]
    scaling_events = int(len(nonzero_diffs))
    # Reversal = direction flip between consecutive scaling actions (up -> down or down -> up)
    reversals = 0
    if len(nonzero_diffs) >= 2:
        signs = np.sign(nonzero_diffs)
        reversals = int(np.sum(signs[1:] != signs[:-1]))

    return {
        "under_provisioned_minutes": round(under_minutes, 2),
        "over_provisioned_capacity_rps": round(over_cap, 3),
        "replica_minutes": round(replica_minutes, 2),
        "max_scale_up_delay_minutes": round(scale_up_delay_minutes, 2),
        "scaling_events": scaling_events,
        "scaling_reversals": reversals,
    }
