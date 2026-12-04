"""Pure, I/O-free forecast-to-replica decision engine shared by simulator and K8s controller."""

from __future__ import annotations

import math
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class PolicyConfig:
    policy_version: str = "v1.0"
    capacity_rps_per_pod: float = 25.0
    margin: float = 0.20
    quantile: str = "q90"  # "q50" or "q90"
    r_min: int = 1
    r_max: int = 20
    pod_startup_seconds: int = 30
    control_interval_seconds: int = 300
    cooldown_seconds: int = 300
    min_change_replicas: int = 1
    scale_down_hysteresis: int = 2
    max_scale_down_step: int = 2
    max_forecast_age_seconds: int = 900
    dry_run: bool = True


@dataclass
class PolicyState:
    current_replicas: int = 1
    last_scale_ts: float | None = None  # epoch seconds
    scale_down_streak: int = 0


@dataclass(frozen=True)
class ScalingDecision:
    decision_id: str
    forecast_id: str
    ts: str
    current_replicas: int
    desired_replicas: int
    applied_replicas: int
    status: str        # applied | dry_run | blocked | held
    reason_code: str   # STALE_FORECAST | INVALID_CAPACITY | CLIPPED_MAX | COOLDOWN | HYSTERESIS | MIN_CHANGE | OK
    policy_version: str
    dry_run: bool
    capacity_rps: float
    margin: float
    quantile_used: str

    def to_dict(self) -> dict:
        return asdict(self)


def lookahead_window_seconds(cfg: PolicyConfig) -> int:
    """Look-ahead window must cover pod startup + one control interval (PRD P-2)."""
    return cfg.pod_startup_seconds + cfg.control_interval_seconds


def decide_replicas(
    forecast_values: list[float],
    forecast_age_seconds: float,
    now_epoch: float,
    state: PolicyState,
    cfg: PolicyConfig,
    forecast_id: str = "unknown",
) -> tuple[ScalingDecision, PolicyState]:
    """Compute bounded replica target with freshness, cooldown, and hysteresis guards."""
    ts_iso = datetime.fromtimestamp(now_epoch, tz=timezone.utc).isoformat()
    decision_id = str(uuid.uuid4())
    curr = max(1, int(state.current_replicas))

    def _finish(
        desired: int,
        target: int,
        status: str,
        reason: str,
        new_last_scale: float | None,
        new_streak: int,
    ) -> tuple[ScalingDecision, PolicyState]:
        applied = curr if cfg.dry_run else target
        final_status = "dry_run" if (cfg.dry_run and status == "applied") else status
        dec = ScalingDecision(
            decision_id=decision_id,
            forecast_id=forecast_id,
            ts=ts_iso,
            current_replicas=curr,
            desired_replicas=desired,
            applied_replicas=applied,
            status=final_status,
            reason_code=reason,
            policy_version=cfg.policy_version,
            dry_run=cfg.dry_run,
            capacity_rps=cfg.capacity_rps_per_pod,
            margin=cfg.margin,
            quantile_used=cfg.quantile,
        )
        next_state = PolicyState(
            current_replicas=applied,
            last_scale_ts=state.last_scale_ts if cfg.dry_run else new_last_scale,
            scale_down_streak=0 if cfg.dry_run else new_streak,
        )
        return dec, next_state

    # Guard 1: Invalid capacity -> hold current replicas
    if not math.isfinite(cfg.capacity_rps_per_pod) or cfg.capacity_rps_per_pod <= 0.0:
        return _finish(curr, curr, "blocked", "INVALID_CAPACITY", state.last_scale_ts, 0)

    # Guard 2: Missing or stale forecast -> hold current replicas (never scale to 0)
    if (
        not forecast_values
        or forecast_age_seconds < 0
        or forecast_age_seconds > cfg.max_forecast_age_seconds
    ):
        return _finish(curr, curr, "held", "STALE_FORECAST", state.last_scale_ts, 0)

    clean_vals = [float(v) for v in forecast_values if math.isfinite(v) and v >= 0.0]
    if not clean_vals:
        return _finish(curr, curr, "held", "STALE_FORECAST", state.last_scale_ts, 0)

    # Core sizing formula: required = ceil(d * (1 + m) / c), clipped to [r_min, r_max]
    d_peak = max(clean_vals)
    raw_required = math.ceil((d_peak * (1.0 + cfg.margin)) / cfg.capacity_rps_per_pod)
    r_min = max(1, cfg.r_min)  # never scale to 0
    r_max = max(r_min, cfg.r_max)
    desired = max(r_min, min(r_max, raw_required))
    clipped_max = raw_required > r_max

    if desired == curr:
        return _finish(desired, curr, "held", "OK", state.last_scale_ts, 0)

    # Guard 3: Minimum change threshold
    if abs(desired - curr) < cfg.min_change_replicas:
        return _finish(desired, curr, "held", "MIN_CHANGE", state.last_scale_ts, 0)

    # Guard 4: Cooldown check
    if (
        state.last_scale_ts is not None
        and (now_epoch - state.last_scale_ts) < cfg.cooldown_seconds
    ):
        return _finish(desired, curr, "held", "COOLDOWN", state.last_scale_ts, state.scale_down_streak)

    # Scale-up path: act immediately to prevent under-provisioning
    if desired > curr:
        reason = "CLIPPED_MAX" if clipped_max else "OK"
        return _finish(desired, desired, "applied", reason, now_epoch, 0)

    # Scale-down path: require N consecutive cycles (hysteresis) and cap step size
    next_streak = state.scale_down_streak + 1
    if next_streak < cfg.scale_down_hysteresis:
        return _finish(desired, curr, "held", "HYSTERESIS", state.last_scale_ts, next_streak)

    stepped_target = max(desired, curr - max(1, cfg.max_scale_down_step))
    return _finish(desired, stepped_target, "applied", "OK", now_epoch, 0)
