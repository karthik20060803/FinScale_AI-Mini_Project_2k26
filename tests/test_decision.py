"""Unit and property tests for the pure-Python decision engine."""

import math

from kpredict.decision.policy import PolicyConfig, PolicyState, decide_replicas


def test_hand_calculated_replica_sizing():
    cfg = PolicyConfig(capacity_rps_per_pod=25.0, margin=0.20, r_min=1, r_max=20, dry_run=False)
    state = PolicyState(current_replicas=1)
    # peak=50 -> ceil(50 * 1.2 / 25) = ceil(2.4) = 3
    dec, next_state = decide_replicas([30.0, 50.0, 40.0], 10.0, 1000.0, state, cfg)
    assert dec.desired_replicas == 3
    assert dec.applied_replicas == 3
    assert dec.status == "applied"
    assert next_state.current_replicas == 3


def test_stale_forecast_and_invalid_capacity_hold_replicas():
    cfg = PolicyConfig(capacity_rps_per_pod=25.0, max_forecast_age_seconds=900, dry_run=False)
    state = PolicyState(current_replicas=4)
    dec_stale, _ = decide_replicas([100.0], 901.0, 1000.0, state, cfg)
    assert dec_stale.status == "held"
    assert dec_stale.reason_code == "STALE_FORECAST"
    assert dec_stale.applied_replicas == 4

    bad_cfg = PolicyConfig(capacity_rps_per_pod=0.0, dry_run=False)
    dec_bad, _ = decide_replicas([100.0], 10.0, 1000.0, state, bad_cfg)
    assert dec_bad.status == "blocked"
    assert dec_bad.reason_code == "INVALID_CAPACITY"
    assert dec_bad.applied_replicas == 4


def test_bounds_monotonicity_and_never_zero():
    cfg = PolicyConfig(capacity_rps_per_pod=20.0, margin=0.2, r_min=1, r_max=8, dry_run=False)
    prev_desired = 0
    for q in (0.0, 1.0, 20.0, 60.0, 120.0, 500.0):
        dec, _ = decide_replicas([q], 0.0, 1000.0, PolicyState(current_replicas=1), cfg)
        assert cfg.r_min <= dec.desired_replicas <= cfg.r_max
        assert dec.applied_replicas >= 1
        assert dec.desired_replicas >= prev_desired
        prev_desired = dec.desired_replicas


def test_cooldown_and_scale_down_hysteresis():
    cfg = PolicyConfig(
        capacity_rps_per_pod=25.0,
        margin=0.0,
        cooldown_seconds=300,
        scale_down_hysteresis=2,
        max_scale_down_step=2,
        dry_run=False,
    )
    state = PolicyState(current_replicas=6, last_scale_ts=1000.0)
    # Within cooldown -> hold
    dec1, state = decide_replicas([25.0], 0.0, 1100.0, state, cfg)
    assert dec1.reason_code == "COOLDOWN"
    assert dec1.applied_replicas == 6

    # After cooldown, first low reading -> hysteresis hold
    dec2, state = decide_replicas([25.0], 0.0, 1400.0, state, cfg)
    assert dec2.reason_code == "HYSTERESIS"
    assert dec2.applied_replicas == 6

    # Second consecutive low reading -> scale down capped at max_scale_down_step=2 (6 -> 4)
    dec3, state = decide_replicas([25.0], 0.0, 1700.0, state, cfg)
    assert dec3.status == "applied"
    assert dec3.applied_replicas == 4
    assert math.isclose(state.last_scale_ts or 0.0, 1700.0)
