"""Controller tests (TC-01 to TC-08): dry-run, apply, HPA coexistence, rollout hold, JSONL log."""

import json
import time

import pandas as pd

from kpredict.controller import operator as op


def test_controller_dry_run_vs_apply_and_hpa_coexistence(tmp_path, monkeypatch):
    log_file = tmp_path / "decisions.jsonl"
    monkeypatch.setattr(op, "DECISION_LOG_PATH", log_file)
    op._POLICY_STATES.clear()

    now = time.time()
    forecast_file = tmp_path / "forecasts.parquet"
    pd.DataFrame(
        {
            "run_id": ["r1", "r1"],
            "forecast_id": ["f1", "f1"],
            "service_id": ["demo-app", "demo-app"],
            "model_name": ["tft", "tft"],
            "origin_timestamp": [pd.Timestamp.fromtimestamp(now - 60, tz="UTC")] * 2,
            "target_timestamp": [
                pd.Timestamp.fromtimestamp(now + 300, tz="UTC"),
                pd.Timestamp.fromtimestamp(now + 600, tz="UTC"),
            ],
            "horizon_minutes": [60, 60],
            "lead_steps": [1, 2],
            "q10": [40.0, 40.0],
            "q50": [60.0, 60.0],
            "q90": [100.0, 100.0],
            "actual": [0.0, 0.0],
        }
    ).to_parquet(forecast_file, index=False)

    base_spec = {
        "targetRef": {"name": "demo-app"},
        "serviceId": "demo-app",
        "forecastSource": str(forecast_file),
        "capacityRpsPerPod": 25.0,
        "margin": 0.20,
        "quantile": "q90",
        "dryRun": True,
    }

    # Dry-run defaults to keeping current replicas (applied_replicas == current_replicas)
    dec_dry = op.evaluate_policy_step("default/p1", base_spec, current_replicas=1, now_epoch=now)
    assert dec_dry.dry_run is True
    assert dec_dry.status == "dry_run"
    assert dec_dry.desired_replicas == 5
    assert dec_dry.applied_replicas == 1

    # Active HPA blocks active scaling (coexistence rule K-6)
    active_spec = {**base_spec, "dryRun": False}
    dec_hpa = op.evaluate_policy_step(
        "default/p2", active_spec, current_replicas=1, hpa_active=True, now_epoch=now
    )
    assert dec_hpa.status == "blocked"
    assert dec_hpa.reason_code == "HPA_ACTIVE"

    # Mid-rollout holds scaling
    dec_roll = op.evaluate_policy_step(
        "default/p3", active_spec, current_replicas=1, mid_rollout=True, now_epoch=now
    )
    assert dec_roll.status == "held"
    assert dec_roll.reason_code == "MID_ROLLOUT"

    # Apply mode patches to desired=5
    dec_apply = op.evaluate_policy_step(
        "default/p4", active_spec, current_replicas=1, hpa_active=False, now_epoch=now
    )
    assert dec_apply.status == "applied"
    assert dec_apply.applied_replicas == 5

    # Verify JSONL decision logs were written
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4
    assert json.loads(lines[-1])["applied_replicas"] == 5
