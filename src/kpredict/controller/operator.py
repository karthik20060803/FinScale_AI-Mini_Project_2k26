"""kopf Kubernetes operator for PredictiveScalingPolicy (dry-run default, least-privilege)."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd

from kpredict.decision.policy import (
    PolicyConfig,
    PolicyState,
    ScalingDecision,
    decide_replicas,
    lookahead_window_seconds,
)

logger = logging.getLogger("kpredict.controller")

# In-memory per-policy state (single-replica prototype; leader election off)
_POLICY_STATES: dict[str, PolicyState] = {}
DECISION_LOG_PATH = Path(os.getenv("KPREDICT_DECISION_LOG", "reports/controller_decisions.jsonl"))


def _init_prometheus_metrics() -> dict[str, Any]:
    try:
        from prometheus_client import Counter, Gauge, start_http_server
    except ImportError:
        return {}
    port = int(os.getenv("KPREDICT_METRICS_PORT", "9108"))
    try:
        start_http_server(port)
    except OSError:
        pass
    return {
        "decisions_total": Counter(
            "kpredict_decisions_total", "Total scaling decisions", ["policy", "status", "reason"]
        ),
        "blocked_total": Counter(
            "kpredict_blocked_total", "Total blocked/held scaling decisions", ["policy", "reason"]
        ),
        "forecast_age_seconds": Gauge(
            "kpredict_forecast_age_seconds", "Age of latest forecast in seconds", ["policy"]
        ),
    }


_METRICS = _init_prometheus_metrics()


def load_latest_forecast(
    forecast_path: str | Path,
    service_id: str,
    quantile_col: str,
    lookahead_secs: int,
    now_epoch: float,
) -> tuple[list[float], float, str]:
    """Read latest forecast window for service_id from Parquet/JSON and compute forecast age."""
    path = Path(forecast_path)
    if not path.exists():
        return [], float("inf"), "missing"

    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_json(path)

    svc_df = df[df["service_id"] == service_id].copy()
    if len(svc_df) == 0:
        return [], float("inf"), "missing"

    svc_df["origin_timestamp"] = pd.to_datetime(svc_df["origin_timestamp"], utc=True)
    latest_origin = svc_df["origin_timestamp"].max()
    window_df = svc_df[svc_df["origin_timestamp"] == latest_origin].sort_values("lead_steps")
    max_steps = max(1, (lookahead_secs + 299) // 300)
    window_df = window_df[window_df["lead_steps"] <= max_steps]

    if len(window_df) == 0 or quantile_col not in window_df.columns:
        return [], float("inf"), "missing"

    age_secs = max(0.0, now_epoch - latest_origin.timestamp())
    f_id = str(window_df["forecast_id"].iloc[0])
    return window_df[quantile_col].astype(float).tolist(), age_secs, f_id


def append_decision_jsonl(decision: ScalingDecision, log_path: Path | None = None) -> None:
    """Persist structured JSONL decision log (PRD Section 8.2)."""
    target = log_path or DECISION_LOG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(decision.to_dict()) + "\n")


def policy_config_from_spec(spec: dict[str, Any]) -> PolicyConfig:
    """Build PolicyConfig from PredictiveScalingPolicy CRD spec."""
    return PolicyConfig(
        policy_version=str(spec.get("policyVersion", "v1.0")),
        capacity_rps_per_pod=float(spec.get("capacityRpsPerPod", 25.0)),
        margin=float(spec.get("margin", 0.20)),
        quantile=str(spec.get("quantile", "q90")),
        r_min=int(spec.get("rMin", 1)),
        r_max=int(spec.get("rMax", 20)),
        pod_startup_seconds=int(spec.get("podStartupSeconds", 30)),
        control_interval_seconds=int(spec.get("intervalMinutes", 5)) * 60,
        cooldown_seconds=int(spec.get("cooldownSeconds", 300)),
        min_change_replicas=int(spec.get("minChangeReplicas", 1)),
        scale_down_hysteresis=int(spec.get("scaleDownHysteresis", 2)),
        max_scale_down_step=int(spec.get("maxScaleDownStep", 2)),
        max_forecast_age_seconds=int(spec.get("maxForecastAgeSeconds", 900)),
        dry_run=bool(spec.get("dryRun", True)),
    )


def evaluate_policy_step(
    policy_key: str,
    spec: dict[str, Any],
    current_replicas: int,
    hpa_active: bool = False,
    mid_rollout: bool = False,
    now_epoch: float | None = None,
) -> ScalingDecision:
    """Core testable reconcile step (decoupled from Kubernetes client calls)."""
    now = now_epoch if now_epoch is not None else time.time()
    cfg = policy_config_from_spec(spec)
    state = _POLICY_STATES.setdefault(policy_key, PolicyState(current_replicas=current_replicas))
    state.current_replicas = current_replicas

    # Coexistence rule (K-6): refuse active scaling if HPA targets same Deployment
    if hpa_active and not cfg.dry_run:
        dec = ScalingDecision(
            decision_id="hpa-conflict",
            forecast_id="none",
            ts=pd.Timestamp.fromtimestamp(now, tz="UTC").isoformat(),
            current_replicas=current_replicas,
            desired_replicas=current_replicas,
            applied_replicas=current_replicas,
            status="blocked",
            reason_code="HPA_ACTIVE",
            policy_version=cfg.policy_version,
            dry_run=cfg.dry_run,
            capacity_rps=cfg.capacity_rps_per_pod,
            margin=cfg.margin,
            quantile_used=cfg.quantile,
        )
        append_decision_jsonl(dec)
        return dec

    # Do not scale mid-rollout unless policy explicitly permits
    if mid_rollout and not bool(spec.get("allowMidRollout", False)):
        dec = ScalingDecision(
            decision_id="mid-rollout",
            forecast_id="none",
            ts=pd.Timestamp.fromtimestamp(now, tz="UTC").isoformat(),
            current_replicas=current_replicas,
            desired_replicas=current_replicas,
            applied_replicas=current_replicas,
            status="held",
            reason_code="MID_ROLLOUT",
            policy_version=cfg.policy_version,
            dry_run=cfg.dry_run,
            capacity_rps=cfg.capacity_rps_per_pod,
            margin=cfg.margin,
            quantile_used=cfg.quantile,
        )
        append_decision_jsonl(dec)
        return dec

    service_id = str(spec.get("serviceId", spec["targetRef"]["name"]))
    forecast_source = str(spec.get("forecastSource", "data/processed/forecasts.parquet"))
    vals, age_secs, f_id = load_latest_forecast(
        forecast_source, service_id, cfg.quantile, lookahead_window_seconds(cfg), now
    )
    if _METRICS:
        _METRICS["forecast_age_seconds"].labels(policy=policy_key).set(age_secs)

    dec, next_state = decide_replicas(
        forecast_values=vals,
        forecast_age_seconds=age_secs,
        now_epoch=now,
        state=state,
        cfg=cfg,
        forecast_id=f_id,
    )
    _POLICY_STATES[policy_key] = next_state
    append_decision_jsonl(dec)

    if _METRICS:
        _METRICS["decisions_total"].labels(
            policy=policy_key, status=dec.status, reason=dec.reason_code
        ).inc()
        if dec.status in ("blocked", "held"):
            _METRICS["blocked_total"].labels(policy=policy_key, reason=dec.reason_code).inc()

    return dec


# Register kopf timer handler only when kopf is installed
try:
    import kopf
    from kubernetes import client as k8s_client
    from kubernetes import config as k8s_config

    def _apps_api() -> tuple[k8s_client.AppsV1Api, k8s_client.AutoscalingV2Api]:
        try:
            k8s_config.load_incluster_config()
        except k8s_config.ConfigException:
            k8s_config.load_kube_config()
        return k8s_client.AppsV1Api(), k8s_client.AutoscalingV2Api()

    @kopf.timer("kpredict.io", "v1alpha1", "predictivescalingpolicies", interval=30.0)
    def reconcile_policy(spec: dict[str, Any], name: str, namespace: str, **_: Any) -> None:
        apps_api, hpa_api = _apps_api()
        target_name = spec["targetRef"]["name"]
        deploy = apps_api.read_namespaced_deployment(name=target_name, namespace=namespace)
        curr = int(deploy.spec.replicas or 1)
        unavailable = int(deploy.status.unavailable_replicas or 0)

        hpas = hpa_api.list_namespaced_horizontal_pod_autoscaler(namespace=namespace)
        hpa_active = any(
            h.spec.scale_target_ref.name == target_name for h in hpas.items
        )

        dec = evaluate_policy_step(
            policy_key=f"{namespace}/{name}",
            spec=spec,
            current_replicas=curr,
            hpa_active=hpa_active,
            mid_rollout=unavailable > 0,
        )
        logger.info("Decision %s/%s: %s", namespace, name, dec.to_dict())

        if not dec.dry_run and dec.status == "applied" and dec.applied_replicas != curr:
            apps_api.patch_namespaced_deployment_scale(
                name=target_name,
                namespace=namespace,
                body={"spec": {"replicas": dec.applied_replicas}},
            )

except ImportError:
    pass
