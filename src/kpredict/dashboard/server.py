"""Local FastAPI web dashboard serving live K8s status, decisions, and experiment results."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from kpredict.controller.operator import append_decision_jsonl
from kpredict.dashboard.upload_analyzer import analyze_uploaded_dataset, build_sample_upload_csv
from kpredict.data.schema import DataValidationError
from kpredict.decision.policy import PolicyConfig, PolicyState, ScalingDecision, decide_replicas

STATIC_DIR = Path(__file__).parent
app = FastAPI(title="FINAI | Predictive Kubernetes Autoscaling", version="0.1.0")


class DryRunRequest(BaseModel):
    service_id: str | None = None
    model_name: str = "lightgbm"
    current_replicas: int = 1
    simulate_fresh_forecast: bool = True
    capacity_rps: float | None = None
    margin: float | None = None
    quantile: str | None = None


class AutoscaleRequest(BaseModel):
    service_id: str | None = None
    model_name: str = "lightgbm"
    capacity_rps: float | None = None
    margin: float | None = None
    quantile: str | None = None
    target_replicas: int | None = None
    r_max: int | None = None


class UploadDatasetRequest(BaseModel):
    filename: str = "uploaded.csv"
    csv_text: str
    capacity_rps: float = 70.0
    margin: float = 0.20
    quantile: str = "q90"
    r_min: int = 1
    r_max: int | None = None


def _project_root() -> Path:
    return Path.cwd()


def _safe_read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return pd.read_csv(path).fillna(0).to_dict(orient="records")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    html_path = STATIC_DIR / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.get("/finscale-mark.svg")
@app.get("/favicon.ico")
def finscale_logo_svg() -> Response:
    svg_path = STATIC_DIR / "finscale-mark.svg"
    if not svg_path.exists():
        raise HTTPException(status_code=404, detail="Logo not found")
    return Response(content=svg_path.read_text(encoding="utf-8"), media_type="image/svg+xml")


@app.get("/api/overview")
def api_overview() -> dict[str, Any]:
    root = _project_root()
    manifest = _safe_read_json(root / "data/processed/DatasetManifest.json")
    policy_path = root / "configs/policy.yaml"
    policy = yaml.safe_load(policy_path.read_text(encoding="utf-8")) if policy_path.exists() else {}
    return {
        "manifest": manifest,
        "policy": policy,
        "forecast_leaderboard": _safe_read_csv(root / "reports/tables/forecast_leaderboard.csv"),
        "forecast_by_class": _safe_read_csv(root / "reports/tables/forecast_by_class.csv"),
        "control_summary": _safe_read_csv(root / "reports/tables/control_summary.csv"),
    }


@app.get("/api/decisions")
def api_decisions(
    limit: int = Query(default=50, ge=1, le=500),
    hide_stale: bool = Query(default=False),
) -> dict[str, Any]:
    log_path = _project_root() / "reports/controller_decisions.jsonl"
    if not log_path.exists():
        return {"decisions": [], "total": 0}
    lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    parsed = []
    only_fresh = hide_stale is True
    for ln in lines:
        try:
            item = json.loads(ln)
            if only_fresh and item.get("reason_code") == "STALE_FORECAST":
                continue
            parsed.append(item)
        except json.JSONDecodeError:
            continue
    total = len(parsed)
    parsed = parsed[-limit:]
    parsed.reverse()
    return {"decisions": parsed, "total": total}


def _build_policy_config(
    root: Path,
    capacity_rps: float | None,
    margin: float | None,
    quantile: str | None,
    dry_run: bool,
    r_max_cap: int | None = None,
    hysteresis_override: int | None = None,
) -> PolicyConfig:
    policy_path = root / "configs/policy.yaml"
    policy_raw = yaml.safe_load(policy_path.read_text(encoding="utf-8")) if policy_path.exists() else {}
    overrides: dict[str, Any] = {"dry_run": dry_run}
    if capacity_rps is not None and capacity_rps > 0:
        overrides["capacity_rps_per_pod"] = float(capacity_rps)
    if margin is not None and margin >= 0:
        overrides["margin"] = float(margin)
    if quantile in ("q50", "q90"):
        overrides["quantile"] = quantile
    if r_max_cap is not None:
        overrides["r_max"] = int(r_max_cap)
    if hysteresis_override is not None:
        overrides["scale_down_hysteresis"] = hysteresis_override
    return PolicyConfig(**{**policy_raw, **overrides})


def _load_rescaled_forecast_window(
    f_path: Path,
    service_id: str | None,
    model_name: str,
    cfg: PolicyConfig,
    simulate_fresh: bool,
    now: float,
) -> tuple[list[float], float, str]:
    if not f_path.exists():
        return [], float("inf"), "missing"
    df = pd.read_parquet(f_path)
    svc_id = service_id or str(df["service_id"].iloc[0])
    sub = df[(df["service_id"] == svc_id) & (df["model_name"] == model_name)]
    if len(sub) == 0:
        sub = df[df["service_id"] == svc_id]
    if len(sub) == 0:
        return [], float("inf"), "missing"

    latest_origin = pd.to_datetime(sub["origin_timestamp"], utc=True).max()
    win = sub[pd.to_datetime(sub["origin_timestamp"], utc=True) == latest_origin].sort_values(
        "lead_steps"
    )
    raw_vals = win[cfg.quantile].astype(float).tolist()
    p99 = float(sub[cfg.quantile].quantile(0.99))
    if p99 > cfg.r_max * cfg.capacity_rps_per_pod:
        # Scale huge cloud-scale Alibaba QPS into realistic 1..20 pod cluster demo range
        demo_target_pods = min(cfg.r_max, 12)
        scale = (demo_target_pods * cfg.capacity_rps_per_pod * 0.85) / max(p99, 1e-6)
        vals = [round(v * scale, 2) for v in raw_vals]
    else:
        vals = raw_vals
    age_secs = 5.0 if simulate_fresh else max(0.0, now - latest_origin.timestamp())
    return vals, age_secs, str(win["forecast_id"].iloc[0])


@app.post("/api/evaluate-dry-run")
def api_evaluate_dry_run(req: DryRunRequest) -> dict[str, Any]:
    """Run the pure decision engine in dry-run mode and log the decision."""
    root = _project_root()
    cfg = _build_policy_config(root, req.capacity_rps, req.margin, req.quantile, dry_run=True)
    now = time.time()
    vals, age_secs, f_id = _load_rescaled_forecast_window(
        root / "data/processed/forecasts.parquet",
        req.service_id,
        req.model_name,
        cfg,
        req.simulate_fresh_forecast,
        now,
    )
    dec, _ = decide_replicas(
        forecast_values=vals,
        forecast_age_seconds=age_secs,
        now_epoch=now,
        state=PolicyState(current_replicas=req.current_replicas),
        cfg=cfg,
        forecast_id=f_id,
    )
    append_decision_jsonl(dec, root / "reports/controller_decisions.jsonl")
    return {"decision": dec.to_dict(), "forecast_window_rps": vals}


@app.post("/api/autoscale")
def api_autoscale(req: AutoscaleRequest) -> dict[str, Any]:
    """Compute bounded target replicas and actively scale demo-app in Kubernetes."""
    root = _project_root()
    ok_dep, dep_raw = _run_kubectl(["get", "deployment", "demo-app", "-o", "json"])
    if not ok_dep:
        raise HTTPException(status_code=503, detail=f"Kubernetes cluster unreachable: {dep_raw}")

    dep = json.loads(dep_raw)
    curr = max(1, int(dep.get("spec", {}).get("replicas", 1)))
    cfg = _build_policy_config(
        root,
        req.capacity_rps,
        req.margin,
        req.quantile,
        dry_run=False,
        r_max_cap=req.r_max,
        hysteresis_override=1,
    )
    now = time.time()

    ok_hpa, hpa_raw = _run_kubectl(["get", "hpa", "-o", "json"])
    if ok_hpa:
        for item in json.loads(hpa_raw).get("items", []):
            if item.get("spec", {}).get("scaleTargetRef", {}).get("name") == "demo-app":
                raise HTTPException(
                    status_code=409,
                    detail="Blocked: Kubernetes HPA already targets demo-app. Delete HPA first.",
                )

    vals: list[float] = []
    if req.target_replicas is not None:
        target = max(cfg.r_min, min(cfg.r_max, int(req.target_replicas)))
        dec = ScalingDecision(
            decision_id=f"manual-{int(now)}",
            forecast_id="uploaded-or-manual",
            ts=pd.Timestamp.fromtimestamp(now, tz="UTC").isoformat(),
            current_replicas=curr,
            desired_replicas=target,
            applied_replicas=target,
            status="applied",
            reason_code="RESET_BASELINE" if target == 1 else "USER_APPLIED",
            policy_version=cfg.policy_version,
            dry_run=False,
            capacity_rps=cfg.capacity_rps_per_pod,
            margin=cfg.margin,
            quantile_used=cfg.quantile,
        )
    else:
        vals, age_secs, f_id = _load_rescaled_forecast_window(
            root / "data/processed/forecasts.parquet",
            req.service_id,
            req.model_name,
            cfg,
            simulate_fresh=True,
            now=now,
        )
        dec, _ = decide_replicas(
            forecast_values=vals,
            forecast_age_seconds=age_secs,
            now_epoch=now,
            state=PolicyState(current_replicas=curr),
            cfg=cfg,
            forecast_id=f_id,
        )
        target = dec.applied_replicas

    ok_scale, scale_msg = _run_kubectl(["scale", "deployment/demo-app", f"--replicas={target}"])
    if not ok_scale:
        raise HTTPException(status_code=500, detail=f"kubectl scale failed: {scale_msg}")

    append_decision_jsonl(dec, root / "reports/controller_decisions.jsonl")
    return {
        "ok": True,
        "previous_replicas": curr,
        "applied_replicas": target,
        "decision": dec.to_dict(),
        "forecast_window_rps": vals,
    }


@app.post("/api/ping-demo")
def api_ping_demo() -> dict[str, Any]:
    """Send a single live test request to demo-app (/work) and report latency."""
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/work", timeout=3) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {"ok": True, "latency_ms": latency_ms, "response": body}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@app.get("/api/services")
def api_services() -> dict[str, Any]:
    audit_path = _project_root() / "data/processed/audit.parquet"
    if not audit_path.exists():
        return {"services": []}
    df = pd.read_parquet(audit_path)
    # Return top 60 services across classes (Bursty/Variable/Intermittent/Stable)
    top = df.sort_values(["workload_class", "peak_to_median"], ascending=[True, False]).head(60)
    return {"services": top[["service_id", "workload_class", "mean_qps", "cv", "peak_to_median"]].to_dict(orient="records")}


@app.get("/api/forecast-series")
def api_forecast_series(
    service_id: str | None = None,
    model_name: str = "lightgbm",
) -> dict[str, Any]:
    f_path = _project_root() / "data/processed/forecasts.parquet"
    if not f_path.exists():
        return {"points": [], "models": [], "service_id": service_id}
    df = pd.read_parquet(f_path)
    models = sorted(df["model_name"].unique().tolist())
    if not service_id:
        service_id = str(df["service_id"].iloc[0])
    sub = df[(df["service_id"] == service_id) & (df["model_name"] == model_name)].copy()
    if len(sub) == 0:
        return {"points": [], "models": models, "service_id": service_id}
    # Take the latest origin window so horizon steps are monotonic
    latest_origin = sub["origin_timestamp"].max()
    win = sub[sub["origin_timestamp"] == latest_origin].sort_values("lead_steps")
    points = [
        {
            "lead_steps": int(r["lead_steps"]),
            "target_timestamp": str(r["target_timestamp"]),
            "q10": round(float(r["q10"]), 2),
            "q50": round(float(r["q50"]), 2),
            "q90": round(float(r["q90"]), 2),
            "actual": round(float(r["actual"]), 2),
        }
        for _, r in win.iterrows()
    ]
    return {
        "service_id": service_id,
        "model_name": model_name,
        "origin_timestamp": str(latest_origin),
        "models": models,
        "points": points,
    }


def _run_kubectl(args: list[str]) -> tuple[bool, str]:
    try:
        res = subprocess.run(
            ["kubectl", *args],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        return res.returncode == 0, res.stdout.strip() or res.stderr.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)


@app.get("/api/k8s")
def api_k8s() -> dict[str, Any]:
    ok_dep, dep_raw = _run_kubectl(["get", "deployment", "demo-app", "-o", "json"])
    if not ok_dep:
        return {"connected": False, "error": dep_raw, "pods": [], "policy": None}

    dep = json.loads(dep_raw)
    ok_pods, pods_raw = _run_kubectl(["get", "pods", "-l", "app=demo-app", "-o", "json"])
    pods = []
    if ok_pods:
        for p in json.loads(pods_raw).get("items", []):
            pods.append(
                {
                    "name": p["metadata"]["name"],
                    "phase": p["status"].get("phase", "Unknown"),
                    "ready": all(
                        cs.get("ready", False) for cs in p["status"].get("containerStatuses", [])
                    ),
                }
            )

    ok_psp, psp_raw = _run_kubectl(["get", "psp", "demo-app-policy", "-o", "json"])
    psp_spec = json.loads(psp_raw).get("spec") if ok_psp else None

    ok_top, top_raw = _run_kubectl(["top", "pods", "-l", "app=demo-app", "--no-headers"])
    metrics = []
    if ok_top and top_raw:
        for line in top_raw.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                metrics.append({"pod": parts[0], "cpu": parts[1], "memory": parts[2]})

    return {
        "connected": True,
        "deployment": {
            "name": dep["metadata"]["name"],
            "desired_replicas": dep["spec"].get("replicas", 0),
            "ready_replicas": dep["status"].get("readyReplicas", 0),
            "available_replicas": dep["status"].get("availableReplicas", 0),
        },
        "pods": pods,
        "metrics": metrics,
        "policy": psp_spec,
    }


@app.post("/api/upload-dataset")
def api_upload_dataset(req: UploadDatasetRequest) -> dict[str, Any]:
    """Ingest uploaded traffic CSV, forecast +5m..+15m RPS, and compute pod requirements."""
    try:
        return analyze_uploaded_dataset(
            csv_text=req.csv_text,
            filename=req.filename,
            capacity_rps_per_pod=req.capacity_rps,
            margin=req.margin,
            quantile=req.quantile,
            r_min=req.r_min,
            r_max=req.r_max,
        )
    except (DataValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/sample-upload-csv")
def api_sample_upload_csv() -> PlainTextResponse:
    """Download a realistic multi-service sample CSV for testing the Upload Dataset tab."""
    return PlainTextResponse(
        build_sample_upload_csv(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="sample_traffic.csv"'},
    )


def mount_figures(target_app: FastAPI) -> None:
    figs = _project_root() / "reports/figures"
    if figs.exists():
        target_app.mount("/figures", StaticFiles(directory=str(figs)), name="figures")


mount_figures(app)
