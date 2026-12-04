"""Tests for the FINAI FastAPI dashboard endpoints and HTML landing page."""

import pytest
from fastapi import HTTPException

from kpredict.dashboard.server import (
    AutoscaleRequest,
    DryRunRequest,
    UploadDatasetRequest,
    api_autoscale,
    api_decisions,
    api_evaluate_dry_run,
    api_k8s,
    api_overview,
    api_ping_demo,
    api_sample_upload_csv,
    api_upload_dataset,
    index,
)


def test_dashboard_html_renders_finai():
    html = index()
    assert "FINAI" in html
    assert "finscale-mark.svg" in html
    assert "User Planner" in html
    assert "Admin Console" in html
    assert "toggleTheme" in html
    assert "/api/autoscale" in html
    assert "/api/evaluate-dry-run" in html
    assert "/api/ping-demo" in html
    assert "/api/upload-dataset" in html
    assert "/api/sample-upload-csv" in html


def test_dashboard_api_endpoints_work_in_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr("kpredict.dashboard.server._project_root", lambda: tmp_path)
    ov = api_overview()
    assert ov["forecast_leaderboard"] == []
    dec = api_decisions(limit=10)
    assert dec == {"decisions": [], "total": 0}


def test_dashboard_custom_dry_run_override(tmp_path, monkeypatch):
    monkeypatch.setattr("kpredict.dashboard.server._project_root", lambda: tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/policy.yaml").write_text(
        "capacity_rps_per_pod: 70.0\nmargin: 0.2\nquantile: q90\ndry_run: true\n",
        encoding="utf-8",
    )
    res = api_evaluate_dry_run(DryRunRequest(capacity_rps=50.0, margin=0.3))
    assert res["decision"]["capacity_rps"] == 50.0
    assert res["decision"]["margin"] == 0.3
    assert res["decision"]["dry_run"] is True


def test_dashboard_k8s_and_ping_handle_offline_gracefully(monkeypatch):
    monkeypatch.setattr(
        "kpredict.dashboard.server._run_kubectl", lambda args: (False, "kubectl not available")
    )
    res = api_k8s()
    assert res["connected"] is False
    assert res["pods"] == []

    monkeypatch.setattr(
        "kpredict.dashboard.server.urllib.request.urlopen",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("connection refused")),
    )
    ping = api_ping_demo()
    assert ping["ok"] is False


def test_upload_sample_csv_forecasts_and_sizes_pods():
    sample_resp = api_sample_upload_csv()
    csv_text = sample_resp.body.decode("utf-8")
    res = api_upload_dataset(
        UploadDatasetRequest(
            filename="sample_traffic.csv",
            csv_text=csv_text,
            capacity_rps=70.0,
            margin=0.20,
            quantile="q90",
        )
    )
    assert res["summary"]["services_analyzed"] == 3
    assert res["summary"]["model_used"] == "lightgbm"
    assert res["summary"]["total_recommended_pods"] >= 3
    by_svc = {s["service_id"]: s for s in res["services"]}
    assert set(by_svc) == {"auth-service", "checkout-api", "search-api"}
    assert len(by_svc["checkout-api"]["forecast_points"]) == 3
    assert by_svc["checkout-api"]["recommended_pods"] >= by_svc["auth-service"]["recommended_pods"]


def test_upload_short_two_column_csv_and_capacity_sensitivity():
    csv_text = "\n".join(
        [
            "time,rps",
            "2026-12-04T10:00:00Z,100",
            "2026-12-04T10:05:00Z,120",
            "2026-12-04T10:10:00Z,140",
            "2026-12-04T10:15:00Z,160",
            "2026-12-04T10:20:00Z,180",
            "2026-12-04T10:25:00Z,210",
        ]
    )
    high_cap = api_upload_dataset(
        UploadDatasetRequest(filename="web.csv", csv_text=csv_text, capacity_rps=100.0, margin=0.2)
    )
    low_cap = api_upload_dataset(
        UploadDatasetRequest(filename="web.csv", csv_text=csv_text, capacity_rps=25.0, margin=0.2)
    )
    assert high_cap["summary"]["model_used"] == "exp_smoothing"
    assert high_cap["services"][0]["service_id"] == "web"
    assert low_cap["services"][0]["recommended_pods"] > high_cap["services"][0]["recommended_pods"]


def test_upload_invalid_csv_raises_400():
    with pytest.raises(HTTPException) as exc:
        api_upload_dataset(UploadDatasetRequest(filename="empty.csv", csv_text="   "))
    assert exc.value.status_code == 400


def test_autoscale_scales_deployment_and_guards_offline_or_hpa(tmp_path, monkeypatch):
    monkeypatch.setattr("kpredict.dashboard.server._project_root", lambda: tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/policy.yaml").write_text(
        "capacity_rps_per_pod: 70.0\nmargin: 0.2\nquantile: q90\n"
        "r_min: 1\nr_max: 10\ndry_run: true\n",
        encoding="utf-8",
    )

    # 1. Offline cluster -> 503
    monkeypatch.setattr("kpredict.dashboard.server._run_kubectl", lambda args: (False, "offline"))
    with pytest.raises(HTTPException) as exc503:
        api_autoscale(AutoscaleRequest(target_replicas=3))
    assert exc503.value.status_code == 503

    # 2. Conflicting HPA -> 409
    def fake_kubectl_hpa(args):
        if args[:2] == ["get", "deployment"]:
            return True, '{"spec":{"replicas":1}}'
        if args[:2] == ["get", "hpa"]:
            return True, '{"items":[{"spec":{"scaleTargetRef":{"name":"demo-app"}}}]}'
        return False, "unexpected"

    monkeypatch.setattr("kpredict.dashboard.server._run_kubectl", fake_kubectl_hpa)
    with pytest.raises(HTTPException) as exc409:
        api_autoscale(AutoscaleRequest(target_replicas=3))
    assert exc409.value.status_code == 409

    # 3. Clean scale -> scales deployment to 4 and appends applied log
    calls = []

    def fake_kubectl_ok(args):
        calls.append(args)
        if args[:2] == ["get", "deployment"]:
            return True, '{"spec":{"replicas":1}}'
        if args[:2] == ["get", "hpa"]:
            return True, '{"items":[]}'
        if args[0] == "scale":
            return True, "deployment.apps/demo-app scaled"
        return False, "unexpected"

    monkeypatch.setattr("kpredict.dashboard.server._run_kubectl", fake_kubectl_ok)
    res = api_autoscale(AutoscaleRequest(target_replicas=4))
    assert res["ok"] is True
    assert res["previous_replicas"] == 1
    assert res["applied_replicas"] == 4
    assert res["decision"]["status"] == "applied"
    assert ["scale", "deployment/demo-app", "--replicas=4"] in calls
    dec_feed = api_decisions(limit=5)
    assert dec_feed["total"] == 1
    assert dec_feed["decisions"][0]["applied_replicas"] == 4


def test_upload_scales_above_ten_pods_when_traffic_demands():
    csv_text = "\n".join(
        [
            "time,rps",
            "2026-12-04T10:00:00Z,1200",
            "2026-12-04T10:05:00Z,1350",
            "2026-12-04T10:10:00Z,1500",
            "2026-12-04T10:15:00Z,1700",
            "2026-12-04T10:20:00Z,1850",
            "2026-12-04T10:25:00Z,2000",
        ]
    )
    res = api_upload_dataset(
        UploadDatasetRequest(filename="heavy.csv", csv_text=csv_text, capacity_rps=70.0, margin=0.2)
    )
    assert res["services"][0]["recommended_pods"] > 20
    assert res["summary"]["r_max"] is None
