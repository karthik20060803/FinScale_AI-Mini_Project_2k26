"""Small FastAPI demo workload with a deterministic CPU-bound endpoint for capacity calibration."""

from __future__ import annotations

import hashlib
import os

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest

app = FastAPI(title="kpredict-demo-app", version="0.1.0")

WORK_ITERATIONS = int(os.getenv("WORK_ITERATIONS", "4000"))
REQUEST_COUNTER = Counter("demo_requests_total", "Total requests handled", ["endpoint"])


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/work")
def work(iterations: int | None = None) -> dict[str, object]:
    """Perform deterministic CPU-bound hashing so per-pod capacity c is repeatable."""
    REQUEST_COUNTER.labels(endpoint="/work").inc()
    iters = iterations if iterations is not None else WORK_ITERATIONS
    digest = b"kpredict-cpu-work"
    for _ in range(iters):
        digest = hashlib.sha256(digest).digest()
    return {"ok": True, "iterations": iters, "digest_prefix": digest[:4].hex()}


@app.get("/metrics")
def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest().decode("utf-8"), media_type=CONTENT_TYPE_LATEST)
