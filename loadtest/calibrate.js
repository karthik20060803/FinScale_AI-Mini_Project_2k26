// k6 capacity calibration script: ramps RPS against 1 demo_app pod to find capacity c
// Usage: k6 run -e BASE_URL=http://localhost:8080 loadtest/calibrate.js
import http from "k6/http";
import { check } from "k6";

const BASE_URL = __ENV.BASE_URL || "http://localhost:8080";

export const options = {
  scenarios: {
    ramp_rps: {
      executor: "ramping-arrival-rate",
      startRate: 5,
      timeUnit: "1s",
      preAllocatedVUs: 50,
      maxVUs: 200,
      stages: [
        { target: 10, duration: "30s" },
        { target: 20, duration: "30s" },
        { target: 30, duration: "30s" },
        { target: 45, duration: "30s" },
        { target: 60, duration: "30s" },
      ],
    },
  },
  thresholds: {
    http_req_duration: ["p(95)<300"], // SLO: p95 latency < 300ms
    http_req_failed: ["rate<0.01"],
  },
};

export default function () {
  const res = http.get(`${BASE_URL}/work`);
  check(res, { "status is 200": (r) => r.status === 200 });
}
