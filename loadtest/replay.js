// k6 time-compressed trace replay driver for Tier B kind evaluation
// Usage: k6 run -e BASE_URL=http://localhost:8080 -e SCENARIO=bursty loadtest/replay.js
import http from "k6/http";
import { check } from "k6";

const BASE_URL = __ENV.BASE_URL || "http://localhost:8080";
const SCENARIO = __ENV.SCENARIO || "bursty";

// Example time-compressed stages (compression factor k=10: 5-min bin -> 30s)
const SCENARIOS = {
  stable: [
    { target: 40, duration: "30s" },
    { target: 45, duration: "30s" },
    { target: 42, duration: "30s" },
    { target: 44, duration: "30s" },
  ],
  variable: [
    { target: 25, duration: "30s" },
    { target: 60, duration: "30s" },
    { target: 90, duration: "30s" },
    { target: 40, duration: "30s" },
  ],
  intermittent: [
    { target: 5, duration: "30s" },
    { target: 80, duration: "30s" },
    { target: 5, duration: "30s" },
    { target: 75, duration: "30s" },
  ],
  bursty: [
    { target: 25, duration: "30s" },
    { target: 30, duration: "30s" },
    { target: 160, duration: "30s" },
    { target: 30, duration: "30s" },
  ],
};

export const options = {
  scenarios: {
    trace_replay: {
      executor: "ramping-arrival-rate",
      startRate: 20,
      timeUnit: "1s",
      preAllocatedVUs: 100,
      maxVUs: 300,
      stages: SCENARIOS[SCENARIO] || SCENARIOS.bursty,
    },
  },
  thresholds: {
    http_req_duration: ["p(95)<300"],
  },
};

export default function () {
  const res = http.get(`${BASE_URL}/work`);
  check(res, { "status is 200": (r) => r.status === 200 });
}
