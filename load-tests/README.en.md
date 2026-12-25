# CardioGuard-RPM Load Testing (k6)

**English** | [Українська](README.md)

The goal of this experiment is to measure demo-stack behavior under concurrent clinician load (REST) and realtime fan-out (STOMP), accounting for **SessionManager** (multiple `telemetry_token` streams each with its own ECG).

Tooling: [k6](https://k6.io/) (JS scenarios in git). JMeter is not used in this stage.

## Environment

1. Start Compose with the dev override to expose `core` (`:8080`) and `ai-dsp` (`:8081`):
   `docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build`
2. Install k6 ([docs](https://grafana.com/docs/k6/latest/set-up/install-k6/)).
3. Base API URL: `http://localhost:8080` (or Nginx at `http://localhost` when proxying `/api` and `/ws`).

Demo account (seed):

- email: `doctor@cardioguard.local`
- password: `Doctor123!`

## Structure

```
load-tests/
  README.md
  README.en.md
  k6/
    lib/config.js auth.js stomp.js
    scenarios/
      smoke.js
      doctor_api.js
      live_monitoring.js
      soap_report.js
    run-smoke.ps1
    run-smoke.sh
  results/          # gitignored, summary-export
```

## Running

From the repository root (or from `load-tests/k6`):

```bash
# Smoke (sanity)
k6 run load-tests/k6/scenarios/smoke.js

# Windows helper
./load-tests/k6/run-smoke.ps1

# Clinician REST + create→START_GENERATOR
k6 run load-tests/k6/scenarios/doctor_api.js

# STOMP fan-out on a single seed patient
k6 run load-tests/k6/scenarios/live_monitoring.js

# Multi-patient (up to 3 seed tokens)
k6 run -e MULTI_PATIENT=true load-tests/k6/scenarios/live_monitoring.js

# SOAP / PDF (separate run; requires Ollama)
k6 run -e VUS=1 -e SESSION_MINUTES=5 load-tests/k6/scenarios/soap_report.js
```

Saving the summary:

```bash
mkdir -p load-tests/results
k6 run --summary-export=load-tests/results/smoke.json load-tests/k6/scenarios/smoke.js
```

Useful environment variables:

| Variable | Default | Purpose |
|----------|---------|---------|
| `BASE_URL` | `http://localhost:8080` | HTTP API |
| `WS_URL` | `ws://localhost:8080/ws` | Native STOMP endpoint |
| `DOCTOR_EMAIL` / `DOCTOR_PASSWORD` | seed | Login credentials |
| `VUS` / `VUS_RAMP*` | scenario-dependent | Virtual user count |
| `MULTI_PATIENT` | `false` | Distribute VUs across seed tokens |
| `HOLD_MS` | `20000` | STOMP session duration |
| `SESSION_MINUTES` | `5` | SOAP window length |
| `CREATE_EVERY_N` | `20` | Frequency of create→START in `doctor_api` |

## Scenarios and Thresholds

| Scenario | What it measures | Target thresholds |
|----------|------------------|-------------------|
| `smoke` | login, list, detail, health | `http_req_failed < 1%`, p95 login/list `< 800 ms` |
| `doctor_api` | browse + create patient + START | `http_req_failed < 2%`, p95 list/detail/alerts `< 1 s` |
| `live_monitoring` | STOMP CONNECT + telemetry/risk msgs | connect p95 `< 3 s`, first telemetry p95 `< 10 s`, bounded errors |
| `soap_report` | SOAP + list/get/PDF | p95 SOAP `< 360 s` (separate from realtime) |

Custom STOMP metrics: `stomp_connect_ms`, `stomp_first_telemetry_ms`, `stomp_telemetry_messages`, `stomp_risk_messages`, `stomp_errors`.

## How to Interpret Results for the Report

- **p95 latency** — typical tail latency for REST under concurrent VUs.
- **http_req_failed / checks rate** — API stability under load.
- **stomp_telemetry_messages / msgs** — whether `core` keeps up with broadcasting `telemetry.processed` to subscribers.
- **stomp_first_telemetry_ms** — time from opening WS to the first waveform frame (after START in setup).
- **doctor_api_creates_ok / starts_ok** — proof of the "new patient → SessionManager → generator" path.

`MULTI_PATIENT=true` demonstrates that multiple seed tokens simultaneously carry live ECG streams (SessionManager), not just single-channel fan-out.

## Experiment Limitations

- Kafka topics have **1 partition** — a single consumer in `core-service`.
- STOMP **SimpleBroker** is in-memory — fan-out is scoped to a single JVM.
- `/ws/**` **requires JWT** (`?access_token=<accessToken>`). Current k6 scenarios `live_monitoring.js` / `lib/stomp.js` connect to `WS_URL` without `access_token`, so for the current stack the token must be passed in the URL.
- SOAP depends on Ollama (`qwen2.5:14b`) — long timeouts, run separately.
- Edge ingest (`ws://…:8081/ws/telemetry/{token}`, requires HMAC `exp`+`sig`) is **not** covered in this k6 iteration; the internal generator + SessionManager are sufficient for multi-patient REST/STOMP.
- DSP has **`MAX_SESSIONS` (default 16)**. `doctor_api` immediately sends `STOP_GENERATOR` after create→START to avoid exhausting the limit. If `live_monitoring` fails with "DSP at MAX_SESSIONS", run `docker restart cardioguard-ai-dsp`.
