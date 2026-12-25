# CardioGuard-RPM

**English** | [Українська](README.md)

An intelligent biometric time-series analysis and real-time remote cardiac patient monitoring platform.

## Key Features

- **Real-time ECG monitoring** — ingests streaming telemetry, filters signals, computes Signal Quality Index (SQI), and broadcasts updates to clinicians over WebSocket.
- **Cardiac rhythm classification** — automatically recognizes *Normal*, *Arrhythmia*, and *Noise* states using a neural network running in ONNX Runtime.
- **Alert system** — enforces prioritized threshold rules (`UNRELIABLE` → `Noise-veto` → `NORMAL` → `PRE_ALERT` → `CRITICAL`).
- **Clinical reports (SOAP / PDF)** — generates structured SOAP summaries from de-identified session metrics via a local LLM (Ollama) with PDF export.
- **Signal generator control** — switch between synthetic mode (adjustable BPM, rhythm type, noise level, and baseline drift) and MIT-BIH recordings directly from the web UI.

## How the System Works

1. **Telemetry stream.** ECG signals (synthetic or from MIT-BIH recordings) arrive at `ai-dsp-service`, where digital signal processing (DSP) and Signal Quality Index (SQI) calculation are performed.
2. **Model inference.** 10-second signal windows (`0.5–8 Hz` band) are classified by model `B8` (`CNN → BiLSTM → avg/max pooling → Softmax`, `ai-dsp-service/models/cardio_cnn_lstm.onnx`), trained on `splits/split_v2.json` with fixed `v3_f8` noise mixing (noise is filtered together with the signal). Classifier thresholds `0.50 / 0.50` and `f_high = 8.0` are read from ONNX `metadata_props`; default alert threshold `θ = 0.50`, `K_live = 2`, event grouping window `60 s`. On the fixed `v3_f8` test set, `B8` achieves `Macro F1 0.849 ± 0.006` across 5 seeds (`0.846` for the exported seed 42). For comparison, the previous model `B-ref` (archived at `ai-dsp-service/models/archive/cardio_cnn_lstm_bref_v2.onnx`) scored `Macro F1 0.872 ± 0.009` on the old `v2` test set (26 groups), but on the fixed `v3_f8` test set scored `0.712 ± 0.011` at thresholds `0.10/0.70` and `0.779 ± 0.012` at `argmax` (see [`docs/evaluation/alarm_events_and_band.md`](docs/evaluation/alarm_events_and_band.md)).
3. **Messaging and storage.** Analysis results and telemetry are exchanged through **Redpanda** (Kafka API). Time-series data is stored in **InfluxDB**, while patient metadata, alerts, and clinical reports are stored in **PostgreSQL**.
4. **Business logic and notifications.** `core-service` processes events, computes per-patient alert states, enforces access control (JWT, encrypted personal data), and pushes updates to the web client via WebSocket STOMP.
5. **Visualization and reporting.** In `frontend-client`, clinicians inspect live ECG charts and alerts, control generator parameters, and generate SOAP summaries: the service sends de-identified session metrics to `ai-dsp-service`, which calls **Ollama** (`qwen2.5:14b`; falls back to a deterministic template if unavailable).

## Project Structure

| Directory | Purpose |
|-----------|---------|
| `frontend-client/` | Clinician web application (React, TypeScript, Vite, Nginx) |
| `core-service/` | Business logic, security, alerts, SOAP/PDF, WebSocket STOMP (Java 21, Spring Boot) |
| `ai-dsp-service/` | ECG signal generation & processing, ONNX inference, Ollama integration (Python, FastAPI) |
| `infra/` | PostgreSQL initialization and Redpanda topic creation |
| `splits/` | Disjoint train/test patient split (`split_v2.json`) |
| `docs/` | OpenAPI contract ([`docs/api/openapi.yaml`](docs/api/openapi.yaml)) and evaluation report ([`docs/evaluation/README.en.md`](docs/evaluation/README.en.md)) |
| `tests/` | Automated tests for shared code |

## Security

- By default, only port `80` (Nginx) is exposed externally, proxying requests to internal services.
- Client WebSocket (STOMP) connections and the REST API are protected by JWT, and report access is restricted to the owner.
- Streaming telemetry ingest is verified with an HMAC signature, and personal data in the database is stored encrypted.

## Quick Start

```bash
cp .env.example .env
docker compose up --build
```

Once started, the web interface is available at `http://localhost`.

- **Demo clinician:** `doctor@cardioguard.local` / `Doctor123!`
- **Note:** the first startup may take several minutes because `ollama-init` downloads the `qwen2.5:14b` model.

For development with internal service ports exposed (`core-service`, `ai-dsp-service`, `Ollama`, `InfluxDB`, `Redpanda`, `PostgreSQL`):

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build
```

## PostgreSQL Migration (Alert Event Grouping)

`infra/postgres/init.sql` only runs on an empty volume. If you are upgrading over an **existing** `postgres_data` volume (without deleting data), apply the idempotent migration script before or right after starting PostgreSQL:

```bash
docker compose exec -T postgres psql -U cardioguard -d cardioguard < infra/postgres/migrations/2026_12_alert_events.sql
```

On Windows PowerShell:

```powershell
Get-Content infra/postgres/migrations/2026_12_alert_events.sql -Raw | docker compose exec -T postgres psql -U cardioguard -d cardioguard
```

The script adds the `last_triggered_at`, `trigger_count`, and `max_confidence` columns, backfills existing rows, and creates the `(patient_id, last_triggered_at DESC)` index. Re-running it is safe.

## Rolling Back to the Previous Model

A backup of the previous production model `B-ref` is stored in the repository:

- ONNX: `ai-dsp-service/models/archive/cardio_cnn_lstm_bref_v2.onnx` (SHA-256 `b491c913666b3f2dd997f823c2574620ff2bc5410036ef1be4ee13479d07dfb4`)
- Config: `docs/evaluation/archive/final_config_bref_v2.json`

Quick rollback (PowerShell, without deleting Docker volumes):

```powershell
Copy-Item -Force ai-dsp-service/models/archive/cardio_cnn_lstm_bref_v2.onnx ai-dsp-service/models/cardio_cnn_lstm.onnx
Copy-Item -Force docs/evaluation/archive/final_config_bref_v2.json docs/evaluation/final_config.json
# Set ALERT_DEFAULT_THRESHOLD=0.70 in .env (or run git revert 6f0fe44 9fa5b99)
docker compose up -d --build ai-dsp-service core-service frontend-client
```

Detailed steps (including the reverse SQL for `patient_profiles.alert_threshold`) are documented in [`docs/evaluation/alarm_events_and_band.md`](docs/evaluation/alarm_events_and_band.md).

For details on the API contract, see [`docs/api/openapi.yaml`](docs/api/openapi.yaml).
