# Навантажувальне тестування CardioGuard-RPM (k6)

Мета експерименту — виміряти поведінку demo-контуру під concurrent навантаженням лікаря (REST) і realtime fan-out (STOMP), з урахуванням **SessionManager** (кілька `telemetry_token` зі своїм ECG).

Інструмент: [k6](https://k6.io/) (JS-сценарії в git). JMeter у цьому етапі не використовується.

## Середовище

1. Підняти Compose (`core` `:8080`, `ai-dsp` `:8081`, Redpanda, Postgres, Influx).
2. Встановити k6 ([документація](https://grafana.com/docs/k6/latest/set-up/install-k6/)).
3. Базовий URL API: `http://localhost:8080` (або nginx `:3000`, якщо проксує `/api` і `/ws`).

Демо-обліковий запис (seed):

- email: `doctor@cardioguard.local`
- password: `Doctor123!`

## Структура

```
load-tests/
  README.md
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

## Запуск

З кореня репозиторію (або з `load-tests/k6`):

```bash
# Smoke (sanity)
k6 run load-tests/k6/scenarios/smoke.js

# Windows helper
./load-tests/k6/run-smoke.ps1

# REST лікаря + create→START_GENERATOR
k6 run load-tests/k6/scenarios/doctor_api.js

# STOMP fan-out на один seed-пацієнт
k6 run load-tests/k6/scenarios/live_monitoring.js

# Multi-patient (до 3 seed-токенів)
k6 run -e MULTI_PATIENT=true load-tests/k6/scenarios/live_monitoring.js

# SOAP / PDF (окремо; потрібен Ollama)
k6 run -e VUS=1 -e SESSION_MINUTES=5 load-tests/k6/scenarios/soap_report.js
```

Збереження summary:

```bash
mkdir -p load-tests/results
k6 run --summary-export=load-tests/results/smoke.json load-tests/k6/scenarios/smoke.js
```

Корисні змінні середовища:

| Змінна | Дефолт | Призначення |
|--------|--------|-------------|
| `BASE_URL` | `http://localhost:8080` | HTTP API |
| `WS_URL` | `ws://localhost:8080/ws` | нативний STOMP endpoint |
| `DOCTOR_EMAIL` / `DOCTOR_PASSWORD` | seed | логін |
| `VUS` / `VUS_RAMP*` | залежить від сценарію | кількість VU |
| `MULTI_PATIENT` | `false` | розподіл VU по seed-токенах |
| `HOLD_MS` | `20000` | тривалість STOMP-сесії |
| `SESSION_MINUTES` | `5` | вікно SOAP |
| `CREATE_EVERY_N` | `20` | частота create→START у `doctor_api` |

## Сценарії та пороги

| Сценарій | Що міряє | Орієнтири thresholds |
|----------|----------|----------------------|
| `smoke` | login, list, detail, health | `http_req_failed < 1%`, p95 login/list `< 800 ms` |
| `doctor_api` | browse + create patient + START | `http_req_failed < 2%`, p95 list/detail/alerts `< 1 s` |
| `live_monitoring` | STOMP CONNECT + telemetry/risk msgs | connect p95 `< 3 s`, first telemetry p95 `< 10 s`, errors обмежені |
| `soap_report` | SOAP + list/get/PDF | p95 SOAP `< 360 s` (окремо від realtime) |

Кастомні метрики STOMP: `stomp_connect_ms`, `stomp_first_telemetry_ms`, `stomp_telemetry_messages`, `stomp_risk_messages`, `stomp_errors`.

## Як читати результати для звіту

- **p95 latency** — типовий хвіст для REST під concurrent VU.
- **http_req_failed / checks rate** — стабільність API під навантаженням.
- **stomp_telemetry_messages / msgs** — чи core встигає розсилати `telemetry.processed` підписникам.
- **stomp_first_telemetry_ms** — час від відкриття WS до першого кадру хвилі (після START у setup).
- **doctor_api_creates_ok / starts_ok** — доказ шляху «новий пацієнт → SessionManager → generator».

`MULTI_PATIENT=true` показує, що кілька seed-токенів одночасно мають живий ECG (SessionManager), а не лише fan-out одного каналу.

## Обмеження експерименту

- Kafka-топики з **1 partition** — один consumer у `core-service`.
- STOMP **SimpleBroker** in-memory — fan-out у межах одного JVM.
- `/ws/**` без JWT — сценарій міряє throughput підписок, не ACL на WebSocket.
- SOAP залежить від Ollama (`qwen2.5:14b`) — довгі таймаути, окремий прогін.
- Edge ingest (`ws://…:8081/ws/telemetry/{token}`) у цій ітерації k6 **не** покритий; внутрішній generator + SessionManager достатні для multi-patient REST/STOMP.
- DSP має **`MAX_SESSIONS` (дефолт 16)**. `doctor_api` після create→START одразу шле `STOP_GENERATOR`, щоб не забити ліміт. Якщо `live_monitoring` падає з «DSP at MAX_SESSIONS» — `docker restart cardioguard-ai-dsp`.

## Що доводить SessionManager

1. `doctor_api`: `POST /api/patients` → `POST /api/telemetry/{id}/control` `START_GENERATOR` з `accepted: true` для **нового** random `telemetryToken`.
2. `live_monitoring` + `MULTI_PATIENT=true`: START для кількох seed-пацієнтів і отримання MESSAGE на різних `/topic/telemetry.{token}`.
