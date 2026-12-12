# Telemetry WebSocket token semantics (Session 6)

## As-is (до HMAC)

| Властивість | Факт |
|-------------|------|
| Формат | UUID у path `/ws/telemetry/{telemetry_token}` |
| Зберігання | `patient_profiles.telemetry_token` (unique) |
| Одноразовий? | **Ні** |
| TTL? | **Ні** |
| Підпис? | **Ні** |
| Перевірка на ai-dsp | Будь-який UUID → `ensure_session` (лише capacity) |
| «Прив’язка до пацієнта» | Лише як ключ у core/Kafka/Influx; ingest **не** перевіряв існування пацієнта |

Знання UUID = можливість стрімити (capability URL).

## After (мінімум)

- Path UUID **без міграції БД** (той самий seed `9b1deb4d-…`).
- Query обов’язкові: `exp` (unix sec) + `sig` = hex HMAC-SHA256(`{uuid}|{exp}`, `TELEMETRY_WS_SECRET`).
- Не одноразовий; TTL через `exp` (типово 3600 с).
- Прив’язка: UUID входить у підписаний payload (підробити чужий UUID без секрету не можна).
- DSP **досі** не ходить у Postgres — наявність пацієнта не перевіряється окремо.
- Модуль: `ai-dsp-service/app/telemetry_ws_auth.py`.
- Емулятор додає `exp`/`sig` автоматично (`sensor_emulator.py`).

Тести: `test_telemetry_ws_auth.py`, `test_ws_ingest.py` (foreign / expired / missing).
