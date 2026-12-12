# Опубліковані порти та мережі (Session 6 / Етап 7)

Джерело: `docker-compose.yml` на гілці `fix/review-2026-12`.
Знято **до** hardening (as-is), потім оновлено після змін (after).

## Мережі Compose

| Мережа | Призначення | Учасники |
|--------|-------------|----------|
| `backend-secure-net` | Дані / брокер / AI | postgres, influxdb, redpanda (+init), ollama (+init), ai-dsp-service, core-service |
| `frontend-net` | Edge → API | frontend-client, core-service, ai-dsp-service |

Внутрішній DNS (напр. `postgres:5432`, `redpanda:9092`, `ai-dsp-service:8081`) працює **без** host-publish.

## As-is (до hardening): host → container

| Сервіс | Host:Container | З хоста? |
|--------|----------------|----------|
| postgres | `5432:5432` | так |
| influxdb | `8086:8086` | так |
| redpanda | `19092:19092`, `18082:18082`, `18081:18081` | так |
| ollama | `${OLLAMA_PORT:-11434}:11434` | так |
| ai-dsp-service | `${AI_DSP_PORT:-8081}:8081` | так |
| core-service | `${CORE_SERVICE_PORT:-8080}:8080` | так |
| frontend-client | `${FRONTEND_PORT:-3000}:80` | так (UI на :3000) |
| — | 80 / 443 | **не** опубліковано |

Висновок as-is: сегментація мереж Compose **не** блокує зовнішній доступ до БД/брокера/Ollama/ai-dsp — порти опубліковані на хост.

## After hardening (default compose)

| Сервіс | Host publish (default) |
|--------|------------------------|
| postgres, influxdb, redpanda, ollama, ai-dsp, core | **немає** |
| frontend-client | `${FRONTEND_PORT:-80}:80` |
| 443 / TLS edge | **немає** (сертифікатів у репо немає) |

Демо з браузера: `http://localhost/` → Nginx → `core-service:8080` у `frontend-net`.

## Профіль / override `dev`

Файл: `docker-compose.dev.yml` (підключати явно):

```text
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d
```

Повторно публікує: 5432, 8086, 19092/18082/18081, 11434, 8081, 8080 — для Vite, k6, `sensor_emulator.py` з хоста.

Без `dev` емулятор на `127.0.0.1:8081` **не** підключиться.
