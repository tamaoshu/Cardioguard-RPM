# CardioGuard-RPM

[English](README.en.md) | **Українська**

Програмний комплекс інтелектуального аналізу біометричних часових рядів та дистанційного кардіологічного моніторингу пацієнтів у режимі реального часу.

## Основні можливості

- **Моніторинг ЕКГ у реальному часі** – прийом потокової телеметрії, фільтрація сигналу, оцінка якості (SQI) та трансляція лікареві через WebSocket.
- **Класифікація серцевого ритму** – автоматичне розпізнавання станів *Normal*, *Arrhythmia* та *Noise* за допомогою нейромережевої моделі в ONNX Runtime.
- **Система тривог** – контроль порогових значень із пріоритетами (`UNRELIABLE` → `Noise-veto` → `NORMAL` → `PRE_ALERT` → `CRITICAL`).
- **Клінічні звіти (SOAP / PDF)** – генерація структурованого SOAP-висновку на основі деідентифікованих метрик сесії через локальну LLM (Ollama) із можливістю експорту в PDF.
- **Керування генератором сигналів** – вибір синтетичного режиму (зміна BPM, типу ритму, рівня шуму та дрейфу базової лінії) або даних MIT-BIH безпосередньо з вебінтерфейсу.

## Як працює система

1. **Потік телеметрії.** Сигнал ЕКГ (синтетичний або із записів MIT-BIH) надходить до `ai-dsp-service`, де проходить цифрову обробку сигналів (DSP) і розрахунок індексу якості сигналу (SQI).
2. **Інференс моделі.** 10-секундні вікна сигналу (смуга `0.5–8 Гц`) класифікуються моделлю `B8` (`CNN → BiLSTM → avg/max pooling → Softmax`, `ai-dsp-service/models/cardio_cnn_lstm.onnx`), навченою на поділі `splits/split_v2.json` із виправленим змішуванням шуму `v3_f8` (шум фільтрується разом із сигналом). Пороги класифікатора `0.50 / 0.50` та `f_high = 8.0` читаються з `metadata_props` ONNX; стандартний поріг тривоги `θ = 0.50`, `K_live = 2`, вікно групування подій `60 с`. На виправленому тесті `v3_f8` модель `B8` дає `Macro F1 0.849 ± 0.006` за 5 seed (`0.846` для експортованого seed 42). Для порівняння: попередня модель `B-ref` (архів `ai-dsp-service/models/archive/cardio_cnn_lstm_bref_v2.onnx`) мала `Macro F1 0.872 ± 0.009` на старому тесті `v2` (26 груп), але на виправленому тесті `v3_f8` давала `0.712 ± 0.011` за порогів `0.10/0.70` і `0.779 ± 0.012` за `argmax` (див. [`docs/evaluation/alarm_events_and_band.md`](docs/evaluation/alarm_events_and_band.md)).
3. **Обмін даними та зберігання.** Результати аналізу й телеметрія передаються через брокер повідомлень **Redpanda** (Kafka API). Часові ряди зберігаються в **InfluxDB**, а метадані пацієнтів, тривоги та клінічні звіти – у **PostgreSQL**.
4. **Бізнес-логіка та сповіщення.** `core-service` обробляє події, обчислює стан тривог для кожного пацієнта, керує доступом (JWT, шифрування персональних даних) і розсилає оновлення через WebSocket STOMP у клієнтський застосунок.
5. **Візуалізація та звітність.** У `frontend-client` лікар переглядає поточні графіки ЕКГ і сповіщення, керує параметрами генератора та формує SOAP-висновок: сервіс передає знеособлені метрики сесії в `ai-dsp-service`, який звертається до **Ollama** (`qwen2.5:14b`; за недоступності моделі використовується детермінований шаблон).

## Структура проєкту

| Каталог | Призначення |
|---------|-------------|
| `frontend-client/` | Вебзастосунок лікаря (React, TypeScript, Vite, Nginx) |
| `core-service/` | Бізнес-логіка, безпека, тривоги, SOAP/PDF, WebSocket STOMP (Java 21, Spring Boot) |
| `ai-dsp-service/` | Генерація й обробка сигналів ЕКГ, ONNX-інференс, інтеграція з Ollama (Python, FastAPI) |
| `infra/` | Ініціалізація PostgreSQL і створення топіків Redpanda |
| `splits/` | Поділ пацієнтів train/test без перетину груп (`split_v2.json`) |
| `docs/` | OpenAPI-контракт ([`docs/api/openapi.yaml`](docs/api/openapi.yaml)) та звіт з оцінювання ([`docs/evaluation/README.md`](docs/evaluation/README.md)) |
| `tests/` | Автоматизовані тести спільного коду |

## Безпека

- За замовчуванням назовні відкрито лише порт `80` (Nginx), який проксіює запити до внутрішніх сервісів.
- Клієнтське WebSocket-підключення (STOMP) і REST API захищено JWT, а доступ до звітів обмежується власником.
- Потоковий вхід телеметрії перевіряється HMAC-підписом, а персональні дані в БД зберігаються із шифруванням.

## Швидкий запуск

```bash
cp .env.example .env
docker compose up --build
```

Після запуску вебінтерфейс доступний за адресою `http://localhost`.

- **Тестовий лікар:** `doctor@cardioguard.local` / `Doctor123!`
- **Примітка:** перший запуск може тривати кілька хвилин, оскільки `ollama-init` завантажує модель `qwen2.5:14b`.

Для розробки з відкритими портами внутрішніх сервісів (`core-service`, `ai-dsp-service`, `Ollama`, `InfluxDB`, `Redpanda`, `PostgreSQL`):

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build
```

## Міграція PostgreSQL (групування подій тривог)

`infra/postgres/init.sql` виконується лише на порожньому томі. Якщо ви оновлюєте систему поверх **наявного** тому `postgres_data` (не видаляючи дані), застосуйте ідемпотентний скрипт міграції перед або одразу після запуску PostgreSQL:

```bash
docker compose exec -T postgres psql -U cardioguard -d cardioguard < infra/postgres/migrations/2026_12_alert_events.sql
```

У Windows PowerShell:

```powershell
Get-Content infra/postgres/migrations/2026_12_alert_events.sql -Raw | docker compose exec -T postgres psql -U cardioguard -d cardioguard
```

Скрипт додає колонки `last_triggered_at`, `trigger_count`, `max_confidence`, заповнює їх для старих рядків і створює індекс `(patient_id, last_triggered_at DESC)`. Повторний запуск безпечний.

## Повернення старої моделі (Rollback)

Резервна копія попередньої робочої моделі `B-ref` зберігається в репозиторії:

- ONNX: `ai-dsp-service/models/archive/cardio_cnn_lstm_bref_v2.onnx` (SHA-256 `b491c913666b3f2dd997f823c2574620ff2bc5410036ef1be4ee13479d07dfb4`)
- Конфіг: `docs/evaluation/archive/final_config_bref_v2.json`

Швидкий відкат (PowerShell, без видалення Docker-томів):

```powershell
Copy-Item -Force ai-dsp-service/models/archive/cardio_cnn_lstm_bref_v2.onnx ai-dsp-service/models/cardio_cnn_lstm.onnx
Copy-Item -Force docs/evaluation/archive/final_config_bref_v2.json docs/evaluation/final_config.json
# У .env задайте ALERT_DEFAULT_THRESHOLD=0.70 (або виконайте git revert 6f0fe44 9fa5b99)
docker compose up -d --build ai-dsp-service core-service frontend-client
```

Детальні кроки (включно зі зворотним SQL для `patient_profiles.alert_threshold`) — у [`docs/evaluation/alarm_events_and_band.md`](docs/evaluation/alarm_events_and_band.md).

Детальніше про API-контракт – у [`docs/api/openapi.yaml`](docs/api/openapi.yaml).