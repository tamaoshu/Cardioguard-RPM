# CardioGuard-RPM

Програмний комплекс інтелектуального аналізу біометричних часових рядів та
дистанційного кардіологічного моніторингу пацієнтів.

## Структура репозиторію

| Каталог | Призначення |
|---------|-------------|
| `ai-dsp-service/` | Мікросервіс генерації/обробки сигналів та ONNX-інференсу (Python / FastAPI) |
| `core-service/` | Бізнес-логіка, безпека, WebSocket STOMP (Java / Spring Boot) |
| `frontend-client/` | Клієнтський SPA (React / TypeScript / Vite) |
| `infra/` | SQL-ініціалізація PostgreSQL, скрипти топіків Redpanda |
| `docs/` | Додаткові матеріали до пояснювальної записки |
| `docs/api/openapi.yaml` | Єдиний OpenAPI 3.0 контракт (core + ai-dsp) |
| `tests/` | Автоматизовані тести спільного коду |

Класифікатор: CNN → BiLSTM → Temporal Attention → Softmax (3 класи:
Normal / Arrhythmia / Noise). Ваги моделі розміщуються локально в
`ai-dsp-service/models/` (`cardio_cnn_lstm.onnx`, за потреби `model_best.pt`).
Набори MIT-BIH — у `data/raw/` (каталоги з даними не версіонуються).

## Запуск

```bash
cp .env.example .env   # за потреби
docker compose up --build
```

| Сервіс | Порт |
|--------|------|
| frontend-client | 3000 |
| core-service | 8080 |
| ai-dsp-service | 8081 |
| Ollama (LLM SOAP) | 11434 |
| InfluxDB | 8086 |
| Redpanda (Kafka API) | 19092 |
| PostgreSQL | 5432 |

Health:

- `GET http://localhost:8080/actuator/health`
- `GET http://localhost:8081/health`

Перший запуск Ollama може зайняти час (`ollama-init` тягне `qwen2.5:14b`, ~9 GB).
На CPU перший SOAP може тривати кілька хвилин. Якщо модель недоступна,
SOAP генерується детермінованим шаблоном з тих самих метрик.

### API-контракт

Повна специфікація REST/WebSocket (обидва сервіси) — [`docs/api/openapi.yaml`](docs/api/openapi.yaml).
Перегляд: [Swagger Editor](https://editor.swagger.io/) (File → Import file) або будь-який OpenAPI UI.

### Автентифікація та API core-service

Демо-лікар: `doctor@cardioguard.local` / `Doctor123!`

```bash
curl -c cookies.txt -X POST http://localhost:8080/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"doctor@cardioguard.local","password":"Doctor123!"}'

curl -H "Authorization: Bearer <accessToken>" http://localhost:8080/api/patients
```

Керування генератором (канонічний шлях через core):

```bash
curl -X POST http://localhost:8080/api/telemetry/<patientId>/control \
  -H "Authorization: Bearer <accessToken>" \
  -H "Content-Type: application/json" \
  -d '{"command":"UPDATE_GENERATOR","mode":"synthetic","params":{"bpm":125,"rhythm_type":"AFIB","noise_level":0.08,"baseline_drift":true}}'
```

STOMP: `ws://localhost:8080/ws` → `/topic/telemetry.<telemetry_token>`

### Frontend

Після `docker compose up --build` UI доступний на http://localhost:3000
(nginx проксі `/api` і `/ws` на `core-service`).

Локальна розробка SPA:

```bash
cd frontend-client
npm install
npm run dev
```

http://localhost:5173 → логін демо-лікарем → список пацієнтів → Live Telemetry Studio.
Керування BPM/AFib на панелі генератора йде через
`POST /api/telemetry/{patientId}/control`.

### SOAP / PDF

У Live View: «Згенерувати SOAP-висновок» → модальне вікно → «Експортувати PDF-звіт».

```bash
# згенерувати SOAP (деідентифіковані метрики сесії → ai-dsp /llm/soap → clinical_reports)
curl -X POST http://localhost:8080/api/patients/<patientId>/reports/soap \
  -H "Authorization: Bearer <accessToken>" \
  -H "Content-Type: application/json" \
  -d '{"sessionMinutes":30}'

# список звітів / PDF
curl -H "Authorization: Bearer <accessToken>" \
  http://localhost:8080/api/patients/<patientId>/reports
curl -H "Authorization: Bearer <accessToken>" \
  -o report.pdf http://localhost:8080/api/reports/<reportId>/pdf
```

Змінні: `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `LLM_ENABLED`, `AI_DSP_BASE_URL`,
`INFLUXDB_*`, `SOAP_SESSION_MINUTES` (див. `.env.example`).

Навантажувальний тест backpressure:

```bash
python scripts/load_backpressure.py
```


### Локальний запуск ai-dsp без брокера

```bash
cd ai-dsp-service
pip install -r requirements.txt
# PowerShell:
$env:KAFKA_ENABLED="false"; $env:INFLUX_ENABLED="false"
uvicorn app.main:app --port 8081
```

### Оцінка класифікатора

```bash
cd ai-dsp-service
python -m training.evaluate \
  --checkpoint models/model_best.pt \
  --onnx models/cardio_cnn_lstm.onnx \
  --test-npz ../data/processed/dataset_test.npz
```
