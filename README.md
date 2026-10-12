# CardioGuard-RPM

Програмний комплекс інтелектуального аналізу біометричних часових рядів та
дистанційного кардіологічного моніторингу пацієнтів (магістерська робота,
спеціальність 121 «Інженерія програмного забезпечення»).

## Структура репозиторію

| Каталог | Призначення |
|---------|-------------|
| `ai-dsp-service/` | Мікросервіс генерації/обробки сигналів та ONNX-інференсу (Python / FastAPI) |
| `core-service/` | Бізнес-логіка, безпека, WebSocket STOMP (Java / Spring Boot) |
| `frontend-client/` | Клієнтський SPA (React / TypeScript / Vite) |
| `infra/` | SQL-ініціалізація PostgreSQL, скрипти топіків Redpanda |
| `docs/` | Додаткові матеріали до пояснювальної записки |
| `tests/` | Автоматизовані тести спільного коду |

Ваги моделі розміщуються локально в `ai-dsp-service/models/`
(`cardio_cnn_lstm.onnx`, за потреби `model_best.pt`). Набори MIT-BIH —
у `data/raw/` (каталоги з даними не версіонуються).

## Запуск

```bash
cp .env.example .env   # за потреби
docker compose up --build
```

| Сервіс | Порт |
|--------|------|
| ai-dsp-service | 8081 |
| InfluxDB | 8086 |
| Redpanda (Kafka API) | 19092 |
| PostgreSQL | 5432 |

Перевірка: `GET http://localhost:8081/health`

Керування генератором сигналу:

```bash
curl -X POST http://localhost:8081/control/9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d \
  -H "Content-Type: application/json" \
  -d '{"command":"UPDATE_GENERATOR","mode":"synthetic","params":{"bpm":125,"rhythm_type":"AFIB","noise_level":0.08,"baseline_drift":true}}'
```

### Локальний запуск без брокера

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
