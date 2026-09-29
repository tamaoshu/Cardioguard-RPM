# CardioGuard-RPM

Програмний комплекс інтелектуального аналізу біометричних часових рядів та дистанційного кардіологічного моніторингу (магістерська робота, спец. 121).

## Архітектура (Sprint 1)

```text
REST /control  →  Redpanda(telemetry.control)
                         ↓
              ai-dsp-service (generator → DSP → SQI/HRV → ONNX)
                         ↓
         telemetry.processed  +  InfluxDB(biometrics_ts)
```

- `ai-dsp-service/` — Python FastAPI AI & DSP engine
- `core-service/` — Java Spring Boot (Sprint 2)
- `frontend-client/` — React SPA (Sprint 3)
- `infra/` — Postgres init SQL, Redpanda topic bootstrap

## Швидкий старт (Docker)

1. Скопіюйте `.env.example` → `.env` (за потреби).
2. Переконайтесь, що ONNX лежить у `ai-dsp-service/models/cardio_cnn_lstm.onnx`.
3. Запустіть:

```bash
docker compose up --build
```

Сервіси:

| Сервіс | Порт |
|--------|------|
| ai-dsp-service | 8081 |
| InfluxDB | 8086 |
| Redpanda Kafka (external) | 19092 |
| PostgreSQL | 5432 |

### Керування генератором

```bash
curl -X POST http://localhost:8081/control/9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d \
  -H "Content-Type: application/json" \
  -d '{"command":"UPDATE_GENERATOR","mode":"synthetic","params":{"bpm":125,"rhythm_type":"AFIB","noise_level":0.08,"baseline_drift":true}}'
```

Health: `GET http://localhost:8081/health`

## Локальний запуск AI без брокера

```bash
cd ai-dsp-service
pip install -r requirements.txt
# PowerShell:
$env:KAFKA_ENABLED="false"; $env:INFLUX_ENABLED="false"
uvicorn app.main:app --port 8081
```

## Оцінка моделі

```bash
cd ai-dsp-service
python -m training.evaluate --checkpoint models/model_best.pt --onnx models/cardio_cnn_lstm.onnx --test-npz ../data/processed/dataset_test.npz
```

## Legacy

Кореневі `backend/`, `sensor_emulator.py`, `run_all.py` — прототип до Sprint 1; позначені deprecated. Використовуйте `docker compose` / `ai-dsp-service`.
