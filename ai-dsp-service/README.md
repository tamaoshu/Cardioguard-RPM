# ai-dsp-service

[English](README.en.md) | **Українська**

Мікросервіс потокової обробки ЕКГ/ППГ: синтез або відтворення MIT-BIH,
смуговий фільтр Баттерворта, SQI, HRV, класифікація CNN–BiLSTM (ONNX Runtime),
публікація в Kafka, запис у InfluxDB та генерація SOAP-висновків (`/llm/soap`) через Ollama (з детермінованим шаблоном як fallback).

## Модель

`models/cardio_cnn_lstm.onnx` (версіонується) — FINAL_CONFIG, навчена на
`splits/split_v2.json` без перетину пацієнтів:

- архітектура: CNN front-end → двошаровий BiLSTM → avg- і max-pooling →
  лінійний класифікатор (3 класи), без шару уваги;
- ONNX має лише вихід `logits`, тому `analysis.attention_weights = null`, і UI
  смугу уваги не показує;
- пороги рішення (Noise ≥ 0.70, інакше Arrhythmia ≥ 0.10, інакше Normal)
  записані в `metadata_props` моделі; `inference_engine.py` читає їх звідти;
- SHA-256 і параметри навчання — у `docs/evaluation/final_config.json`.
  Фактичні значення показує `GET /health` → `model_info`.

Перезапис моделі з checkpoint, з кореня репозиторію:

```bash
python evaluate_and_export.py --cpu --export-onnx --checkpoint <model_best.pt>
```

## Запуск

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8081
```

У Docker сервіс піднімається через кореневий `docker compose up --build`. Щоб опублікувати порт `8081` на хост, використовуйте dev-override:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build ai-dsp-service
```

## Керування генератором

```bash
curl -X POST http://localhost:8081/control/9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d \
  -H "Content-Type: application/json" \
  -d '{"command":"UPDATE_GENERATOR","mode":"synthetic","params":{"bpm":125,"rhythm_type":"AFIB","noise_level":0.08,"baseline_drift":true}}'
```
