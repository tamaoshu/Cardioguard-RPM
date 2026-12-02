# ai-dsp-service

Мікросервіс потокової обробки ЕКГ/ППГ: синтез або відтворення MIT-BIH,
смуговий фільтр Баттерворта, SQI, HRV, класифікація CNN–BiLSTM–Attention
(ONNX Runtime), публікація в Kafka та запис у InfluxDB.

## Модель

У каталозі `models/` очікуються:

- `cardio_cnn_lstm.onnx` — основний граф інференсу
- `model_best.pt` — контрольна точка PyTorch (для оцінки / експорту)

Архітектура: CNN front-end → двошаровий BiLSTM → additive Temporal Attention
(контекст конкатенується з avg- і max-pooling) → лінійний класифікатор (3 класи).
ONNX експортує `logits` і `attention` (T=125); ваги потрапляють у
`analysis.attention_weights` для live-оверлею на фронті (upsample ×8).
Метрики на held-out test set фіксуються у `reports/model_metrics.md` після
запуску `python -m training.evaluate`.

## Запуск

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8081
```

У Docker сервіс піднімається через кореневий `docker compose up --build`.

## Керування генератором

```bash
curl -X POST http://localhost:8081/control/9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d \
  -H "Content-Type: application/json" \
  -d "{\"command\":\"UPDATE_GENERATOR\",\"mode\":\"synthetic\",\"params\":{\"bpm\":125,\"rhythm_type\":\"AFIB\",\"noise_level\":0.08,\"baseline_drift\":true}}"
```
