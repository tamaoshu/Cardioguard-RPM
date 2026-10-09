# ai-dsp-service

Python 3.11 FastAPI microservice: synthetic / MIT-BIH signal generation,
Butterworth DSP, SQI, HRV, ONNX CNN–BiLSTM inference, Kafka I/O, InfluxDB writes.

## Model note (Sprint 1)

Shipped weights use the diploma architecture (**2-layer** BiLSTM, dropout 0.3).
TZ §3.3 specifies 1 LSTM layer / dropout 0.4 — architecture alignment is deferred
so existing `model_best.pt` / ONNX weights remain valid.

**Sprint 1 evaluation baseline** (see `../reports/sprint1_metrics.md`):

| Metric | Value | Target |
|--------|-------|--------|
| Macro F1 | 0.6214 | ≥ 0.88 (follow-up retrain) |
| Arrhythmia F1 | 0.7942 | — |
| ONNX latency (mean) | ~1.0 ms | < 25 ms |

Latency SLA is met. Macro-F1 gap vs TZ is tracked for a dedicated retrain sprint
(class imbalance / Noise class); Sprint 1 does not retrain weights.

Place / keep models in `models/`:

- `cardio_cnn_lstm.onnx` (primary)
- `cardio_model.onnx` (alias)
- `model_best.pt` (optional PyTorch checkpoint)

## Local run (without Docker)

```bash
cd ai-dsp-service
pip install -r requirements.txt
set KAFKA_ENABLED=false
set INFLUX_ENABLED=false
uvicorn app.main:app --host 0.0.0.0 --port 8081
```

## Control example

```bash
curl -X POST http://localhost:8081/control/9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d ^
  -H "Content-Type: application/json" ^
  -d "{\"command\":\"UPDATE_GENERATOR\",\"mode\":\"synthetic\",\"params\":{\"bpm\":125,\"rhythm_type\":\"AFIB\",\"noise_level\":0.08,\"baseline_drift\":true}}"
```
