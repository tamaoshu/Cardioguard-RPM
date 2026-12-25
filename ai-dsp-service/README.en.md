# ai-dsp-service

**English** | [Українська](README.md)

Microservice for streaming ECG/PPG processing: synthetic generation or MIT-BIH playback, Butterworth bandpass filtering, SQI, HRV, CNN–BiLSTM classification (ONNX Runtime), Kafka publishing, InfluxDB writes, and SOAP summary generation (`/llm/soap`) via Ollama (with a deterministic template fallback).

## Model

`models/cardio_cnn_lstm.onnx` (versioned) — trained on `splits/split_v2.json` with zero patient overlap:

- Architecture: CNN front-end → two-layer BiLSTM → avg and max pooling → linear classifier (3 classes), without an attention layer.
- The ONNX graph exposes only the `logits` output, so `analysis.attention_weights = null`, and the UI does not render an attention strip.
- Decision thresholds are stored in the model's `metadata_props` and read by `inference_engine.py`.
- SHA-256 checksum and training parameters are recorded in `docs/evaluation/final_config.json`. Actual runtime values are reported by `GET /health` → `model_info`.

Re-export the model from a checkpoint (run from the repository root):

```bash
python evaluate_and_export.py --cpu --export-onnx --checkpoint <model_best.pt>
```

> **Note:** This README originally documented the archived `B-ref` thresholds (`Noise ≥ 0.70`, else `Arrhythmia ≥ 0.10`, else `Normal`). The current production model `B8` uses `tau_arrhythmia=0.5`, `tau_noise=0.5`, and `f_high=8.0` from its ONNX `metadata_props`. See [`docs/evaluation/README.en.md`](../docs/evaluation/README.en.md) for details.

## Running

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8081
```

In Docker, the service is started via the root `docker compose up --build`. To expose port `8081` on the host, use the dev override:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build ai-dsp-service
```

## Controlling the Generator

```bash
curl -X POST http://localhost:8081/control/9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d \
  -H "Content-Type: application/json" \
  -d '{"command":"UPDATE_GENERATOR","mode":"synthetic","params":{"bpm":125,"rhythm_type":"AFIB","noise_level":0.08,"baseline_drift":true}}'
```
