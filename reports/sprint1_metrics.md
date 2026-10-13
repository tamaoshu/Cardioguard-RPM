# Sprint 1 — Experimental Metrics & Latency Benchmarks

Source: held-out test set (`data/processed/dataset_test.npz`), checkpoint `ai-dsp-service/models/model_best.pt`, ONNX `ai-dsp-service/models/cardio_cnn_lstm.onnx`.

> Macro F1 (0.62) is below the TZ target (≥ 0.88). Latency SLA is met (~1 ms ≪ 25 ms). Retrain is deferred; see `ai-dsp-service/README.md`.

- Decision rule: Noise override ≥ 0.50, AFib/Arrhythmia τ = 0.20 (calibrated).
- Test samples: **19364**.
- Latency protocol: 200 timed runs after 20 warm-up iterations; one 10 s window (`1000` samples @ 100 Hz).

## 1. Classification metrics

| Metric | Value |
|--------|------:|
| Overall Accuracy | 0.7641 |
| Macro F1-Score | 0.6214 |
| Arrhythmia Precision | 0.7005 |
| Arrhythmia Recall / Sensitivity | 0.9169 |
| Arrhythmia F1-Score | 0.7942 |

### Per-class Precision / Recall / F1

| Class | Precision | Recall | F1 | Support |
|-------|----------:|-------:|---:|--------:|
| Normal | 0.8940 | 0.6781 | 0.7713 | 9877 |
| AFib/Arrhythmia | 0.7005 | 0.9169 | 0.7942 | 8581 |
| Noise | 0.3609 | 0.2550 | 0.2988 | 906 |

## 2. Confusion matrix

### Multiclass counts (rows = true, columns = predicted)

| True \ Pred | Normal | AFib/Arrhythmia | Noise |
|-------------|-------:|----------------:|------:|
| Normal | 6698 | 2988 | 191 |
| AFib/Arrhythmia | 495 | 7868 | 218 |
| Noise | 299 | 376 | 231 |

### Arrhythmia class (one-vs-rest)

| Quantity | Count |
|----------|------:|
| True Positives (TP) | 7868 |
| False Positives (FP) | 3364 |
| True Negatives (TN) | 7419 |
| False Negatives (FN) | 713 |

## 3. Inference latency (per 10-second window)

| Runtime | Mean (ms) | Std (ms) | Min (ms) | Max (ms) | Runs |
|---------|----------:|---------:|---------:|---------:|-----:|
| PyTorch (cuda) | 0.886 | 0.183 | 0.727 | 1.634 | 200 |
| ONNX Runtime (CPU) | 0.966 | 0.231 | 0.785 | 2.368 | 200 |

- Speed-up (PyTorch mean / ONNX mean): **0.92×**.
- Real-time budget: **25 ms** — **PASS** (ONNX mean = 0.966 ms).

## 4. Real-time constraint discussion

ONNX Runtime processed each 10-second ECG window in 0.966 ± 0.231 ms on CPU (200 runs), which is well below the 25 ms real-time budget used by the deployment smoke tests. Relative to native PyTorch (0.886 ± 0.183 ms on cuda), the exported graph yields an approximately 0.92× lower mean latency while preserving the same CNN-LSTM decision path. Because inference completes in a small fraction of the 10-second acquisition window (and of the continuous streaming update cycle), the ONNX deployment path satisfies the hard real-time constraint of latency < 25 ms for bedside / dashboard use.
