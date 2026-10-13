# Метрики класифікації та затримки інференсу

Джерело: held-out test set (`data/processed/dataset_test.npz`),
контрольна точка `ai-dsp-service/models/model_best.pt`,
ONNX `ai-dsp-service/models/cardio_cnn_lstm.onnx`.

- Правило рішення: Noise override ≥ 0.50, AFib/Arrhythmia τ = 0.20.
- Обсяг тестової вибірки: **19364** вікон.
- Протокол latency: 200 вимірів після 20 warm-up; вікно 10 с (1000 відліків @ 100 Гц).

## 1. Метрики класифікації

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

## 2. Матриця помилок

| True \ Pred | Normal | AFib/Arrhythmia | Noise |
|-------------|-------:|----------------:|------:|
| Normal | 6698 | 2988 | 191 |
| AFib/Arrhythmia | 495 | 7868 | 218 |
| Noise | 299 | 376 | 231 |

### Arrhythmia (one-vs-rest)

| Quantity | Count |
|----------|------:|
| True Positives (TP) | 7868 |
| False Positives (FP) | 3364 |
| True Negatives (TN) | 7419 |
| False Negatives (FN) | 713 |

## 3. Затримка інференсу (на вікно 10 с)

| Runtime | Mean (ms) | Std (ms) | Min (ms) | Max (ms) | Runs |
|---------|----------:|---------:|---------:|---------:|-----:|
| PyTorch (cuda) | 0.886 | 0.183 | 0.727 | 1.634 | 200 |
| ONNX Runtime (CPU) | 0.966 | 0.231 | 0.785 | 2.368 | 200 |

Бюджет реального часу **25 ms** для ONNX на CPU виконується
(середнє 0.966 ms).
