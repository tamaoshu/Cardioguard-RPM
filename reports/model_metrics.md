# Метрики класифікації та затримки інференсу

Джерело (після розширення NSTDB + AFDB): held-out test set
(`data/processed/dataset_test_ext.npz`), контрольна точка
`ai-dsp-service/models/model_best.pt`, ONNX
`ai-dsp-service/models/cardio_cnn_lstm.onnx`.

- Правило рішення: Noise override ≥ 0.50, AFib/Arrhythmia τ = 0.50 (calibrated).
- Обсяг тестової вибірки: **27427** вікон (MIT-BIH AAMI test + NSTDB 119e\* + AFDB hold-out).
- Протокол latency: 200 вимірів після 20 warm-up; вікно 10 с (1000 відліків @ 100 Гц).

## 0. До / після (порівняння)

| Метрика | Baseline (MIT-BIH only, `dataset_test.npz`) | Extended test (`dataset_test_ext.npz`) | Legacy test з новою моделлю |
|--------|---------------------------------------------:|---------------------------------------:|----------------------------:|
| Macro F1 | 0.6214 | **0.6686** | 0.6342 |
| Accuracy | 0.7641 | 0.7515 | 0.8248 |
| Arrhythmia Recall | 0.9169 | 0.7171 | 0.7218 |
| Arrhythmia F1 | 0.7942 | 0.7095 | 0.8209 |
| Noise F1 | 0.2988 | **0.4406** | 0.2047 |
| Calibrated τ | 0.20 | 0.50 | 0.50 |

Примітки:

- Baseline — попередня модель на MIT-BIH test (див. архів метрик до ретрейну).
- Extended test містить жорсткіший Noise (NSTDB patient 119, SNR ≤ 12 dB) і AFDB;
  Macro F1 та Noise F1 зросли відносно baseline.
- На legacy MIT-BIH test Noise лишається слабким (інший тип артефактів у анотаціях `~`),
  але Arrhythmia F1 тримається ≥ 0.82 при τ = 0.50.
- На validation (сумісний домен NSTDB 118) Noise F1 досягав ≈ 0.88 — модель
  вивчає NSTDB-шум, коли train/val збігаються за пацієнтом/типом шуму.

Тренувальний корпус (`dataset_train_ext.npz`): 39019 вікон —
Normal 58.2% / Arrhythmia 30.3% / Noise 11.6% (раніше Noise ≪ 5%).

## 1. Метрики класифікації (extended test)

| Metric | Value |
|--------|------:|
| Overall Accuracy | 0.7515 |
| Macro F1-Score | 0.6686 |
| Arrhythmia Precision | 0.7020 |
| Arrhythmia Recall / Sensitivity | 0.7171 |
| Arrhythmia F1-Score | 0.7095 |

### Per-class Precision / Recall / F1

| Class | Precision | Recall | F1 | Support |
|-------|----------:|-------:|---:|--------:|
| Normal | 0.8217 | 0.8928 | 0.8558 | 14231 |
| AFib/Arrhythmia | 0.7020 | 0.7171 | 0.7095 | 8697 |
| Noise | 0.5420 | 0.3712 | 0.4406 | 4499 |

## 2. Матриця помилок

| True \ Pred | Normal | AFib/Arrhythmia | Noise |
|-------------|-------:|----------------:|------:|
| Normal | 12705 | 660 | 866 |
| AFib/Arrhythmia | 1915 | 6237 | 545 |
| Noise | 841 | 1988 | 1670 |

### Arrhythmia (one-vs-rest)

| Quantity | Count |
|----------|------:|
| True Positives (TP) | 6237 |
| False Positives (FP) | 2648 |
| True Negatives (TN) | 16082 |
| False Negatives (FN) | 2460 |

## 3. Затримка інференсу (на вікно 10 с)

| Runtime | Mean (ms) | Std (ms) | Min (ms) | Max (ms) | Runs |
|---------|----------:|---------:|---------:|---------:|-----:|
| PyTorch (cuda) | 0.827 | 0.117 | 0.737 | 1.508 | 200 |
| ONNX Runtime (CPU) | 1.206 | 0.628 | 0.770 | 3.702 | 200 |

Бюджет реального часу **25 ms** для ONNX на CPU виконується
(середнє 1.206 ms).

## 4. Артефакти пайплайна

- Препроцесинг: `python -m training.prepare_extended_dataset`
- Тренування: `dataset_train_ext.npz` / `dataset_test_ext.npz` + аугментація
  (shift + Gaussian noise + amplitude scale)
- Моделі: `models/model_best.pt`, `models/cardio_cnn_lstm.onnx`, `models/cardio_model.onnx`
- Фігури: `reports/figures/training_loss.png`, `confusion_matrix.png`, `roc_curve.png`
