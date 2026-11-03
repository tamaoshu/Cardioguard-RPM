# Метрики класифікації та затримки інференсу

Джерело: held-out test set (`data/processed/dataset_test_ext_v2.npz`),
контрольна точка `ai-dsp-service/models/model_best.pt`,
ONNX `ai-dsp-service/models/cardio_cnn_lstm.onnx`.

Методика підготовки даних: MIT-BIH AAMI + NSTDB + AFDB з noise-mixing
треків `bw`/`em`/`ma`, зважене навчання (CE) та калібрування порогу τ.

- Правило рішення: Noise override ≥ 0.50, AFib/Arrhythmia τ = **0.20** (calibrated).
- Обсяг тестової вибірки: **32365** вікон (MIT-BIH AAMI test + NSTDB 119e\* + AFDB hold-out + noise-mix).
- Протокол latency: 200 вимірів після 20 warm-up; вікно 10 с (1000 відліків @ 100 Гц).

## 0. Порівняння етапів навчання

| Метрика | Baseline MIT-BIH | + NSTDB/AFDB | + noise-mix (поточна) | Legacy MIT-BIH (поточна модель) |
|--------|-----------------:|-------------:|----------------------:|--------------------------------:|
| Macro F1 | 0.6214 | 0.6686 | **0.8071** | 0.6963 |
| Accuracy | 0.7641 | 0.7515 | **0.8185** | 0.8625 |
| Arrhythmia Recall | 0.9169 | 0.7171 | **0.8932** | 0.8963 |
| Arrhythmia F1 | 0.7942 | 0.7095 | **0.7753** | 0.8826 |
| Noise F1 | 0.2988 | 0.4406 | **0.7632** | 0.3073 |
| Calibrated τ | 0.20 | 0.50 | **0.20** | 0.20 |

Досягнуті орієнтири на `dataset_test_ext_v2.npz`: Macro F1 ≥ 0.75, Noise F1 ≥ 0.55, Arrhythmia Recall ≥ 0.88.

Ключові зміни останнього етапу відносно попереднього:

- NSTDB tracks `bw`/`em`/`ma` змішані на 50% Normal-вікон MIT-BIH (SNR −6…12 dB).
- Sampler ratios `(0.45, 0.35, 0.20)`; CE weights `[1.0, 1.2, 1.8]`.
- Аугментація: shift + Gaussian + scale + baseline wander.
- Калібрування τ: сітка до 0.70, tie-break → τ nearest 0.35 (обрано 0.20 для max recall).

Тренувальний корпус (`dataset_train_ext_v2.npz`): 44471 вікон —
Normal 51.0% / Arrhythmia 26.6% / Noise **22.4%**.

## 1. Метрики класифікації (розширений тест)

| Metric | Value |
|--------|------:|
| Overall Accuracy | 0.8185 |
| Macro F1-Score | 0.8071 |
| Arrhythmia Precision | 0.6849 |
| Arrhythmia Recall / Sensitivity | 0.8932 |
| Arrhythmia F1-Score | 0.7753 |

### Per-class Precision / Recall / F1

| Class | Precision | Recall | F1 | Support |
|-------|----------:|-------:|---:|--------:|
| Normal | 0.8998 | 0.8663 | 0.8828 | 14231 |
| AFib/Arrhythmia | 0.6849 | 0.8932 | 0.7753 | 8697 |
| Noise | 0.8735 | 0.6777 | 0.7632 | 9437 |

## 2. Матриця помилок

| True \ Pred | Normal | AFib/Arrhythmia | Noise |
|-------------|-------:|----------------:|------:|
| Normal | 12329 | 1372 | 530 |
| AFib/Arrhythmia | 533 | 7768 | 396 |
| Noise | 840 | 2202 | 6395 |

### Arrhythmia (one-vs-rest)

| Quantity | Count |
|----------|------:|
| True Positives (TP) | 7768 |
| False Positives (FP) | 3574 |
| True Negatives (TN) | 20094 |
| False Negatives (FN) | 929 |

## 3. Затримка інференсу (на вікно 10 с)

| Runtime | Mean (ms) | Std (ms) | Min (ms) | Max (ms) | Runs |
|---------|----------:|---------:|---------:|---------:|-----:|
| PyTorch (cuda) | 0.850 | 0.149 | — | — | 200 |
| ONNX Runtime (CPU) | 0.995 | 0.335 | — | — | 200 |

Бюджет реального часу **25 ms** для ONNX на CPU виконується
(середнє 0.995 ms).

## 4. Артефакти пайплайна

- Препроцесинг: `python -m training.prepare_extended_dataset` → `dataset_train_ext_v2.npz` / `dataset_test_ext_v2.npz`
- Тренування: найкраща епоха 9 (val Macro F1 0.8606), early stopping на епосі 17
- Моделі: `models/model_best.pt`, `models/cardio_cnn_lstm.onnx`, `models/cardio_model.onnx`
- Фігури: `reports/figures/training_loss.png`, `confusion_matrix.png`, `roc_curve.png`
