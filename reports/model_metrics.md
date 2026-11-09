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
Формальна ціль ТЗ Macro F1 ≥ 0.88 ще не досягнута; розрив зменшено з 0.62 до 0.81.

Ключові зміни останнього етапу:

- NSTDB tracks `bw`/`em`/`ma` змішані на 50% Normal-вікон MIT-BIH (SNR −6…12 dB).
- Sampler ratios `(0.45, 0.35, 0.20)`; CE weights `[1.0, 1.2, 1.8]`.
- Аугментація: shift + Gaussian + scale + baseline wander.
- Калібрування τ: сітка до 0.70, tie-break → τ nearest 0.35 (обрано 0.20 для max recall).

Тренувальний корпус (`dataset_train_ext_v2.npz`): 44471 вікон —
Normal 51.0% / Arrhythmia 26.6% / Noise **22.4%**.

## 1. Метрики класифікації (розширений тест)

| Metric | Value |
|--------|------:|
| Macro F1 | 0.8071 |
| Accuracy | 0.8185 |
| Arrhythmia Recall | 0.8932 |
| Arrhythmia F1 | 0.7753 |
| Noise F1 | 0.7632 |
| ONNX latency (mean) | ~1.0 ms |

## 2. Артефакти

- Фігури: `reports/figures/training_loss.png`, `confusion_matrix.png`, `roc_curve.png`
- Моделі: `ai-dsp-service/models/model_best.pt`, `cardio_cnn_lstm.onnx`
