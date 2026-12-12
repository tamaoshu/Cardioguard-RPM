# Обмеження RR ≥ 330 мс (ЧСС ≤ ≈182 уд/хв)

## Код

`ai-dsp-service/app/dsp_pipeline.py`: `PEAK_DISTANCE = 33` при
`FS = 100` Гц ⇒ мінімальний RR = 330 мс ⇒
стеля ЧСС ≈ 181.8 уд/хв.
`height=0.5`.

## Вимірювання на test split_v2

Файл: `C:/Users/yozor/Desktop/history/diploma/data/processed/dataset_test_split_v2.npz` (n=29078).

| Показник | Значення |
|----------|---------:|
| Вікон з unconstrained HR > 182 | 9996 (34.38%) |
| Серед них y=Arrhythmia | 1284 |
| Серед них y=Noise | 4570 |
| Серед них y=Normal | 4142 |
| Вікон з capped HR > 0 | 29075 |
| Max free HR | 1380.1 |
| Max capped HR | 159.2 |

## Вплив на метрики класифікатора

HR / RR **не** є входом CNN/BiLSTM (вхід — вікно сигналу 10 с). Обмеження
впливає лише на відображувані HRV-метрики в телеметрії / SOAP, не на
Macro-F1 / recall моделі. Окреме перенавчання не потрібне.
