# Що реально є фінальною моделлю

## Висновок

Фінальна модель експерименту `06_patient_cv` — **один checkpoint**, а не
ансамбль checkpoint-ів.

## Точний шлях у коді

1. `train_cv.py::run_cv` створює 5 OOF-фолдів, щоб вибрати епоху та, за
   окремим прапором, пороги.
2. Після вибору епохи `train_cv.py::fit` запускається ще раз на **всіх**
   train-пацієнтах (`final model on ALL training patients`).
3. `train_cv.py::run_cv` викликає `train.py::save_checkpoint` один раз для
   цієї фінальної моделі й пише `models/cv/model_best.pt`.
4. Fold-моделі використовуються для OOF-передбачень і не усереднюються під
   час тестового або production inference.

`train.py::WeightEMA` підтримує експоненційне ковзне середнє ваг однієї
моделі під час навчання. EMA не є ансамблем незалежних checkpoint-ів.

## Наявний артефакт

- Документоване джерело старого запуску: `models/cv/model_best.pt` (у цій
  копії репозиторію відсутнє).
- Активна копія для offline evaluation: `models/model_best.pt`.
- Deployment-копія: `ai-dsp-service/models/model_best.pt`.
- SHA-256 обох наявних копій:
  `3d77f1fa919037b37c65a6e41c5615d80abe6fa4d0ebf2b61c000b41100ae263`.
- Метадані checkpoint: epoch 12, seed 42, EMA 0.999, `tau_arrhythmia=0.5`,
  `tau_noise=0.5`, протокол
  `5-fold StratifiedGroupKFold OOF, final fit on all train patients`.

Метадані та hash також зафіксовано у
`results_new/split_audit/sensitivity_provenance.json`.

## Виправлення формулювання записки

Твердження про «ансамбль» на с. 54 не відповідає реалізації. Коректне
формулювання: одна CNN/BiLSTM/attention-модель, навчена на всій train-вибірці
до епохи, вибраної за pooled OOF; для її ваг під час навчання застосовано EMA.
