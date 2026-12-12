# CV проти test

## Legacy 06

- OOF recall аритмії на вибраній епосі: `0.638049`.
- Test recall аритмії: `0.865241`.
- Старі per-window OOF probabilities і fold checkpoints не збережено, тому точний legacy recall за записами відновити неможливо без нового навчання.

## Новий split_v2, reference seed 42, однаковий argmax

- OOF recall аритмії: `0.613358`.
- Test recall аритмії: `0.873151`.
- Деталі за patient_group/fold: `cv_vs_test_by_group.csv`; п'ять найнижчих recall серед груп із підтримкою аритмії: `cv_vs_test_outliers.csv`.
- Розрив пояснюється різним складом пацієнтів і нерівномірною складністю записів; test не використовувався для вибору епохи, конфігурації чи порогів.
