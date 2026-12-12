# Правила рішення на однакових ймовірностях

Джерело: `runs/reference_old_final/seed_*/{oof,test}_predictions.parquet`.
Пороги фінальної моделі вибрано лише з OOF і зафіксовано у `selection.json` до test-evaluation.

Середня кількість змінених вікон відносно argmax:

- oof, argmax: 0.0.
- oof, thresholds_0.30_0.70: 2613.6.
- oof, thresholds_0.50_0.50: 720.2.
- test, argmax: 0.0.
- test, thresholds_0.30_0.70: 1330.0.
- test, thresholds_0.50_0.50: 667.0.

Фактичний приклад, де порогове правило повертає Normal, хоча argmax — інший клас:

- `{"split": "oof", "seed": 42, "row": 101, "argmax_class": 1, "threshold_class": 0, "p_normal": 0.35445329546928406, "p_arr": 0.46456676721572876, "p_noise": 0.1809798777103424}`
