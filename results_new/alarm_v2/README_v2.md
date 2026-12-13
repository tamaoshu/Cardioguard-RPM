# Сесія 8b — метрика чутливості v2

**v2 — пост-фактум перегляд після діагностики.** Файли v1
(`grid_oof.csv`, `chosen_configs.json`, `test_eval.csv`, `README.md`)
не змінювались.

## Діагностика (OOF)

Джерела: `diag_missed_oof.csv`, `diag_missed_oof.md`.

Серед епізодів, які виявив legacy (θ=0.5, K=2), але не hysteresis
(θ_in=θ_out=0.5, K=2, R=0): **35** випадків. У **всіх 35** на першому
вікні епізоду hysteresis уже був у ACTIVE (тривога раніше, без нової
всередині епізоду). Медіана lead від початку вікна-тригера: **6 с**
(p25=2, p75=14; `diag_missed_oof.md`).

## Визначення v2

Епізод виявлений, якщо `t_alert ∈ [t_ep_start − 10 с, t_ep_end]`.
Хибна тривога — поза всіма такими інтервалами запису. Допуск 10 с
зафіксовано в `selection_rule_A_v2.md` до перерахунку сітки.

## Порівняння v1 vs v2 (експеримент A, seed 42)

### Вибір на OOF

| | v1 | v2 |
| --- | --- | --- |
| legacy обрано | θ=0.5, K=2, SQI=none | θ=0.5, K=3, SQI=pre_filter_ksqi |
| legacy OOF sens | 0.7025 | 0.7025 |
| legacy OOF FA/год | 99.20 | 48.34 |
| legacy OOF n_alerts | — | 3435 |
| legacy OOF alerts/ep | — | 3.812 |
| hysteresis | **не обрано** (макс. sens 0.6408) | **обрано**: θ_in=0.5, θ_out=0.35, K=2, R=30, median5, SQI=none |
| hysteresis OOF sens | 0.6408 (діагн.) | 0.7077 |
| hysteresis OOF FA/год | 16.25 (діагн.) | 5.367 |
| hysteresis OOF n_alerts | — | 630 |
| hysteresis OOF alerts/ep | — | 0.861 |
| джерело | `chosen_configs.json` | `chosen_configs_v2.json` |

### Тест

| | v1 legacy | v1 hyst (діагн.) | v2 legacy | v2 hyst |
| --- | ---: | ---: | ---: | ---: |
| чутливість | 0.8547 | 0.7785 | 0.8547 | 0.7751 |
| FA/год | 24.95 | 14.24 | 6.252 | 8.728 |
| n_alerts | 3834 | 556 | 2266 | 360 |
| alerts/ep | 11.87 | 1.128 | 7.491 | 0.758 |
| джерело | `test_eval.csv` | `test_eval.csv` | `test_eval_v2.csv` | `test_eval_v2.csv` |

### Bootstrap v2 (1000 × 26 груп)

Джерело: `bootstrap_v2.csv`.

- FA/год ratio (hyst/legacy): середнє `1.537`, 95% CI `[0.278; 3.314]`
  (містить 1 — різниця FA не значуща в бік hysteresis);
- Δ чутливість (hyst − legacy): `−0.080`, CI `[−0.112; −0.039]`;
- alerts/ep ratio (hyst/legacy): `0.104`, CI `[0.063; 0.157]`.

## Висновок

- Діагностика підтвердила артефакт v1: «пропуски» hysteresis = ACTIVE
  до початку епізоду.
- За v2 на OOF hysteresis **досягає** sens ≥ 0.70 і має набагато нижчий
  FA/год, ніж обраний legacy.
- На тесті для **цих** обраних точок FA/год у hysteresis **не менший**
  за legacy (6.25 vs 8.73); чутливість нижча. Менше дубльованих тривог
  на епізод (alerts/ep) — так, але це не компенсує відсутність виграшу
  FA/год на hold-out за правилом сесії.
- v2 лишається пост-фактум переглядом; не підміняє pre-registered v1.

## Файли

- `diag_missed_oof.*`, `selection_rule_A_v2.md`, `metric_v2.py`,
  `run_alarm_v2_metric.py`
- `grid_oof_v2.csv`, `chosen_configs_v2.json`, `test_eval_v2.csv`,
  `bootstrap_v2.csv`
