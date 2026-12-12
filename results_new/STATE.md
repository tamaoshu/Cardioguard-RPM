# Стан виправлень після рецензії

## Сесія 1 / Етап 1 — аудит розбиття та витоку (P0)

Статус: **ЗРОБЛЕНО**

- Базовий commit: `136921a093f1ba22df3cff626f88dbdcd948c17e`
- Робоча гілка: `fix/review-2026-12`
- Поточне legacy-розбиття: `data/processed/dataset_{train,test}_ext_v3.npz`
- **ВИТІК = ТАК**
- Основне розбиття надалі: **`splits/split_v2.json`**
- Основні dataset-файли надалі:
  `data/processed/dataset_{train,test}_split_v2.npz`
- **Перенавчання всіх експериментів у Сесії 2 = ТАК**

### Зроблено

- `audit_split.py` створює точні списки legacy train/test і п'яти OOF
  train/val-фолдів:
  `results_new/split_audit/records_by_split.csv`.
- Legacy ext_v3: 44 312 train-вікон / 42 record IDs / 40 patient groups;
  32 053 test-вікон / 29 record IDs / 28 patient groups. Разом — 66
  унікальних patient groups, а не 71 «пацієнт». Джерело:
  `results_new/split_audit/manifest.json`.
- Виявлено два перетини train/test patient groups:
  `119` (MIT 119 ↔ NSTDB 119e*) і `201_202`. Явні відповіді:
  `results_new/split_audit/overlaps.md`.
- AFDB: у `RECORDS` 25 назв, але `.dat` мають 23; без сигналу `00735` і
  `03665`. Поточний поділ — 18 train / 5 test. Джерело:
  `results_new/split_audit/overlaps.md`.
- Кардіостимулятори 102/104/107/217 відсутні в обох поділах. Джерело:
  `results_new/split_audit/overlaps.md`.
- `bw`/`em`/`ma` не є окремими ECG-record IDs, але використовуються як
  джерело синтетичного шуму в обох поділах. Джерело:
  `results_new/split_audit/overlaps.md`.
- Проведено один inference frozen checkpoint-а; передбачення:
  `results_new/split_audit/preds_full.parquet`, provenance і hashes:
  `results_new/split_audit/sensitivity_provenance.json`.
- Чутливість legacy-моделі:
  - повний test, n=32 053: Macro F1 `0.856324`, recall
    N/A/Noise = `0.908292 / 0.865241 / 0.787780`, macro AUC `0.932842`;
  - без груп `119;201_202`, n=29 084: Macro F1 `0.882919`, recall
    `0.905769 / 0.859811 / 0.886655`, macro AUC `0.967304`.
  Джерело всіх чисел: `results_new/split_audit/sensitivity.csv`.
- Створено group-aware `splits/split_v2.json`: 202 та NSTDB 119e*
  перенесено у train; AFDB не змінено.
- `prepare_extended_dataset.py` читає split v2 та повністю перебудував NPZ:
  - train: 47 287 вікон, 45 record IDs, 40 patient groups;
  - test: 29 078 вікон, 26 record IDs, 26 patient groups;
  - patient-group overlap: немає.
  Джерела: `results_new/split_audit/split_v2_build.txt`,
  `results_new/split_audit/v2/manifest.json`,
  `results_new/split_audit/v2/overlaps.md`.
- `train.py` і `train_cv.py` за замовчуванням використовують NPZ split v2.
  Hold-out і OOF-фолди групуються за семантичним `patient_group`, а не raw
  `record_id`.
- Фінальна стара модель — один checkpoint, не ансамбль:
  `results_new/FINAL_MODEL.md`.
- Python-тести: **54 passed**, coverage 86.09%;
  `results_new/split_audit/pytest.txt`. IDE lint: помилок немає.

### Залишилось

- У Сесії 2 заново навчити 01–08 на split v2; legacy checkpoint не вважати
  фінальним для виправленого протоколу.
- Для нових прогонів зберігати пер-віконні передбачення та рахувати метрики
  лише з них.
- Додати справжній original-signal `window_start` у майбутню схему NPZ.
- Java-тести не запускались: Maven (`mvn`) і wrapper відсутні у середовищі;
  Java-код на цьому етапі не змінювався.

### Ухвалені рішення

- Legacy ext_v3 лишається тільки для відтворення старої оцінки та аналізу
  чутливості.
- Split v2 змінює класичний AAMI DS2 через перенесення 202 до train; нові
  метрики не називати метриками незміненого classic DS2.
- Тест не використовувався для підбору порогів, епох або конфігурацій;
  застосовано пороги `0.5/0.5` із frozen checkpoint.
- Відкриті питання й безпечні рішення: `results_new/QUESTIONS.md`.
