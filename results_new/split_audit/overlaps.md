# Аудит перетинів розбиття

Джерела чисел: `C:/Users/yozor/Desktop/history/diploma/data/processed/dataset_train_ext_v3.npz`, `C:/Users/yozor/Desktop/history/diploma/data/processed/dataset_test_ext_v3.npz`, каталоги `data/external/*/RECORDS` і наявні `.dat`.

## Явні відповіді

- Перетин `patient_group` між train і test: **ТАК** — `119, 201_202`.
- NSTDB 118e* і MIT-BIH 118 по різні боки: **НІ** — MIT 118: train; NSTDB 118e*: train.
- NSTDB 119e* і MIT-BIH 119 по різні боки: **ТАК** — MIT 119: train; NSTDB 119e*: test.
- 201 і 202 по різні боки: **ТАК** — 201: train; 202: test; обидва мають `patient_group=201_202`.
- Кардіостимулятори 102/104/107/217 виключено: **ТАК**; знайдено: `немає`.
- `bw`/`em`/`ma` є самостійними ECG-record IDs у train/test: **НІ**.
- `bw`/`em`/`ma` використовуються як джерело шуму для синтетичного mix в обох поділах: **ТАК**. Код викликає `mix_noise_onto_normal_windows` окремо для MIT train і test; змішані вікна зберігають MIT `record_id`.

## Кількості

- Train: 44312 вікон, 42 record IDs, 40 унікальних patient groups.
- Test: 32053 вікон, 29 record IDs, 28 унікальних patient groups.
- Разом без подвійного рахунку: 66 patient groups.
- Перетин record IDs: `немає`; це не виявляє семантичний витік.

## AFDB

- У `RECORDS`: 25 назв; реально мають `.dat`: 23.
- Без `.dat`: `00735, 03665`.
- Поточний train: 18 — `04043, 04048, 04126, 04746, 04908, 04936, 05091, 06426, 06453, 06995, 07162, 07859, 07910, 08219, 08378, 08405, 08434, 08455`.
- Поточний test: 5 — `04015, 05121, 05261, 07879, 08215`.

## Валідація фінального протоколу

Протокол `06_patient_cv` не має одного фіксованого val. Він використовує 5-fold `StratifiedGroupKFold` на train. Для цього аудиту `groups=record_ids`. Точні списки `cv_train`/`cv_val` кожного фолду є у `records_by_split.csv`. Для legacy ext_v3 `record_ids` не кодували споріднені NSTDB/MIT та 201/202, тому така перевірка сама по собі не захищала від семантичного patient leakage. У split_v2 пов'язані записи заздалегідь розміщені на одному боці.
