# Єдиний протокол абляцій

## Дані

- Train/test: `data/processed/dataset_{train,test}_split_v2.npz`.
- Точний склад: `split_v2_audit/records_by_split.csv`.
- Hashes і схема часової метадані: `dataset_provenance.json`.
- Train і test використовують неперетинні часові половини кожного шумового
  треку `bw/em/ma`.

## Спільний бюджет

- 5-fold `StratifiedGroupKFold` за семантичним `patient_group`.
- 20 епох на fold; epoch вибирається за згладженим pooled OOF
  `selection_score = 0.5 * mean_recall + 0.5 * min_recall`.
- Після вибору epoch одна модель навчається на всьому train до цієї epoch.
- LR `3e-4`, weight decay `1e-3`, batch size `64`, cosine schedule,
  label smoothing і weighted sampler однакові.
- Seed: `42, 43, 44, 45, 46`; fold seed і model seed походять від run seed.
- Test inference відкладено до створення `selection.json`.

## Унікальні навчання

- `reference_old_final`: EMA, attention, augmentation.
- `baseline_no_ema`: лише EMA вимкнено.
- `no_attention`: лише attention вимкнено.
- `no_augmentation`: лише augmentation вимкнено.

`+EMA` з argmax і `+EMA + thresholds 0.50/0.50` використовують ті самі ваги
та ті самі p з `reference_old_final`; повторне навчання не виконується.

## Вибір FINAL_CONFIG

1. Вагову рецептуру обирають за найбільшим середнім OOF selection score під
   argmax по п'яти seed.
2. Пороги для обраної рецептури калібрують лише на OOF канонічного seed 42.
3. До test inference вибір записують у `selection.json`.
4. Test використовується лише для фінальної оцінки всіх наперед визначених
   абляцій і paired patient-bootstrap, не для вибору.

## Артефакти run

Локальний каталог `runs/<config>/seed_<seed>/` містить checkpoint,
`oof_predictions.parquet`, `test_predictions.parquet`, `report.json`, команди,
логи й completion markers. Великі run-артефакти не додаються в git, аналогічно
локальним NPZ і checkpoint; підсумкові CSV/MD/JSON комітяться.
