# Відтворення старих чисел

## Legacy ext_v3

Старий frozen checkpoint на старому `dataset_test_ext_v3.npz` відтворено без
перенавчання:

- Macro F1 `0.856324`;
- recall Normal/Arrhythmia/Noise
  `0.908292 / 0.865241 / 0.787780`;
- Macro AUC `0.932842`.

Джерела: `results_new/split_audit/sensitivity.csv`,
`results_new/split_audit/preds_full.parquet` і
`results_new/split_audit/sensitivity_provenance.json`. Отже, округлене старе
`0.8564` узгоджується з наявним checkpoint; це не є невідтвореним числом.

## Виправлений протокол

Стару фінальну рецептуру повністю перенавчено на виправленому split_v2:

- канонічний seed 42: Macro F1 `0.874301`;
- п'ять seed: `0.878857 ± 0.006094`;
- patient-bootstrap 95% CI: `[0.819542; 0.925081]`;
- Macro AUC: `0.965494 ± 0.002826`.

Джерела: рядки `reference_old_final` у
`results_new/ablation/per_run_metrics.csv` і
`results_new/ablation/table_3_2_new.csv`; точні checkpoint/data hashes та
chosen epoch кожного run — `results_new/ablation/run_manifest.csv`.

Це не спроба повторно отримати `0.8564`: змінилися patient-group split,
навчальна вибірка, test-вибірка і політика синтетичного шуму. На вимогу аудиту
`bw/em/ma` тепер time-disjoint, тому reference оцінює сукупний вплив
виправленого набору даних, а не ізольовано лише перенесення записів. Старі й
нові числа не можна подавати як оцінки на тому самому test.

Чесний новий результат виявився вищим за legacy, але його CI широкий через
лише 26 test patient groups. Він не підтверджує значущу перевагу жодної
абляції за Macro F1; див. `results_new/ablation/pairwise_diffs.csv`.
