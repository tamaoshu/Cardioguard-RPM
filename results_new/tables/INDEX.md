# Індекс таблиць і рисунків для тексту

Копії без змін з прогонів сесій 2–6. Джерело = шлях у `results_new/` поза
`tables/` / `figures/`.

| Файл | Що показує | Прогін / джерело | Що змінилось проти старої версії |
|------|------------|------------------|----------------------------------|
| `table_3_2_new.csv` | Абляції: Macro F1/AUC, recall, patient CI | Сесія 2, `ablation/table_3_2_new.csv` | Замінює одноразові числа `docs/model_comparison` / `reports/chapter3_metrics` на 5 seed + CI на split_v2 |
| `pairwise_diffs.csv` | Парні Δ і 95% CI | Сесія 2, `ablation/pairwise_diffs.csv` | Раніше значущість абляцій за Macro F1 не оцінювалась patient-bootstrap |
| `per_run_metrics.csv` | Метрики кожного seed | Сесія 2 | Немає аналога в `reports/` |
| `alarm_metrics.csv` | Сітка θ/K/SQI: sens, FA/год, latency | Сесія 4 | Старих FA/год у `reports/` немає |
| `alarm_latency.csv` | Розподіл затримки до першої тривоги | Сесія 4, `alarms/latency.csv` | Немає в `reports/` |
| `sqi_summary.csv` | SQI за варіантами й класами; Noise→Arr | Сесія 3 | Замінює невірне «1088 відсічено SQI&lt;0.45» |
| `sqi_alerts.csv` | Хибні Noise-тривоги за бар’єрами | Сесія 3 | Немає в `reports/` |
| `latency_summary.csv` | PyTorch vs ONNX mean/median/p95/p99 | Сесія 5 | Новий прогін (warmup 50); старий — `chapter3_metrics` warmup 20 |
| `k6_latency_by_endpoint.csv` | k6 avg/med/p95 по endpoint | Сесія 5 | Старих k6 у `reports/` немає |
| `backpressure_60_20.csv` | Глибина/латентність черги 60/20 | Сесія 5 | Замінює `reports/backpressure_load.md` (інший pacing: 645/331/123) |
| `rss_over_time.csv` | RSS у часі | Сесія 5 | Немає в `reports/` |
| `jacoco.csv` | JaCoCo по класах | Сесія 5 (135 тестів) | Старого покриття в `reports/` немає |
| `../figures/sqi_by_class.png` | Розподіл SQI за класами | Сесія 3 | Нове |
| `../figures/sens_vs_false_per_hour.png` | Чутливість vs FA/год | Сесія 4 | Нове |
| `../figures/latency_hist.png` | Гістограма затримки тривог | Сесія 4 | Нове |
| `../figures/backpressure_60_20.png` | Черга під 60/20 | Сесія 5 | Нова методика vs `docs/figures/backpressure_queue.png` |
| `../figures/rss_over_time.png` | RSS ≈10 хв | Сесія 5 | Нове |
