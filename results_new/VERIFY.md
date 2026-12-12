# Незалежна перевірка ключових чисел (Сесія 7)

Перерахунок виконано 2026-12-12 з готових csv/parquet/json (pandas), без
повторного навчання чи інференсу. Збіг ТАК лише якщо значущі цифри джерела
збігаються. Окремо: один прогін наявних тестів
`python -m pytest tests/ ai-dsp-service/tests/ -q` → **80 passed**, 1 warning,
покриття рядків ai-dsp **86.07%** (лог сесії, не нова метрика моделі).

| № | Показник | Число зі STATE/README | Перерахунок | Джерело перерахунку | Збіг |
|---|----------|----------------------|-------------|---------------------|------|
| 1 | FINAL Macro F1 (середнє 5 seed) і recall N/A/Noise | STATE: `0.871996 ± 0.008736`; recall `0.830717 / 0.948508 / 0.870260` | Macro F1 `0.8719955949935722`; recall `0.8307166337935568 / 0.948508367693427 / 0.8702596940590539` | середнє рядків `config=final` у `ablation/per_run_metrics.csv` (колонки `macro_f1`, `recall_*`); збіг із рядком `final` у `ablation/table_3_2_new.csv` (`macro_f1_mean`, `recall_*_mean`) | ТАК |
| 2 | Seed 42 Macro F1 і recall (пороги 0.10/0.70) | `per_run_metrics.csv` seed 42: F1 `0.8723452702903481`; recall `0.8412886259040105 / 0.9394858113024497 / 0.8607257203842049` | F1 `0.8723452702903481`; recall `0.8412886259040105 / 0.9394858113024497 / 0.8607257203842049` | `ablation/runs/no_attention/seed_42/test_predictions.parquet` (`y_true`, `p_normal`, `p_arr`, `p_noise`; правило Noise якщо `p_noise≥0.70`, інакше Arrhythmia якщо `p_arr≥0.10`, інакше Normal) | ТАК |
| 3 | Вікна і групи train/test split_v2; перетин груп | STATE: train `47287` вікон / `40` груп; test `29078` / `26`; overlap немає | ті самі `47287/40`, `29078/26`; унікальні `patient_group` train=40, test=26, перетин `[]` | `ablation/split_v2_audit/manifest.json` (`n_windows`, `n_patient_groups`); `ablation/split_v2_audit/records_by_split.csv` (колонки `split`, `patient_group`) | ТАК |
| 4 | FINAL Macro AUC (середнє 5 seed) | STATE: `0.966863 ± 0.001061` (рядок without_attention/final AUC) | `0.966863163522391` | середнє `macro_auc` рядків `config=final` у `per_run_metrics.csv`; `table_3_2_new.csv` `macro_auc_mean` для `final` | ТАК |
| 5 | Діагностична точка тривог: чутливість і FA/год | STATE/README: OOF sens `0.7465`, FA/год `217.35`; test sens `0.8962`, FA/год `67.16` | OOF `0.7464788732394366` / `217.35360669951567`; test `0.8961937716262975` / `67.16417910447761` | `alarms/alarm_metrics.csv`, рядки `split∈{oof,test}`, `source=all`, `theta=0.5`, `k=1`, `sqi_mode=none` (колонки `episode_sensitivity`, `false_alerts_per_hour`) | ТАК |
| 6 | Noise→Arrhythmia і SQI&lt;0.45 | STATE: `382` вікон; з них SQI&lt;0.45 — `1` | `382` і `1` | `sqi/summary.csv` рядок `test,sqi_a_current` (`n_noise_to_arr`, `n_noise_to_arr_below_0_45`); підтверджено з `sqi/windows_test.parquet` (`y_true`, `p_*`, `sqi_a_current`) | ТАК |
| 7 | Затримка інференсу mean PyTorch / ONNX | STATE: PyTorch **8.21** мс, ONNX **3.20** мс | summary mean `8.213680991902947` / `3.199641010724008`; raw mean `8.213681` / `3.199641` (n=200) | `perf/latency_summary.csv` (`mean_ms`); `perf/latency_pytorch_raw.csv` і `latency_onnx_raw.csv` (`latency_ms`) | ТАК |
| 8 | Стрес черги 60/20, 20 с | STATE: produced 1201 / consumed 411 / dropped 600; Hz **60.050 / 20.550**; p50/p95/p99 `3328.53 / 3342.50 / 3541.04` мс | `1201` / `411` / `600`; Hz `60.05` / `20.55`; p50/p95/p99 `3328.5340000875294` / `3342.496099881828` / `3541.0409598611286` | `perf/backpressure_60_20.json` (відповідні ключі) | ТАК |
| 9 | k6 p95 і avg (patients_list; auth_login) | `k6_table.md`: patients_list p95≈17.7 мс; auth_login p95≈286 мс | patients_list avg `8.926447802322967`, p95 `17.7028`; auth_login avg `260.638291`, p95 `286.342075` | `perf/k6_doctor_api_summary.json` метрика `http_req_duration{name:patients_list}`; `perf/k6_auth_login_summary.json` метрика `http_req_duration{name:auth_login}` (`avg`, `p(95)`). У цих summary **немає** `p(99)` для цих endpoint | ТАК |
| 10 | RSS під навантаженням | STATE/README: **72.54–72.79 MiB** | json `72.53515625`–`72.7890625` MiB; csv min/max bytes `76058624`/`76324864` → ті самі MiB | `perf/message_size_bytes.json` (`rss_min_mib`, `rss_max_mib`); `perf/rss_over_time.csv` (`rss_bytes`) | ТАК |

## Додатково (покриття Java з наявного csv)

Перерахунок сум колонок `BRANCH_MISSED`/`BRANCH_COVERED`, `LINE_*`,
`INSTRUCTION_*` у `coverage/jacoco.csv`: гілки **260/299 = 86.9565%**,
рядки **1122/1152 = 97.3958%**, інструкції **4948/5079 = 97.4208%**. Це
збігається з `coverage/SUMMARY.md` (прогін 135 тестів). Оновленого csv після
137 тестів Spring Boot 4.1 у `results_new/coverage/` немає.

## Примітка про округлення STATE

STATE часто пише Macro F1 як `0.871996`; повне значення в csv —
`0.8719955949935722`. Це округлення джерела, не розбіжність даних.
