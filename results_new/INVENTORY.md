# Інвентаризація етапів 1–8 (Сесія 7)

Гілка: `fix/review-2026-12`. Базовий commit до змін:
`136921a093f1ba22df3cff626f88dbdcd948c17e` (`ENV.md`, `STATE.md`).
Джерела статусів: `STATE.md`, README/summary/conclusion у підпапках,
`ENV.md`, `QUESTIONS.md`, `REPRO.md`, `FINAL_MODEL.md`.

| Етап | Назва | Статус | Ключові файли | Коміти (з ENV/STATE) |
|------|-------|--------|---------------|----------------------|
| 1 | Аудит розбиття та витоку | **ЗРОБЛЕНО** | `split_audit/manifest.json`, `overlaps.md`, `records_by_split.csv`, `sensitivity.csv`, `preds_full.parquet`, `v2/manifest.json`, `v2/overlaps.md`, `FINAL_MODEL.md` | аудит `9b8019d`; чутливість `0bdea21`; split v2 `6e246c6` |
| 2 | Абляції, CI, FINAL_CONFIG | **ЗРОБЛЕНО** | `ablation/protocol.md`, `run_manifest.csv`, `table_3_2_new.csv`, `pairwise_diffs.csv`, `per_run_metrics.csv`, `final_config.json`, `selection.json`, `summary.md`, `dataset_provenance.json`, `auc_check.md`, `cv_vs_test.md`, `REPRO.md` | metadata/noise `698b1f4`; OOF runner `23d7993`; протокол `2f657b8` |
| 3 | SQI | **ЗРОБЛЕНО** | `sqi/summary.csv`, `alerts.csv`, `windows_*.parquet`, `alignment.json`, `decision.json`, `formula.md`, `conclusion.md`, `sqi_by_class.png` | (див. ENV сесія 3; рішення kSQI у `decision.json`) |
| 4 | Метрики тривог | **ЗРОБЛЕНО** | `alarms/facts.md`, `selection_rule.md`, `alarm_metrics.csv`, `latency.csv`, `operating_point.json`, `README.md`, `sens_vs_false_per_hour.png`, `latency_hist.png`, `mvn_test.txt` | факти `5588d11`; автомат `26a6c38`; скрипт `09126fb`; метрики/STATE `81939ac` |
| 5 | Продуктивність | **ЗРОБЛЕНО** | `perf/backpressure_60_20.*`, `backpressure_ramp_10_30.*`, `latency_summary.csv`, `latency_*_raw.csv`, `k6_*_summary.json`, `k6_table.md`, `rss_over_time.csv`, `message_size_bytes.json`, `rr_cap_note.md`, `README.md` | backpressure `f23cc94`; RSS `1930c58`; latency `b4c42f9`; k6 `105a441`; RR `835ec48` |
| 6 | Дефекти коду (SOAP, демо, покриття) | **ЗРОБЛЕНО** | `soap/session_window.md`, `metrics_corrected.json`, `facts_normalized.json`; зміна демо 201→232 (STATE); `coverage/jacoco.csv`, `SUMMARY.md`, `mvn_verify.txt` | demo `5ed6484`; SOAP `98a92f9`; JaCoCo `ff8cdd6`; STATE `14440fa` |
| 7 | Безпека й мережа | **ЗРОБЛЕНО** | `security/ports.md`, `telemetry_token.md`, `ws_auth.md`, `idor.md`, `db_tls_pii.md`, `limitations.md` | (сесія 6; ENV: verify 137 passed після hardening) |
| 8 | Смуга фільтра й версії ПЗ | **ЧАСТКОВО** | `filter/README.md`, `filter/r_amp_filtfilt_edges.json` (lean R-амплітуда / filtfilt); `versions/versions.md`, `spring_boot_bump.md`, `spring_boot_4_1_verify.txt`. Повне перенавчання FINAL_CONFIG на нових смугах — **не виконувалось** | Spring Boot bump змерджено `41bf175` (`STATE.md`) |

## Коротко по артефактах верхнього рівня

- `STATE.md` — зведення сесій 1–6.
- `QUESTIONS.md` — Q1–Q15 і безпечні рішення.
- `REPRO.md` — відтворення legacy Macro F1 `0.856324` і новий reference на split_v2.
- `FINAL_MODEL.md` — старий checkpoint (один, не ансамбль); не плутати з `ablation/final_config.json`.
- `ENV.md` — середовище, seeds, hashes NPZ/checkpoint, команди прогонів.
