# Оцінювання класифікатора і системи (після рецензії, грудень 2026)

[English](README.en.md) | **Українська**

Стислий підсумок перевірок, на яких ґрунтуються числа пояснювальної записки.
Машиночитні дані: [`final_config.json`](final_config.json) і
[`ablation_table.csv`](ablation_table.csv). Решту виходів скрипти пишуть у
`results_new/`. Ця директорія ігнорується git.

## 1. Витік пацієнтів і split_v2

- У legacy-поділі `ext_v3` знайдено два перетини patient groups між train і test:
  - `119`: MIT-BIH 119 у train ↔ NSTDB `119e*` у test;
  - `201_202`: записи 201 і 202 належать одному пацієнту.

  Тому legacy Macro F1 0.8564 оцінено на поділі з витоком. Відтворити аудит можна через `audit_split.py`.
- AFDB має 25 назв у `RECORDS`, але сигнали лише для 23 записів: `00735` і `03665` без `.dat`. Записи з кардіостимуляторами 102/104/107/217 виключено.
- [`splits/split_v2.json`](../../splits/split_v2.json) переносить 202 і NSTDB `119e*` у train. Поділ:
  - train: **47 287** вікон / 40 груп;
  - test: **29 078** вікон / 26 груп;
  - перетину груп немає.

  Через перенесення 202 цей test уже не є класичним AAMI DS2.
- Синтетичний шум NSTDB `bw/em/ma` розділено між train і test за неперетинними половинами часу.
- Збірка датасету: `prepare_extended_dataset.py`. OOF-фолди групуються за `patient_group`: `train.py`, `train_cv.py`.

## 2. Протокол і абляції

- Протокол:
  - 5-fold patient-group OOF, 20 епох, seed 42–46;
  - однакові LR, scheduler і sampler;
  - епоха і пороги обираються лише за OOF;
  - test inference виконується тільки після фіксації вибору.
- Скрипти: `run_ablation.py` (навчання) і `analyze_ablation.py` (таблиця, paired patient-bootstrap, 1000 перевибірок 26 груп).

| Конфігурація (test, 5 seed) | Macro F1 | 95 % CI (пацієнти) | Macro AUC | Min recall |
|---|---|---|---|---|
| Baseline без EMA, argmax | 0.865 ± 0.017 | 0.804–0.914 | 0.963 | 0.837 |
| + EMA, пороги 0.50/0.50 (стара рецептура) | 0.879 ± 0.006 | 0.820–0.925 | 0.965 | 0.837 |
| Без уваги, 0.50/0.50 | 0.882 ± 0.007 | 0.825–0.928 | 0.967 | 0.856 |
| Без аугментації, 0.50/0.50 | 0.879 ± 0.008 | 0.819–0.927 | 0.966 | 0.848 |
| **FINAL_CONFIG**: без уваги, OOF-пороги 0.10/0.70 | **0.872 ± 0.009** | 0.811–0.921 | 0.967 | 0.831 |

- Жодна абляція не дає значущої різниці Macro F1: усі paired CI містять нуль. Висновок — «різниця в межах розкиду».
- Recall FINAL_CONFIG: Normal / Arrhythmia / Noise = 0.831 / 0.949 / 0.870.
- Обмеження: OOF min recall FINAL_CONFIG дорівнює 0.696. Це нижче за floor 0.80, а критерій постфактум не змінювався.

## 3. Модель у сервісі

- `ai-dsp-service/models/cardio_cnn_lstm.onnx` — **`B8`** (`no_attention`, смуга `0.5–8 Гц`, датасет `split_v3_f8` із виправленим змішуванням шуму до фільтра), seed `42`, епоха `6`. Параметри та SHA-256 див. у [`final_config.json`](final_config.json) (`selected_before_test_evaluation: false`, оскільки заміну робочої моделі ухвалено після перегляду тестових результатів `v3_f8` та 1-секундного тесту з неперервним шумом).
- Параметри рішення записані в `metadata_props` ONNX (`tau_arrhythmia=0.5`, `tau_noise=0.5`, `f_high=8.0`). `inference_engine.py` читає їх звідти.
- Шару уваги в моделі немає, тому ONNX має лише вихід `logits`, і UI не показує смугу уваги.
- Експорт (checkpoint у git не зберігається):

  ```bash
  python evaluate_and_export.py --cpu --export-onnx --f-high 8.0 \
    --checkpoint results_new/band/B8/final/model_best.pt \
    --onnx ai-dsp-service/models/cardio_cnn_lstm.onnx \
    --test-npz data/processed/dataset_test_split_v3_f8.npz
  ```

- Перевірка після експорту (`results_new/band/B8/candidate_export.json`):
  - parity PyTorch ↔ ONNX (CPU): max abs diff `1.43·10⁻⁶`;
  - тест `v3_f8`: Macro F1 **`0.8461`**, recall Normal / Arrhythmia / Noise = `0.916 / 0.754 / 0.858` (5-seed середнє `0.849 ± 0.006`).
- Попередня модель **`B-ref`** (епоха `10`, пороги `0.10/0.70`, `split_v2`, Macro F1 `0.8724` на `v2` / `0.712 ± 0.011` на `v3_f8`) збережена як резервна копія у `ai-dsp-service/models/archive/cardio_cnn_lstm_bref_v2.onnx` і `docs/evaluation/archive/final_config_bref_v2.json`. Повний звіт і процедура відкату — у [`alarm_events_and_band.md`](alarm_events_and_band.md).

## 4. Індекс якості сигналу (SQI)

- `dsp_pipeline.compute_sqi` рахує частку Welch-потужності в смузі 0.5–8 Гц, але **після** фільтра 0.5–8 Гц. Тому на справжніх даних SQI ≈ 1.
- На split_v2 із порогами 0.10/0.70 класифікатор помилково відносить до Arrhythmia 382 вікна Noise. Лише одне з них має SQI < 0.45. Отже, твердження, що SQI відсікає такі помилки, хибне.
- За OOF-критерієм (AUC ≥ 0.80 і менше хибних тривог) пройшов лише kSQI до фільтрації. Він доступний як опція:
  - режим: `SQI_MODE=pre_filter_ksqi`;
  - поріг: `KSQI_THRESHOLD=1.9936`.

  За замовчуванням працює `post_filter`, бо практичний виграш малий. Аналіз: `analyze_sqi.py`, `sqi_analysis.py`.

## 5. Тривоги

- Офлайн-повтор автомата тривог: `eval_alarms.py`. Сітка: θ ∈ {0.5…0.8}, K ∈ {1, 2, 3}, SQI ∈ {none, kSQI}.
- **Робочої точки з чутливістю епізодів ≥ 0.90 на OOF немає.** Правило не послаблювалось.
- Діагностична точка θ=0.5, K=1:
  - OOF: чутливість 0.75;
  - test: чутливість 0.90, 67 хибних тривог на годину розмічених вікон. Це не клінічна частота.
- Затримка виявлення в офлайн-повторі: медіана 10 с, p90 12 с. Офлайн-вікна мають крок 2 с, а live-сервіс рахує вікно щосекунди (`INFERENCE_STEP=100`).
- Виправлення автомата в `AlertService`:
  - пріоритет UNRELIABLE → Noise-veto → NORMAL → PRE_ALERT → CRITICAL;
  - мінімум θ пацієнта 0.35 (UI, сервіс, SQL CHECK, OpenAPI);
  - стандартна конфігурація після впровадження `B8`: `θ = 0.50`, `K_live = 2` (див. [`alarm_events_and_band.md`](alarm_events_and_band.md)).
- Групування тривог у live-сервісі (без refractory): повторні спрацювання в межах `60 с` від `last_triggered_at` об'єднуються в одну подію зі збереженням `acknowledged` (`AlertService` використовує інжектований серверний `Clock` із допуском розбіжності годинника `±60 с`). Після кожного спрацювання лічильник K обнуляється.

## 6. Продуктивність

- Інференс одного 10-с вікна на CPU (`scripts/bench_inference_latency.py`, 50 warmup, 200 прогонів, checkpoint і ONNX однієї моделі):

  | Середовище | Середнє | Медіана | p95 | p99 | Max |
  |---|---|---|---|---|---|
  | PyTorch | 6.55 мс | 7.13 мс | 9.37 мс | 10.63 мс | 12.07 мс |
  | ONNX Runtime | 2.74 мс | 2.38 мс | 3.67 мс | 4.18 мс | 4.32 мс |

- Backpressure (`scripts/load_backpressure.py`, черга Drop-Oldest, `maxsize=200`), 60 Гц на вході / 20 Гц на виході, 20 с:
  - фактичні частоти 60.05 / 20.55 Гц;
  - викинуто 600 кадрів із 1201;
  - очікування в черзі p95 3.34 с.
- Пам'ять процесу (`scripts/perf_rss_memory.py`, 10 хв): RSS 72.5–72.8 MiB без росту. Розмір повідомлення 1928 B.
- k6, ~50 VU (`scripts/parse_k6_summary.py`), p95:
  - `patients_list` 17.7 мс;
  - `patient_detail` 20.6 мс;
  - `patient_alerts` 69.4 мс;
  - `auth_login` 286 мс (BCrypt-12).

  Генерація SOAP займає 97–173 с і виконується асинхронно.
- `PEAK_DISTANCE=33` обмежує RR ≥ 330 мс, тобто HR ≲ 182 уд/хв. На HR класифікатор не спирається.

## 7. Безпека й розгортання

- Дефолтний `docker compose` публікує лише порт 80 (Nginx). Порти для розробки — у `docker-compose.dev.yml`.
- Ingest `/ws/telemetry/{token}` вимагає HMAC `exp`+`sig` (`TELEMETRY_WS_SECRET`).
- STOMP `/ws` вимагає JWT.
- SOAP/PDF іншого лікаря повертає 403 (перевірка `loadOwned`).
- Обмеження стенда:
  - TLS немає ні на 443, ні в JDBC;
  - ключ pgcrypto передається як bind-параметр і може потрапити в журнали СКБД.
- core-service працює на Spring Boot 4.1.3. `mvn -f core-service verify` (JDK 21) проходить: 151 тест, JaCoCo LINE 97.58 %, BRANCH 87.62 % (gate ≥ 80 %).
- ai-dsp-service: 63 тести pytest, покриття 86.04 % (gate ≥ 80 %).
- Загальні тести репозиторію (`pytest tests`): 38 passed.
